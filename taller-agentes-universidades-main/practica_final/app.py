"""Práctica Final: Chatbot Agéntico con RAG, Búsqueda Web y Guardarraíles.

Arranque (desde la raíz del proyecto):
  uv run streamlit run practica_final/app.py

Requisitos clave (según README):
- UI Streamlit con historial en st.session_state
- Guardarraíl topic: LLM clasifica relevante/irrelevante antes del agente
- Tool RAG buscar_en_documento (Chroma + PDF)
- Tool web buscar_en_internet (DuckDuckGoSearchRun)
- Agente ReAct (create_react_agent) con preferencia documento → web
"""

from __future__ import annotations

import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

try:
    # LangGraph lo deprecó en v1.x (migración hacia langchain.agents)
    from langchain.agents import create_react_agent  # type: ignore
except Exception:  # pragma: no cover
    from langgraph.prebuilt import create_react_agent

load_dotenv()

# PDF por defecto del repo
RUTA_PDF = os.path.join(os.path.dirname(__file__), "..", "datos", "documento.pdf")


def _docs_to_context(docs: list) -> str:
    """Devuelve un string con fragmentos + metadatos mínimos."""
    partes: list[str] = []
    for i, d in enumerate(docs, 1):
        meta = getattr(d, "metadata", {}) or {}
        page = meta.get("page")
        page_txt = f" (pág. {page + 1})" if isinstance(page, int) else ""
        partes.append(f"[DOC {i}{page_txt}]\n{d.page_content}")
    return "\n\n".join(partes)


@st.cache_resource
def _build_vector_store(pdf_path: str) -> Chroma:
    loader = PyPDFLoader(pdf_path)
    documentos = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documentos)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="practica_final_doc",
    )
    return vector_store


def _make_tools(pdf_path: str):
    vector_store = _build_vector_store(pdf_path)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    @tool
    def buscar_en_documento(consulta: str) -> str:
        """Busca en el/los PDF indexados. Úsala primero si la pregunta es relevante."""
        docs = retriever.invoke(consulta)
        if not docs:
            return "FUENTE: documento\n(No se encontró contexto relevante en el documento.)"
        return "FUENTE: documento\n" + _docs_to_context(docs)

    ddg: DuckDuckGoSearchRun | None = None

    @tool
    def buscar_en_internet(consulta: str) -> str:
        """Busca en internet (DuckDuckGo). Úsala solo si el documento no basta o la info es muy reciente."""
        nonlocal ddg
        try:
            if ddg is None:
                ddg = DuckDuckGoSearchRun()
            results = ddg.run(consulta)
        except ImportError as e:
            return (
                "FUENTE: internet\n"
                "No se pudo inicializar la búsqueda web (falta dependencia). "
                "Instala `ddgs` y reintenta.\n"
                f"Detalle: {e}"
            )
        except Exception as e:
            return f"FUENTE: internet\nError en la búsqueda web: {e}"
        return "FUENTE: internet\n" + (results or "(Sin resultados)")

    return buscar_en_documento, buscar_en_internet


def _topic_guard(pregunta: str, historial: list, llm: ChatOpenAI) -> bool:
    """Devuelve True si es relevante para la temática del documento, False si no."""
    system = (
        "Eres un clasificador de relevancia temática.\n"
        "Tu tarea: decidir si la pregunta del usuario es relevante para un documento sobre inteligencia artificial (IA).\n"
        "Clasifica como RELEVANTE si la pregunta:\n"
        "- Trata sobre IA (definiciones, subcampos como machine learning/deep learning/LLMs, aplicaciones, ética, etc.).\n"
        "- Pide explicar/resumir/interpretar el documento (p. ej. 'explicame el documento', 'resume el documento', 'de qué trata').\n"
        "- Es una pregunta corta/ambigua pero parece un seguimiento del contexto reciente sobre IA en la conversación (p. ej. 'como se hace?', 'y eso?', 'cuantos hay?').\n"
        "Clasifica como IRRELEVANTE solo si es claramente de otro tema sin relación con IA ni con el documento (p. ej. recetas, deporte, etc.).\n"
        "Responde ÚNICAMENTE con una palabra: relevante o irrelevante.\n"
        "No añadas puntuación ni explicaciones."
    )
    # Incluir últimos 4 mensajes de historial como contexto
    ctx = ""
    if historial:
        ultimos = historial[-4:]
        ctx = "\n".join(f"{m['role']}: {m['content']}" for m in ultimos)
        ctx = f"\nHistorial reciente:\n{ctx}\n"
    human_content = f"{ctx}Pregunta actual: {pregunta}"
    msg = llm.invoke([SystemMessage(content=system), HumanMessage(content=human_content)])
    raw = (msg.content or "").strip().lower()
    if "irrelevante" in raw:
        return False
    if "relevante" in raw:
        return True
    # Fallback permisivo: solo rechazamos si lo dice explícitamente.
    return True


def _build_agent(tools: list, llm: ChatOpenAI):
    prompt = (
        "Eres un asistente experto en la temática del documento (inteligencia artificial).\n"
        "Tienes dos herramientas:\n"
        "1) buscar_en_documento: para consultar el PDF indexado.\n"
        "2) buscar_en_internet: para información actual o no presente en el documento.\n\n"
        "Reglas de uso:\n"
        "- Primero intenta buscar_en_documento.\n"
        "- Solo usa buscar_en_internet si el documento no aporta suficiente información o la pregunta requiere actualidad.\n\n"
        "En la respuesta final, indica claramente si la información proviene del documento, de internet o de ambos."
    )
    return create_react_agent(llm, tools=tools, prompt=prompt)


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "tokens_out" not in st.session_state:
        st.session_state["tokens_out"] = 0


def _shorten(text: str, max_len: int = 120) -> str:
    t = (text or "").strip().replace("\n", " ")
    if len(t) <= max_len:
        return t
    return t[: max_len - 1] + "…"


def _iter_tool_calls(result_messages: list[Any]):
    """Itera tool calls estructurados desde mensajes del agente."""
    for m in result_messages:
        calls = getattr(m, "tool_calls", None)
        if not calls:
            continue
        for c in calls:
            if isinstance(c, dict):
                yield c


def _iter_tool_outputs(result_messages: list[Any]):
    """Itera salidas de herramientas (ToolMessage-like) si están disponibles."""
    for m in result_messages:
        name = getattr(m, "name", None)
        if name in {"buscar_en_documento", "buscar_en_internet"}:
            yield str(name), str(getattr(m, "content", "") or "")


def _extract_query_from_args(args: Any) -> str | None:
    if args is None:
        return None
    if isinstance(args, str):
        return args
    if isinstance(args, dict):
        # En LangChain suele venir como {"consulta": "..."}
        q = args.get("consulta") or args.get("query") or args.get("input")
        if q is None:
            return None
        return str(q)
    return str(args)


def _build_reasoning_summary(
    *,
    user_question: str,
    used_doc: bool,
    used_web: bool,
    doc_query: str | None,
    web_query: str | None,
    doc_fragments_found: int | None,
    doc_had_context: bool | None,
    web_had_results: bool | None,
    web_had_error: bool | None,
) -> str:
    """Resumen de razonamiento (seguro) basado en señales observables.

    Nota: no muestra cadena de pensamiento literal del modelo.
    """

    pasos: list[str] = [
        "- Pasé el guardarraíl de tema (pregunta relevante para IA/documento).",
    ]

    if used_doc:
        q = _shorten(doc_query or user_question)
        if doc_fragments_found is not None and doc_fragments_found > 0:
            pasos.append(
                f"- Consulté el documento (RAG) con: “{q}” y recuperé {doc_fragments_found} fragmento(s) relevantes."
            )
        elif doc_had_context is False:
            pasos.append(
                f"- Consulté el documento (RAG) con: “{q}”, pero no encontré contexto claro."
            )
        else:
            pasos.append(f"- Consulté el documento (RAG) con: “{q}” para obtener contexto.")

    if used_web:
        q = _shorten(web_query or user_question)
        if web_had_error:
            pasos.append(f"- Intenté buscar en internet con: “{q}”, pero la búsqueda devolvió un error.")
        elif web_had_results is False:
            pasos.append(f"- Busqué en internet con: “{q}”, pero no aparecieron resultados útiles.")
        else:
            pasos.append(
                f"- Busqué en internet con: “{q}” como respaldo para completar/actualizar la respuesta."
            )

    if not used_doc and not used_web:
        pasos.append("- Respondí sin herramientas (conocimiento general y el contexto del chat).")

    pasos.append("- Redacté la respuesta final e indiqué las fuentes usadas.")
    return "\n".join(pasos)


def _history_for_agent(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Devuelve el historial compatible con LangChain/LangGraph.

    Importante: excluye metadatos de UI (p. ej. tool_calls como strings) que podrían
    romper la conversión interna a mensajes.
    """

    history: list[dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", ""))
        if role not in {"user", "assistant", "system"}:
            continue
        content = m.get("content", "")
        history.append({"role": role, "content": str(content)})
    return history


def main() -> None:
    st.set_page_config(page_title="Práctica Final", layout="centered")
    st.title("Práctica Final: Chatbot agéntico")

    if not os.getenv("OPENAI_API_KEY"):
        st.error(
            "Falta `OPENAI_API_KEY`. Crea/edita tu `.env` (desde `.env.example`) y vuelve a ejecutar."
        )
        st.stop()

    if not os.path.exists(RUTA_PDF):
        st.error(f"No se encuentra el PDF esperado en: {os.path.abspath(RUTA_PDF)}")
        st.stop()

    _init_state()

    with st.sidebar:
        with st.expander("Ajustes", expanded=True):
            temperatura_ui = st.slider("Temperatura", 0.0, 1.0, 0.0, 0.1)
            max_output_tokens = st.slider("Máx. tokens de respuesta", 64, 128000, 65000, 64)
            mostrar_trazas = st.checkbox("Mostrar herramientas usadas", value=True)
            mostrar_razonamiento = st.checkbox("Mostrar razonamiento (resumen)", value=False)
            st.divider()
            st.caption(f"Tokens de salida (sesión): **{st.session_state['tokens_out']}**")

    # Mostrar historial
    for msg in st.session_state["messages"]:
        with st.chat_message(msg.get("role", "assistant")):
            st.write(msg.get("content", ""))

            if msg.get("role") == "assistant":
                fuentes_prev = msg.get("sources")
                if fuentes_prev:
                    if isinstance(fuentes_prev, list):
                        st.caption("Fuentes: " + ", ".join(fuentes_prev))
                    else:
                        st.caption(f"Fuentes: {fuentes_prev}")

                if mostrar_trazas:
                    tool_calls_prev = msg.get("tool_calls")
                    if tool_calls_prev:
                        st.caption("Herramientas usadas:")
                        if isinstance(tool_calls_prev, list):
                            st.markdown("\n".join(tool_calls_prev))
                        else:
                            st.markdown(str(tool_calls_prev))

                if mostrar_razonamiento:
                    reasoning_prev = msg.get("reasoning_summary")
                    if reasoning_prev:
                        with st.expander("Razonamiento (resumen)"):
                            st.markdown(str(reasoning_prev))

    user_text = st.chat_input("Escribe tu pregunta...")
    if not user_text:
        return

    st.session_state["messages"].append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.write(user_text)

    # Guardarraíl (temperature=0)
    llm_guard = ChatOpenAI(model="gpt-5.4-nano", temperature=0, max_completion_tokens=10)
    relevante = _topic_guard(user_text, st.session_state["messages"], llm_guard)

    if not relevante:
        rechazo = (
            "Puedo ayudarte con preguntas relacionadas con el documento (inteligencia artificial). "
            "Si quieres, reformula tu pregunta hacia ese tema."
        )
        st.session_state["messages"].append({"role": "assistant", "content": rechazo})
        with st.chat_message("assistant"):
            st.write(rechazo)
        return

    # Agente (temperature=0 según README)
    buscar_doc, buscar_web = _make_tools(RUTA_PDF)
    llm_agent = ChatOpenAI(model="gpt-5.4-nano", temperature=temperatura_ui, max_completion_tokens=max_output_tokens)
    agent = _build_agent([buscar_doc, buscar_web], llm_agent)

    # Enviamos historial compatible (sin metadatos de UI)
    inputs: dict[str, Any] = {"messages": _history_for_agent(st.session_state["messages"]) }

    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            result = agent.invoke(inputs)

        # Acumular tokens de salida
        for m in result.get("messages", []):
            usage = (getattr(m, "response_metadata", None) or {}).get("token_usage") or {}
            st.session_state["tokens_out"] += usage.get("completion_tokens", 0)

        # Mostrar respuesta final
        last_msg = result["messages"][-1]
        assistant_text = getattr(last_msg, "content", None) or str(last_msg)
        st.write(assistant_text)

        # Fuentes y trazas (derivadas de tools realmente usadas)
        used_doc = False
        used_web = False
        tool_calls: list[str] = []

        doc_queries: list[str] = []
        web_queries: list[str] = []

        for c in _iter_tool_calls(result.get("messages", [])):
            name = c.get("name")
            args = c.get("args")
            if name == "buscar_en_documento":
                used_doc = True
                q = _extract_query_from_args(args)
                if q:
                    doc_queries.append(q)
            if name == "buscar_en_internet":
                used_web = True
                q = _extract_query_from_args(args)
                if q:
                    web_queries.append(q)
            tool_calls.append(f"- {name} {args}")

        # Señales desde el output de tools para un resumen más realista
        doc_fragments_found: int | None = None
        doc_had_context: bool | None = None
        web_had_results: bool | None = None
        web_had_error: bool | None = None

        for name, out in _iter_tool_outputs(result.get("messages", [])):
            out_l = (out or "").lower()
            if name == "buscar_en_documento":
                doc_fragments_found = out.count("[DOC ")
                if "no se encontró contexto relevante" in out_l:
                    doc_had_context = False
                else:
                    # Si hay [DOC] asumimos que sí hubo algo.
                    if doc_fragments_found and doc_fragments_found > 0:
                        doc_had_context = True
            if name == "buscar_en_internet":
                if "error en la búsqueda web" in out_l or "no se pudo inicializar" in out_l:
                    web_had_error = True
                elif "(sin resultados)" in out_l:
                    web_had_results = False
                else:
                    web_had_results = True

        if mostrar_trazas and tool_calls:
            st.caption("Herramientas usadas:")
            st.markdown("\n".join(tool_calls))

        fuentes: list[str] = []
        if used_doc:
            fuentes.append("documento")
        if used_web:
            fuentes.append("internet")
        if fuentes:
            st.caption("Fuentes: " + ", ".join(fuentes))

        reasoning_summary = _build_reasoning_summary(
            user_question=user_text,
            used_doc=used_doc,
            used_web=used_web,
            doc_query=doc_queries[0] if doc_queries else None,
            web_query=web_queries[0] if web_queries else None,
            doc_fragments_found=doc_fragments_found,
            doc_had_context=doc_had_context,
            web_had_results=web_had_results,
            web_had_error=web_had_error,
        )

        if mostrar_razonamiento:
            with st.expander("Razonamiento (resumen)"):
                st.markdown(reasoning_summary)

    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": assistant_text,
            "sources": fuentes,
            "tool_calls": tool_calls,
            "reasoning_summary": reasoning_summary,
        }
    )


if __name__ == "__main__":
    main()
