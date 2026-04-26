"""
Sesión 2 - Ejercicio 1: Evaluador de relevancia (RAG con filtro)

Objetivo
--------
Tras recuperar fragmentos del vector store, un segundo paso con el LLM
decide si el contexto es realmente útil para la pregunta. Solo si es así
se genera la respuesta RAG; si no, se informa al usuario de que no hay
información suficiente en los documentos.

Instrucciones
-------------
1. Reutiliza el patrón de carga de PDF, chunking y Chroma de
   sesion_2/2_conexion_documentos.py (ajusta la ruta al PDF: desde esta
   carpeta son dos niveles arriba hasta la raíz del proyecto, luego datos/).
2. Recupera k fragmentos con el retriever para una PREGUNTA fija.
3. Construye un prompt que pida al modelo un JSON con:
   - es_relevante (booleano)
   - razon (breve texto)
   Usa response_format json_object como en sesion_1/4_extraccion_json.py.
4. Si es_relevante es True, invoca una cadena RAG (prompt + contexto + pregunta)
   para la respuesta final. Si es False, imprime un mensaje claro sin inventar.

Pista: formatea los fragmentos recuperados en un solo string para el
prompt del evaluador y para el generador.
"""

import json
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Raíz del repo: sesion_2/ejercicios/ -> ../../
RUTA_PDF = os.path.join(os.path.dirname(__file__), "..", "..", "datos", "documento.pdf")

PREGUNTA = "¿Qué es la inteligencia artificial según el documento?"


def formatear_contexto(docs: list) -> str:
   return "\n\n".join(doc.page_content for doc in docs)


def main() -> None:
   print("=" * 60)
   print("EJERCICIO 1 - Evaluador de relevancia (RAG)")
   print("=" * 60)

   # 1. Cargar el PDF
   print("\n1. Cargando PDF...")
   loader = PyPDFLoader(RUTA_PDF)
   documentos = loader.load()
   print(f"   Páginas cargadas: {len(documentos)}")

   # 2. Trocear (chunking)
   print("\n2. Troceando documento...")
   splitter = RecursiveCharacterTextSplitter(
      chunk_size=500,
      chunk_overlap=50,
      separators=["\n\n", "\n", ". ", " ", ""],
   )
   chunks = splitter.split_documents(documentos)
   print(f"   Chunks generados: {len(chunks)}")

   # 3. Crear vector store + retriever
   print("\n3. Generando embeddings y almacenando en Chroma...")
   embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
   vector_store = Chroma.from_documents(
      documents=chunks,
      embedding=embeddings,
      collection_name="documento_pdf",
   )
   retriever = vector_store.as_retriever(k=3)

   # 4. Recuperar fragmentos para una pregunta fija
   print(f"\n4. Recuperando contexto para: \"{PREGUNTA}\"")
   docs_recuperados = retriever.invoke(PREGUNTA)
   contexto = formatear_contexto(docs_recuperados)
   print(f"   Fragmentos recuperados: {len(docs_recuperados)}")

   # 5. Paso evaluador de relevancia (JSON) y decisión
   print("\n5. Evaluando relevancia del contexto (LLM + JSON)...")
   llm_eval = ChatOpenAI(
      model="gpt-5.4-nano",
      temperature=0,
      model_kwargs={"response_format": {"type": "json_object"}},
   )
   eval_prompt = ChatPromptTemplate.from_template(
      "Eres un evaluador de relevancia para RAG.\n"
      "Dado una PREGUNTA y un CONTEXTO recuperado, decide si el contexto contiene\n"
      "información suficiente y directamente relacionada para responder la pregunta.\n\n"
      "Responde SOLO con un JSON válido con estas claves:\n"
      "- es_relevante: booleano\n"
      "- razon: string breve\n\n"
      "PREGUNTA: {pregunta}\n\n"
      "CONTEXTO:\n{contexto}"
   )
   eval_chain = eval_prompt | llm_eval | StrOutputParser()
   evaluacion_raw = eval_chain.invoke({"pregunta": PREGUNTA, "contexto": contexto})

   try:
      evaluacion = json.loads(evaluacion_raw)
   except json.JSONDecodeError:
      print("   No se pudo parsear el JSON del evaluador. Respuesta raw:")
      print(evaluacion_raw)
      return

   es_relevante = evaluacion.get("es_relevante", False)
   if isinstance(es_relevante, str):
      es_relevante = es_relevante.strip().lower() in {"true", "1", "yes", "si", "sí"}
   razon = evaluacion.get("razon", "")

   print(f"   es_relevante: {es_relevante}")
   if razon:
      print(f"   razon: {razon}")

   if not es_relevante:
      print("\nNo hay información suficiente en los documentos para responder sin inventar.")
      return

   # 6. Respuesta RAG (solo si es relevante)
   print("\n6. Generando respuesta final (RAG)...")
   llm = ChatOpenAI(model="gpt-5.4-nano", temperature=0)
   rag_prompt = ChatPromptTemplate.from_template(
      "Responde la pregunta basándote solo en el siguiente contexto:\n\n{context}\n\n"
      "Pregunta: {input}"
   )
   rag_chain = (
      RunnablePassthrough.assign(context=lambda _: contexto)
      | rag_prompt
      | llm
      | StrOutputParser()
   )

   print("\nRespuesta:")
   resultado = rag_chain.invoke({"input": PREGUNTA})
   print(resultado)


if __name__ == "__main__":
    main()
