"""
Sesión 2 - Ejercicio 2: Memoria por resumen (compactar historial)

Objetivo
--------
Simular un chat cuya lista de mensajes crece. Cuando supere un umbral,
los mensajes más antiguos se resumen en un solo bloque (p. ej. un
SystemMessage con el resumen) y se conservan solo los últimos turnos.
Así se evita crecer sin límite y se mantiene contexto aproximado del pasado.

Instrucciones
-------------
1. Representa el historial como lista de mensajes LangChain:
   HumanMessage / AIMessage (y opcionalmente un SystemMessage inicial).
2. Tras cada turno simulado (o al final de una secuencia de turnos),
   si len(historial) > LIMITE, llama al LLM para resumir los mensajes
   "viejos" y reemplázalos por un único SystemMessage (o HumanMessage
   fijo) que contenga solo el resumen, seguido de los mensajes recientes
   que decidas conservar (p. ej. los últimos 4 mensajes).
3. Imprime o muestra el historial antes y después de compactar para
   comprobar que el tamaño baja y el resumen aparece.

Pista: no hace falta interfaz gráfica; un bucle for con preguntas de
ejemplo en main() es suficiente. Revisa sesion_2/3_memoria_rag.py para
el estilo de mensajes, aunque aquí implementas tú la lógica de resumen.
"""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

LIMITE_MENSAJES = 8  # al superarlo, compactar
MENSAJES_A_MANTENER = 4  # cuántos mensajes recientes conservar tras compactar


def _rol(msg) -> str:
    if isinstance(msg, HumanMessage):
        return "HUMAN"
    if isinstance(msg, AIMessage):
        return "AI"
    if isinstance(msg, SystemMessage):
        return "SYSTEM"
    return type(msg).__name__.upper()


def imprimir_historial(historial: list, titulo: str) -> None:
    print("\n" + "-" * 60)
    print(titulo)
    print("-" * 60)
    print(f"Mensajes: {len(historial)}")
    for i, msg in enumerate(historial, 1):
        contenido = (msg.content or "").strip().replace("\n", " ")
        if len(contenido) > 160:
            contenido = contenido[:160] + "…"
        print(f"{i:02d}. {_rol(msg)}: {contenido}")


def serializar_mensajes_para_resumen(mensajes: list) -> str:
    lineas: list[str] = []
    for msg in mensajes:
        if isinstance(msg, HumanMessage):
            prefijo = "Usuario"
        elif isinstance(msg, AIMessage):
            prefijo = "Asistente"
        elif isinstance(msg, SystemMessage):
            prefijo = "Sistema"
        else:
            prefijo = type(msg).__name__
        lineas.append(f"{prefijo}: {msg.content}")
    return "\n".join(lineas)


def compactar_historial(
    historial: list,
    llm: ChatOpenAI,
    limite: int = LIMITE_MENSAJES,
    mensajes_a_mantener: int = MENSAJES_A_MANTENER,
) -> list:
    """Si el historial supera el límite, resume mensajes antiguos y conserva los recientes."""
    if len(historial) <= limite:
        return historial

    # Mantener un SystemMessage inicial "fijo" (si existe) como instrucciones.
    fijos: list = []
    resto: list = list(historial)
    if resto and isinstance(resto[0], SystemMessage) and not resto[0].content.startswith("MEMORIA RESUMIDA:"):
        fijos.append(resto[0])
        resto = resto[1:]

    if mensajes_a_mantener < 0:
        mensajes_a_mantener = 0
    mensajes_a_mantener = min(mensajes_a_mantener, len(resto))

    recientes = resto[-mensajes_a_mantener:] if mensajes_a_mantener else []
    viejos = resto[:-mensajes_a_mantener] if mensajes_a_mantener else resto

    # Si no hay mensajes viejos que resumir, no compactamos.
    if not viejos:
        return fijos + resto

    texto_viejo = serializar_mensajes_para_resumen(viejos)

    prompt = ChatPromptTemplate.from_template(
        "Vas a resumir un historial de conversación para usarlo como memoria compacta.\n"
        "Reglas:\n"
        "- No inventes detalles que no estén en el historial.\n"
        "- Sé breve, pero conserva: objetivos del usuario, datos importantes, decisiones, preferencias.\n"
        "- Devuelve un resumen en español, en 4-8 viñetas (bullets) como texto.\n\n"
        "HISTORIAL A RESUMIR:\n{historial}\n"
    )
    resumen = (prompt | llm).invoke({"historial": texto_viejo}).content

    memoria = SystemMessage(content=f"MEMORIA RESUMIDA:\n{resumen.strip()}")
    return fijos + [memoria] + recientes


def main() -> None:
    print("=" * 60)
    print("EJERCICIO 2 - Memoria por resumen")
    print("=" * 60)

    llm = ChatOpenAI(model="gpt-5.4-nano", temperature=0)

    historial: list = [
        SystemMessage(
            content=(
                "Eres un asistente útil. Mantén el contexto de la conversación. "
                "Si te falta información, pide aclaraciones."
            )
        )
    ]

    # Simulación de varios turnos (no hace falta que el asistente sea realista).
    turnos = [
        ("Hola, estoy preparando un taller de agentes.", "¡Genial! ¿Qué tema quieres cubrir primero?"),
        ("Quiero explicar RAG con PDFs.", "Perfecto: carga PDF, trocea, embeddings y retriever."),
        ("¿Qué chunk_size recomiendas?", "Empieza con 500 y chunk_overlap 50, y ajusta."),
        ("También quiero hablar de herramientas de búsqueda web.", "Puedes exponer una tool y un agente ReAct."),
        ("Me interesa cómo evitar que el historial crezca infinito.", "Puedes compactar el historial con resúmenes."),
        ("¿Puedes recordarme mis objetivos?", "Sí: RAG con PDF, tools web, y memoria compacta."),
        ("Vale, y quiero que sea en español.", "Perfecto, responderé en español."),
        ("¿Qué riesgos hay con los resúmenes?", "Pérdida de detalle; conviene mantener los últimos turnos."),
        ("Ok, seguimos con ejemplos.", "Dime qué ejemplo quieres ver."),
    ]

    for idx, (h, a) in enumerate(turnos, 1):
        historial.append(HumanMessage(content=h))
        historial.append(AIMessage(content=a))

        if len(historial) > LIMITE_MENSAJES:
            imprimir_historial(historial, f"ANTES DE COMPACTAR (turno {idx})")
            historial = compactar_historial(historial, llm)
            imprimir_historial(historial, f"DESPUÉS DE COMPACTAR (turno {idx})")

    print("\nFin de la demo.")


if __name__ == "__main__":
    main()
