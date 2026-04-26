"""
Sesión 2 - Ejercicio 3: Chat mínimo con Streamlit

Objetivo
--------
Crear una interfaz web sencilla de chat que conserve la conversación usando
st.session_state y permita ajustar la temperatura del modelo desde la barra
lateral.

Cómo ejecutarlo
---------------
Desde la raíz del proyecto (con el entorno activado):

  streamlit run sesion_2/ejercicios/ejercicio_3_enunciado.py

Instrucciones
-------------
1. Inicializa st.session_state["messages"] como lista vacía la primera vez
   (patrón: comprobar si la clave no está en session_state).
2. Muestra el historial con st.chat_message("user") / st.chat_message("assistant").
3. Lee nuevos mensajes con st.chat_input("Escribe un mensaje...").
4. Al enviar un mensaje: añádelo al historial, construye la lista de mensajes
   para LangChain (HumanMessage / AIMessage) y obtén la respuesta del
   ChatOpenAI usando la temperature del sidebar (st.sidebar.slider).
5. Añade la respuesta del asistente al historial y vuelve a mostrar.

Pista: Streamlit re-ejecuta todo el script en cada interacción; por eso
session_state es obligatorio para no perder el chat.
"""

from dotenv import load_dotenv
import streamlit as st

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage

load_dotenv()

def _to_langchain_messages(messages: list[dict]) -> list:
    lc_messages: list = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            lc_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            lc_messages.append(AIMessage(content=content))
    return lc_messages


def main() -> None:
    st.set_page_config(page_title="Chat mínimo", layout="centered")
    st.title("Chat mínimo")

    temperatura = st.sidebar.slider(
        "Temperatura",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
    )

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # 1) Mostrar historial
    for msg in st.session_state["messages"]:
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.write(content)

    # 2) Entrada del usuario
    user_text = st.chat_input("Escribe un mensaje...")
    if not user_text:
        return

    st.session_state["messages"].append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.write(user_text)

    # 3) Llamada al modelo con historial
    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            llm = ChatOpenAI(model="gpt-5.4-nano", temperature=temperatura)
            lc_messages = _to_langchain_messages(st.session_state["messages"])
            response = llm.invoke(lc_messages)
            assistant_text = response.content
            st.write(assistant_text)

    st.session_state["messages"].append({"role": "assistant", "content": assistant_text})


if __name__ == "__main__":
    main()
