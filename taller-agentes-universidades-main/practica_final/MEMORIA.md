# Memoria técnica — Práctica Final (Chatbot agéntico)

## 1) Objetivo
Construir un **chatbot agéntico** con interfaz web (Streamlit) especializado en la temática del documento indexado (IA). El sistema:

- Mantiene **historial de chat** en sesión.
- Aplica un **guardarraíl de tema** (topic guard) para rechazar preguntas fuera de dominio antes de ejecutar el agente.
- Usa **RAG** (Chroma + embeddings OpenAI) como primera fuente.
- Usa **búsqueda web** (DuckDuckGo) como respaldo.
- Implementa un **agente ReAct** con herramientas (`@tool`) para decidir cuándo llamar a cada tool.

## 2) Estructura y archivos relevantes
- `practica_final/app.py`: aplicación Streamlit (UI + guardarraíl + tools + agente).
- `datos/documento.pdf`: PDF de ejemplo indexado.

Arranque (desde la raíz del repo):

```bash
uv run streamlit run practica_final/app.py
```

## 3) Arquitectura (visión general)

```text
┌───────────────────────────┐
│ Streamlit (UI)            │
│ - st.session_state        │
│ - chat_input + chat msgs  │
└─────────────┬─────────────┘
              │ pregunta usuario
              ▼
┌───────────────────────────┐
│ Guardarraíl (Topic Guard) │
│ - LLM clasifica           │
│   relevante / irrelevante │
└───────┬─────────┬─────────┘
        │sí        │no
        ▼          ▼
┌───────────────────────────┐      ┌───────────────────────────┐
│ Agente ReAct              │      │ Respuesta de rechazo       │
│ - create_react_agent      │      │ (sin tools)                │
│ - orden: doc → web        │      └───────────────────────────┘
└───────┬─────────┬─────────┘
        │         │
        ▼         ▼
┌──────────────┐  ┌───────────────────┐
│ Tool RAG      │  │ Tool Web Search   │
│ buscar_en_... │  │ buscar_en_internet│
│ - Chroma       │  │ - DuckDuckGo      │
└──────────────┘  └───────────────────┘
        │         │
        └────┬────┘
             ▼
   Respuesta final + “Fuentes”
```

## 4) Componentes principales

### 4.1 UI (Streamlit)
En `main()`:

- Configura la página: `st.set_page_config(...)`.
- Título: `st.title(...)`.
- Inicializa estado con `_init_state()`:
  - `st.session_state["messages"]`: lista de mensajes `{"role": ..., "content": ...}`.
  - `st.session_state["tokens_out"]`: contador acumulado de tokens de salida (sesión).
- Sidebar (`st.sidebar`):
  - Slider de **Temperatura**.
  - Slider de **Máx. tokens de respuesta**.
  - Checkbox de **Mostrar herramientas usadas**.
  - Indicador de tokens de salida acumulados.
- Render del historial: recorre `st.session_state["messages"]` y los pinta con `st.chat_message(...)`.
- Entrada: `st.chat_input(...)`.

> Nota: el historial “visible” se conserva en sesión. Es el historial que se envía al agente (no hay truncado automático en el input).

### 4.2 Precondiciones (configuración)
Antes de ejecutar:

- Comprueba `OPENAI_API_KEY` en entorno. Si falta, muestra `st.error(...)` y hace `st.stop()`.
- Verifica que existe el PDF en la ruta calculada (`RUTA_PDF`). Si falta, muestra error y detiene.

### 4.3 RAG (vector store)
Funciones:

- `_build_vector_store(pdf_path)` (cacheado con `@st.cache_resource`):
  - Carga PDF con `PyPDFLoader`.
  - Parte en chunks con `RecursiveCharacterTextSplitter`:
    - `chunk_size=500`, `chunk_overlap=50`.
  - Genera embeddings con `OpenAIEmbeddings(model="text-embedding-3-small")`.
  - Crea un `Chroma.from_documents(...)` en memoria (colección `practica_final_doc`).

Formateo:

- `_docs_to_context(docs)`: concatena fragmentos recuperados e incluye número de página cuando existe `metadata["page"]`.

### 4.4 Tools (herramientas)
`_make_tools(pdf_path)` devuelve dos tools decoradas con `@tool`:

1) `buscar_en_documento(consulta: str) -> str`
- Usa `retriever.invoke(consulta)` (top-k = 3).
- Devuelve texto con prefijo `FUENTE: documento`.

2) `buscar_en_internet(consulta: str) -> str`
- Usa `DuckDuckGoSearchRun`.
- Se inicializa de forma **lazy** (solo al primer uso), para evitar que la app falle en el arranque si la dependencia no está disponible.
- Devuelve texto con prefijo `FUENTE: internet`.

### 4.5 Guardarraíl de tema (Topic Guard)
`_topic_guard(pregunta, historial, llm)`:

- Hace una llamada al LLM con `SystemMessage` + `HumanMessage`.
- Inyecta contexto de **los últimos 4 mensajes** como “Historial reciente”.
- Instruye al modelo a responder *solo* con `relevante` o `irrelevante`.
- Política actual:
  - Marca como relevante si es IA, si pide explicar/resumir el documento, o si es un seguimiento ambiguo pero coherente con contexto de IA.
  - Solo rechaza si es claramente fuera de dominio.
- Si el modelo no obedece el formato exacto, el fallback es permisivo (acepta).

Parámetros del LLM del guardarraíl:
- `model="gpt-5.4-nano"`
- `temperature=0`
- `max_completion_tokens=10`

### 4.6 Agente ReAct
`_build_agent(tools, llm)`:

- Define un prompt con reglas:
  - Intentar primero `buscar_en_documento`.
  - Usar `buscar_en_internet` solo si el documento no basta o la pregunta requiere actualidad.
- Crea el agente con `create_react_agent(llm, tools=tools, prompt=prompt)`.

Parámetros del LLM del agente:
- Modelo: `gpt-5.4-nano`.
- Temperatura y tokens máximos de salida se toman de los sliders de la sidebar.

> Compatibilidad: hay un `try/except` para importar `create_react_agent` desde `langchain.agents`, con fallback a `langgraph.prebuilt`.

## 5) Flujo de ejecución (paso a paso)
1. Usuario escribe un mensaje (se añade a `st.session_state["messages"]`).
2. Guardarraíl evalúa relevancia.
   - Si `irrelevante`: se responde con rechazo educado y se termina ese turno.
   - Si `relevante`: continúa.
3. Se construyen tools (`_make_tools`) y el agente ReAct.
4. Se invoca el agente con `inputs = {"messages": st.session_state["messages"]}`.
5. Se extrae la respuesta final del último mensaje de `result["messages"]`.
6. Se computan:
   - Tokens de salida acumulados (a partir de `response_metadata.token_usage.completion_tokens` cuando existe).
   - Fuentes: se detecta si se llamó a `buscar_en_documento` y/o `buscar_en_internet` recorriendo `tool_calls`.
7. Se muestra la respuesta + (opcional) listado de tool calls + caption de fuentes.

## 6) Dependencias y configuración
Dependencias relevantes:
- `streamlit`
- `python-dotenv`
- `langchain-openai`, `langchain-core`
- `langchain-community` (loader PDF + DuckDuckGo tool)
- `langchain-chroma` + `chromadb`
- `pypdf`
- `ddgs` (requerido por `DuckDuckGoSearchRun`)

Variables de entorno:
- `OPENAI_API_KEY` (obligatoria).

## 7) Requisitos del README (enunciado) + checklist
Esta sección resume lo que pedía la práctica en el README y verifica su cumplimiento en la implementación actual.

### 7.1 Requisitos funcionales

**1. Interfaz (Streamlit)**
- [x] Pantalla de chat con historial persistente durante la sesión (`st.session_state["messages"]`).
- [x] Campo de entrada para el usuario (`st.chat_input`).
- [x] Respuestas mostradas en el chat (`st.chat_message`).
- [x] Indicar fuente (documento / internet): se muestra `Fuentes: ...` en base a tools realmente usadas.
- [x] Opcional: mostrar razonamiento (implementado como **resumen** del proceso, sin exponer cadena de pensamiento literal).

**2. Guardarraíles (topic guard)**
- [x] Evalúa relevancia antes de invocar al agente.
- [x] Si es irrelevante, responde educadamente sin llamar al agente ni tools.
- [x] Implementado como llamada a LLM que devuelve `relevante`/`irrelevante`.
- [x] Configurado con `temperature=0`.

**3. Herramienta RAG (`buscar_en_documento`)**
- [x] Carga PDF(s) y los indexa en vector store (Chroma).
- [x] Expone el retriever como `@tool`.
- [x] El agente la tiene disponible y el prompt refuerza su uso como primera opción.

**4. Herramienta de búsqueda web (`buscar_en_internet`)**
- [x] Usa `DuckDuckGoSearchRun` como herramienta.
- [x] Prompt del agente refuerza que solo se use como respaldo.

**5. Agente**
- [x] Agente ReAct con `create_react_agent` y acceso a ambas tools.
- [x] Prompt del agente refuerza especialización y orden de preferencia.

### 7.2 Requisitos técnicos

- [x] Interfaz: Streamlit.
- [x] Agente: `create_react_agent`.
- [x] LLM: OpenAI `gpt-5.4-nano`.
- [x] Embeddings: `text-embedding-3-small`.
- [x] Base vectorial: Chroma.
- [x] Búsqueda web: `DuckDuckGoSearchRun`.
- [x] Variables de entorno: `python-dotenv`.

### 7.3 Extras / desviaciones respecto al README
Estos puntos no son requeridos por el enunciado, pero están implementados (o afectan al comportamiento):

- [!] Slider de **Temperatura** para el agente: el README sugiere `temperature=0` en el agente, pero en la implementación actual puede variarse desde la sidebar.
- [!] Slider de **máx. tokens de respuesta** (`max_completion_tokens`) para controlar longitud de salida.
- [+] Contador de tokens de salida acumulados por sesión (`tokens_out`).

> Si necesitas que quede **estrictamente** como el README (agente siempre a temperatura 0 y sin controles extra), habría que fijar `temperature=0` en el agente y/o retirar los controles no solicitados.

## 8) Cómo validar rápidamente
- Arranque:
  - `uv run streamlit run practica_final/app.py`
- Pruebas manuales recomendadas:
  - Pregunta fuera de dominio (p. ej. “receta de tortilla”) → debe rechazar.
  - “Explica el documento” → debe aceptar y usar RAG.
  - Pregunta muy reciente (p. ej. “noticias IA hoy”) → probablemente use web.
  - Activar “Mostrar herramientas usadas” → ver tool calls.

## 9) Limitaciones conocidas
- El vector store es “en memoria” (no persistente en disco) y se recalcula si cambia el cache o el entorno.
- El guardarraíl depende del LLM: puede fallar en edge cases (se intenta reducir con prompts y temperature=0).
- El conteo de tokens de salida depende de que el backend devuelva `token_usage` en `response_metadata`.

---

**Autoría**: Generado automáticamente como memoria técnica de la práctica a partir del código actual de `practica_final/app.py`.
