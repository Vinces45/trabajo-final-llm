"""Interfaz web en Streamlit para el Asistente Turístico de Tenerife."""

from datetime import date, timedelta
import json

import streamlit as st

from src.asistente import (
    AsistenteTenerife,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MODEL,
    LOG_PATH,
    SIMILITUD_MINIMA_RAG,
    crear_herramienta_guia,
    get_weather,
    inicializar_recursos,
)

st.set_page_config(
    page_title="Asistente Turístico de Tenerife",
    layout="wide",
)


@st.cache_resource(show_spinner="Cargando modelo y base vectorial Chroma DB...")
def cargar_backend():
    """Carga una sola vez el LLM y la colección persistente de Chroma DB."""
    return inicializar_recursos()


def leer_ultimos_logs(n: int = 6) -> list[dict]:
    """Lee las últimas n líneas de logs/tool_calls.log si existe."""
    if not LOG_PATH.exists():
        return []
    lineas = LOG_PATH.read_text(encoding="utf-8").splitlines()[-n:]
    registros = []
    for linea in reversed(lineas):
        try:
            registros.append(json.loads(linea))
        except json.JSONDecodeError:
            continue
    return registros


# --- Carga inicial del backend ---
try:
    llm_base, vectorstore, total_chunks = cargar_backend()
except Exception as exc:
    st.error(f"Error al inicializar el asistente: {exc}")
    st.stop()


# --- Barra lateral: configuración, ejemplos y auditoría ---
with st.sidebar:
    st.title("Configuración")
    st.caption(
        f"**LLM:** `{DEFAULT_MODEL}`  \n"
        f"**Embeddings:** `{DEFAULT_EMBEDDING_MODEL}`  \n"
        f"**Base vectorial:** Chroma DB ({total_chunks} chunks, umbral ≥ {SIMILITUD_MINIMA_RAG})"
    )

    st.divider()
    k_slider = st.slider(
        "Fragmentos RAG por defecto (k)",
        min_value=1,
        max_value=6,
        value=4,
        help="Número de chunks recuperados por defecto desde TENERIFE.pdf.",
    )
    max_tokens_slider = st.slider(
        "Presupuesto de memoria (tokens)",
        min_value=300,
        max_value=4000,
        value=2500,
        step=100,
        help="Si el historial supera este límite, se recortan los turnos más antiguos.",
    )

    if st.button("Reiniciar conversación", use_container_width=True):
        st.session_state.mensajes_ui = []
        if "asistente" in st.session_state:
            st.session_state.asistente.reiniciar_memoria()
        st.rerun()

    st.divider()
    st.subheader("Pruebas rápidas")
    fecha_lejana = (date.today() + timedelta(days=45)).isoformat()
    ejemplos = [
        ("Guachinches en el norte", "¿Qué bebidas sirven en un guachinche tradicional y cuál me recomiendas?"),
        ("Playas y planes en el sur", "¿Qué playas y parques me recomiendas en la zona sur de Tenerife?"),
        ("Clima mañana + ruta", "¿Qué tiempo hará mañana en Tenerife y qué me recomiendas ver en Anaga?"),
        ("Clima fuera de rango", f"¿Qué tiempo hará en Tenerife el {fecha_lejana}?"),
        ("Fuera de dominio", "¿Qué hotel barato me recomiendas cerca de la Puerta del Sol en Madrid?"),
    ]
    prompt_ejemplo = None
    for etiqueta, texto_ejemplo in ejemplos:
        if st.button(etiqueta, use_container_width=True):
            prompt_ejemplo = texto_ejemplo

    st.divider()
    with st.expander("Últimos logs de herramientas"):
        logs_recientes = leer_ultimos_logs(5)
        if not logs_recientes:
            st.caption("Aún no hay invocaciones registradas.")
        else:
            for reg in logs_recientes:
                icono = "✅" if reg["status"] == "OK" else ("⚠️" if reg["status"] == "EMPTY" else "❌")
                st.markdown(
                    f"{icono} **`{reg['tool']}`** (`{reg['timestamp'].split('T')[-1]}`)  \n"
                    f"<small>`{reg['params']}`</small>",
                    unsafe_allow_html=True,
                )


# --- Estado de sesión del asistente ---
config_actual = (k_slider, max_tokens_slider)
if "asistente" not in st.session_state:
    st.session_state.asistente = AsistenteTenerife(
        llm_base=llm_base,
        herramientas=[get_weather, crear_herramienta_guia(vectorstore, k_por_defecto=k_slider)],
        max_tokens_historial=max_tokens_slider,
    )
    st.session_state.config_asistente = config_actual
elif st.session_state.config_asistente != config_actual:
    # Conservamos el historial al actualizar hiperparámetros desde la barra lateral
    historial_previo = st.session_state.asistente.historial
    st.session_state.asistente = AsistenteTenerife(
        llm_base=llm_base,
        herramientas=[get_weather, crear_herramienta_guia(vectorstore, k_por_defecto=k_slider)],
        max_tokens_historial=max_tokens_slider,
    )
    st.session_state.asistente.historial = historial_previo
    st.session_state.config_asistente = config_actual

if "mensajes_ui" not in st.session_state:
    st.session_state.mensajes_ui = [
        {
            "role": "assistant",
            "content": (
                "¡Hola! Soy tu asistente turístico de **Tenerife**. Puedo recomendarte playas, "
                "rutas y guachinches citando la guía oficial (`TENERIFE.pdf`), y consultar la "
                "previsión meteorológica real de los próximos 15 días. ¿En qué te ayudo hoy?"
            ),
            "telemetria": None,
        }
    ]


# --- Cabecera e historial de chat ---
st.title("Asistente Turístico de Tenerife")
st.caption("RAG con Chroma DB + citación de fuentes (`TENERIFE.pdf`) + previsión real con Open-Meteo")

for msg in st.session_state.mensajes_ui:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        telemetria = msg.get("telemetria")
        if telemetria:
            with st.expander("Ver herramientas y telemetría del turno"):
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Latencia", f"{telemetria['latencia_s']} s")
                col2.metric("Tokens entrada", telemetria["tokens_entrada"])
                col3.metric("Tokens salida", telemetria["tokens_salida"])
                col4.metric(
                    "Memoria",
                    f"{telemetria['turnos_en_memoria']} turnos",
                    delta=(
                        f"-{telemetria['turnos_recortados']} recortados"
                        if telemetria["turnos_recortados"]
                        else None
                    ),
                )
                if telemetria["herramientas_usadas"]:
                    st.markdown("**Herramientas invocadas:**")
                    for h in telemetria["herramientas_usadas"]:
                        st.code(f"{h['tool']}({h['args']})\n-> {h['preview_output']}...", language="text")
                else:
                    st.caption("Respuesta directa del LLM sin invocación de herramientas.")


# --- Entrada del usuario ---
prompt_usuario = st.chat_input("Pregunta sobre playas, rutas, guachinches o el tiempo en Tenerife...")
consulta_activa = prompt_ejemplo or prompt_usuario

if consulta_activa:
    st.session_state.mensajes_ui.append({"role": "user", "content": consulta_activa, "telemetria": None})
    with st.chat_message("user"):
        st.markdown(consulta_activa)

    with st.chat_message("assistant"):
        with st.spinner("Consultando guía y herramientas..."):
            respuesta = st.session_state.asistente.responder(consulta_activa)

        st.markdown(respuesta.texto)
        telemetria_turno = {
            "latencia_s": respuesta.latencia_s,
            "tokens_entrada": respuesta.tokens_entrada,
            "tokens_salida": respuesta.tokens_salida,
            "turnos_en_memoria": respuesta.turnos_en_memoria,
            "turnos_recortados": respuesta.turnos_recortados,
            "herramientas_usadas": respuesta.herramientas_usadas,
        }
        st.session_state.mensajes_ui.append(
            {
                "role": "assistant",
                "content": respuesta.texto,
                "telemetria": telemetria_turno,
            }
        )
    st.rerun()