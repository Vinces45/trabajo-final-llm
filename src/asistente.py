"""Módulo principal del Asistente Turístico de Tenerife (RAG + Function Calling)."""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
import requests

# Rutas del proyecto resueltas desde la raíz del repositorio
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "TENERIFE.pdf"
VECTORSTORE_DIR = BASE_DIR / "vectorstore" / "cd_tenerife"
LOG_PATH = BASE_DIR / "logs" / "tool_calls.log"

load_dotenv(BASE_DIR / ".env")

# Configuración y constantes de dominio
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
TENERIFE_LAT = 28.4636
TENERIFE_LON = -16.2518
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
MAX_FORECAST_DAYS = 15
SIMILITUD_MINIMA_RAG = 0.60
ZONAS_VALIDAS = {"zona_norte", "zona_sur", "gastronomia"}

PATRONES_RUIDO = [
    r"\b123RF\b",
    r"\b(?:dep)?ositphotos\b",
    r"Image ID:\s*\d+",
    r"www\.\S+",
    r"el ecoturista",
    r"\[(?:vídeo\s*-\s*ubicación|ubicación|vídeo|web|Tripadvisor)\]",
    r"\(ubicación\)",
]

WMO_CODES_ES = {
    0: "Cielo despejado",
    1: "Mayormente despejado",
    2: "Parcialmente nublado",
    3: "Nublado",
    45: "Niebla",
    48: "Niebla con escarcha",
    51: "Llovizna ligera",
    53: "Llovizna moderada",
    55: "Llovizna densa",
    61: "Lluvia ligera",
    63: "Lluvia moderada",
    65: "Lluvia fuerte",
    80: "Chubascos ligeros",
    81: "Chubascos moderados",
    82: "Chubascos fuertes",
    95: "Tormenta",
}


@dataclass(frozen=True)
class ResultadoBusqueda:
    """Fragmento recuperado de Chroma DB junto con su similitud coseno."""

    chunk_id: str
    source: str
    page: int
    zone: str
    similitud: float
    contenido: str


@dataclass
class RespuestaAsistente:
    """Resultado estructurado de un turno conversacional con telemetría."""

    texto: str
    herramientas_usadas: list[dict[str, Any]] = field(default_factory=list)
    latencia_s: float = 0.0
    tokens_entrada: int = 0
    tokens_salida: int = 0
    turnos_en_memoria: int = 0
    turnos_recortados: int = 0


def limpiar_pdf_text(text: str) -> str:
    """Elimina marcas de agua, etiquetas sueltas y espacios redundantes."""
    limpio = text
    for patron in PATRONES_RUIDO:
        limpio = re.sub(patron, " ", limpio, flags=re.IGNORECASE)
    limpio = re.sub(r"[ \t]+", " ", limpio)
    limpio = re.sub(r"\n{3,}", "\n\n", limpio)
    return limpio.strip()


def deteccion_zona_transicion(text: str, zona_actual: str) -> str:
    """Actualiza la etiqueta de zona al detectar un encabezado de sección en mayúsculas."""
    if zona_actual == "gastronomia":
        return "gastronomia"
    if "OTRAS VAINAS" in text or "Sitios para comer" in text:
        return "gastronomia"
    if "ZONA SUR" in text:
        return "zona_sur"
    if "ZONA NORTE" in text:
        return "zona_norte"
    return zona_actual


def cargar_trocear_pdf(
    pdf_path: Path = DATA_PATH,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[Document]:
    """Carga el PDF, limpia cada página, trocea en chunks y añade metadatos."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo PDF en: {pdf_path}")

    raw_pages = PyPDFLoader(str(pdf_path)).load()
    doc_preparados: list[Document] = []

    for doc in raw_pages:
        limpio_text = limpiar_pdf_text(doc.page_content)
        if not limpio_text:
            continue
        numero_pagina = int(doc.metadata.get("page", 0)) + 1
        secciones = re.split(r"(?=\b(?:ZONA SUR|OTRAS VAINAS)\b)", limpio_text)
        for seccion_text in secciones:
            seccion_text = seccion_text.strip()
            if seccion_text:
                doc_preparados.append(
                    Document(
                        page_content=seccion_text,
                        metadata={"source": pdf_path.name, "page": numero_pagina},
                    )
                )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", ";", ",", " ", ""],
    )
    chunks = splitter.split_documents(doc_preparados)

    zona_actual = "zona_norte"
    for idx, chunk in enumerate(chunks, start=1):
        zona_actual = deteccion_zona_transicion(chunk.page_content, zona_actual)
        chunk.metadata["zone"] = zona_actual
        chunk.metadata["chunk_id"] = f"tenerife_c{idx:03d}"

    return chunks


def construir_o_cargar_chroma(
    modelo_embeddings: GoogleGenerativeAIEmbeddings,
    directorio_persistencia: Path = VECTORSTORE_DIR,
    nombre_coleccion: str = "guia_tenerife",
) -> Chroma:
    """Carga la colección persistente de Chroma DB o la construye si está vacía."""
    directorio_persistencia.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma(
        collection_name=nombre_coleccion,
        embedding_function=modelo_embeddings,
        persist_directory=str(directorio_persistencia),
        collection_metadata={"hnsw:space": "cosine"},
    )

    if not vectorstore.get().get("ids"):
        chunks = cargar_trocear_pdf()
        ids_nuevos = [doc.metadata["chunk_id"] for doc in chunks]
        vectorstore.add_documents(documents=chunks, ids=ids_nuevos)

    return vectorstore


def buscar_en_guia(
    vectorstore: Chroma,
    consulta: str,
    k: int = 4,
    zona: str | None = None,
    similitud_minima: float = SIMILITUD_MINIMA_RAG,
) -> list[ResultadoBusqueda]:
    """Busca los k chunks más relevantes devolviendo similitud coseno."""
    filtro = {"zone": zona} if zona else None
    docs_con_distancia = vectorstore.similarity_search_with_score(
        query=consulta,
        k=k,
        filter=filtro,
    )

    resultados: list[ResultadoBusqueda] = []
    for doc, distancia in docs_con_distancia:
        similitud = 1.0 - float(distancia)
        if similitud < similitud_minima:
            continue
        resultados.append(
            ResultadoBusqueda(
                chunk_id=str(doc.metadata.get("chunk_id", "desconocido")),
                source=str(doc.metadata.get("source", "TENERIFE.pdf")),
                page=int(doc.metadata.get("page", 0)),
                zone=str(doc.metadata.get("zone", "general")),
                similitud=round(similitud, 4),
                contenido=doc.page_content,
            )
        )
    return resultados


def formatear_contexto(resultados: list[ResultadoBusqueda]) -> str:
    """Formatea los fragmentos recuperados con sus metadatos para citar fuentes."""
    if not resultados:
        return "No se encontraron fragmentos relevantes en la guía turística."
    bloques = [
        (
            f"[Fuente: {r.source} | Pág. {r.page} | Zona: {r.zone} | "
            f"ID: {r.chunk_id} | Similitud: {r.similitud:.3f}]\n{r.contenido}"
        )
        for r in resultados
    ]
    return "\n\n---\n\n".join(bloques)


def registrar_llamada_herramienta(
    nombre_herramienta: str,
    parametros: dict[str, Any],
    estado: str,
    detalle: str,
) -> None:
    """Guarda en logs/tool_calls.log cada ejecución de herramienta en formato JSONL."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    registro = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "tool": nombre_herramienta,
        "params": parametros,
        "status": estado,
        "detail": detalle,
    }
    with LOG_PATH.open("a", encoding="utf-8") as archivo_log:
        archivo_log.write(json.dumps(registro, ensure_ascii=False) + "\n")


class WeatherInput(BaseModel):
    """Esquema de entrada validado para la herramienta meteorológica."""

    fecha: str = Field(
        ...,
        description=(
            "Fecha a consultar en formato ISO exacto YYYY-MM-DD "
            "(por ejemplo, '2026-12-30'). Debe estar entre hoy y los próximos 15 días."
        ),
    )


@tool("get_weather", args_schema=WeatherInput)
def get_weather(fecha: str) -> str:
    """Consulta la previsión meteorológica diaria en Tenerife para una fecha (YYYY-MM-DD)."""
    params_log = {"fecha": fecha}

    try:
        fecha_objetivo = date.fromisoformat(fecha.strip())
    except ValueError:
        mensaje = (
            f"ERROR_FORMATO: La fecha '{fecha}' no es válida. "
            "Usa estrictamente el formato YYYY-MM-DD (ejemplo: 2026-12-30)."
        )
        registrar_llamada_herramienta("get_weather", params_log, "ERROR", mensaje)
        return mensaje

    hoy = date.today()
    dias_diferencia = (fecha_objetivo - hoy).days

    if dias_diferencia < 0:
        mensaje = (
            f"ERROR_RANGO: La fecha {fecha_objetivo.isoformat()} ya ha pasado "
            f"(hoy es {hoy.isoformat()}). Solo hay previsión desde hoy hasta los próximos {MAX_FORECAST_DAYS} días."
        )
        registrar_llamada_herramienta("get_weather", params_log, "ERROR", mensaje)
        return mensaje

    if dias_diferencia > MAX_FORECAST_DAYS:
        fecha_limite = (hoy + timedelta(days=MAX_FORECAST_DAYS)).isoformat()
        mensaje = (
            f"ERROR_RANGO: No hay previsión disponible para {fecha_objetivo.isoformat()}. "
            f"Open-Meteo solo ofrece predicción hasta el {fecha_limite} (próximos {MAX_FORECAST_DAYS} días)."
        )
        registrar_llamada_herramienta("get_weather", params_log, "ERROR", mensaje)
        return mensaje

    query_params = {
        "latitude": TENERIFE_LAT,
        "longitude": TENERIFE_LON,
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max,wind_speed_10m_max"
        ),
        "timezone": "Atlantic/Canary",
        "start_date": fecha_objetivo.isoformat(),
        "end_date": fecha_objetivo.isoformat(),
    }

    try:
        respuesta = requests.get(OPEN_METEO_URL, params=query_params, timeout=10)
        respuesta.raise_for_status()
        datos = respuesta.json().get("daily", {})

        codigo_clima = int(datos["weather_code"][0])
        temp_max = datos["temperature_2m_max"][0]
        temp_min = datos["temperature_2m_min"][0]
        prob_lluvia = datos["precipitation_probability_max"][0]
        viento_max = datos["wind_speed_10m_max"][0]
        descripcion = WMO_CODES_ES.get(codigo_clima, f"Condición WMO {codigo_clima}")

        resultado = (
            f"Previsión en Tenerife para el {fecha_objetivo.isoformat()}: "
            f"{descripcion}. Temp. mín/máx: {temp_min}°C / {temp_max}°C. "
            f"Probabilidad de lluvia: {prob_lluvia}%. Viento máx.: {viento_max} km/h."
        )
        registrar_llamada_herramienta("get_weather", params_log, "OK", resultado)
        return resultado
    except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
        mensaje = (
            f"ERROR_API: No se pudo obtener el tiempo para {fecha_objetivo.isoformat()} "
            f"por un fallo al conectar con Open-Meteo ({type(exc).__name__})."
        )
        registrar_llamada_herramienta("get_weather", params_log, "ERROR", mensaje)
        return mensaje


def crear_herramienta_guia(vectorstore: Chroma, k_por_defecto: int = 4):
    """Construye la herramienta RAG vinculada a la colección Chroma DB."""

    class GuiaSearchInput(BaseModel):
        consulta: str = Field(
            ...,
            description="Pregunta o términos clave a buscar en la guía turística de Tenerife.",
        )
        zona: str = Field(
            default="",
            description=(
                "Filtro opcional de zona: 'zona_norte', 'zona_sur' o 'gastronomia'. "
                "Déjalo vacío ('') si la consulta abarca toda la isla."
            ),
        )
        k: int = Field(
            default=k_por_defecto,
            ge=1,
            le=6,
            description="Número de fragmentos a recuperar (entre 1 y 6).",
        )

    @tool("buscar_en_guia_tenerife", args_schema=GuiaSearchInput)
    def buscar_en_guia_tenerife(consulta: str, zona: str = "", k: int = k_por_defecto) -> str:
        """Busca recomendaciones turísticas, playas, rutas y gastronomía en TENERIFE.pdf."""
        zona_limpia = zona.strip().lower()
        if zona_limpia and zona_limpia not in ZONAS_VALIDAS:
            zona_limpia = ""

        resultados = buscar_en_guia(
            vectorstore=vectorstore,
            consulta=consulta,
            k=k,
            zona=zona_limpia or None,
            similitud_minima=SIMILITUD_MINIMA_RAG,
        )

        detalle = f"{len(resultados)} chunks recuperados (zona={zona_limpia or 'todas'})"
        registrar_llamada_herramienta(
            "buscar_en_guia_tenerife",
            {"consulta": consulta, "zona": zona_limpia or None, "k": k},
            "OK" if resultados else "EMPTY",
            detalle,
        )

        if not resultados:
            return (
                "SIN_RESULTADOS_EN_GUIA: No se encontraron fragmentos con relevancia suficiente "
                f"(umbral >= {SIMILITUD_MINIMA_RAG}) en TENERIFE.pdf para '{consulta}'."
            )
        return formatear_contexto(resultados)

    return buscar_en_guia_tenerife


def estimar_tokens(texto: str) -> int:
    """Estima el número de tokens (~4 caracteres por token en español)."""
    return max(1, len(texto) // 4)


def recortar_historial_por_tokens(
    historial: list[BaseMessage],
    max_tokens: int,
) -> tuple[list[BaseMessage], int]:
    """Conserva los pares (usuario, asistente) más recientes dentro del presupuesto."""
    if not historial:
        return [], 0

    pares = [historial[i : i + 2] for i in range(0, len(historial), 2)]
    seleccionados: list[list[BaseMessage]] = []
    tokens_acumulados = 0

    for par in reversed(pares):
        tokens_par = sum(estimar_tokens(str(msg.content)) for msg in par)
        if seleccionados and (tokens_acumulados + tokens_par > max_tokens):
            break
        seleccionados.append(par)
        tokens_acumulados += tokens_par

    seleccionados.reverse()
    turnos_recortados = len(pares) - len(seleccionados)
    historial_recortado = [msg for par in seleccionados for msg in par]
    return historial_recortado, turnos_recortados


def construir_prompt_sistema(fecha_actual: date | None = None) -> str:
    """Genera las instrucciones de sistema inyectando la fecha actual."""
    hoy = (fecha_actual or date.today()).isoformat()
    return f"""Eres un asistente turístico experto en Tenerife basado estrictamente en la guía oficial TENERIFE.pdf y en la herramienta meteorológica disponible.
La fecha actual es {hoy}.

REGLAS OBLIGATORIAS:
1. Para cualquier pregunta sobre lugares, playas, rutas, actividades o gastronomía de Tenerife, consulta SIEMPRE `buscar_en_guia_tenerife` antes de responder.
2. Si el usuario menciona una zona concreta (norte, sur o restaurantes/guachinches), usa el parámetro `zona` ('zona_norte', 'zona_sur' o 'gastronomia') para filtrar mejor la búsqueda.
3. Cita SIEMPRE las fuentes que utilices indicando archivo y página con el formato [TENERIFE.pdf, Pág. X]. No inventes páginas ni datos que no aparezcan en los fragmentos recuperados.
4. Si `buscar_en_guia_tenerife` devuelve `SIN_RESULTADOS_EN_GUIA`, indica claramente al usuario que esa información no figura en tu guía turística de Tenerife y no inventes la respuesta.
5. Para preguntas sobre el tiempo o previsión meteorológica, usa SIEMPRE `get_weather` convirtiendo cualquier referencia relativa (como 'mañana' o 'en 3 días') a formato exacto YYYY-MM-DD usando la fecha actual ({hoy}).
6. Si `get_weather` devuelve un error (`ERROR_FORMATO`, `ERROR_RANGO` o `ERROR_API`), explica amablemente el motivo al usuario y qué alternativa tiene (por ejemplo, consultar dentro de los próximos 15 días).
7. Para saludos o conversación básica que no requiera datos de la guía ni del tiempo, responde de forma cordial y directa sin llamar a herramientas.
8. Responde siempre en español claro, útil y estructurado."""


class AsistenteTenerife:
    """Orquestador conversacional con RAG, memoria recortada por tokens y function calling."""

    def __init__(
        self,
        llm_base: ChatGoogleGenerativeAI,
        herramientas: list,
        max_tokens_historial: int = 2500,
        max_iteraciones: int = 4,
    ) -> None:
        self.llm_con_herramientas = llm_base.bind_tools(herramientas)
        self.mapa_herramientas = {h.name: h for h in herramientas}
        self.max_tokens_historial = max_tokens_historial
        self.max_iteraciones = max_iteraciones
        self.historial: list[BaseMessage] = []

    def reiniciar_memoria(self) -> None:
        """Limpia el historial de conversación."""
        self.historial = []

    def responder(self, pregunta_usuario: str) -> RespuestaAsistente:
        """Procesa un turno completo resolviendo llamadas a herramientas si es necesario."""
        inicio = time.perf_counter()

        historial_activo, recortados = recortar_historial_por_tokens(
            self.historial,
            max_tokens=self.max_tokens_historial,
        )

        mensajes_turno: list[BaseMessage] = [
            SystemMessage(content=construir_prompt_sistema()),
            *historial_activo,
            HumanMessage(content=pregunta_usuario),
        ]

        herramientas_usadas: list[dict[str, Any]] = []
        tokens_in_total = 0
        tokens_out_total = 0
        texto_final = ""

        for _ in range(self.max_iteraciones):
            respuesta_llm = self.llm_con_herramientas.invoke(mensajes_turno)
            mensajes_turno.append(respuesta_llm)

            uso = getattr(respuesta_llm, "usage_metadata", None) or {}
            tokens_in_total += int(uso.get("input_tokens", 0))
            tokens_out_total += int(uso.get("output_tokens", 0))

            if not respuesta_llm.tool_calls:
                texto_final = respuesta_llm.text.strip()
                break

            for llamada in respuesta_llm.tool_calls:
                nombre = llamada["name"]
                argumentos = llamada["args"]
                call_id = llamada["id"]

                herramienta = self.mapa_herramientas.get(nombre)
                if herramienta is None:
                    salida = f"ERROR_HERRAMIENTA: La herramienta '{nombre}' no existe."
                else:
                    try:
                        salida = herramienta.invoke(argumentos)
                    except Exception as exc:
                        salida = (
                            f"ERROR_INVOCACION: Parámetros inválidos para '{nombre}' "
                            f"({type(exc).__name__}: {exc})."
                        )

                herramientas_usadas.append(
                    {
                        "tool": nombre,
                        "args": argumentos,
                        "preview_output": str(salida)[:180],
                    }
                )
                mensajes_turno.append(
                    ToolMessage(
                        content=str(salida),
                        tool_call_id=call_id,
                        name=nombre,
                    )
                )
        else:
            texto_final = (
                "Lo siento, he superado el límite de pasos internos al procesar tu consulta. "
                "¿Puedes reformularla de forma más concreta?"
            )

        self.historial.append(HumanMessage(content=pregunta_usuario))
        self.historial.append(AIMessage(content=texto_final))

        latencia = round(time.perf_counter() - inicio, 2)
        return RespuestaAsistente(
            texto=texto_final,
            herramientas_usadas=herramientas_usadas,
            latencia_s=latencia,
            tokens_entrada=tokens_in_total,
            tokens_salida=tokens_out_total,
            turnos_en_memoria=len(self.historial) // 2,
            turnos_recortados=recortados,
        )


def inicializar_recursos() -> tuple[ChatGoogleGenerativeAI, Chroma, int]:
    """Inicializa el LLM y la colección Chroma DB verificando GOOGLE_API_KEY."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise EnvironmentError(
            "Falta GOOGLE_API_KEY en el archivo .env. Copia .env.example a .env y añade tu clave."
        )

    embeddings = GoogleGenerativeAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL)
    vectorstore = construir_o_cargar_chroma(modelo_embeddings=embeddings)
    llm = ChatGoogleGenerativeAI(model=DEFAULT_MODEL)
    total_chunks = len(vectorstore.get().get("ids", []))
    return llm, vectorstore, total_chunks