# Asistente Turístico de Tenerife (RAG + Function Calling)

Asistente conversacional multiturno en español basado en **LangChain**, **Chroma DB** y **Google Gemini** (`gemini-3.5-flash-lite` y `gemini-embedding-001`), diseñado para responder preguntas sobre la guía turística `TENERIFE.pdf` citando fuentes exactas y consultar la previsión meteorológica real de la isla mediante *function calling*.

## Arquitectura y funcionalidades

* **Pipeline RAG persistente (`Chroma DB`):** carga y limpieza de marcas de agua y ruido en `data/TENERIFE.pdf`, división consciente de secciones (`zona_norte`, `zona_sur` y `gastronomia`) en **37 *chunks*** enriquecidos con metadatos (`source`, `page`, `zone`, `chunk_id`) e indexación en espacio de similitud coseno con umbral calibrado empíricamente en `0,60`.
* **Herramientas con esquemas Pydantic (`@tool`):**
  * `get_weather(fecha)`: consulta la API gratuita de **Open-Meteo** para Santa Cruz de Tenerife (`28.4636, -16.2518`), con validación estricta en formato `YYYY-MM-DD`, control del horizonte temporal (hoy + 15 días), manejo de errores sin interrupción y registro auditable en `logs/tool_calls.log`.
  * `buscar_en_guia_tenerife(consulta, zona, k)`: expone la recuperación vectorial de Chroma DB como herramienta para evitar búsquedas innecesarias en saludos o consultas fuera de dominio.
* **Orquestador multiturno (`AsistenteTenerife`):** inyección dinámica de la fecha actual en el *prompt* de sistema, citación obligatoria `[TENERIFE.pdf, Pág. X]`, bucle iterativo de *function calling* con límite de pasos y gestión de memoria mediante recorte automático por presupuesto de tokens.
* **Evaluación cuantitativa reproducible:** batería fija de 10 casos (*Hit Rate@k*, precisión en selección de herramientas, cumplimiento de citas, cobertura de contenido, latencia y comparativa controlada `k=2` frente a `k=4`).

## Resultados principales

| Métrica (Evaluación *end-to-end*, `k=4`) | Resultado |
| :--- | :---: |
| *Hit Rate@k* en Chroma DB (`k=1, 2, 4, 6`) | **100 %** |
| Selección correcta de herramientas | **100 % (10/10)** |
| Cumplimiento de citas `[TENERIFE.pdf, Pág. X]` | **100 % (6/6)** |
| Acierto de contenido esperado | **100 % (10/10)** |
| Comparativa `k=2` vs. `k=4` (consultas RAG) | `k=2`: 2351 tok / 4,15 s · `k=4`: 2574 tok / 5,25 s |

![Evaluación cuantitativa de AsistenteTenerife](logs/evaluacion_graficos.png)

## Estructura del repositorio

```text
.
├── data/
│   └── TENERIFE.pdf                 # Guía turística base
├── logs/
│   ├── tool_calls.log               # Registro JSONL de invocaciones a herramientas
│   ├── evaluacion_resultados.csv    # Métricas detalladas de la batería de evaluación
│   └── evaluacion_graficos.png      # Gráficos de evaluación generados con matplotlib
├── notebooks/ 
    ├── asistente_tenerife.ipynb    # Notebook principal con código e informe integrado
├── src/ 
    ├── asistente.py                # Código 
├── app.py                          # Código con la interfaz de la app web hecha con Streamlit 
├── requirements.txt                 # Dependencias del proyecto
├── .env.example                     # Plantilla de variables de entorno
└── README.md


## Bonus: Interfaz web con Streamlit

El proyecto incluye una aplicación interactiva en Streamlit (`app.py`) que reutiliza el núcleo modular extraído en `src/asistente.py`:

* **Chat multiturno con memoria configurable** desde la barra lateral (presupuesto de tokens y número de fragmentos $k$).
* **Botones de prueba rápida** para validar RAG, previsión meteorológica, control de errores y rechazo fuera de dominio.
* **Panel de telemetría por turno** (herramientas invocadas, latencia, tokens y recortes de memoria) y visor en vivo de `logs/tool_calls.log`.

### Ejecución de la interfaz web

```bash
streamlit run app.py