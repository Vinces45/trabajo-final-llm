# Asistente Turístico de Tenerife (RAG + Function Calling)

Asistente conversacional desarrollado para la entrega final de la asignatura **Large Language Models**. Combina búsqueda semántica (RAG) sobre una guía turística de Tenerife, diálogo multiturno con control de tokens y consulta meteorológica externa mediante *function calling*.

## Funcionalidades principales
- **RAG con citación de fuentes:** recuperación semántica sobre `data/TENERIFE.pdf` citando página y sección.
- **Memoria conversacional multiturno:** mantenimiento de contexto con recorte automático para no superar el límite de tokens.
- **Function calling (`get_weather`):** predicción meteorológica por fecha con validación mediante Pydantic, manejo de errores y registro en `logs/tool_calls.log`.
- **Evaluación reproducible:** batería de *prompts*, métricas y gráficos en el notebook principal.

## Stack técnico
- **Orquestación:** LangChain
- **LLM y Embeddings:** Google Gemini (`gemini-3.8-flash` y `gemini-embedding-001`)
- **Vector Store:** 
- **Validación y análisis:** Pydantic, Pandas, Matplotlib

## Estructura del proyecto
```text
trabajo-final-llm/
├── data/               # Guía turística original (TENERIFE.pdf)
├── src/                # Módulos Python (config, rag, memory, tools, assistant)
├── notebooks/          # Notebook principal reproducible
├── docs/               # Informe final del proyecto
├── logs/               # Registros de llamadas a herramientas
├── vectorstore/        # Índice FAISS generado en ejecución
├── .env.example        # Plantilla de variables de entorno
└── requirements.txt    # Dependencias del proyecto