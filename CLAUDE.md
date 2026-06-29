# CLAUDE.md — ai-agent

## Qué es este proyecto

Agente de IA conversacional construido con **LangGraph + Google Gemini (gemini-1.5-flash)**.
Herramientas disponibles: búsqueda web (DuckDuckGo), llamadas HTTP a APIs externas, lectura/escritura de archivos, listado de directorios.

## Stack

| Componente | Tecnología |
|------------|-----------|
| Runtime | Python 3.12+ con `uv` |
| LLM | Google Gemini via `langchain-google-genai` |
| Framework | LangGraph (`create_react_agent`) |
| HTTP | `requests` |
| Config | `python-dotenv` + `.env` |

## Estructura

```
ai-agent/
├── agent.py          ← Definición del agente, tools y loop de chat (archivo principal)
├── main.py           ← Entry point (llama a chat())
├── .env              ← API keys reales (gitignored)
├── .env.example      ← Template sin valores reales
├── pyproject.toml    ← Dependencias (uv)
└── .python-version   ← Versión de Python fijada
```

## Comandos

```bash
# Instalar dependencias
uv sync

# Correr el agente
uv run python main.py

# Correr directamente
uv run python agent.py
```

## Variables de entorno requeridas

| Variable | Descripción |
|----------|-------------|
| `GOOGLE_API_KEY` | API Key de Google AI Studio (Gemini) |

## Reglas específicas

- El modelo está en `agent.py` línea 22: `model="gemini-1.5-flash"`. No cambiar sin consultar.
- El historial de mensajes se mantiene dentro de `chat()` — no persistir a disco sin pedirlo.
- Las tools tienen límite de caracteres en respuesta (2000-3000) para no sobrecargar contexto. Mantener ese límite al agregar nuevas tools.
- Si se agrega una nueva tool, debe: tener `@tool`, docstring claro en español, manejo de excepciones con mensaje descriptivo.
