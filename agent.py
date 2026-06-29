"""
AI Agent con LangGraph + Google Gemini
Herramientas: búsqueda web, llamadas API, lectura/escritura de archivos
"""

import os
import json
import requests
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# ─── Cargar variables de entorno ───────────────────────────────────────────────
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("❌ No se encontró GOOGLE_API_KEY en el archivo .env")

# ─── Modelo Gemini ─────────────────────────────────────────────────────────────
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=api_key,
    temperature=0.1,
)

# ─── HERRAMIENTAS DEL AGENTE ───────────────────────────────────────────────────

@tool
def buscar_en_web(query: str) -> str:
    """Busca información en internet usando DuckDuckGo. Úsalo cuando necesites datos actuales."""
    try:
        url = "https://api.duckduckgo.com/"
        params = {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1}
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        results = []
        if data.get("AbstractText"):
            results.append(f"📖 Resumen: {data['AbstractText']}")
        for topic in data.get("RelatedTopics", [])[:3]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(f"• {topic['Text']}")

        return "\n".join(results) if results else "No se encontraron resultados para: " + query
    except Exception as e:
        return f"Error al buscar: {str(e)}"


@tool
def llamar_api(url: str, metodo: str = "GET", parametros: str = "{}") -> str:
    """
    Hace llamadas a APIs HTTP. 
    - url: URL completa de la API
    - metodo: GET o POST
    - parametros: JSON con parámetros (para GET) o body (para POST)
    """
    try:
        params = json.loads(parametros)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}

        if metodo.upper() == "GET":
            response = requests.get(url, params=params, headers=headers, timeout=15)
        else:
            response = requests.post(url, json=params, headers=headers, timeout=15)

        response.raise_for_status()
        data = response.json()
        # Limitar la respuesta para no sobrecargar el contexto
        texto = json.dumps(data, ensure_ascii=False, indent=2)
        return texto[:2000] + "..." if len(texto) > 2000 else texto
    except Exception as e:
        return f"Error en la llamada API: {str(e)}"


@tool
def leer_archivo(ruta: str) -> str:
    """Lee el contenido de un archivo de texto. Proporciona la ruta absoluta o relativa."""
    try:
        path = Path(ruta)
        if not path.exists():
            return f"❌ Archivo no encontrado: {ruta}"
        contenido = path.read_text(encoding="utf-8")
        return contenido[:3000] + "..." if len(contenido) > 3000 else contenido
    except Exception as e:
        return f"Error al leer archivo: {str(e)}"


@tool
def escribir_archivo(ruta: str, contenido: str) -> str:
    """Escribe o crea un archivo con el contenido dado. Úsalo para guardar resultados."""
    try:
        path = Path(ruta)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contenido, encoding="utf-8")
        return f"✅ Archivo guardado exitosamente en: {path.absolute()}"
    except Exception as e:
        return f"Error al escribir archivo: {str(e)}"


@tool
def listar_archivos(directorio: str = ".") -> str:
    """Lista los archivos en un directorio."""
    try:
        path = Path(directorio)
        if not path.exists():
            return f"❌ Directorio no encontrado: {directorio}"
        archivos = [f.name for f in path.iterdir()]
        return f"📁 Archivos en {path.absolute()}:\n" + "\n".join(f"  • {a}" for a in archivos)
    except Exception as e:
        return f"Error: {str(e)}"


# ─── CREAR EL AGENTE ──────────────────────────────────────────────────────────
tools = [buscar_en_web, llamar_api, leer_archivo, escribir_archivo, listar_archivos]

agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=(
        "Eres un asistente de IA útil y eficiente. Tienes acceso a herramientas para:\n"
        "- Buscar información en internet\n"
        "- Llamar APIs externas\n"
        "- Leer y escribir archivos\n"
        "Responde siempre en el idioma del usuario. "
        "Usa las herramientas cuando sea necesario para dar respuestas precisas y actualizadas."
    ),
)

# ─── INTERFAZ DE CHAT ─────────────────────────────────────────────────────────
def chat():
    print("\n" + "="*60)
    print("🤖  AI Agent - LangGraph + Gemini")
    print("="*60)
    print("Escribe tu pregunta o tarea. Escribe 'salir' para terminar.\n")

    historial = []

    while True:
        try:
            user_input = input("👤 Tú: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 ¡Hasta luego!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("salir", "exit", "quit"):
            print("\n👋 ¡Hasta luego!")
            break

        print("\n🤖 Agente: ", end="", flush=True)

        historial.append({"role": "user", "content": user_input})

        try:
            result = agent.invoke({"messages": historial})
            respuesta = result["messages"][-1].content
            historial = result["messages"]  # mantener historial completo
            print(respuesta)
        except Exception as e:
            print(f"❌ Error: {str(e)}")

        print()


if __name__ == "__main__":
    chat()
