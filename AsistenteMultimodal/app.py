import os
import uuid
import requests
import streamlit as st

# Obtiene la URL del backend desde Streamlit Secrets (en la nube) o variable de entorno (en local)
try:
    API_URL = st.secrets["BACKEND_API_URL"]
except Exception:
    API_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:5000")

st.set_page_config(page_title="Asistente Multimodal", page_icon="🤖", layout="centered")

# Inicialización del estado de sesión
st.session_state.setdefault("session_id", str(uuid.uuid4()))
st.session_state.setdefault(
    "messages",
    [{"role": "assistant", "content": "¡Hola! Soy tu asistente virtual. Escríbeme tu consulta o sube una imagen del producto."}],
)
st.session_state.setdefault("agent_state", {})

# --- BARRA LATERAL (UX y contexto de sesión) ---
with st.sidebar:
    st.subheader("Contexto de sesión")
    slots = st.session_state.agent_state.get("slots", {})
    st.metric("Modelo identificado", slots.get("modelo") or "No definido")

    if st.session_state.agent_state.get("escalated"):
        st.warning("Caso derivado a un asesor humano.")

    st.divider()
    if st.button("Reiniciar conversación", use_container_width=True):
        try:
            requests.post(
                f"{API_URL}/api/v1/session/reset",
                json={"session_id": st.session_state.session_id},
                timeout=10,
            )
        except requests.RequestException:
            pass
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = [
            {"role": "assistant", "content": "Sesión reiniciada. ¿En qué te puedo ayudar?"}
        ]
        st.session_state.agent_state = {}
        st.rerun()

st.title("Asistente Virtual Multimodal")

# --- HISTORIAL DE MENSAJES ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("image"):
            st.image(msg["image"], width=200)

# --- BOTONES DE ACCIÓN RÁPIDA (UX) ---
st.caption("Consultas rápidas:")
col1, col2, col3 = st.columns(3)
quick_prompt = None
if col1.button("Horarios", use_container_width=True):
    quick_prompt = "¿Cuáles son sus horarios de atención?"
elif col2.button("Políticas", use_container_width=True):
    quick_prompt = "¿Cuáles son sus políticas?"
elif col3.button("Hablar con asesor", use_container_width=True):
    quick_prompt = "Tengo una queja y necesito hablar con un asesor"

# --- CARGA DE IMAGEN ---
uploaded = st.file_uploader("Adjuntar imagen del producto (JPG/PNG)", type=["jpg", "jpeg", "png"])
if uploaded:
    st.image(uploaded, caption="Vista previa de imagen a enviar", width=160)

# --- ENTRADA DE TEXTO Y ENVÍO ---
chat_input = st.chat_input("Escribe tu consulta (ej. stock, precio, horarios)...")
send_image_only = bool(uploaded and st.button("Enviar imagen"))

user_text = quick_prompt or chat_input or ("Consulta sobre la imagen adjunta" if send_image_only else None)

if user_text:
    img_bytes = uploaded.getvalue() if uploaded else None
    img_name = uploaded.name if uploaded else "upload.jpg"
    img_type = uploaded.type if uploaded else "image/jpeg"

    st.session_state.messages.append({"role": "user", "content": user_text, "image": img_bytes})
    with st.chat_message("user"):
        st.markdown(user_text)
        if img_bytes:
            st.image(img_bytes, width=200)

    with st.chat_message("assistant"):
        with st.spinner("Analizando consulta..."):
            try:
                files = {"image": (img_name, img_bytes, img_type)} if img_bytes else None
                response = requests.post(
                    f"{API_URL}/api/v1/chat",
                    data={"session_id": st.session_state.session_id, "message": user_text},
                    files=files,
                    timeout=20,
                )
                response.raise_for_status()
                payload = response.json()

                reply = payload.get("reply", "No se recibió respuesta del servidor.")
                st.session_state.agent_state = payload.get("state", {})

                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.rerun()

            except requests.exceptions.Timeout:
                st.error("El servidor tardó demasiado en responder. Intenta de nuevo.")
            except requests.exceptions.ConnectionError:
                st.error("No se pudo conectar con la API REST. Verifica que Flask y Cloudflare Tunnel estén activos.")
            except requests.exceptions.HTTPError as err:
                detail = ""
                try:
                    detail = err.response.json().get("error", "")
                except Exception:
                    pass
                st.error(f"Error en la solicitud ({err.response.status_code}): {detail or 'Verifica los datos enviados.'}")
            except Exception:
                st.error("Ocurrió un error inesperado en la interfaz.")