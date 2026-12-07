import os
import requests
import streamlit as st

st.set_page_config(page_title="Asistente de Farmacia", page_icon="💊", layout="centered")

DEFAULT_BACKEND_URL = "http://127.0.0.1:5000"


def get_backend_url() -> str:
    try:
        secret_url = st.secrets.get("BACKEND_API_URL", "")
        if secret_url:
            return str(secret_url).strip()
    except Exception:
        pass
    return os.environ.get("BACKEND_API_URL", DEFAULT_BACKEND_URL).strip()


if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("Asistente de Farmacia")
st.caption("Usa `aprende: frase -> Medicamento` para enseñar sinónimos durante la ejecución.")

backend_url = get_backend_url()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

uploaded_file = st.file_uploader(
    "Foto de caja de medicamento (opcional)",
    type=["jpg", "jpeg", "png", "webp"],
)

prompt = st.chat_input("Escribe tu consulta o 'aprende: frase -> Medicamento'...")

if prompt is not None:
    clean_prompt = prompt.strip()

    files = None
    if uploaded_file is not None and uploaded_file.size > 0:
        files = {
            "image": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "image/jpeg",
            )
        }

    if not clean_prompt and files is None:
        st.warning("Escribe un mensaje o sube una imagen válida.")
    else:
        user_display = clean_prompt if clean_prompt else "[Imagen enviada]"
        st.session_state.messages.append({"role": "user", "content": user_display})
        with st.chat_message("user"):
            st.markdown(user_display)

        try:
            response = requests.post(
                f"{backend_url.rstrip('/')}/api/v1/chat",
                data={"message": clean_prompt},
                files=files,
                timeout=60,
            )
            response.raise_for_status()
            data = response.json()
            reply = data.get("reply") or data.get("response") or data.get("answer") or str(data)
        except Exception as exc:
            reply = f"Error al consultar el backend: {exc}"

        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)