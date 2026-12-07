from flask import Flask, request, jsonify

app = Flask(__name__)
SESSIONS = {}

@app.get("/api/v1/health")
def health():
    return jsonify({"status": "ok"}), 200

@app.post("/api/v1/chat")
def chat():
    session_id = request.form.get("session_id")
    message = (request.form.get("message") or "").strip()
    image = request.files.get("image")

    if not session_id or (not message and not image):
        return jsonify({"error": "Falta session_id o contenido (texto/imagen)."}), 400

    # Conectado al orquestador/agente en la Etapa 3
    from agent_core import process_turn
    return jsonify(process_turn(session_id, message, image, SESSIONS)), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)