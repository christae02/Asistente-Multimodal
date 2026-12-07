import os
from flask import Flask, jsonify, request
from flask_cors import CORS

from agent_core import PharmacyAssistantAgent

app = Flask(__name__)
CORS(app)

agent = PharmacyAssistantAgent()


@app.get("/api/v1/health")
def health():
    return jsonify({"status": "ok"}), 200


@app.post("/api/v1/chat")
def chat():
    message = ""
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        message = (payload.get("message") or "").strip()
    else:
        message = (request.form.get("message") or "").strip()

    image_bytes = None
    if "image" in request.files and request.files["image"] is not None:
        uploaded = request.files["image"]
        if uploaded.filename:
            data = uploaded.read()
            if len(data) > 0:
                image_bytes = data

    if not message and image_bytes is None:
        return jsonify({"error": "Debes enviar un mensaje o una imagen."}), 400

    try:
        result = agent.respond(message=message, image_bytes=image_bytes)
        return jsonify(result), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/v1/teach")
def teach():
    payload = request.get_json(silent=True) or {}
    phrase = (payload.get("phrase") or "").strip()
    med_name = (payload.get("med_name") or "").strip()
    ok, msg = agent.teach_synonym(phrase=phrase, med_name=med_name)
    status_code = 200 if ok else 400
    return jsonify({"ok": ok, "message": msg}), status_code

@app.get("/api/v1/metrics")
def get_metrics():
    vision_metrics = None
    try:
        from eval_vision import evaluate_classifier
        if os.path.isdir(os.path.join("dataset_medicamentos", "val")):
            vision_metrics = evaluate_classifier()
    except Exception as exc:
        vision_metrics = {"error": str(exc)}

    return jsonify({
        "chatbot": agent.metrics.summary(learned_path=agent.learned_path),
        "vision": vision_metrics,
    }), 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)