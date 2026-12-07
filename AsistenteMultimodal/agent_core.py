import json
from pathlib import Path

KB = json.loads(Path("knowledge_base.json").read_text(encoding="utf-8"))

def run_nlp(text: str) -> dict:
    t = text.lower()
    if any(w in t for w in ["hola", "buenas"]):
        return {"intent": "saludo", "confidence": 0.95, "entities": {}}
    if "horario" in t:
        return {"intent": "horarios", "confidence": 0.9, "entities": {}}
    if any(w in t for w in ["queja", "reclamo", "molesto"]):
        return {"intent": "queja", "confidence": 0.9, "entities": {}}
    intent = "stock" if "stock" in t or "disponible" in t else ("precio" if "precio" in t or "cuanto" in t else "consulta")
    modelo = next((m for m in KB.get("productos", {}) if m.lower() in t), None)
    return {"intent": intent, "confidence": 0.8, "entities": {"modelo": modelo}}

def run_vision(image_file) -> dict:
    # Aquí se carga e infiere el modelo visual entrenado; ejemplo base:
    _ = image_file.read()
    return {"predicted_class": None, "confidence": 0.0}

def process_turn(session_id: str, message: str, image_file, sessions: dict) -> dict:
    state = sessions.setdefault(session_id, {"slots": {}, "escalated": False})
    nlp = run_nlp(message) if message else {"intent": "consulta", "confidence": 0.7, "entities": {}}
    vis = run_vision(image_file) if image_file else None

    for k, v in nlp["entities"].items():
        if v:
            state["slots"][k] = v

    # Capa reactiva
    if nlp["intent"] == "saludo":
        return {"reply": "¡Hola! Pregúntame por precios, stock, horarios o sube una imagen.", "state": state}
    if nlp["intent"] == "horarios":
        return {"reply": f"Horario: {KB.get('horarios', 'Lun-Vie 9:00-18:00')}.", "state": state}
    if nlp["intent"] == "queja":
        state["escalated"] = True
        return {"reply": "He derivado tu queja a un asesor con el historial de la sesión.", "state": state}

    # Capa deliberativa (fusión multimodal + consulta KB)
    if vis and vis.get("confidence", 0) >= 0.6 and vis.get("predicted_class"):
        state["slots"]["modelo"] = vis["predicted_class"]

    if nlp["intent"] in ("stock", "precio"):
        modelo = state["slots"].get("modelo")
        if not modelo:
            return {"reply": "¿De qué modelo deseas consultar esa información?", "state": state}
        prod = KB.get("productos", {}).get(modelo)
        if not prod:
            state["escalated"] = True
            return {"reply": f"No encontré '{modelo}' en catálogo; lo pasé a un asesor.", "state": state}
        dato = f"{prod['stock']} unidades en stock" if nlp["intent"] == "stock" else f"${prod['precio']} MXN"
        return {"reply": f"Modelo **{modelo}**: {dato}.", "state": state}

    state["escalated"] = True
    return {"reply": "Transferí tu consulta a un empleado para darte seguimiento.", "state": state}