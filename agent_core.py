import io
import json
import os
import re
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

KB_PATH = "knowledge_base.json"
MODEL_PATH = "vision_model.pth"
LABELS_PATH = "vision_labels.json"
LEARNED_PATH = "learned_chat.json"
CONFIDENCE_THRESHOLD = 0.70


class PharmacyAssistantAgent:
    def __init__(
        self,
        kb_path: str = KB_PATH,
        model_path: str = MODEL_PATH,
        labels_path: str = LABELS_PATH,
        learned_path: str = LEARNED_PATH,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ):
        self.kb_path = kb_path
        self.model_path = model_path
        self.labels_path = labels_path
        self.learned_path = learned_path
        self.confidence_threshold = confidence_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.kb = self._load_kb()
        self.labels = self._load_labels()
        self.learned = self._load_learned()
        self.model = self._load_model()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _load_kb(self) -> dict:
        if not os.path.isfile(self.kb_path):
            return {"medicamentos": {}, "faq": {}}
        with open(self.kb_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_labels(self) -> list[str]:
        if not os.path.isfile(self.labels_path):
            return []
        with open(self.labels_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []

    def _load_learned(self) -> dict:
        if not os.path.isfile(self.learned_path):
            data = {"synonyms": {}, "unmatched": {}}
            self._save_learned(data)
            return data
        with open(self.learned_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {"synonyms": {}, "unmatched": {}}
        data.setdefault("synonyms", {})
        data.setdefault("unmatched", {})
        return data

    def _save_learned(self, data: dict | None = None) -> None:
        target = data if data is not None else self.learned
        with open(self.learned_path, "w", encoding="utf-8") as f:
            json.dump(target, f, ensure_ascii=False, indent=2)

    def _load_model(self):
        if not self.labels or not os.path.isfile(self.model_path):
            return None
        model = models.mobilenet_v2(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(model.last_channel, len(self.labels)),
        )
        state_dict = torch.load(self.model_path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def _predict_image(self, image_bytes: bytes) -> tuple[str | None, float]:
        if self.model is None or not self.labels:
            return None, 0.0
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            conf, idx = torch.max(probs, dim=0)
        return self.labels[int(idx.item())], float(conf.item())

    def _get_med_dict(self) -> dict:
        meds = self.kb.get("medicamentos")
        if isinstance(meds, dict):
            return meds
        return {
            k: v
            for k, v in self.kb.items()
            if k not in {"faq", "horarios", "politicas", "farmacia"} and isinstance(v, dict)
        }

    def _resolve_med_name(self, raw_name: str) -> str | None:
        meds = self._get_med_dict()
        cleaned = raw_name.strip().lower()
        for med_name in meds:
            if med_name.lower() == cleaned:
                return med_name
        for med_name in meds:
            if cleaned in med_name.lower() or med_name.lower() in cleaned:
                return med_name
        return None

    def teach_synonym(self, phrase: str, med_name: str) -> tuple[bool, str]:
        clean_phrase = " ".join(phrase.strip().lower().split())
        resolved_med = self._resolve_med_name(med_name)
        if not clean_phrase:
            return False, "Indica una frase o palabra clave para aprender."
        if resolved_med is None:
            available = ", ".join(self._get_med_dict().keys())
            return False, f"Medicamento no encontrado '{med_name}'. Disponibles: {available}."

        med_synonyms = self.learned["synonyms"].setdefault(resolved_med, [])
        if clean_phrase not in med_synonyms:
            med_synonyms.append(clean_phrase)
            self._save_learned()
        return True, f"Aprendido: '{clean_phrase}' asociado a **{resolved_med}**."

    def _record_unmatched(self, message: str) -> None:
        key = " ".join(message.strip().lower().split())
        if not key:
            return
        unmatched = self.learned["unmatched"]
        unmatched[key] = int(unmatched.get(key, 0)) + 1
        self._save_learned()

    def _format_med_info(self, name: str, info: dict) -> str:
        lines = [f"**{name}**"]
        if "presentacion" in info:
            lines.append(f"- Presentación: {info['presentacion']}")
        if "precio" in info:
            lines.append(f"- Precio: {info['precio']}")
        if "stock" in info or "disponibilidad" in info:
            stock_val = info.get("stock", info.get("disponibilidad"))
            lines.append(f"- Disponibilidad: {stock_val}")
        if "receta" in info:
            lines.append(f"- Requiere receta: {info['receta']}")
        if "uso" in info:
            lines.append(f"- Uso general: {info['uso']}")
        if "via_administracion" in info:
            lines.append(f"- Vía de administración: {info['via_administracion']}")
        if "precauciones" in info:
            lines.append(f"- Precauciones: {info['precauciones']}")
        return "\n".join(lines)

    def _parse_teach_command(self, message: str) -> tuple[str, str] | None:
        match = re.match(r"^\s*aprende\s*:\s*(.+?)\s*(?:->|=)\s*(.+?)\s*$", message, flags=re.IGNORECASE)
        if not match:
            return None
        return match.group(1), match.group(2)

    def _find_mentioned_meds(self, msg_lower: str) -> list[tuple[str, dict]]:
        meds = self._get_med_dict()
        found = []
        for med_name, info in meds.items():
            names_and_syns = [med_name.lower()] + [
                s.lower() for s in info.get("sinonimos", []) if isinstance(s, str)
            ]
            if any(term and re.search(rf"\b{re.escape(term)}\b", msg_lower) for term in names_and_syns):
                found.append((med_name, info))
        return found

    def _format_comparison(self, med_a: tuple[str, dict], med_b: tuple[str, dict]) -> str:
        name_a, info_a = med_a
        name_b, info_b = med_b
        return (
            f"**Comparación: {name_a} vs. {name_b}**\n"
            f"- **Grupo:** {info_a.get('grupo_terapeutico', 'N/D')} | {info_b.get('grupo_terapeutico', 'N/D')}\n"
            f"- **Presentación:** {info_a.get('presentacion', 'N/D')} | {info_b.get('presentacion', 'N/D')}\n"
            f"- **Precio:** {info_a.get('precio', 'N/D')} | {info_b.get('precio', 'N/D')}\n"
            f"- **Disponibilidad:** {info_a.get('stock', info_a.get('disponibilidad', 'N/D'))} | "
            f"{info_b.get('stock', info_b.get('disponibilidad', 'N/D'))}\n"
            f"- **Uso general:** {info_a.get('uso', 'N/D')} | {info_b.get('uso', 'N/D')}"
        )

    def _format_catalog(self) -> str:
        meds = self._get_med_dict()
        if not meds:
            return "No hay medicamentos cargados en `knowledge_base.json`."
        lines = ["**Catálogo disponible:**"]
        for name, info in meds.items():
            precio = info.get("precio", "N/D")
            stock = info.get("stock", info.get("disponibilidad", "N/D"))
            pres = info.get("presentacion", "N/D")
            lines.append(f"- **{name}**: {precio} — {stock} ({pres})")
        return "\n".join(lines)

    def _format_learning_status(self) -> str:
        syns = self.learned.get("synonyms", {})
        unmatched = self.learned.get("unmatched", {})
        syn_lines = []
        for med, phrases in syns.items():
            if phrases:
                syn_lines.append(f"  - {med}: {', '.join(phrases)}")
        syn_block = "\n".join(syn_lines) if syn_lines else "  - Ninguno registrado aún."

        if unmatched:
            top_u = sorted(unmatched.items(), key=lambda kv: kv[1], reverse=True)[:5]
            u_block = "\n".join(f"  - '{phrase}' ({cnt}x)" for phrase, cnt in top_u)
        else:
            u_block = "  - Sin consultas pendientes."

        return (
            "**Estado de aprendizaje conversacional:**\n"
            f"- **Sinónimos aprendidos:**\n{syn_block}\n"
            f"- **Consultas sin coincidencia recientes:**\n{u_block}\n"
            "- **Cómo enseñar:** `aprende: <frase> -> <Medicamento>`"
        )

    def _search_text(self, message: str) -> str:
        teach_pair = self._parse_teach_command(message)
        if teach_pair is not None:
            _, status_msg = self.teach_synonym(teach_pair[0], teach_pair[1])
            return status_msg

        msg_lower = " ".join(message.lower().strip().split())
        meds = self._get_med_dict()

        matched_meds = []
        for med_name, info in meds.items():
            kb_syn = [s.lower() for s in info.get("sinonimos", []) if isinstance(s, str)]
            learned_syn = [s.lower() for s in self.learned.get("synonyms", {}).get(med_name, []) if isinstance(s, str)]
            candidates = [med_name.lower()] + kb_syn + learned_syn
            if any(term and term in msg_lower for term in candidates):
                matched_meds.append((med_name, info))

        if matched_meds:
            return "\n\n".join(self._format_med_info(name, info) for name, info in matched_meds)

        intentions = self.kb.get("intenciones")
        if isinstance(intentions, dict):
            for _, intent_data in intentions.items():
                if not isinstance(intent_data, dict):
                    continue
                patterns = [p.lower() for p in intent_data.get("patrones", []) if isinstance(p, str)]
                if any(pat and pat in msg_lower for pat in patterns):
                    return str(intent_data.get("respuesta", ""))

        faq = self.kb.get("faq")
        if isinstance(faq, dict):
            msg_lower = " ".join(message.lower().strip().split())

            if any(k in msg_lower for k in
                   ["comparar", "diferencia entre", "cual es mejor", "en que se diferencian", " vs "]):
                mentioned = self._find_mentioned_meds(msg_lower)
                if len(mentioned) >= 2:
                    return self._format_comparison(mentioned[0], mentioned[1])
                return "Indica dos medicamentos para comparar, por ejemplo: `comparar Ibuprofeno y Paracetamol 500mg`."

            if any(k in msg_lower for k in
                   ["catalogo", "lista de medicamentos", "que medicamentos tienen", "todos los medicamentos"]):
                return self._format_catalog()

            if any(k in msg_lower for k in
                   ["que aprendiste", "sinonimos aprendidos", "consultas sin resolver", "como te entreno"]):
                return self._format_learning_status()
            msg_tokens = {w for w in msg_lower.replace("?", "").replace("¿", "").split() if len(w) >= 4}
            best_answer = None
            best_score = 0
            for question, answer in faq.items():
                q_tokens = {w for w in question.lower().replace("?", "").replace("¿", "").split() if len(w) >= 4}
                score = len(msg_tokens & q_tokens)
                if score > best_score:
                    best_score = score
                    best_answer = str(answer)
            if best_answer and best_score > 0:
                return best_answer

        self._record_unmatched(message)

        if meds:
            names_str = ", ".join(meds.keys())
            return (
                f"No encontré coincidencia directa para tu consulta. "
                f"Medicamentos disponibles: {names_str}. "
                "Puedes subir una foto o enseñarme con: aprende: <frase> -> <Medicamento>."
            )

        return "Consulta recibida. Revisa que `knowledge_base.json` tenga información de medicamentos."

    def respond(self, message: str = "", image_bytes: bytes | None = None) -> dict:
        parts = []

        if image_bytes is not None:
            pred_label, confidence = self._predict_image(image_bytes)
            if pred_label is None:
                parts.append(
                    "El modelo visual aún no está disponible (`vision_model.pth` o `vision_labels.json` faltante)."
                )
            elif confidence >= self.confidence_threshold:
                meds = self._get_med_dict()
                if pred_label in meds:
                    parts.append(
                        f"Caja detectada como **{pred_label}** (confianza: {confidence:.1%}):\n"
                        + self._format_med_info(pred_label, meds[pred_label])
                    )
                else:
                    parts.append(
                        f"Caja detectada como **{pred_label}** (confianza: {confidence:.1%}), "
                        "pero no aparece en `knowledge_base.json`."
                    )
            else:
                parts.append(
                    f"La confianza visual es baja ({confidence:.1%}, posible coincidencia: **{pred_label}**). "
                    "Intenta con una foto más clara o escribe el nombre del medicamento."
                )

        if message:
            parts.append(self._search_text(message))

        if not parts:
            return {"reply": "Envía el nombre de un medicamento o sube la foto de una caja."}

        return {"reply": "\n\n".join(parts)}