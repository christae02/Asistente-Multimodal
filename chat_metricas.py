import json
import os
import time

METRICS_LOG_PATH = "chat_metrics_log.json"


class ChatMetricsTracker:
    def __init__(self, log_path: str = METRICS_LOG_PATH):
        self.log_path = log_path
        self.data = self._load()

    def _load(self) -> dict:
        if not os.path.isfile(self.log_path):
            return {"events": []}
        try:
            with open(self.log_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict) and isinstance(loaded.get("events"), list):
                return loaded
        except json.JSONDecodeError:
            pass
        return {"events": []}

    def _save(self) -> None:
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    def record_event(
        self,
        matched: bool,
        source: str,
        latency_ms: float,
        has_image: bool = False,
        has_text: bool = False,
    ) -> None:
        self.data["events"].append({
            "timestamp": time.time(),
            "matched": bool(matched),
            "source": source,
            "latency_ms": round(float(latency_ms), 2),
            "has_image": bool(has_image),
            "has_text": bool(has_text),
        })
        self._save()

    def summary(self, learned_path: str = "learned_chat.json") -> dict:
        events = self.data.get("events", [])
        total = len(events)
        matched_count = sum(1 for e in events if e.get("matched"))
        unmatched_count = total - matched_count
        match_rate = (matched_count / total) if total > 0 else 0.0
        avg_latency = (sum(e.get("latency_ms", 0.0) for e in events) / total) if total > 0 else 0.0

        by_source = {}
        for e in events:
            src = e.get("source", "unknown")
            by_source[src] = by_source.get(src, 0) + 1

        learned_synonyms_count = 0
        top_unmatched = {}
        if os.path.isfile(learned_path):
            try:
                with open(learned_path, "r", encoding="utf-8") as f:
                    learned = json.load(f)
                syn_map = learned.get("synonyms", {})
                if isinstance(syn_map, dict):
                    learned_synonyms_count = sum(len(v) for v in syn_map.values() if isinstance(v, list))
                unmatched_map = learned.get("unmatched", {})
                if isinstance(unmatched_map, dict):
                    sorted_u = sorted(unmatched_map.items(), key=lambda kv: kv[1], reverse=True)
                    top_unmatched = dict(sorted_u[:10])
            except json.JSONDecodeError:
                pass

        return {
            "total_queries": total,
            "matched_queries": matched_count,
            "unmatched_queries": unmatched_count,
            "match_rate": round(match_rate, 4),
            "avg_latency_ms": round(avg_latency, 2),
            "by_source": by_source,
            "learned_synonyms_total": learned_synonyms_count,
            "top_unmatched": top_unmatched,
        }


if __name__ == "__main__":
    tracker = ChatMetricsTracker()
    print(json.dumps(tracker.summary(), ensure_ascii=False, indent=2))