import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class StanceVerifier:
    def __init__(self, model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.id2label = {int(k): v.upper() for k, v in self.model.config.id2label.items()}

    def verify(self, claim: str, evidence: str) -> dict:
        inputs = self.tokenizer(
            evidence,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]

        scores = {}
        for i, p in enumerate(probs):
            raw = self.id2label.get(i, str(i))
            if "ENTAIL" in raw:
                key = "SUPPORT"
            elif "CONTRAD" in raw:
                key = "REFUTE"
            else:
                key = "NEUTRAL"
            scores[key] = scores.get(key, 0.0) + float(p)

        best_label = max(scores, key=scores.get)
        confidence = scores[best_label]
        return {
            "label": best_label,
            "confidence": confidence,
            "scores": scores,
        }


def compute_verdict(evidence_results: list[dict], stance_results: list[dict]) -> dict:
    if not stance_results:
        return {"verdict": "UNCERTAIN", "reason": "No evidence found."}

    support_w = 0.0
    refute_w = 0.0
    high_tier_count = 0

    for ev, st in zip(evidence_results, stance_results):
        tier = ev.get("source_tier", "").lower()
        tier_weight = 1.3 if tier == "high" else 0.7
        if tier == "high":
            high_tier_count += 1
        conf = st["confidence"]
        if st["label"] == "SUPPORT":
            support_w += conf * tier_weight
        elif st["label"] == "REFUTE":
            refute_w += conf * tier_weight

    max_conf = max(s["confidence"] for s in stance_results)
    if max_conf < 0.55 or high_tier_count == 0:
        return {
            "verdict": "UNCERTAIN",
            "reason": "Low stance confidence or no high-credibility source.",
        }

    if support_w > refute_w * 1.25:
        return {"verdict": "TRUE / SUPPORTED", "reason": "High-tier evidence supports claim."}
    if refute_w > support_w * 1.25:
        return {"verdict": "FALSE / REFUTED", "reason": "High-tier evidence refutes claim."}
    return {"verdict": "UNCERTAIN", "reason": "Conflicting or weak evidence."}
