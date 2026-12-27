import re


def extract_claims(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    claims = [p.strip() for p in parts if len(p.strip()) > 8]
    return claims if claims else [text.strip()]
