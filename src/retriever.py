import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer


class EvidenceRetriever:
    def __init__(self, corpus_path: str, model_name: str = "all-MiniLM-L6-v2"):
        self.df = pd.read_csv(corpus_path)
        self.model = SentenceTransformer(model_name)
        texts = self.df["text"].fillna("").tolist()
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype="float32")
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def retrieve(self, claim: str, top_k: int = 3) -> list[dict]:
        q_emb = self.model.encode([claim], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype="float32")
        scores, indices = self.index.search(q_emb, min(top_k, len(self.df)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            row = self.df.iloc[int(idx)]
            results.append(
                {
                    "passage_id": str(row.get("passage_id", "")),
                    "text": str(row.get("text", "")),
                    "source_name": str(row.get("source_name", "")),
                    "url": str(row.get("url", "")),
                    "source_tier": str(row.get("source_tier", "Unknown")),
                    "published_date": str(row.get("published_date", "")),
                    "score": float(score),
                }
            )
        return results
