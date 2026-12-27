import streamlit as st
from src.claim_extractor import extract_claims
from src.retriever import EvidenceRetriever
from src.stance_verifier import StanceVerifier, compute_verdict

st.set_page_config(page_title="Fake News & Claim Verifier", layout="wide")
st.title("AI-Powered Fake News & Claim Verification Assistant")

CORPUS_PATH = "data/corpus.csv"


@st.cache_resource
def load_models():
    retriever = EvidenceRetriever(CORPUS_PATH)
    verifier = StanceVerifier()
    return retriever, verifier


try:
    retriever, verifier = load_models()
except Exception as e:
    st.error(f"Failed to load corpus/models: {e}")
    st.stop()

user_input = st.text_area(
    "Enter news text or a claim to verify:",
    height=130,
    placeholder="Example: RBI kept repo rate unchanged at 6.5 percent in December 2024.",
)

top_k = st.slider("Evidence passages per claim", min_value=1, max_value=5, value=3)

if st.button("Verify Claims"):
    claims = extract_claims(user_input)
    if not claims:
        st.warning("Please enter a claim first.")
        st.stop()

    for idx, claim in enumerate(claims, start=1):
        st.subheader(f"Claim {idx}: {claim}")
        evidences = retriever.retrieve(claim, top_k=top_k)
        stances = [verifier.verify(claim, ev["text"]) for ev in evidences]
        verdict = compute_verdict(evidences, stances)

        st.markdown(f"**Verdict:** `{verdict['verdict']}` — {verdict['reason']}")

        for ev, st_res in zip(evidences, stances):
            with st.expander(
                f"[{ev['passage_id']}] {ev['source_name']} ({ev['source_tier']}) | "
                f"Stance: {st_res['label']} ({st_res['confidence']:.2f}) | Sim: {ev['score']:.2f}"
            ):
                st.write(ev["text"])
                st.caption(f"Date: {ev['published_date']} | URL: {ev['url']}")