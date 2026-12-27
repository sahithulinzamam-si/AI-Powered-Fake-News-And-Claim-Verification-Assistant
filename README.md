# AI-Powered Fake News & Claim Verification Assistant

Claim extraction, FAISS retrieval, DeBERTa-v3 NLI stance verification, and source-tier credibility weighting built with Streamlit.

## Project Structure
- `app.py` — Streamlit frontend and orchestration
- `src/` — claim extractor, retriever, and stance verifier modules
- `data/corpus.csv` — knowledge base passages and source tiers

## Run Locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py
