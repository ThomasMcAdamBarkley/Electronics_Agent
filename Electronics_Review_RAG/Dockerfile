FROM python:3.11-slim

# ── System deps ────────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python deps ────────────────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm \
    && python -m textblob.download_corpora

# ── Data directories ──────────────────────────────────────────────────────────
# /data/raw      → mount the source CSV here  (read-only recommended)
# /data/processed → SQLite output written here
RUN mkdir -p /data/raw /data/processed

# ── Notebook ──────────────────────────────────────────────────────────────────
COPY journal.ipynb .

# Execute notebook in-place; output artefact is /data/processed/processed_sentiment.db
CMD ["jupyter", "nbconvert", \
     "--to", "notebook", \
     "--execute", \
     "--inplace", \
     "--ExecutePreprocessor.timeout=3600", \
     "journal.ipynb"]
