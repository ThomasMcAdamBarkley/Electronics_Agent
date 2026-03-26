FROM python:3.11-slim

WORKDIR /app

# System deps for lxml (BeautifulSoup fast parser)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libxml2 libxslt1.1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY embed_projects.py .

# Pre-download the embedding model into the image layer
# (avoids network at runtime — model is pulled during build)
RUN python - <<'EOF'
from sentence_transformers import SentenceTransformer
SentenceTransformer("all-MiniLM-L6-v2")
EOF

CMD ["python", "embed_projects.py"]
