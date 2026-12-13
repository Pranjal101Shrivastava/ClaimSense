# Serving image for the Streamlit demo (any container host; the live demo itself runs on Streamlit Community Cloud).
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 HF_HOME=/app/.hf \
    STREAMLIT_SERVER_HEADLESS=true STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
RUN useradd -m -u 1000 app
WORKDIR /app
COPY requirements-app.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-app.txt
COPY --chown=app pyproject.toml params.yaml ./
COPY --chown=app src ./src
COPY --chown=app app ./app
COPY --chown=app models ./models
COPY --chown=app reports ./reports
COPY --chown=app docs/policy_corpus ./docs/policy_corpus
RUN pip install --no-deps -e . \
 && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
 && chown -R app /app
USER app
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]
