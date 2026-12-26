FROM node:22-alpine AS web
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock && useradd --create-home --uid 10001 orbit
COPY config.sh ./
COPY compose.yaml .env.example requirements-train.txt ./deploy/
COPY scripts/init_env.py scripts/serve_local.sh scripts/train.py ./deploy/scripts/
COPY ours/ ./deploy/ours/
COPY agent_core/__init__.py agent_core/settings.py ./deploy/agent_core/
COPY agent_core/ ./agent_core/
COPY scripts/import_sqlite.py ./scripts/
COPY --from=web /ui/dist ./frontend/dist
USER orbit
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:3000/health', timeout=3)"
CMD ["python","-m","uvicorn","agent_core.api:app","--host","0.0.0.0","--port","3000"]
