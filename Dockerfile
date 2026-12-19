FROM python:3.12-slim

RUN useradd -m -u 1000 app

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY persist.py entrypoint.sh ./
RUN chmod +x entrypoint.sh && mkdir -p /data && chown -R app:app /data /app

USER app
ENV DATA_DIR=/data \
    HOST=0.0.0.0 \
    PORT=7860 \
    ENABLE_CLAUDE_CODE=false \
    ENABLE_CHATGPT_PLAN=false \
    PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["/app/entrypoint.sh"]
