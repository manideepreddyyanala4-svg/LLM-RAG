FROM python:3.14.11-slim-trixie
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# 0.0.0.0 is needed inside a container. compose.yaml publishes the port on 127.0.0.1 only.
ENV EVIDENCEOPS_HOST=0.0.0.0 EVIDENCEOPS_LOCAL_DIR=/storage
WORKDIR /app

# Install only the first half of the list: the image does not need test tools.
COPY requirements.txt .
RUN sed '/^# What the checks need/,$d' requirements.txt > app.txt && pip install --no-cache-dir -r app.txt

# Run as a normal user who may write to one folder only.
RUN useradd --uid 10001 --no-create-home app && mkdir /storage && chown app /storage
COPY *.py dashboard.html eval_questions.json ./
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["python", "main.py", "serve"]
