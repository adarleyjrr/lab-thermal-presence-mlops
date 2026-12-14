# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm AS package
ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
COPY requirements.txt /build/requirements.txt
RUN pip install --no-cache-dir -r /build/requirements.txt

WORKDIR /build
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-build-isolation --no-deps . && pip check

FROM python:3.12-slim-bookworm AS runtime
ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
COPY --from=package /opt/venv /opt/venv
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --no-create-home app \
    && mkdir /outputs && chown app:app /outputs
WORKDIR /app
USER 10001:10001

FROM runtime AS training
# Override the command with thermal-train or thermal-evaluate and their arguments.
CMD ["thermal-train", "--help"]

FROM training AS sagemaker
USER root
RUN ln -s /opt/venv/bin/thermal-sagemaker-train /usr/local/bin/train

FROM runtime AS serving
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).close()"]
CMD ["thermal-serve", "--host", "0.0.0.0"]
