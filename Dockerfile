# Persistent-VM target only (docs/LATENCY.md, PERSON_A.md A5). The HNSW
# index and the ONNX encoder are built once at process startup and held in
# RAM for the life of the process - on serverless, every cold start rebuilds
# both and P100 becomes seconds instead of milliseconds. Deploy this as a
# long-running container (Fly.io machine, Railway service, a plain VM), never
# behind a scale-to-zero / request-triggered runtime.
#
# Prerequisite, run once before `docker build` (not inside the build - the
# corpus artifacts are gitignored and derived from a 462MB parquet that
# does not belong in the image build context):
#
#   PYTHONPATH=src .venv/bin/python -m vrag.data.ingest --max-queries 6000
#
# That produces data/corpus/{docs,queries}.jsonl, which this Dockerfile
# copies in below.

FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/

# Runtime deps only - pyarrow/datasets/httpx/pytest are ingest- and
# test-time tools (see the prerequisite step above and tests/), not
# something a deployed server needs, so they stay out of the image.
RUN pip install --no-cache-dir \
    pydantic fastapi uvicorn numpy hnswlib fastembed python-multipart

# Bake the ONNX embedding model into the image layer so the ~30s model
# download (docs/LATENCY.md: "startup cost, not a request cost") happens at
# build time, never on a user's first request against a fresh deploy.
RUN PYTHONPATH=/app/src python -c \
    "from vrag.embed.encoder import get_encoder; get_encoder('fastembed').warmup()"

# Pre-built corpus - see the prerequisite step above. Fails loudly at build
# time if you forgot to run ingest, rather than failing at container startup.
COPY data/corpus/ ./data/corpus/
COPY web/ ./web/

ENV PYTHONPATH=/app/src
# 4,000 is the benchmarked default (bench_results/RETRIEVAL.md); raising it
# trades startup time for recall - see CONTEXT.md section 5.
ENV MAX_DOCS=4000
EXPOSE 8000

# getUserMedia refuses plain HTTP in the browser - TLS termination happens at
# the platform edge (Fly/Railway/etc.), not in this container.
# start-period matches fly.toml's grace_period: index build measured locally
# at 97-185s for MAX_DOCS=4000, so 90s was cutting it close on a fast run and
# wrong on a slow one.
HEALTHCHECK --interval=15s --timeout=5s --start-period=240s --retries=3 \
    CMD python -c "import urllib.request as u,sys; sys.exit(0 if u.urlopen('http://localhost:8000/health', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "vrag.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
