# ChartProbe: standardized, reproducible environment.
#   docker build -t chartprobe .
#   docker run --rm -v "$PWD/out:/out" chartprobe                 # offline demo (mock models), no API keys
#   docker run --rm -v "$PWD/out:/out" chartprobe chartprobe rebuild-check
#   docker run --rm -v "$PWD/out:/out" -e GEMINI_API_KEY chartprobe \
#       sh -c "chartprobe generate --n-trials 5 --out /out/data && chartprobe evaluate --data /out/data \
#              --models gemini:gemini-3.8-flash --rpm 4 --max-calls 16 && chartprobe report --data /out/data --out /out/report"
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libcairo2 fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY chartprobe ./chartprobe
COPY tests ./tests
COPY scripts ./scripts
RUN python -m pip install --no-cache-dir -e ".[all]"

VOLUME /out
CMD ["chartprobe", "demo", "--out", "/out/demo_run"]
