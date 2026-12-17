# Deployment

Follow the [local setup](../README.md#try-it-locally) to run Streamlit directly. Docker Compose is available for a single instance with a persistent local index.

## Docker Compose

Create `.env` from `.env.example` and populate `OPENAI_API_KEY`. Start the app from the repository root.

```bash
docker compose up --build -d
docker compose logs -f ai-research-copilot
```

Open [localhost:8501](http://localhost:8501). Verify server health with:

```bash
curl -fsS http://localhost:8501/_stcore/health
```

Compose binds to the loopback interface and stores files in the `copilot_data` named volume. Keep a backup of the volume or the local `data/` directory before changing deployments. Mounted storage must be writable by the container's `appuser`; leave path overrides inside `/app/data` if they need to persist in Compose.

## Existing indexes

The app can read the earlier local FAISS index metadata. Start with the original `data/` directory if you want to keep those documents. The first successful index update writes the new snapshot format. Legacy rows lack page metadata, so remove and re-index those documents to cite individual pages.

If you previously ran Compose with a host-mounted `./data` directory, copy that data into the named volume before the first start:

```bash
docker compose build
docker compose run --rm --user root -v "$(pwd)/data:/prior:ro" ai-research-copilot \
  sh -c 'cp -a /prior/. /app/data/ && chown -R appuser:appuser /app/data'
```

Run one app process per data directory. Everyone who can access that instance can see and change its shared document collection. For remote access, put the instance behind authentication and TLS. See the [README](../README.md#how-it-works) for which document data the app sends to OpenAI.
