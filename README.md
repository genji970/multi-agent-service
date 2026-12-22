# Orbit · Personal multi-agent workspace

Enter a goal and the Planner creates two to five tasks, assigns roles, and identifies dependencies. Up to three independent tasks can run in parallel. The Writer combines the results and the Reviewer checks the answer. If needed, the Writer revises the draft once. If it still fails review, Orbit marks it **Needs review**.

## Run with Docker Compose

1. Run `python3 scripts/init_env.py` to create a local `.env` file. Alternatively, copy `.env.example` to `.env` and set distinct random values for `APP_TOKEN` and `POSTGRES_PASSWORD`. If you already have a configuration, keep it and add any missing settings. Use at least 40 random URL-safe alphanumeric characters for the database password.
2. Run `docker compose up -d --build`.
3. Open http://127.0.0.1:3000 and enter the server's `APP_TOKEN`. Refreshing the page locks the workspace.

Compose runs PostgreSQL 16 on a private network and stores its data in the `pgdata` volume. Compose sets the internal database URL automatically. Changing the password in `.env` alone will not change the password in an existing database.

Stop the services with `docker compose down`. Adding `-v` deletes the database volume and its history.

To use a published image, put `compose.yaml` and `.env` in a directory and set `ORBIT_IMAGE` in `.env`, for example `username/orbit:v0.1.0`. Run `docker compose pull` followed by `docker compose up -d --no-build`.

## Local development

Use Python 3.11, Node.js 22, and npm. Run these commands from the project root.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.lock
    python scripts/init_env.py
    (cd frontend && npm ci && npm run build)
    python -m unittest discover -v

The setup script creates credentials only when `.env` is absent. Rebuild the frontend after editing it. `requirements.txt` lists direct dependency ranges and `requirements.lock` pins the tested versions.

### PostgreSQL

The web app requires PostgreSQL. The CLI runs without it. For local Python and standalone RunPod deployments, create a dedicated database and set `DATABASE_URL` in the environment or `.env`. An example is `postgresql://user:password@host:5432/orbit?sslmode=verify-full`. Check the provider's TLS and certificate settings for remote connections. The application account needs permission to create a table and index on first startup.

Orbit stores runs in `orbit_runs`. Run one application process with a direct database connection so the scheduler can hold its session lock. If the database connection drops, restart the app once the database is available.

For integration tests, export `TEST_DATABASE_URL` with the address of a separate empty test database before running the test suite. Tests write records and mark incomplete runs as interrupted. Never use a production database for tests. The suite skips database integration tests when this variable is unset.

### Web and CLI

- Start the web app with `bash scripts/run.sh` and open http://127.0.0.1:3000.
- Choose **Demo** to preview the workflow with sample results and no API key. For the CLI, run `bash scripts/run.sh "Plan a product launch"`.
- Choose **Live model** to generate an answer. Enter a key for one run or set `OPENAI_API_KEY` in `.env`. For the CLI, run `bash scripts/run.sh --live "Plan a product launch"`. CLI runs do not appear in web history.
- To test on RunPod, configure HTTP port 3000, `APP_TOKEN`, and `DATABASE_URL`. When running from source, start the server with `HOST=0.0.0.0 bash scripts/run.sh`. Use a trusted HTTPS proxy or an SSH tunnel and keep the token private.

## Import previous SQLite history

Stop Orbit and back up the original `runs.db` and destination database. For a local installation, set `DATABASE_URL` and run `python -m scripts.import_sqlite data/runs.db`. The importer reads the source without modifying it and skips existing IDs. Orbit marks unfinished runs as interrupted on the next startup.

For Docker, copy `runs.db` from the old volume into the project root. Keep the old volume until you have verified the imported history.

    docker compose stop orbit
    docker compose build orbit
    docker compose run --rm -v "$PWD/runs.db:/tmp/runs.db:ro" orbit python -m scripts.import_sqlite /tmp/runs.db
    docker compose up -d

## Publishing

GitHub Actions runs tests and checks the image on pushes to main and pull requests. To publish, create an Orbit repository named `orbit` on Docker Hub and configure `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` as GitHub secrets. Pushing a version tag beginning with `v` publishes amd64 and arm64 images under that tag after verification.

## Operating limits

- Orbit is designed for one user, one server, and one process. Anyone with the token can read all records and cancel runs. The sidebar shows the latest 50 runs. Goals and results are stored in plain text.
- Live mode sends the key and task data to the Chat Completions endpoint at `OPENAI_BASE_URL`. Verify the endpoint before use. Calls may incur charges. For a compatible local server, configure its key and model. Inside Docker, localhost refers to the container itself.
- Orbit accepts three simultaneous runs. Each has a 600-second timeout. Restarting the server marks unfinished runs as interrupted. **Reuse goal** copies the goal into a new run that starts from the beginning. Token counts reflect reported usage and do not cap spending.
- Long task outputs may be truncated during synthesis. Model review does not independently verify facts. The default tool registry is empty. It includes no search, shell, file, or calculator tools.

## Source map

| File | Responsibility |
| --- | --- |
| agent_core/gateway.py | Model integration |
| agent_core/tools.py | Tool validation and execution |
| agent_core/runtime.py | Agent execution loop |
| agent_core/team.py | Planning, scheduling, and review |
| agent_core/store.py | PostgreSQL storage |
| agent_core/api.py | Authentication and run management |
| frontend/main.tsx | Web interface |
