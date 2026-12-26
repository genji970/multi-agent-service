# Orbit · Personal multi-agent workspace

With default settings, enter a goal and the Planner creates two to five tasks, assigns roles, and identifies dependencies. Up to three independent tasks can run in parallel. The Writer combines the results and the Reviewer checks the answer. If needed, the Writer revises the draft once. If it still fails review, Orbit marks it **Needs review**.

## LangGraph workflow and prompts

The web app and CLI run the same LangGraph state graph. The planner assigns tasks. Each round uses `Send` to run ready workers in parallel, merges their outputs by task index, then checks dependencies for the next round. The writer drafts an answer after all tasks finish. A separate reviewer node checks the goal and draft using the configured model. Only the writer revises the answer. Each revision returns to the reviewer.

Edit `agent_core/prompt.py` to change `PLANNER`, `WORKER`, `WRITER`, `REVISION` and `REVIEWER`. The planner supplies each worker's specific task and role at runtime. Keep the planner and reviewer JSON fields consistent with their Pydantic schemas. Restart Python after edits or rebuild the Docker image.

PostgreSQL stores web run snapshots, including task outputs, review feedback and the final answer. Graph execution state lives in memory. An interrupted workflow cannot resume from a LangGraph checkpoint.

## Read-only MCP tools

Live workers use an embedded FastMCP server and an MCP client over in-memory streams. No extra daemon or listening port is needed. Planner, Writer, Reviewer and Demo have no tool access. Open each worker in the web UI to see tool names and outcomes. Tool output goes to the selected model and may appear in saved answers. Only share data appropriate for that model and all users of the app token.

| Source | Scope in config.sh | Credentials in .env |
| --- | --- | --- |
| GitHub | `MCP_GITHUB_REPO=genji970/multi-agent-service` selects one repository. Set to `""` to disable. | Optional `MCP_GITHUB_TOKEN` for private repos. Limit it to the selected repository with read access to contents and issues. |
| Filesystem | `MCP_FILESYSTEM_ROOT=mcp_files` selects the shared directory. Set to `""` to disable. | None. Compose mounts `./mcp_files` read-only at `/app/mcp_files`. |
| PostgreSQL | `MCP_POSTGRES_ENABLED=true` enables status counts when DATABASE_URL exists. Set to false to disable all PostgreSQL tools. | For additional row access, set a separate `MCP_DATABASE_URL` using a read-only role and set `MCP_POSTGRES_TABLES="public.sales,reporting.summary"` in config.sh. |

Run `python3 scripts/init_env.py` to create the shared directory. Place only shareable UTF-8 files there. Dot paths, traversal and symlinks are blocked. The local filesystem tool requires Linux or a compatible Unix host. Restart after config changes. Recreate Compose containers after changing credentials.

GitHub tools list paths, read files on the default branch and list open issues and PRs. PostgreSQL row samples are limited to 50 rows from explicitly listed tables or views. Prefer views exposing only intended columns. No free-form SQL or writes are provided. Each tool response is capped at 12,000 characters.

Example live requests include “Summarize the GitHub README”, “Read notes.txt in the shared folder” and “Count Orbit runs by status”. For local inference, use a tool-capable model and match `SGLANG_TOOL_PARSER` to it. The launcher defaults to `llama3`. Set it to `""` to omit the parser argument.

## Model selection and workflow settings

Edit the root `config.sh` and restart Orbit. Web, CLI and Compose read this file at startup. Use literal `export NAME=value` lines only. These values take precedence over shell variables, old model settings in `.env` and web requests. Keep credentials in the environment or `.env`. Demo runs use no model.

- `MODEL_PROVIDER=openai` selects `OPENAI_MODEL` (default `gpt-4.1-mini`) and `OPENAI_BASE_URL`. Set `OPENAI_API_KEY` or enter a key for one web run.
- `MODEL_PROVIDER=local` selects `LOCAL_MODEL` at `http://SGLANG_HOST:SGLANG_PORT/v1`. Every role uses the same server. Orbit never falls back to OpenAI.
- `MAX_ACTIVE_RUNS` limits concurrent web runs. `MAX_PARALLEL_TASKS` limits workers per run. Set `MAX_REVISIONS=0` for review without rewrites. `RUN_TIMEOUT_SECONDS` covers the workflow and `MODEL_TIMEOUT_SECONDS` sets the SDK request timeout.

### Local Llama with SGLang

1. Set `MODEL_PROVIDER=local`. Obtain access to `meta-llama/Llama-3.2-3B-Instruct` and authenticate on the GPU host, or set `LOCAL_MODEL` to an accessible Llama Instruct checkpoint.
2. In a separate GPU environment with [SGLang installed](https://docs.sglang.io/docs/get-started/quickstart), run `bash scripts/serve_local.sh` from this checkout. Wait for the server to load. Install `python-dotenv` in that environment. Set `HF_TOKEN` in `.env` for gated downloads after requesting model access at Hugging Face. Set `SGLANG_API_KEY` there to require server authentication. The launcher reads only those two keys from `.env` and prefers existing shell values. Orbit does not need the Hugging Face token.
3. In the Orbit environment run `bash scripts/run.sh --live "Plan a product launch"` or choose **Live model** in the web app. Restart the server after changing the checkpoint or listener.

For Compose with SGLang on the host, set `SGLANG_HOST=host.docker.internal` and set `SGLANG_BIND_HOST` to a host interface reachable from the container. Restrict access to trusted clients. For a published image, place the matching `config.sh` beside `compose.yaml`.

## Recursive GRPO training in ours/

Training runs separately on the GPU host. Stop SGLang before training on a GPU with limited memory. Set HF_TOKEN in .env to a token with base model access and write permission for your private model repo. The current HF_CHECKPOINT_REPO is `changgyu/serving_llm`. The first real upload creates it as private if missing. A public repo or concurrent update stops synchronization.

```bash
python3 -m venv .venv-train
.venv-train/bin/python -m pip install -r requirements-train.txt
.venv-train/bin/python -m ours smoke
```

Smoke runs two small GPU rounds in a temporary directory. It does not publish or reuse trained weights. To start or continue a real run, use the following command. An interrupted round counts toward the requested number of rounds.

```bash
.venv-train/bin/python -m ours train --rounds 3
```

- **Synthesis**. The local policy proposes unique numeric operands by constrained sampling. Python templates produce list lookup, slicing, filtering, sorted indexing, minimum and difference problems with deterministic answers. No generated code is executed. No training JSONL or conversation data is required.
- **GRPO**. For each prompt the policy samples GRPO_GROUP_SIZE answers. Exact integer answers earn 1, malformed outputs earn 0 and wrong integers receive 0.1 + 0.3 / (1 + absolute error). The optimizer compares rewards within the group. Equal-reward groups are skipped. The clipped objective trains LoRA adapters over completion tokens with a KL penalty against the frozen base model.
- **Recursion**. After each round the trainer ranks imperfect groups by proximity to 50% accuracy. Up to half of the next round mutates these cases using the updated policy. The remaining groups explore new problems. A fixed evaluation set uses a separate range of operands. Accuracy is recorded before training and after each round. The latest checkpoint can regress and is not selected by evaluation score.
- **Logs**. `data/ours/rollouts.jsonl` contains problems, parent group IDs, completions, per-answer rewards and gradient norms. `data/ours/metrics.jsonl` contains evaluation accuracy and optimizer update counts. Group count includes skipped groups. The logs stay local.
- **Checkpoints**. Each run pulls the latest private checkpoint, including the pinned base revision, adapter, AdamW state, group counter, and failed examples for the next round. Keep the seed and groups per round unchanged when resuming. Local snapshots are saved every TRAIN_SAVE_STEPS groups and at round boundaries. On normal completion or graceful Ctrl+C the trainer uploads the final group. A forced shutdown or a failed network request can leave local changes. Retry upload before restarting.

```bash
.venv-train/bin/python -m ours upload
.venv-train/bin/python -m ours pull
```

During a run, upload queues a request for the next completed group. Otherwise it sends the latest local snapshot. All commits update the same four files under `latest/`. The training state includes selected synthetic operands, not full rollout logs. Only use repositories whose writers you trust.

To serve the trained adapter, set MODEL_PROVIDER=local and SERVE_CHECKPOINT=true. Start scripts/serve_local.sh on the GPU host. It pulls the latest snapshot before starting SGLang and registers the adapter as orbit. Restart the server and Orbit after changing the configuration. The default SERVE_CHECKPOINT=false serves the base model.

## Run with Docker Compose

1. Run `python3 scripts/init_env.py` to create a local `.env` file. Alternatively, copy `.env.example` to `.env` and set distinct random values for `APP_TOKEN` and `POSTGRES_PASSWORD`. If you already have a configuration, keep it and add any missing settings. Use at least 40 random URL-safe alphanumeric characters for the database password.
2. Run `docker compose up -d --build`.
3. Open http://127.0.0.1:3000 and enter the server's `APP_TOKEN`. Refreshing the page locks the workspace.

Compose runs PostgreSQL 16 on a private network and stores its data in the `pgdata` volume. Compose sets the internal database URL automatically. Changing the password in `.env` alone will not change the password in an existing database.

Stop the services with `docker compose down`. Adding `-v` deletes the database volume and its history.

### Restore from Docker Hub without a checkout

Start in a new empty directory. Replace the example image with the published tag. For private images, log in with `docker login` first.

```bash
export ORBIT_IMAGE=username/orbit:v0.1.0
docker pull "$ORBIT_IMAGE"
container=$(docker create "$ORBIT_IMAGE")
docker cp "$container:/app/deploy/." .
docker cp "$container:/app/config.sh" ./config.sh
docker rm "$container"
python3 scripts/init_env.py
printf '\nORBIT_IMAGE=%s\n' "$ORBIT_IMAGE" >> .env
```

Set your keys in `.env` and choose the provider in `config.sh`. Start the app and PostgreSQL with `docker compose up -d --no-build --wait`. Open http://127.0.0.1:3000 and use the new APP_TOKEN. The image contains the web UI and API. Credentials, PostgreSQL history, GPU runtime and model weights are separate. To keep existing history on another machine, back up and restore PostgreSQL separately. For local inference, follow the SGLang steps above.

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
- Choose **Live model** to generate an answer. For OpenAI, enter a key for one run or set `OPENAI_API_KEY` in `.env`. For the CLI, run `bash scripts/run.sh --live "Plan a product launch"`. CLI runs do not appear in web history.
- To test on RunPod, configure HTTP port 3000, `APP_TOKEN`, and `DATABASE_URL`. When running from source, start the server with `HOST=0.0.0.0 bash scripts/run.sh`. Use a trusted HTTPS proxy or an SSH tunnel and keep the token private.

## Import previous SQLite history

Stop Orbit and back up the original `runs.db` and destination database. For a local installation, set `DATABASE_URL` and run `python -m scripts.import_sqlite data/runs.db`. The importer reads the source without modifying it and skips existing IDs. Orbit marks unfinished runs as interrupted on the next startup.

For Docker, copy `runs.db` from the old volume into the project root. Keep the old volume until you have verified the imported history.

    docker compose stop orbit
    docker compose build orbit
    docker compose run --rm -v "$PWD/runs.db:/tmp/runs.db:ro" orbit python -m scripts.import_sqlite /tmp/runs.db
    docker compose up -d

## Publishing

GitHub Actions runs tests and checks the image on pushes to main or master and on pull requests. To publish, create an Orbit repository named `orbit` on Docker Hub and configure `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` as GitHub secrets. Pushing a version tag beginning with `v` publishes amd64 and arm64 images under that tag after verification.

## Operating limits

- Orbit is designed for one user, one server, and one process. Anyone with the token can read all records and cancel runs. The sidebar shows the latest 50 runs. Goals and results are stored in plain text.
- OpenAI mode sends the key and task data to the Chat Completions endpoint at `OPENAI_BASE_URL`. Verify the endpoint before use. Calls may incur charges. Local mode uses the configured SGLang endpoint. Inside Docker, localhost refers to the container itself.
- By default Orbit accepts three simultaneous runs. Each has a 600-second timeout. Restarting the server marks unfinished runs as interrupted. **Reuse goal** copies the goal into a new run that starts from the beginning. Token counts reflect reported usage and do not cap spending.
- Long task outputs may be truncated during synthesis. Model review does not independently verify facts. Workers can read enabled MCP sources. They cannot run shell commands.

## Source map

| File | Responsibility |
| --- | --- |
| agent_core/gateway.py | Model integration |
| agent_core/mcp_tools.py | Embedded MCP server, client and read-only tools |
| agent_core/tools.py | Tool validation and execution |
| agent_core/runtime.py | Agent execution loop |
| agent_core/team.py | LangGraph workflow and parallel task dispatch |
| agent_core/reviewer.py | Independent review node and response validation |
| agent_core/prompt.py | Agent instructions and format retry |
| agent_core/store.py | PostgreSQL storage |
| agent_core/api.py | Authentication and run management |
| frontend/main.tsx | Web interface |
