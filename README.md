# safrOn1.0

**Resource-aware on-device intelligence through incremental hybrid retrieval and adaptive inference.**

safrOn1.0 is a research platform for document-grounded small language model applications. It indexes local documents, retrieves evidence, and runs a local model through llama.cpp. Its workspaces let reviewers compare index maintenance costs and inference policies, inspect the underlying trials, and trace chat answers back to source excerpts.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB)
![FastAPI 0.115.6](https://img.shields.io/badge/FastAPI-0.115.6-009688)
![llama-cpp-python 0.3.35](https://img.shields.io/badge/llama--cpp--python-0.3.35-4B5563)

[Research contributions](#research-contributions) · [Architecture](#architecture) · [Workspaces](#workspaces) · [Results](#experimental-results) · [Installation](#installation) · [Reproduction](#reproduce-the-experiments) · [Testing](#testing)

## Research motivation

Updating one document can make a full index rebuild repeat embedding work for hundreds of unchanged chunks. On a local device, that cost competes with interactive retrieval and inference. A second problem arises at inference time. Fixed context, retrieval, and output budgets can create unnecessary work when available memory, battery state, or thermal conditions change.

The prototype evaluates two interventions on these bottlenecks. Its current evidence covers controlled synthetic retrieval and real CPU inference under simulated resource profiles. Physical energy measurement, cross-device comparison, and large public-corpus evaluation remain research objectives.

## Research contributions

### Incremental hybrid indexing

1. The ingest pipeline parses text-bearing PDF, Markdown, and plain text, then splits text on word boundaries. Uploads default to 300-word chunks with 50-word overlap. Controlled experiments use 96-word chunks with zero overlap.
2. The index normalizes chunk text and computes a SHA-256 content fingerprint. Document updates compare the old and new chunk identities and preserve source references for retained content.
3. The index reuses a stored vector only when its content hash and compatibility fingerprint match. The fingerprint covers the embedding model file hash, normalization, vector format, runtime version, embedding context, and chunking configuration. Missing compatible vectors are computed when the embedding model is available.
4. SQLite commits document relationships, lexical postings, and vectors together. Shared content stays indexed while other documents reference it. Write-ahead logging lets readers continue using the last committed state during an update.
5. Keyword retrieval uses BM25. Dense retrieval ranks compatible vectors by exact cosine similarity. Hybrid mode combines the two ranked lists using Reciprocal Rank Fusion with a default constant of 60. Both retrieval branches read the same committed snapshot.

A full rebuild starts with an empty database and computes embeddings for the final corpus. Incremental maintenance starts with the previous indexed snapshot and updates it to the same final corpus. The experiment compares measured work and checks whether each labelled query returns the same ordered hybrid chunk IDs and scores in both databases.

### Adaptive resource routing

The router selects the most restrictive tier indicated by known battery, thermal, and available-memory readings. The tier caps retrieval depth and output tokens. Its logical context budget also constrains the prompt and reserved output space within the model's physical context.

| Tier | Logical context limit | Retrieval top-k cap | Output token cap |
| --- | ---: | ---: | ---: |
| Green | 4,096 | 8 | 384 |
| Balanced | 3,072 | 6 | 256 |
| Constrained | 2,048 | 4 | 192 |
| Critical | 1,024 | 2 | 96 |

| Signal | Default policy |
| --- | --- |
| Available RAM | Below 1,500 MiB selects at least Balanced, below 800 MiB selects at least Constrained, and below 450 MiB selects Critical. |
| Battery | Below 15% selects at least Constrained and below 8% selects Critical, including while charging. |
| Thermal state | Warm, hot, and critical map to Balanced, Constrained, and Critical. When temperature readings are available, the thresholds start at 65, 80, and 92 °C. |

The router tightens immediately and relaxes one tier after three consecutive safe samples taken at least 10 seconds apart. Recovery applies a 200 MiB memory margin and a 5 percentage point battery margin. Live available memory below 256 MiB or a critical live thermal state can pause generation. The fixed Green benchmark also refuses to run below 800 MiB of live available RAM or with a hot live thermal reading.

Prompt construction measures tokens with the loaded model's tokenizer and chat template. It can drop old turns and lower-ranked excerpts to fit the budget. During generation, live telemetry can reduce the output limit or stop decoding at a token boundary. Each tier uses the same loaded model and physical context allocation.

Live telemetry uses psutil and, where available, Linux container memory limits. The container reports memory and CPU observations from its runtime and leaves battery and thermal readings unavailable. In benchmark mode, a simulated input selects the adaptive tier while both fixed and adaptive configurations execute on the CPU under live safety checks.

## Architecture

### System overview

~~~mermaid
flowchart LR
    UI["Browser workspaces"] <-->|"HTTP and local assets"| API["FastAPI"]
    API --> IDX["Ingestion and retrieval"]
    API --> POL["Resource router"]
    API --> EXP["Benchmark engine"]
    EXP --> IDX
    EXP --> POL
    API --> LM["llama.cpp chat runtime"]
    IDX --> EMB["llama.cpp embedding runtime"]
    IDX <--> DB["SQLite corpus and indexes"]
    EXP --> DB
~~~

### Document update and retrieval

~~~mermaid
flowchart LR
    DOC["PDF, Markdown, or text"] --> HASH["Parse, chunk, normalize, and hash"]
    HASH --> DIFF{"Compatible vector stored?"}
    DIFF -->|"Yes"| REUSE["Reuse vector"]
    DIFF -->|"No, embedding model available"| EMBED["Compute vector"]
    DIFF -->|"No embedding model"| LEX["Retain lexical retrieval"]
    REUSE --> COMMIT["Commit source references, postings, and vectors"]
    EMBED --> COMMIT
    LEX --> COMMIT
    COMMIT --> SNAP["Committed SQLite snapshot"]
    SNAP --> BM["BM25 ranking"]
    SNAP --> VEC["Dense cosine ranking"]
    BM --> FUSE["Reciprocal Rank Fusion"]
    VEC --> FUSE
~~~

### Resource-aware inference

~~~mermaid
flowchart LR
    REQ["Question and chat context"] --> ROUTE["Select tier and budgets"]
    SENSE["Live telemetry or benchmark profile"] --> ROUTE
    ROUTE --> RET["Retrieve up to top-k chunks"]
    RET --> PROMPT["Construct token-budgeted prompt"]
    PROMPT --> GEN["Generate with the local model"]
    LIVE["Live safety checks"] --> GEN
    GEN --> OUT["Answer, source excerpts, routing, and timings"]
~~~

## Workspaces

| Workspace | Use it to |
| --- | --- |
| **Research Overview** | Review the two bottlenecks, measured evidence, and current runtime status. Start the guided research demo. |
| **Incremental Indexing Lab** | Upload PDF, Markdown, or text, inspect indexed chunks, and replace, rename, or delete documents. Edit text where the source is available. Run an isolated comparison and inspect changed hashes, reused embeddings, timings, and ranking agreement. |
| **Adaptive Resource Routing Lab** | Inspect live telemetry, preview a policy, and compare fixed and adaptive inference. Choose healthy, low battery, severe thermal, low available memory, or critical conditions, or enter custom observations and a question. |
| **Research Benchmarks** | Run indexing and inference sweeps or custom trials. Set corpus size, change fraction, mutation type, repetitions, seed, warm-up pairs, or inference ablations as applicable. Inspect records and download `safrOn1.0-experiments.json` or `safrOn1.0-experiments.csv`. |
| **AI Chat** | Ask document-grounded questions in hybrid, BM25, or dense mode, or turn retrieval off. Open **Inference Details** for the route, token counts, timing, source excerpts, and PDF page references where available. |
| **System Diagnostics** | Verify the two loaded model identities, context and thread settings, index and vector counts, and the source of telemetry readings. |

## Experimental results

The December 6, 2026 runs summarized here used Docker Desktop with WSL 2 on an Intel Core i5-13450HX. Both llama.cpp runtimes used four threads. The chat model used a 4,096-token physical context. The tables summarize the later controlled runs, separately from an earlier pilot.

### Incremental index maintenance

The modification-only experiment used a synthetic field-survey corpus of 100 chunks, six labelled queries, seed 42, and 10 paired trials per change fraction. Edited chunk positions were selected using the base seed plus the zero-based trial index. The embedding model was warm. The two operations alternated order across trials, and timing included parsing, diffing, embedding, index writes, and commit. Initial corpus creation preceded the timed update.

| Chunks modified | Median full rebuild | Median incremental update | Median paired speedup | Embeddings computed, full → incremental | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1% | 1,518.5 ms | 30.6 ms | 49.39× | 100 → 1 | 99% |
| 5% | 1,779.4 ms | 111.9 ms | 16.55× | 100 → 5 | 95% |
| 20% | 1,496.3 ms | 331.3 ms | 4.53× | 100 → 20 | 80% |

Each speedup is the median of the individual full-to-incremental time ratios. Dividing the two latency medians can yield a different result. Every one of the **30 paired trials** returned equivalent hybrid rankings and scores for all six queries.

| Retrieval mode | Recall@10 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: |
| BM25 | 1.000 | 1.000 | 1.000 |
| Dense cosine | 1.000 | 1.000 | 1.000 |
| Hybrid RRF | 1.000 | 1.000 | 1.000 |

The modes tied on this small labelled corpus. The result supports equivalence across the tested index updates and leaves relative retrieval quality on harder datasets open.

### Adaptive inference

Each simulated profile used five measured fixed/adaptive pairs after one warm-up pair, seed 42, and one reference question on a 20-chunk synthetic corpus. The fixed configuration used the Green tier. Both configurations used greedy decoding, the same no-thinking template, alternating execution order, and a reset KV prefix for each run.

| Simulated profile | Adaptive tier | Median fixed wall time | Median adaptive wall time | Median latency change | Prompt tokens, fixed → adaptive |
| --- | --- | ---: | ---: | ---: | ---: |
| Healthy | Green | 7.85 s | 8.18 s | +4.2% | 1,259 → 1,259 |
| Low battery | Constrained | 7.53 s | 4.56 s | −39.5% | 1,259 → 759 |
| Severe thermal | Constrained | 11.72 s | 6.09 s | −48.0% | 1,259 → 759 |
| Low available memory | Constrained | 11.47 s | 6.42 s | −44.0% | 1,259 → 759 |
| Critical | Critical | 8.17 s | 3.20 s | −60.9% | 1,259 → 510 |

The percentage change uses the fixed median as the denominator. Both configurations matched the reference answer in all five trials per profile. That is an exact-match check on one question. The healthy profile used identical budgets and still differed in timing, which illustrates run variability. The CPU measurements quantify this workload under simulated policy inputs. Physical energy use and general peak-memory reduction remain unverified.

## Implementation and model files

| Layer | Implementation |
| --- | --- |
| Interface | HTML, CSS, and JavaScript served locally by FastAPI |
| API | Python 3.11, FastAPI 0.115.6, Uvicorn 0.34.0, Pydantic 2.10.4 |
| Local inference | llama-cpp-python 0.3.35, GGUF, CPU by default |
| Ingestion, retrieval, and telemetry | pypdf 5.1.0, SQLite, NumPy 1.26.4, psutil 6.1.1 |

| Local filename | Identity read from GGUF metadata | Quantization | Runtime configuration |
| --- | --- | --- | --- |
| `models/model.gguf` | Qwen3 1.7B (`qwen3`) | Q4_K_M | 4,096-token physical context by default. GGUF training context 40,960. |
| `models/embedding-model.gguf` | all-MiniLM-L6-v2 (`bert`) | Q4_K_M | 384-dimensional mean-pooled vectors, with a 512-token embedding context. |

The metadata reports GGUF file type 15 for both files. By default, each runtime uses up to four CPU threads, depending on the reported CPU count. The tested binaries total about 1.30 GB and are excluded from Git. Their SHA-256 values match revision-pinned Hugging Face GGUF artifacts. Alternate builds may change retrieval and generation results. [Model sources, licenses, and checksums](models/README.md)

## Installation

### Prerequisites

- Git and a current Docker installation with the Compose plugin.
- On Windows, use Docker Desktop with the WSL 2 backend for Linux containers. Docker specifies WSL 2.1.5 or later for this backend. Enable hardware virtualization and check the supported OS and hardware requirements. [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/) · [WSL 2 backend setup](https://docs.docker.com/desktop/features/wsl/)
- Local disk space for the image build, the two GGUF files, and runtime data. The first build downloads dependencies and compiles a native wheel. Chat, indexing, and inference run locally once the image and models are available.

Clone the eventual public repository using its published clone URL when available, then open the cloned directory. Place the two GGUF files in `models/` before starting.

~~~sh
docker version
docker compose version
docker compose config --quiet
docker compose up --build -d --wait
docker compose ps
~~~

Open the [application](http://localhost:8000), [health endpoint](http://localhost:8000/health), or [OpenAPI explorer](http://localhost:8000/docs). To confirm inference readiness, check that the health response reports `model_loaded: true` and review both model statuses in System Diagnostics.

### Daily operations

| Operation | Command |
| --- | --- |
| Start the existing build | `docker compose up -d --wait` |
| View status | `docker compose ps` |
| Inspect logs | `docker compose logs --tail=100` |
| Stop services | `docker compose stop` |
| Restart the current container | `docker compose restart safron` |
| Rebuild after source changes | `docker compose up --build -d --wait` |

Compose uses project and service `safron` and builds image `safron:1.0`. It binds `./models` at `/app/models` and `./data` at `/app/data`. The local `data/safron/manifest.db` stores indexed documents, lexical postings, vectors, and benchmark history across restarts and image rebuilds. Chat sessions last for the lifetime of the server process. A fresh clone starts with an empty corpus and experiment history. The application has no built-in authentication. Use it on a trusted machine and restrict access to the published port before indexing private documents.

### Configuration

Copy the [environment template](.env.example) to `.env` to configure Compose overrides. The service loads that optional file into the container. Useful overrides include `SAFRON_MODEL_FILENAME`, `SAFRON_EMBEDDING_MODEL_FILENAME`, `SAFRON_N_CTX`, `SAFRON_N_THREADS`, and `SAFRON_EMBEDDING_N_THREADS`. `SAFRON_PORT` controls the container listener and health check. `SAFRON_PUBLISHED_PORT` controls the host port. Both default to 8000. The runtime accepts legacy `LUMINIX_` keys as fallbacks when the corresponding `SAFRON_` key is absent. [Settings and defaults](app/core/config.py)

## Reproduce the experiments

1. Open **Research Overview** and select **Start Research Demo**. In **Incremental Indexing Lab**, upload a PDF with selectable text, Markdown, or a plain-text document. Uploading builds the index. Inspect a chunk and its source, then edit or replace an available document and review the operation history.
2. Run the indexing demo to compare incremental maintenance and a full rebuild on the isolated synthetic corpus. Inspect changed hashes, reused and computed embeddings, elapsed time, and ranking agreement.
3. In **Adaptive Resource Routing Lab**, select a simulated profile, preview the tier, and run the fixed/adaptive comparison. Review actual prompt tokens, time to first token, end-to-end time, and answers.
4. In **Research Benchmarks**, run a sweep or set custom parameters. Inspect the recorded trials and export the JSON and CSV. In **AI Chat**, select an indexed document, ask a grounded question, and open **Inference Details** to inspect citations. Check **System Diagnostics** for runtime and index provenance.

The CLI runs the modification-only indexing sweep for 100 chunks at 1%, 5%, and 20%. The built-in inference sweep covers healthy, low battery, severe thermal, and low available memory. Use the custom benchmark form for the critical condition and select five repetitions, one warm-up pair, seed 42, and the full policy.

~~~sh
docker compose exec -T safron python -m app.run_research --help
docker compose exec -T safron python -m app.run_research --track index --repetitions 10 --seed 42
docker compose exec -T safron python -m app.run_research --track inference --repetitions 5 --warmup 1 --seed 42
~~~

The CLI accepts `--track all`, `--include-mixed` for an additional mixed update case, and `--output` to choose a path. By default it writes `data/safrOn1.0-experiments.json` on the host. Each export includes up to 20 recent successful experiment records from the API. The synthetic corpus and labels are generated by the [benchmark implementation](app/research.py). The original private runtime database and exports are outside the release.

## Testing

The [recorded test report](app/static/test-results.json) documents **91 collected, 91 passed, 0 failed, and 0 skipped** in 4.77 seconds on December 7, 2026. The local regression used a disposable container based on the deployed image with isolated storage and pinned dependencies.

For a local run, use a Python 3.11 environment with a C/C++ toolchain and CMake available for native dependencies. The commands below use a POSIX shell, such as WSL on Windows.

~~~sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt pytest==8.3.4 httpx==0.28.1
python -m pytest -q
~~~

Tests use isolated fixtures and injected providers where applicable. The GitHub workflow installs the pinned application requirements with bounded native build parallelism and checks the `llama_cpp` import before running pytest. The local regression passed. Hosted GitHub Actions has yet to run for this release.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Docker commands fail to reach the daemon | Start Docker Desktop, wait for the Linux engine, and run `docker version`. |
| Model missing or initialization fails | Check the filenames, bind mount, available memory, and `docker compose logs --tail=100`. Confirm the files are valid, compatible GGUF models. |
| Port 8000 is already in use | Stop the conflicting service or set `SAFRON_PUBLISHED_PORT` in `.env` and use that port in the browser. |
| Native wheel build reports a compiler error or Docker RPC EOF | Check the Docker daemon, then run `docker compose --progress plain build` for diagnostic output. For constrained build memory, try `docker compose build --build-arg LLAMA_BUILD_JOBS=1`. |
| SQLite or ingestion reports a permissions error | Check that the host `data/` directory is writable by the container and that the configured storage path resolves inside the bind mount. |
| Inference slows or refuses a request under memory pressure | Inspect available memory in the routing lab and logs. Free memory or reduce context and workload settings where appropriate. Recheck the Windows WSL or container memory limit if applicable. |

## Repository structure

~~~text
app/
  api/                 HTTP endpoints
  core/                Settings and resource telemetry
  inference/           Model runtimes and adaptive routing
  ingestion/           Parsing, chunking, and indexing
  models/              API schemas
  retrieval/           BM25, dense search, and rank fusion
  sessions/            Chat session state
  static/              Workspaces and recorded test evidence
  storage/             SQLite manifest and indexes
  research.py          Synthetic workload and experiment engine
  run_research.py      Benchmark CLI
tests/
.github/workflows/
models/README.md
data/.gitkeep
.env.example
.dockerignore
.gitignore
Dockerfile
docker-compose.yml
requirements.txt
Makefile
README.md
LICENSE
~~~

## Research limitations

- Retrieval uses six labelled questions on an authored synthetic corpus. It does not establish accuracy at large scale or on public question-answering datasets.
- Inference quality was checked on one reference question. Broader response quality, latency variance across machines, and behavior on other GGUF builds need further evaluation.
- Battery, thermal, and memory benchmark states are simulated. CPU inference and latency are measured. Physical energy and a general reduction in peak memory are unverified.
- Dense search scans compatible vectors, and document-grounded chat uses retrieved excerpts. Scanned PDFs need upstream OCR.
- The results describe a working prototype on one host. Publication-level claims require a broader evaluation across workloads, configurations, and devices.

## License

This project is distributed under the MIT License. See the [LICENSE](LICENSE) file for details.
