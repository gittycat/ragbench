# Code review, 2026-12-31

Scope: clarity, accuracy and simplicity of the whole repo at `7f86b68`. The tables
list what is still open; fixed items are below.

**C** = confirmed by running it or by reading the code involved a second time.
**R** = found by one reading of the code, not checked again. Verify before fixing.

Checks run before any change: rag_server unit tests 214 passed, 2 skipped, 1 xfailed; evals unit tests
471 passed, 20 skipped; all compose overlays parse; `svelte-check` reports 4 errors and
3 warnings. Docker was not running, so nothing was tested against a live stack.

## Done on 2026-12-31

- GPU start and stop recipes (`llm-up`, `llm-down`) and the vLLM boot script. Checked
  against a stub `aws`, never against a real account.
- Upload limit: `BODY_SIZE_LIMIT` is set in the base compose file.
- Stream parser no longer loses events split across network reads.
- `chunking:` and `chat_memory:` in `config.yml` take effect. The settings API refuses an
  overlap that is not smaller than the chunk size.
- Chunk text is sent to the LLM once. With PII masking on, the second copy was unmasked.
- `/query/with-context` masks PII, and masked nodes keep their id.
- The judge data-policy gate covers `judge:` blocks in `--config` files, and `--tier` can
  no longer be used to get round it.
- The rag-server image installs from `uv.lock`. Unpinned versions had broken PDF ingestion.
- Chat returns and numbers every retrieved passage, so `[2]` in an answer is source 2.
- `gpt5-mini` is no longer offered. OpenAI has retired `gpt-5-mini`.
- Claude Sonnet 5 and Opus 5 load as eval judges: newer Anthropic client, and a reply limit of
  16,000 tokens in place of the default 512. Checked offline, never with a paid call.
- Claude chat models get the same 16,000-token limit. Checked offline only.
- Claude Sonnet 5 is priced at the published $2/$10. Costs saved by older eval runs keep the old rate.
- All published ports, Postgres included, listen on `127.0.0.1` only. Only the AWS overlay
  still publishes the web app, for its load balancer.
- Uploaded files are stored under their base name. Folder uploads can now be downloaded too.
- `just test-integration` could never pass: it looked for TEI on `localhost:8080`. The 22 tests that
  make no paid call now pass. The ones that ask the LLM, and the slow ones, have not been run.
- Dead code removed (section 2).

## 1. Bugs

### Deployment

| | Where | Problem | Fix |
|---|---|---|---|
| R | `justfile` `embed-*` | They select the stack by the suffixed name; CDK matches the bare construct id, so only `demo` can work. | Use the bare id, as `aws-up` does |
| C | `justfile:486` | `embed-up` writes a bare IP as `base_url`; it needs `http://IP:8080`. | Add scheme and port |
| R | `justfile` `embed-up` | It edits the laptop's `config.yml`, but only the demo instance can reach that GPU. | Rewrite the instance's config |
| R | `justfile` `embed-up` | Endpoint parameters in SSM survive teardown, so a second run reads the old IP. | Delete them on `-down` |
| R | `docker-compose.server.yml` | `ORIGIN` stays `http://localhost:8000`, so uploads through Caddy should fail the CSRF check. | Set it from `SERVER_DOMAIN` |
| R | server and AWS overlays | evals sends no bearer token, so its calls to rag-server should get 401. | Mount and send the token |
| R | `docker-compose.cloud.yml` | Points at unqualified image names that nothing publishes, so `just deploy cloud` fails. | Delete the overlay |
| R | `infra/lib/bundle.ts:12-22` | Omits `services/evals/evals/data`, so the golden dataset is missing on AWS. | Add it |
| C | `justfile` `release` | Tags before the version-bump commit. | Tag after |
| R | `justfile` `clean` | `fd` skips gitignored files, so nothing is deleted. | Add `-I`, exclude `.venv` |
| R | `justfile` `llm-price` | Prints unquoted JSON; pasting it strips the quotes. | `shlex.quote` |
| R | `justfile` `up` | On a new volume, `db-reconcile` can run while Postgres is still initialising: `pg_isready` over the socket succeeds against the temporary init server. | Check over TCP (`-h localhost`) |

### Security and privacy

| | Where | Problem | Fix |
|---|---|---|---|
| R | `services/webapp/src/hooks.server.ts` | The webapp adds the bearer token itself and Caddy has no login, so in the server tier anyone reaching port 443 has full access. | Authenticate at Caddy |

### RAG server (`services/rag_server/`)

| | Where | Problem | Fix |
|---|---|---|---|
| C | `pipelines/ingestion.py:589,958` | Contextual retrieval tells the LLM the temp filename (`tmpXXXX.pdf`), not the real one. | Pass `filename` |
| C | `pipelines/inference.py` (`_prepare_pii_masking`) | With PII masking on, retrieval searches for tokens like `[[[PERSON_0]]]`. | Unmask before retrieval |
| R | `infrastructure/tasks/worker.py:100` | A permanently failed ingestion leaves its row, whose unique hash blocks uploading the file again. | Delete it on final failure |
| C | `infrastructure/database/jobs.py:104` | Tasks that exhaust retries when stuck don't count as completed, so the batch never finishes. | Use `fail_task` |
| R | `api/routes/api_keys.py:98` | A key set in the UI is stored, but the cached config and LLM client keep the old one. | Reset both |
| C | `tests/integration/test_async_upload.py` | Four tests never delete the documents they upload, so each run leaves files in the real corpus. | Use `document_cleanup` |
| R | `new_query_health_scope` | Only tests call it, so stage traces never report `degraded`. | Open it around retrieval |

### Evals (`services/evals/`)

| | Where | Problem | Fix |
|---|---|---|---|
| C | `evals/runner.py:629,1148` | Reads `eval.citation_scope` from `/models/info`, which doesn't return it. Every run wrongly warns that the scope is `retrieved`. | Return it from the server |
| C | `evals/runner.py:701` | The cancel check runs before waiting on the semaphore, so queued questions still run and still cost money. | Check inside |
| R | `api/job_manager.py:265` | Cancel frees the slot at once, so a new job can overlap the old one. | Hold it until the thread exits |
| R | `evals/attribution.py:88,113` | Compares gold chunk ids with server ids in a different format, so answerable questions are reported as `retrieval_miss`. | Reuse the hash matching in `metrics/retrieval.py` |
| C | `evals/cli.py:303,858` | `contextual-ab` defaults to `golden` in the end-to-end tier, which `golden` doesn't support. | Change the default |
| C | `evals/metrics/generation.py:~160` | `answer_correctness` is 0.0 when there is no reference answer, which penalises correct abstentions. | Return `None` |
| R | `evals/runner.py:1374` | Three overlapping abstention metrics are averaged into `accuracy`, so abstention counts twice. | Keep one |
| C | `evals/claims.py:78,148` | "It launched in 2021. It closed." is read as one claim, and "(1998)" as a citation. | Fix both patterns |
| C | `evals/runner.py:1263` | P50 of two values returns the larger; P95 of 20 returns the maximum. | `statistics.median`, nearest rank |
| R | `evals/cli.py:374` | With `--config`, `--samples` and `--datasets` are ignored. | Apply flags only when given |
| R | `evals/cache.py:105` | The query cache key omits `rrf_k`, `top_n` and chunking. | Hash the whole retrieval config |
| R | `evals/config.py:296` | `--no-judge` runs are still refused by the judge gate. | Skip it when disabled |
| R | `evals/config.py:53`, `runner.py:470` | Evidence metrics only work with `golden`, which never runs in a tier that computes them. `suggestions.md` §2.3 says Done. | Allow `golden` end to end |
| R | `evals/datasets/ragbench.py:145` | `--samples 5` gives 4 questions, `10` gives 8. | Spread the remainder |

### Web app (`services/webapp/src/`)

| | Where | Problem | Fix |
|---|---|---|---|
| C | `routes/chat/+page.svelte:211` | Temporary chats never send a session id, so follow-up questions have no history. | Keep the returned id |
| R | `routes/chat/+page.svelte` | Switching chats mid-answer doesn't abort, so the answer lands in the wrong chat. | Abort on change |
| C | `lib/utils/export.ts:59` | CSV export crashes on a null metric. | `!= null` |
| R | `routes/upload/+page.svelte:268,303` | Real ingestion errors are never shown, and one failed poll stops progress updates. | Read `tasks[id].error`; retry |
| R | `lib/utils/diff.ts:24` | Runs that differ only in chunking or prompts show as "Identical". | Compare those fields |
| R | `analytics/ConfigContext.svelte:48` | Shows current settings in place of missing run settings. | Show "not recorded" |
| R | `app.css:25`, `ChatSidebar.svelte:519` | Uses `--bc` and `--p`, which DaisyUI 5 removed. | `--color-base-content`, `--color-primary` |
| R | `ChatSidebar.svelte:98` | Deleting a chat has no confirmation. | Add one |
| R | `routes/analytics/+page.svelte:205` | The "last updated" time never changes. | Store the load time |
| C | `routes/chat/+page.svelte:137` | One of the three remaining `svelte-check` errors. | Fix the type |

## 2. Dead code

Removed. Kept on purpose:

- `_print_full_banner` (evals): the justfile's full config recipe calls it. The first
  version of this review was wrong to list it.
- `METRIC_GROUPS` and `requires_gold` (evals): only tests read them, but the eval plan
  docs require every metric to declare them.
- `new_query_health_scope` (rag_server): only tests call it, which is a bug (section 1).
- `total_stage_duration_ms` (rag_server): only tests use it, to check the stage timings.
- `onRefresh` in `ExperimentsTab.svelte`: passed in but never called. Probably a missing
  refresh, not dead code.

## 3. Simplification

In order of payoff:

1. **Split `inference.py`** into memory, PII, tracing and query modules, now that the
   synchronous path is gone.
2. **Stop maintaining two `models_config.py` files.** About 58% of the evals copy matches
   the server's. Trim evals to the parts it reads (about 250 lines less).
3. **Split `evals/runner.py` (1,609)** into client, ingestion, scoring and serialisation.
   `dataclasses.asdict` replaces much of the hand-written serialisation.
4. **Move the AWS recipes out of the `justfile`** into scripts sharing one helper for
   environment and stack names. Four of the bugs above come from that inline shell.
5. **Share the row-to-node and health code** between the two retrievers (~100 lines). The
   duplicated prompt text then has a single fix.
6. **Replace manager classes with functions:** `ModelsConfigManager`, and the server's
   `LLMClientManager`.
7. **Webapp:** convert `routes/settings` to runes, merge the two upload handlers, render
   the sidebar lists from one snippet.

## 4. Comments

Many comments tell the history of the code ("used to", "Track D #4", "the old code",
"Phase 4 shipped only half") instead of what it does now. The worst files are
`inference.py`, `runner.py`, both retrievers, `docker-compose.yml` and the `justfile`.
Keep the constraint, drop the story; git has it.

Comments that are wrong:

- `config.yml:3`: API keys are not in `secrets/.env`. Each is its own file in `secrets/`. (C)
- `docker-compose.ci.yml:45` cites `docs/FORGEJO_CI_SETUP.md`, which doesn't exist. (R)
- `models_config.py:808` claims to preserve comments but erases the one on the edited line. (R)
- `infra/README.md:105` says three stacks; there are five. (C)

## 5. Documentation

R unless marked. The most misleading first:

- `just init MODEL=x` (guide 02, 03, 07, 10) passes the text `MODEL=x`. Use `just init x`.
- Guide 05, 06 and 07 use the `golden` dataset, which the shipped data policy refuses.
  Guide 08 and `config.yml` say so (C); the tutorial chapters should too.
- Guide 02 says `ANTHROPIC_API_KEY` is only needed for Anthropic models. Compose mounts
  the file regardless, so it should at least exist.
- `configuration-reference.md` and `retrieval.md` call `top_n` and `abstention_phrases`
  dead config. Both are used.
- `database.md` says eval runs are not in Postgres. They are.
- `eval-service-api.md` documents a 409 and no queue. The API queues, and returns 429 when full.
- Guide 04 and 06 say `citation_scope` defaults to `retrieved`. It ships as `explicit` (C).
- `OVERVIEW.md` lists Google, DeepSeek and Moonshot, which are not supported (C).

To consolidate:

- Delete `OVERVIEW.md`. It repeats the guide and `architecture.md`, and reads like a brochure.
- Archive the three finished `eval-pipeline-*.md` plans and `private-model-slate-plan.md`.
- Move the two open items in `TODO.md` to `suggestions.md` and delete the file.
- Cut each Done entry in `suggestions.md` to one line.

## 6. Not covered

Test files were searched, not reviewed. Lockfiles, `docs/archives/` and `secrets/` were
not read. `ROADMAP.md`, `AWS.md` and about half of `docs/internal/` were only skimmed.
