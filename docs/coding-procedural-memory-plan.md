# Coding procedural memory: plan

A memory of how work gets done **in a given project**: which commands build, test and lint it, which errors come
up and what fixed them, and which files a kind of change touches. Learned from finished `coding-agent` runs, kept
per project, and handed back to the coding agent as a short project brief at the start of a session plus a recall
tool for task recipes.

2026-12-02. Phases 1-4 are built, off by default; see [Phase 1 as built](#phase-1-as-built-2026-12-02) and
[Phases 2-4 as built](#phases-2-4-as-built-2026-12-02). Recipes stay off by default until the Phase 4 A/B says otherwise.

> The SWE-bench side described below (`run.py --memory`, `bench.sh --memory` and `--per-repo`) is not in the repo
> yet; it lands with the SWE-rebench harness changes. The backend endpoints it calls are.

## Why a separate system

The desktop/browser memory (`backend/procedural_memory/`, see [procedural-memory-plan.md](procedural-memory-plan.md))
answers "how did I do this step in this app". Coding needs a different shape:

| | Desktop / browser (`procedural_memory`) | Coding (`coding_memory`, this plan) |
|---|---|---|
| Scope key | App name (shared by every task in that app) | **Project** (repo root, git remote when there is one). Nothing crosses projects |
| What transfers | Menu paths, AX labels, AppleScript | Commands, env prefixes, file paths, error → fix pairs |
| Ground truth | Hard: needs a judge or post-condition probe | **Cheap and exact for much of it**: exit codes, test pass/fail, the user's Keep / Undo / Revert |
| Staleness | App version changes | Every commit. Facts must be checked against config file hashes and paths on disk |
| Delivery | Agent must call `recall_procedure` (local models often don't) | Project facts are **injected once** into the mapped-project block; recipes through a tool |
| Privacy risk | Typed text in fields | Secrets in commands and env, proprietary code in diffs |

Sharing the store or the compaction would couple two moving targets with different schemas. The two systems share
only generic pieces: the embedder (`procedural_memory/embed.py`), the transcript row loader and run splitter (lifted
into a neutral module, below), and the Wilson bound used for calibration.

### Relation to the existing `AGENTS.md` learnings

`MemoryExtractionMiddleware` already writes LLM-chosen "learnings" for `coding-agent` into its **global** `AGENTS.md`
every few turns. That is unscoped (a Django fact lands in every project's prompt), unverified, and unbounded. Coding
memory replaces it for project facts. When `coding_memory.enabled` is on, the extraction prompt for `coding-agent`
is limited to user preferences (style, workflow habits), and project facts go only to coding memory. Project
`AGENTS.md` / `CLAUDE.md` files remain the user's, read-only to Otto (the coding prompt already says so).

## What is stored

All rows carry `project_id`. A project is identified by the resolved repo root plus the normalised `origin` URL
when present, so a re-cloned repo keeps its memory and two checkouts of different repos never share it.

| Kind | Example | Comes from | Admitted when |
|---|---|---|---|
| `command` | test: `uv run pytest -q tests/` (cwd `.`) | `execute`, `terminal_run`, `run_tests`, `project_check` calls | Exit 0 and no "command not found" / "No such file" / `ModuleNotFoundError` in output (pipelines mask exit codes; seen in real transcripts). Category from the command (test, build, lint, typecheck, run, install, format) |
| `fix` | "`pytest` → `ModuleNotFoundError: backend`; works as `PYTHONPATH=. pytest`" | A command that failed with an **environment** error, then a near-identical command that succeeded in the same run | Both halves seen with exit codes. Deterministic, no LLM |
| `recipe` | "Add an API route: `backend/routes/*.py`, register in `server.py`, test in `tests/test_*_routes.py`; verify with `pytest tests/test_x.py`" | A run labelled success (below) | Trusted success label only |
| `lesson` | "After editing `schemas.py`, run `npm run typecheck` in `app/`: the TS types are generated" | One LLM call per labelled run, success or failure, at most 3, phrased as checks | Run labelled success or failure from a trusted source |

What is **not** stored: file contents, diffs, test output beyond a status line, environment variable values,
anything matching the existing secret redactor (`backend/output_redactor.py`). Recipes keep paths and symbol
names, not code: code goes stale within days, paths and conventions last.

Before an item is shown it is **checked against the files on disk**: its folder exists, an `npm run X` script is
still in `package.json`, a `make X` target is still in the Makefile, and every relative path it names exists. (Whole
file hashes were the first idea; they hid working commands after every version bump in `package.json`.)

## Labels

Exit codes give exact labels for commands. For whole runs (recipes, lessons), sources from most to least trusted:

| Source | Signal | Trust |
|---|---|---|
| `user` | Revert turn / Undo all on the run's changes → failure. Thumbs on the run → either. A `git_commit` the user asked for that includes the changed files → success | High; overrides the rest |
| `verified` | After the run's **last** edit, the project's test or typecheck command ran and passed, and the changed files are covered by what ran (test file touched, or the full suite) | Medium-high |
| `kept` | Next turn starts, or the session idles 30 min, with the run's changes still on disk and not reverted | Medium. Used only together with `verified`, never alone |
| `self_report` | The agent says it is done | Never admits |

Rules: a recipe needs `user` success, or `verified` + `kept`. A lesson can come from a `user` failure (a revert is
the clearest failure signal Otto gets). Infra errors (model errors, cancelled runs, sandbox refusals) are never
stored. Plan / Ask turns are skipped. Debug turns are stored like Agent turns.

## Delivery

**1. Project brief (injected, no tool call).** When a coding session maps a project, add at most ~250 tokens to the
existing mapped-project block:

```
Known in this project (learned from earlier runs, checked against current files):
- test: uv run pytest -q          (passed 6/6, last 2026-11-30)
- typecheck: cd app && npm run typecheck
- If pytest says ModuleNotFoundError: backend, run from the repo root.
```

Only `command` and `fix` items whose evidence still matches. Ranked by category then success count. This is the
cheapest, highest-value piece: the coding prompt's step 3 ("find the project's own test commands") is repeated on
every session today. It also avoids the desktop finding that models often don't call a memory tool.

**2. `recall_project_procedure(task, paths=None, id=None)` (tool).** Bound to `coding-agent` only. Hybrid score
inside the project: dense cosine on the recipe intent (0.6), BM25 on intent + paths (0.2), path overlap with
`paths` or files already read this session (0.2). k=1 recipe plus up to 2 lessons, 600-token cap, nothing below
the similarity floor. A second item or full detail only by `id`. One prompt line, added only when the tool is
bound: "For a change like one made before in this project, you may call `recall_project_procedure`; confirm every
path against the current tree."

## Staleness and lifecycle

- On brief build and on recall, check each item against the files (above). One that no longer fits is hidden, and
  shown again if it fits and works again. A recipe whose paths no longer exist is retired.
- A `command` that later fails with an **environment** error (not "tests failed": pytest exit 1 with failures is a
  working command) twice in a row is retired. Exit-code classification lives in one function with tests.
- Usage tracking as in the desktop store: times served, outcome of the runs that used it. Items whose use
  correlates with reverts get a negative prior, then retire.
- Removing a project from Allowed folders offers to delete its memory. Per-project cap (default 200 items),
  oldest unused first.

## Modules

New package `backend/coding_memory/`, each module one job, no imports from `procedural_memory` except `embed`:

| Module | Does | Est. lines |
|---|---|---|
| `project.py` | `project_id(host_path)`: repo root + normalised remote. Evidence file list and hashing | 60 |
| `trace.py` | Session rows → `CodingRun`: ordered `Command(cmd, cwd, exit, error_kind, category)` and `Edit(path)` events. `classify(cmd, output) -> error_kind` (ok, env_error, test_failure, usage_error, unknown) | 150 |
| `extract.py` | `CodingRun` → candidate `command`, `fix`, `recipe` items. Deterministic | 150 |
| `labels.py` | Label sources, `effective_label`, admission rules above | 60 |
| `store.py` | SQLite `coding_memory.db`: `projects`, `runs`, `items`, `evidence`, `labels`, `usage`, float32 vectors, FTS5 | 250 |
| `enrich.py` | Optional LLM: recipe intent + ≤3 lessons. Deterministic fallback | 100 |
| `retrieve.py` | `brief(project)`, `recall(project, task, paths)`, `render` with token caps | 150 |
| `service.py` | `save_session`, `label_run`, `refresh_evidence`, `status`. The only module the rest of Otto calls | 150 |
| `tool.py` | `build_tools(agent, session_id)`, `apply_prompt`, brief injection | 100 |

Shared, small refactor first: move `load_rows` and `split_runs` from `procedural_memory/compact.py` into
`backend/agent_trace.py`; `compact.py` re-exports them so nothing else changes.

Integration points (each a guarded call, like the existing procedural hooks, so a failure never breaks a run):

- `session_manager._maybe_save_procedures` → also `coding_memory.service.save_session` when the run used
  `coding-agent` (direct or delegated) and a project is mapped.
- Mapped-project block builder (`session_manager.py`, near `_INSTRUCTION_NAMES`) → `retrieve.brief`.
- `build_procedure_tools` call sites → `coding_memory.tool.build_tools`.
- `workspace_git.revert` and the Undo-all route → `label_run(..., "failure", "user")`.
- `git_commit` tool → success label when it includes the run's files.
- `backend/routes/coding_memory.py`: list / delete / exclude per project, label a run.
- `config.py`: new `CodingMemoryConfig` section (`enabled=False`, `inject_brief`, `serve_recipes`,
  `similarity_floor`, `max_brief_tokens`, `max_items_per_project`, `enrich_with_llm`). Separate from
  `procedural_memory` so each can be turned on alone.
- `swebench-coding-agent` stays in `_AGENTS_WITHOUT_MEMORY`; coding memory is off for it unless the benchmark
  sets `OTTO_CODING_MEMORY_SERVE_DB` (Phase 4).

## Phases

### Phase 0: offline check (½-1 day, script only)

`scripts/codemem/survey.py` over local sessions and SWE-bench trajectories (`scripts/swebench` outputs; repos
repeat across instances, so they are the larger pool: only 4 local sessions use `/links/` today).

- How many steps per run go to rediscovering test/build commands? How often does the first test command fail with
  an env error? This is the brief's upside.
- How often does the same project's command repeat across runs? Confirms facts transfer.
- Run `trace.classify` on every command; hand-check 50 for env-error vs test-failure precision.

*Gate:* if rediscovery costs under ~2 steps per run, ship the brief only and skip recipes.

### Phase 1: trace, store, project brief (2-3 days)

`agent_trace.py` refactor, `project.py`, `trace.py`, `extract.py` (commands and fixes only), `store.py`,
`retrieve.brief`, injection, config. Off by default. Tests in `tests/test_coding_memory.py`: fixture transcripts,
exit-code classification (including masked pipelines), secret redaction, file checks, project isolation
(two projects never see each other's items).

#### Phase 1 as built (2026-12-02)

| Module | Does |
| --- | --- |
| `backend/agent_trace.py` | `load_rows`, `split_runs(rows, session_id, agents=..., direct_agent=...)`, `Run`. Lifted from `procedural_memory/compact.py`, which now calls it with its own agent set |
| `coding_memory/project.py` | `identify(host_path)`: id from the normalised `origin` remote (credentials dropped), else the repo root; a sub-folder of a repo is its own project. `still_valid(root, cwd, command)` |
| `coding_memory/trace.py` | `execute`, `terminal_run`, `run_tests` calls → `Command`s: leading `cd` → cwd, pipes and redirects dropped, `&&` chains split (earlier parts credited only when the chain passed cleanly), category, exit code, outcome (`ok`, `test_failure`, `env_error`, `usage_error`, `failed`, `unknown`) |
| `coding_memory/extract.py` | `command` facts (working and could-not-run sightings) keyed by category + cwd + shape (`pytest -q <path> -k <expr>`); `fix` facts (env error, then a different command of the same category worked within 8 commands). Commands outside the project, over 200 chars, or with anything credential-like are not stored |
| `coding_memory/store.py` | `coding_memory.db`: `projects`, `items`, `sightings`. Counts come from sightings keyed by session + tool call, so saving a session again after each turn changes nothing. `hide` (sticks when seen again), `prune`, `forget_project` |
| `coding_memory/retrieve.py` | The brief: usable items (worked at least once, fewer than 2 could-not-run sightings since, still fit the files), up to 2 per category in different folders, up to 3 fixes, token cap |
| `coding_memory/service.py` | `save_session` (run end), `brief_for(host_path, agent)`. Only `coding-agent`, direct (Code tab) or delegated |

Hooks: `session_manager._maybe_save_coding_memory` after each run; `_mapped_project_prompt_block(..., agent=)` adds
the brief for `coding-agent`. Config: `coding_memory.enabled` (off), `inject_brief`, `max_brief_tokens` (250),
`max_items_per_project` (200). Tests: `tests/test_coding_memory.py`.

Also built: `backend/routes/coding_memory.py` (`GET /api/coding-memory/projects`, `GET .../projects/{id}` with
each item's `shown` flag and the brief as the agent sees it, `POST .../items/{id}/hide`, `DELETE .../projects/{id}`),
and, when coding memory is on, an extra "do not extract" line in `MemoryExtractionMiddleware` for `coding-agent`
so project commands stay out of its global `AGENTS.md`.

The UI on top of the route came in Phase 3, below.

#### Phase 0 result (2026-12-02)

`scripts/codemem/survey.py --swebench ../otto-swebench-runs/out/202610271735` (500 SWE-bench runs, 12 repos) plus
the local app sessions (3 coding-agent runs in a mapped folder, 2 projects: too few to read anything from).

| SWE-bench | |
| --- | --- |
| Runs that ran a test command that worked | 253 of 500 |
| Steps finding how to test before it (config reads + test commands that could not run) | mean 0.18, median 0; 9 runs ≥ 2 |
| First test command could not run | 82 of 319 (26%), mostly `python -m pytest` → `No module named pytest` in the Django / SymPy containers |
| Working test command already used by an earlier run of the same repo | 176 of 253 (70%) |
| Hand check of 60 test commands classified `env_error` | 59 right. The miss (a pytest SKIPPED line saying "Inkscape is not installed") led to dropping that pattern; the survey also showed `Failed to import test module` is a wrong test name, now `usage_error` |

Reading:

- **Facts transfer.** 70% of working test commands repeat within a repo, and a quarter of runs start with a test
  command that cannot run, which is exactly what a `fix` item answers.
- **Rediscovery is cheap on SWE-bench because the harness prompt already names the test command**, so SWE-bench
  understates what the brief saves in the app, where nothing names it. The ~2-step gate cannot be read from this
  data: the app sample is 3 runs. Re-run the survey once there are a few dozen Code sessions.
- **Recipes stay gated.** Nothing here measures whether recipes help; Phase 2 waits for app data or the Phase 4 A/B.
  For a SWE-bench A/B of the brief, the comparison is the first-test-could-not-run rate and steps, not the score.

### Phase 2: labels, recipes, recall tool (3-4 days)

`labels.py`, revert / commit / thumbs hooks, recipe extraction, `enrich.py`, `retrieve.recall`, `tool.py`.
Tests: admission rules, revert retires, k=1 and token caps, floor abstains.

### Phase 3: UI and lifecycle (2-3 days)

A **Project memory** section in Code (per project: brief preview, items with source and last success, delete,
"don't learn from this run"). Settings switch "Learn from coding runs", off by default. Usage-based retirement.
Update `docs/code.md` and `docs/settings.md`.

### Phase 4: measure (run time)

- **App:** steps and tokens to first green test, first-command env-error rate, revert rate, with memory on vs off.
- **SWE-bench**, budget-matched as the desktop plan learned: arms (1) off, (2) off with extra steps equal to the
  memory arm's overhead, (3) brief only, (4) brief + recall. Memory per repo built **only from instances created
  earlier** than the one being run (time split, no future fixes), never from the same instance, and never from gold
  patches. Frozen snapshot per run. Use the rebench `baseline.py` / `compare.py` on this branch for reporting.

*Gate:* turn recipes on by default only if arm 4 beats arm 2 beyond noise. The brief can ship on the app metrics
alone.

## Risks

- **Stale facts mislead.** Evidence hashes, path checks, retirement on env errors; the brief says "checked against
  current files".
- **Masked exit codes admit broken commands.** Output scan for not-found / import errors; Phase 0 hand check.
- **Secrets in commands.** Redactor on every stored string; env values never stored; tests for it.
- **Negative transfer from recipes.** k=1, floor, path overlap, "confirm every path" line, revert-based retirement.
- **Two memories saying different things** (`AGENTS.md` learnings vs coding memory). Narrow the extraction prompt
  for `coding-agent` when coding memory is on.

## Phases 2-4 as built (2026-12-02)

Built on request ahead of the Phase 0 gate, behind switches. `coding_memory.enabled` stays off by default; when it
is on, `serve_recipes` is on too, so only turn coding memory on where you want recipes tried.

**Runs and labels** (`labels.py`, `service.coding_runs`, `store.runs` / `run_labels`). One run per coding-agent turn,
keyed by the index of the user message that started it (the index the Code tab's checkpoints keep), or per delegated
`task` call. Labels: `benchmark` (snapshots only), `user` (thumbs, a whole-turn revert or Undo all = failure, a
successful `git_commit` in the run = success), `verified` (a test or typecheck passed after the last edit), `kept`
(a later turn started without undoing it). A recipe needs user/benchmark success, or verified + kept.

**Recipes and lessons** (`extract.recipe`, `enrich.py`). A recipe is the intent, the files changed in first-edit order
(paths only, max 8) and the checks that passed after the last edit. Lessons: up to 3 per run from one call to the
memory model, phrased as checks, from admitted runs and user failures. Without a model the intent is the task's
first sentence with values stripped and there are no lessons. Embedded with Otto's memory embedder.

**Recall** (`retrieve.recall`, `tool.py`). `recall_project_procedure(task, paths, id)` for `coding-agent` (and the
SWE-bench agent under a snapshot): dense 0.6 + BM25 0.2 + path overlap 0.2, times a usage prior; floor on the dense
score (0.45); one recipe and up to 2 lessons in 600 tokens. Recipes whose files are gone are skipped. Items used
3+ times with 2/3 of those sessions ending badly retire. The prompt line is added only when the tool is bound.

**Serving log** (`store.served`). Every brief and recall is logged per session, for `scripts/codemem/metrics.py`.

**UI** (Phase 3). Memory → **Coding**: switches, projects, each project's brief / commands / recipes / lessons
(remove any), runs with thumbs and **Don't learn**, **Forget project**. Code → inspector → **Memory**: the same view
for the open project and "Did the last change work?".

**Measurement** (Phase 4).

- `scripts/codemem/build_snapshot.py`: a read-only snapshot from SWE-bench trajectories, keyed by repository,
  stamped with each instance's `created_at`, labelled from the SWE-bench report. Gold patches are never read.
- Serving: `OTTO_CODING_MEMORY_SERVE_DB` (read-only), `OTTO_CODING_MEMORY_RECIPES=0` for brief-only,
  `OTTO_CODING_MEMORY_FLOOR`. `run.py --memory` posts each task's repository, time and id to
  `/api/coding-memory/benchmark/project` (refused outside a benchmark backend), so a task sees only earlier issues of
  its repository and never itself. It checks `GET /api/coding-memory/benchmark` first and stops if nothing is served.
- `bench.sh --memory DB [--memory-brief-only]` sets those variables on the benchmark backend and passes `--memory`
  to `run.py`; without it `bench.sh` clears them, so a memory-off run stays off.
- Live benchmark memory: `OTTO_CODING_MEMORY_MODE=live` (`bench.sh --memory live`). `run.py` points the store at
  `out/<run>/memory/coding.db` (`POST /benchmark/write-db`) and, when each task ends, calls `POST /benchmark/ingest`
  before recording it as done; a resumed run reattaches the file and catches up finished tasks missing from
  `GET /benchmark/ingested`. Labels are `verified` plus `kept` (the task ended without its change being undone), never
  the hidden tests; no LLM calls while saving.
- `scripts/codemem/metrics.py`: app sessions grouped by what was served (none / brief / recall / both).
- Arms and commands: `scripts/swebench/README.md` → "Coding memory arm".

Snapshot from the 2026-10 run (500 instances): 484 runs, 314 admitted (resolved), 161 failures, 12 repositories.
Its fixes are the useful kind: for Django, "`python -m pytest` could not run here: No module named pytest.
`./tests/runtests.py … --settings=test_sqlite` works"; the same for SymPy with `bin/test`. Building it found and
fixed: commands carrying another checkout's absolute path or a `/links/<name>/` path (now never stored), runners
that were not recognised (`runtests.py`, `bin/test`), test labels and option values in command shapes, and the root
being stripped from the middle of other paths.

Not run yet: the A/B itself (needs model time), and the app metrics with enough sessions to mean anything.


## Contrasts: what separated attempts that worked (2026-12-03)

Group-relative scoring, as in GRPO, applied to memory instead of weights. Attempts at the same task are compared with
each other, and what the passing ones did that the failing ones did not is served as context. Nothing is trained.
Shared by coding memory and desktop procedural memory: `backend/attempt_groups.py` holds the grouping, the scoring and
the tables; each memory keeps the tables in its own store and only says what an attempt looked like and how to word
it.

**Attempt** (one per coding run / desktop episode, written after every label change): outcome and weight from the
labels (benchmark and user 1.0, judge its confidence, verified 0.6; the agent's own report never counts), features,
steps in order, the raw prompt's key, the intent, and the intent's vector.

| Memory | Features |
|---|---|
| Coding | `file:` each file changed, `dir:` its top folder, `check:` each check that passed after the last edit (or `nocheck`), `error:` commands that could not run |
| Desktop | `app:` each app, `script:` / `ui:` per app (scripted or clicked), `verify:` an app read after the last change (or `noverify`) |

**Groups**, formed after a run, never while the user waits:

| Kind | Rule | Cost |
|---|---|---|
| `retry` | in one session, a failed turn and the later turns that go at it again (they share a file / app, or their intents are similar), up to the first that does not fail. Position says "try again" is the same task, so the text does not need to | rebuilt per session: a handful of rows |
| `task` | the same benchmark task id, scheduled task, or long prompt (6+ words, normalised) | one indexed lookup |
| `intent` | another session's attempt with intent cosine ≥ 0.9 **and** file / app overlap ≥ 0.5 | one pass over the scope's vectors: 4 ms at 200 attempts, 32 ms at 2,000, 172 ms at 10,000 |

**Contrast**, only for a group where some attempts worked and some did not: each feature's advantage (weighted share
among passing minus share among failing); `do` = advantage ≥ 0.5, `avoid` = ≤ −0.5, worded by the memory. So every
line names something the attempts did; no model writes steps. When no feature differs, the first step where the best
passing and failing attempts part (difflib) becomes one "why" line. It is titled with the first attempt's prompt that
names the task (a retry's own prompt is often "try again"). Strength = the weaker side's total weight; served only
from 0.6, and shown as weak evidence below 1.0.

**Serving**: one contrast, ahead of the recipe, inside the recall budget, from the same tool call (`recall_project_procedure`,
`recall_procedure`): the agent's own description of the step and the files / app it names are the query, not the
opening prompt. Never from the asking session, never from its own task (benchmark task id or the prompt's key),
never newer than a benchmark task's time, never retired (3+ uses, 2/3 ended badly), never hidden. The Coding memory
page lists them with a remove button.

**Honest limits**: in everyday use, mixed groups need a failure the user marked (revert, thumbs down) followed by a
retry that worked, or a task repeated; most sessions have neither, so contrasts will be rare and recipes and fixes
carry most of the value. Prompt similarity alone is a weak test of "same task" ("test for login" vs "test for logout"),
which is why intent groups also need file / app overlap. Coding `verified` is weak (a test passed, not the right
test): a contrast resting on it is marked weak. Not built yet: looking contrasts up by an error message mid-run, and a
desktop UI for them.

**Measured on real data (2026-12-03, `scripts/codemem/contrast_survey.py`, read-only on copies):** zero contrasts
from every source. Desktop store: 5 labelled runs, no two at the same task. App sessions: 69, of which 5 had a mapped
folder and 1 coding turn changed files (coding memory was off, so there were no revert labels; of 56 follow-up messages,
none complained about the previous change). MacArena live runs: 186 tasks, one attempt each, so no task groups; across
4,466 worked/failed pairs, one came near an intent group (cosine 0.90, two Reminders tasks) and every other pair
was a different task. Prompts that did repeat across app sessions were on agents that neither memory covers. To get signal: run benchmarks with
`--runs 2` or more, and turn coding memory on so reverts are recorded.
