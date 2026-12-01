# Opponent Tendencies Analyst

**Evidence-backed NFL opponent scouting.** Pick an opponent and the weeks you want to study, and
the app builds one scouting report from three sources:

- **Play-by-play statistics:** run/pass mix, yards per play and third-down conversion, split by
  down, distance, field position and week.
- **Beat-reporter coverage:** what local writers and film breakdowns say the team is doing.
- **Coach quotes:** what the coaches said about their plans, quoted word for word.

The report says where the sources agree, where they conflict, and what's missing. Every claim
cites the evidence behind it. It describes what an opponent does; it doesn't predict games or
recommend a game plan.

### How it stays trustworthy

- **Python does the math.** All statistics are computed in plain, deterministic Python. The
  language model (VT ARC) only reads those results and the retrieved articles, then writes up what
  they show.
- **Every claim must cite evidence.** The model may cite only evidence IDs that Python built.
  Unknown citations are dropped.
- **Claims are fact-checked.** A separate verification step checks each claim against its sources.
  Unsupported claims are removed, and partly supported ones are flagged for review.
- **Quotes are exact.** A coach quote must appear character-for-character in a stored article.
- **Small samples are labeled.** Splits with too few plays are flagged, and missing data is never
  filled in.

---

## Quick start

You need Python 3.12 or newer, network access for the first data download, and a VT ARC API key to
generate reports.

### 1. Install

```bash
git clone <repo-url> opponent_tendencies
cd opponent_tendencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Add your credentials

```bash
cp .env.example .env
```

Then fill in `.env`:

| Variable | Required | What it is |
| --- | --- | --- |
| `VT_ARC_BASE_URL` | yes | The VT ARC endpoint (prefilled in the template) |
| `VT_ARC_API_KEY` | yes | Your API key. Never commit `.env` |
| `VT_ARC_MODEL` | yes | Chat model. Avoid heavy "thinking" models; they time out |
| `EMBEDDING_MODEL` | yes | Embedding model used for the article search index |
| `VT_ARC_ENABLE_THINKING` | no | Leave `false` (default) |
| `LIVE_MEDIA` | no | `false` skips fetching fresh team articles at report time |
| `DATA_DIR`, `CHROMA_DIR` | no | Where local data is stored (default `data/`) |

You only need credentials to generate reports. Loading data and the `--stats-only` command
work without them.

### 3. Load the data

```bash
python scripts/refresh_data.py --season 2026   # play-by-play and schedules from nflverse
python scripts/build_index.py --season 2026    # articles and quotes, plus the search index
```

Re-run `refresh_data.py` during the season to pick up new games. You can also use the
**Refresh from nflverse** button in the app's sidebar. Re-running either script on unchanged data
changes nothing.

### 4. Run the app

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually <http://localhost:8501>).

---

## Using the app

1. **Choose an opponent and weeks.** A summary of the selected games and scores appears before
   anything is generated.
2. **Click Build report.** A progress card shows each step as it runs:
   - checking the selection;
   - the statistics, beat-reporter and coach-quote agents, which run in parallel;
   - synthesis;
   - the fact check.

   A report takes a few minutes.
3. **Read the report.** It contains:
   - statistic tables with play counts;
   - cited tendencies and observations;
   - coach quotes, labeled as context rather than proof;
   - agreements, conflicts and gaps;
   - warnings.

   Weak evidence and any missing section are clearly labeled.
4. **Export or ask follow-ups.** Download the report as a PDF, or ask questions such as *"What do
   they do on third and long?"* Answers come only from the stored report's evidence, and no agents
   are re-run.

Reports are cached. Building the same opponent and weeks again returns the saved report instantly,
unless the data or prompts have changed. A report with a failed section is never cached, so the
next build retries it.

## Command line

The same pipeline runs without the UI:

```bash
python scripts/report.py --opponent BUF --weeks 5 6 7 8 9                  # full report summary
python scripts/report.py --opponent BUF --weeks 5 6 7 8 9 --json --output report.json
python scripts/report.py --opponent BUF --weeks 5 6 7 8 9 --stats-only     # tables only, no LLM
```

Useful flags:
- `--no-cache` forces a fresh run.
- `--min-sample N` sets the play count below which a split is flagged.
- `--quiet` reduces output.

Exit codes: `0` means a report was produced (possibly partial), `1` means the run failed, and `2`
means a bad argument or missing configuration.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `ConfigurationError: Missing required environment variable(s)` | Copy `.env.example` to `.env` and fill in every listed value. |
| `... has schema_version ...; delete the file and refresh` | Stored data is from an older version. Delete `data/seasons/<season>.json` (or `data/media/<season>.json`) and re-run the matching script. |
| `IndexModelMismatchError` | The search index was built with a different embedding model. Re-run `scripts/build_index.py --season 2026 --force` with your current `EMBEDDING_MODEL`. |
| Report fails with a timeout or `truncated at the completion limit` | Use a non-thinking `VT_ARC_MODEL` and keep `VT_ARC_ENABLE_THINKING=false`. |
| `LLMTimeoutError` / `LLMConnectionError` | VT ARC was slow or unreachable. Check `VT_ARC_BASE_URL` and your network, then retry. |
| A report looks out of date | Refresh the data. To force a rebuild anyway, use `--no-cache` or delete the matching file in `data/reports/`. |
| `Port 8501 is already in use` | Run `streamlit run app.py --server.port 8502`. |

---

## Development

Run the checks before committing. There is no CI:

```bash
pytest -q                                   # offline: fixtures and mocked LLM, no network
ruff check . && ruff format --check .
mypy src tests scripts
```

Further reading:
- **[`AGENTS.md`](AGENTS.md):** the rules that must not break (Python owns facts, frozen
  contracts, prompt versioning, offline tests) and subsystem gotchas. Read it before changing
  code.
- **[`PLAN.md`](PLAN.md):** the full design and requirement traceability.

Occasional evaluation scripts:
- `scripts/eval_consistency.py` runs one report five times and checks that the results are
  stable.
- `scripts/eval_retrieval.py` checks the chunking and article search.
- `scripts/optimize_prompts.py` is a design-time prompt tuner.

### Project layout

```text
app.py                     Streamlit app
scripts/                   data refresh, index build, report CLI, evaluations
src/opponent_tendencies/
  data/                    nflverse import, play/media stores, live articles, search index
  stats/engine.py          deterministic statistics
  validation/checks.py     data, source and citation checks
  agents/                  statistics, beat-reporter, coach-quote, synthesis, verification
  llm/                     VT ARC client, prompts, response schemas, embeddings
  orchestrator.py          runs the pipeline and decides how failures are handled
  ui/                      app rendering, report building, PDF export
corpus/media_2026.json     curated articles and quotes
tests/                     unit and integration tests (offline)
docs/                      course write-up (separate from the app)
notes/                     code audits and the project showcase summary
data/                      generated locally by the scripts (gitignored)
```

### Status

| Area | State |
| --- | --- |
| Data import (nflverse play-by-play, curated and live articles, search index) | ✅ Complete |
| Statistics engine and validation checks | ✅ Complete |
| Agents, synthesis and claim verification | ✅ Complete |
| Orchestrator, failure handling and report cache | ✅ Complete |
| Streamlit app (progress, report, PDF export, follow-up chat) and CLI | ✅ Complete |
| Consistency and retrieval evaluations | ✅ Complete |

Open issues are tracked in [`notes/audits/2026-12-01-audit.md`](notes/audits/2026-12-01-audit.md).

## Credits

- Play-by-play data: [nflverse](https://github.com/nflverse).
- Football helmet icon: Phosphor Icons, MIT License.
