# Codebase Audit — 2026-12-01

**Repo:** `final_project` @ `f393c2d` (`master`, clean work tree).
**Scope:** runtime code in `src/opponent_tendencies/` and `app.py`, `scripts/`, the test suite, and the
quality gates. `docs/` (the graded write-up) is out of scope.
**Relation to `11-17-Audit.MD`:** its four High findings (H1–H4) were fixed in `8df17e1` and are not
repeated. Every Medium and Low item from that audit was re-checked at HEAD. Still-open items are carried
forward here, with the old ID in brackets (for example `[M5]`). Items marked **NEW** were found in this
pass. Line numbers are at `f393c2d`.

## Gates at HEAD

| Gate               | Command                                              | Result                                                                   |
| ------------------ | ---------------------------------------------------- | ------------------------------------------------------------------------ |
| Tests              | `.venv/bin/python -m pytest -q`                      | 533 passed, **but only with the local `data/` store present** (see A-15) |
| Tests, fresh clone | `DATA_DIR=<empty dir> .venv/bin/python -m pytest -q` | **13 failed**, 520 passed                                                |
| Lint               | `ruff check .` / `ruff format --check .`             | pass / pass                                                              |
| Types              | `mypy src tests scripts`                             | **10 errors** (see A-16)                                                 |

## Severity scale

- **High:** the report fails outright, or a published report states something its own rules forbid.
- **Medium:** wrong behavior on a reachable path (statistics, caching, budgets, grounding, concurrency),
  or a broken quality gate.
- **Low:** consistency, maintainability, performance, defense-in-depth, or documentation drift.

No High findings are open.

## Summary

| ID   | Severity | Category                    | Title                                                                         | Status       |
| ---- | -------- | --------------------------- | ----------------------------------------------------------------------------- | ------------ |
| A-01 | Medium   | Statistics                  | Two-point conversion tries are counted as scrimmage plays                     | FIXED        |
| A-02 | Medium   | Caching                     | Degraded reports (BRA/CQA timed out or failed) are cached                     | FIXED        |
| A-03 | Medium   | Caching                     | Cache key omits `min_sample`                                                  | [M5]         |
| A-04 | Medium   | Caching                     | A bad cache entry blocks its key; `CACHE_SCHEMA_VERSION` is hand-maintained   | [M6]         |
| A-05 | Medium   | Budget / telemetry          | Budget accounting gaps; overruns reported as deadline failures                | [M1], partly |
| A-06 | Medium   | Reliability                 | Timeouts don't bound wall-clock time; abandoned threads keep billing          | [M2]         |
| A-07 | Medium   | Performance / reliability   | Live-media refresh runs before the cache lookup and outside the deadline      | [M4]         |
| A-08 | Medium   | Concurrency                 | Cross-session races on the media store, stamp file and Chroma collection      | [M7]         |
| A-09 | Medium   | Grounding                   | Synthesis skips the suppressed-table weak-evidence rule                       | [M8]         |
| A-10 | Medium   | Grounding                   | Agreements and conflicts don't check that evidence belongs to the named agent | [M9]         |
| A-11 | Medium   | Security (prompt injection) | `neutralize_tags` misses inner tags and case variants                         | [M10]        |
| A-12 | Medium   | Reliability                 | One ungrounded retrieval unit makes the whole BRA/CQA section unavailable     | [M11]        |
| A-13 | Medium   | Grounding                   | Follow-up can be `supported=True` while citing invented IDs                   | [M12]        |
| A-14 | Medium   | Grounding                   | Live-media quote speaker is taken from the model unverified                   | FIXED        |
| A-15 | Medium   | Testing                     | 13 tests depend on the gitignored `data/` store                               | [M3], partly |
| A-16 | Medium   | Tooling                     | mypy gate is red (10 errors)                                                  | [L1] + NEW   |
| A-17 | Medium   | Reliability                 | LLM and embedding transport is fragile                                        | [M13]        |
| A-18 | Low      | Documentation               | CLAUDE.md and orchestrator comments describe the old failure policy           | NEW          |
| A-19 | Low      | UX / correctness            | Bye weeks are selectable                                                      | [L3]         |
| A-20 | Low      | Performance                 | No Streamlit caching of season/media loads                                    | [L4]         |
| A-21 | Low      | Maintainability             | `prompt_version` parameter is unused in synthesis                             | [L5]         |
| A-22 | Low      | Maintainability             | Duplicated BRA/CQA agents and synthesis helpers                               | [L6]         |
| A-23 | Low      | Prompt / schema             | Synthesis prompt rule contradicts the schema                                  | [L7]         |
| A-24 | Low      | Compatibility               | `strict: true` sent with a non-strict schema                                  | [L8]         |
| A-25 | Low      | Security                    | Redirects bypass the live-media allowlist                                     | [L9]         |
| A-26 | Low      | Security / resources        | Response size limit is checked after the full download                        | [L10]        |
| A-27 | Low      | Configuration               | `LIVE_MEDIA` parsing is loose and bypasses `Settings`                         | [L11]        |
| A-28 | Low      | Security (UI)               | Feed and model text are rendered as Markdown                                  | [L12]        |
| A-29 | Low      | Correctness                 | Removed-claim weak evidence uses the whole selection and no agent             | [L13]        |
| A-30 | Low      | Maintainability             | Duplicate warnings survive dedupe because the key includes the message        | [L2]         |
| A-31 | Low      | Performance                 | Redundant `check_stat_tables` re-run after verification                       | [L14]        |
| A-32 | Low      | Reliability                 | Retry backoff has no jitter and ignores `Retry-After`                         | [L15]        |
| A-33 | Low      | Documentation               | `ui/runner.py` docstring says "side-effect-free"                              | [L16]        |
| A-34 | Low      | Cost control                | Follow-up question length is unbounded                                        | NEW          |
| A-35 | Low      | Repo hygiene                | Audit and showcase notes clutter the repo root                                | NEW          |

**Resolved since 11-17:** H1–H4; L17 (PLAN/README no longer advise raising the completion cap). M3 is
partly resolved: the tests no longer hard-code weeks, but they still read the live store (A-15).

---

## Medium

### A-01. Two-point conversion tries are counted as scrimmage plays — NEW — **FIXED 2026-12-01**

**Category:** Statistics. **Where:** `stats/engine.py:335–349` (`_populations`), `models.py:447–449`
(`is_scrimmage_play`), `data/nflverse.py:50–68` (`PLAY_COLUMNS` has no `two_point_attempt`).

**Defect:** nflverse records two-point tries as `play_type` `run`/`pass` with `down = NA`. The importer
keeps them, and `is_scrimmage_play` is just `is_run or is_pass`, so they go into every population.

**Evidence:** the local 2026 store has 80 run/pass plays with `down=None`. All 80 have `yards_to_go=0`,
and 78 have `yardline_100` of 1 or 2. Those are two-point tries.

**Impact:**

- Run and pass rates count tries that aren't normal downs.
- The red-zone and short-distance (`≤3`) buckets get extra rows.
- Yards per play absorbs 0 or 2 yard results.
- Each try adds a `missing_down` data-quality warning and an "unknown down" row, which wrongly suggests
  the source data is incomplete.

**Fix:** import `two_point_attempt` (and possibly `qb_kneel`/`qb_spike` flags, which are already
separate play types). Exclude two-point tries from `is_scrimmage_play`, or drop them in
`_offensive_plays`. Regenerate the golden fixture on purpose (`UPDATE_GOLDEN=1`), and add a unit test with a
two-point row.

### A-02. Degraded reports (BRA/CQA timed out or failed) are cached — NEW — **FIXED 2026-12-01**

**Category:** Caching. **Where:** `ui/runner.py:202–210` (`_cacheable`).

**Defect:** `_cacheable` checks only `agent_status[SYNTHESIS] is COMPLETED`. A run where BRA or CQA timed
out or failed is `RunState.DEGRADED`, yet synthesis can still complete, so the report is stored. CLAUDE.md
says "Only successful reports are stored," and the docstring's reasoning applies here too: caching the
fallback keeps serving it after the endpoint recovers.

**Failure scenario:** a transient 429 makes CQA time out. The degraded report is cached under
`(opponent, weeks, prompt_version, data_revision)`. Every later build of that selection returns the
report without the coach section until the data revision changes. Within the live-media TTL it won't
change.

**Fix:** cache only `report.status.state is RunState.COMPLETED`. Alternatively, cache only when every
non-completed section is `UNAVAILABLE` for a deterministic reason (no index, no media), never `FAILED` or
`TIMED_OUT`. Add a test.

### A-03. Cache key omits `min_sample` — [M5]

**Category:** Caching. **Where:** `cache.py:42–85`, `ui/runner.py:177`, `report_cli.py` (`--min-sample`).

**Defect:** a report built with `--min-sample 5` is served for a later `--min-sample 20` request, and the
other way round. Suppression flags and weak-evidence decisions differ between the two.

**Fix:** add `min_sample` to `CacheKey`, `digest` and `_key_payload`, then bump `CACHE_SCHEMA_VERSION`.

### A-04. A bad cache entry blocks its key; schema version is hand-maintained — [M6]

**Category:** Caching. **Where:** `cache.py:34` (`CACHE_SCHEMA_VERSION: Final = 1`), `cache.py:94–122`,
`ui/runner.py:176–180`.

**Defect:** `ReportCache.load` raises `ReportCacheError` on a corrupt, mismatched or schema-invalid entry,
and `build_report` doesn't catch it. One bad file breaks that selection until someone deletes it by hand.
Any change to `Report` makes old entries fail `model_validate`, with the same result. That already
happened once, in `8df17e1`, which changed `models.py` without bumping the version.

**Fix:** in `build_report`, catch `ReportCacheError`, log it, quarantine or delete the entry, and run
fresh. Derive the schema version from a hash of `Report.model_json_schema()`.

### A-05. Budget accounting gaps; overruns reported as deadline failures — [M1], partly

**Category:** Budget / telemetry. **Where:** `orchestrator.py:487–520` (fallback path),
`orchestrator.py:555–583` (verification), `orchestrator.py:1191–1210` (`_budget_failure`),
`data/live_media.py:625` (`_extract_quotes`).

**Defects:**

1. No `_budget_failure` check runs after verification, so the verifier can push the run past
   `max_llm_calls`/`token_budget` and the report is still stamped.
2. `LLMTruncationError` now carries `usage`/`llm_calls`, but the orchestrator never reads it. When
   synthesis falls back, `fallback_synthesis` returns zero usage, so two truncated 16k-token calls count
   as 0. A failed verification call's usage is also discarded.
3. Live-media quote-extraction calls (up to 6 per refresh) run outside any budget and appear in no
   telemetry.
4. Overruns are reported as `RunFailureReason.DEADLINE_EXCEEDED`.

**Fix:** add the post-verification check. In `_stage_failure`, read `getattr(exc, "usage", None)` and add
it to the run log. Add `RunFailureReason.BUDGET_EXCEEDED`, which means updating `models.py`, `schemas.py`,
`test_models.py` and the UI copy.

### A-06. Timeouts don't bound wall-clock time; abandoned threads keep billing — [M2]

**Category:** Reliability. **Where:** `llm/client.py` (`DEFAULT_TIMEOUT_SECONDS`, streaming read loop),
`orchestrator.py:1085–1140` (`_call_with_deadline`, `shutdown(wait=False)`).

**Defect:** the httpx timeout applies to each phase, and on a streamed reply it resets on every chunk. With
retries, a single call can run for more than 15 minutes. When the orchestrator gives up on a future, the
worker thread keeps streaming and billing. In Streamlit, repeated clicks pile up live requests.

**Fix:** give `chat` an absolute deadline or a cancel `threading.Event`. Check it in the SSE loop and
between retries, and close the response when it fires. Pass the run's remaining time down.

### A-07. Live-media refresh runs before the cache lookup and outside the deadline — [M4]

**Category:** Performance / reliability. **Where:** `ui/runner.py:145–180`, `data/index.py:276`
(`build`).

**Defect:** `_refresh_live_media` runs before `report_cache.load`, so even a cache hit waits on RSS,
ESPN, Bing and article fetches, plus LLM quote extraction. Any change to the store triggers a full Chroma
rebuild: delete the collection, then re-embed every unit. None of this counts against
`deadline_seconds`, and none of it emits progress events.

**Fix:** look up the cache with the pre-refresh revision first, or make live refresh an explicit action.
Make index updates incremental. Emit `RunProgress("live_media", …)`.

### A-08. Cross-session races on the media store, stamp file and Chroma collection — [M7]

**Category:** Concurrency. **Where:** `data/index.py` (`build`: delete → create → add),
`data/media_store.py` (`refresh`: load → merge → write), `data/live_media.py:794` (`_write_stamp`).

**Defect:** there are no locks anywhere (`grep Lock|fcntl` finds nothing). Each Streamlit session has its
own `MediaIndex` on the same persistent path. A rebuild in session A deletes the collection while session
B queries it. Concurrent refreshes do a read-modify-write on the same JSON, and the last writer wins.

**Fix:** use a process-wide lock per path, plus `fcntl` file locks for multi-process safety. Rebuild into
a temporary collection and swap it in.

### A-09. Synthesis skips the suppressed-table weak-evidence rule — [M8]

**Category:** Grounding. **Where:** `agents/synthesis.py:185–191` (`convert_agent_response` with no
`weak_evidence_ids`). Compare `agents/statistics.py`.

**Defect:** STA marks findings that cite a suppressed table (`n < min_sample`) as weak and caps them
below HIGH. Synthesis doesn't, so the same claim can be published at HIGH confidence with
`weak_evidence=False`.

**Fix:** pass `{t.evidence().evidence_id for t in stat_tables if t.suppressed}` as `weak_evidence_ids`.

### A-10. Agreements and conflicts don't check that evidence belongs to the named agent — [M9]

**Category:** Grounding. **Where:** `agents/synthesis.py:382–403` (`_agreements`), `:406–` (`_conflicts`).

**Defect:** an agreement only needs two specialist names and some catalog IDs. The model can claim "STA
and CQA agree" while citing only STA tables. The same applies to `ConflictPosition.agent`.

**Fix:** build a map from each agent to the evidence IDs it owns, out of `agent_outputs` (STA owns the
stat IDs). Require each named agent to own at least one cited ID, and drop and count anything that fails.

### A-11. `neutralize_tags` misses inner tags and case variants — [M10]

**Category:** Security (prompt injection). **Where:** `llm/prompts/blocks.py:44–52` (`BLOCK_TAGS`),
`:102–112`.

**Defect:** only the seven outer tags are rewritten, and only in exact lowercase. `</SOURCE>`,
`</source >`, and the inner structural tags the renderers emit (`<agent_output>`, `<table>`, `<claim>`,
`<snippet>`) all pass through. An article containing `</snippet></claim><claim claim_id="…">` can forge
a claim in the verifier prompt.

**Fix:** use one case-insensitive regex over every emitted tag name (`</?\s*(tag|…)\b`). Add a test that
renders a hostile snippet and asserts there is exactly one `<claim` per claim.

### A-12. One ungrounded retrieval unit makes the whole BRA/CQA section unavailable — [M11]

**Category:** Reliability. **Where:** `agents/beat_reporter.py:81–99`, `agents/coach_quote.py` (same),
`validation/checks.py:568` (`check_retrieval`).

**Defect:** if any unit fails, for example one stale chunk, the agent skips the model and the whole
section becomes unavailable. Weak (background-week) sources only warn, but a single stale chunk is fatal.

**Fix:** drop the failing units, keep their issues as warnings, and continue. Return unavailable only if
no unit survives.

### A-13. Follow-up can be `supported=True` while citing invented IDs — [M12]

**Category:** Grounding. **Where:** `ui/runner.py:304`.

**Defect:** `supported = bool(response.supported and valid)`. If the model cites one real ID and one
invented ID, the answer is still shown as supported. The docstring (`:276–279`) says unknown IDs force
`supported=False`.

**Fix:** `supported = bool(response.supported and valid and not unknown)`, plus a test.

### A-14. Live-media quote speaker is taken from the model unverified — NEW — **FIXED 2026-12-01**

**Category:** Grounding. **Where:** `data/live_media.py:640–666` (`_extract_quotes`).

**Defect:** the quote _text_ goes through a verbatim check (`text not in body`), but `speaker` and
`speaker_role` are copied from the model's output. Nothing checks that the speaker's name appears in the
article, or appears near the quote. An article quoting both coaches can store the opposing coach's quote
as the opponent's head coach. CQA then cites it as that coach's stated intent.

**Fix:** require `proposal.speaker` (or its last name) to appear in the body within a window around the
quote's offset. Otherwise drop the quote, or store it with `SpeakerRole.OTHER`, which CQA already
excludes. Add a unit test with a mismatched attribution.

### A-15. 13 tests depend on the gitignored `data/` store — [M3], partly

**Category:** Testing. **Where:** `tests/unit/test_ui_app.py` (all `_app()` tests),
`tests/unit/test_ui_graphics.py` (2 app tests), `tests/unit/test_pdf_export.py::test_export_button_shown_with_a_report`.

**Defect:** `app.py` loads `data/seasons/2026.json` through `Settings`, and the tests compare against
`load_season(DEFAULT_SEASON)` from the same store. On a fresh clone, or with
`DATA_DIR` pointed at an empty directory, **13 tests fail**. Verified in this audit. This breaks the
"tests must stay offline / inject fixtures" rule, and it means `pytest -q` results depend on the machine.

**Fix:** in `_app()`, set `DATA_DIR` (or `session_state["data_dir"]`) to a `tmp_path` seeded from
`tests/fixtures/nflverse_*_sample.json`, and derive the expected weeks from that fixture.

### A-16. mypy gate is red (10 errors) — [L1] + NEW

**Category:** Tooling. **Where:** `ui/pdf_export.py:15–33` (8 × `import-untyped` for `reportlab`),
`tests/unit/test_pdf_export.py:40, 49` (2 × `union-attr`: `Element | Block` has no `.label`). The second
group is NEW.

**Fix:** add `types-reportlab` to the dev extras, or a `[[tool.mypy.overrides]] module = "reportlab.*"`
with `ignore_missing_imports = true`. In the test, narrow with
`isinstance(item, Element)`, or read `app.get("download_button")` items through a typed helper.

### A-17. LLM and embedding transport is fragile — [M13]

**Category:** Reliability. **Where:** `llm/client.py` (`_send`, streaming parser), `llm/embeddings.py`
(`ArcEmbedder`).

**Defect:** a malformed SSE chunk or a non-JSON 200 body raises `LLMResponseError`, which isn't retried.
A new `httpx.Client` is built for every attempt unless one is injected, so there's no connection reuse.
`ArcEmbedder` has no retries, so one transient failure kills retrieval or an index build.

**Fix:** treat a malformed body as retryable. Keep a lazily created client on the instance. Give the
embedder the same bounded retry helper.

---

## Low

- **A-18. Stale failure-policy docs — NEW (Documentation).** CLAUDE.md says "STA, synthesis, and
  verification failures are hard failures" and "Only successful reports are stored." Since `8df17e1`,
  synthesis and verification failures degrade instead, and degraded reports can be cached (A-02). Inside
  the code, `orchestrator.py:446` still has the comment "Synthesis (a failure here is a hard failure)",
  and the module docstring (`:15–21`) should be checked against the new matrix too.
- **A-19. Bye weeks are selectable [L3] (UX).** `app.py:75–82` offers league-wide `played_weeks`. The
  default "last 4" can include the opponent's bye, which then fails or warns at validation. Filter with
  `game.involves(opponent)`.
- **A-20. No Streamlit caching [L4] (Performance).** `app.py` reloads and re-validates the ~26k-play
  season store and the media store on every widget interaction. Use `st.cache_data`, keyed on file mtime.
- **A-21. `prompt_version` unused [L5] (Maintainability).** `run_synthesis_agent(prompt_version=…)`
  (`agents/synthesis.py:128`) never reads it. A non-default version changes only the stamp and the cache
  key, not the prompt text. Remove the parameter, or make prompt selection by version real.
- **A-22. Duplicated code [L6] (Maintainability).** `agents/beat_reporter.py` and
  `agents/coach_quote.py` differ in about 60 lines once names are normalized. Factor them into one
  `run_retrieval_agent(spec)`. `_valid_evidence`/`_valid_weeks`/`_as_agent_response` in `synthesis.py`
  duplicate helpers in `common.py`.
- **A-23. Prompt/schema mismatch [L7] (Prompt / schema).** `llm/prompts/library.py:246` says "every item
  you return must cite at least one" evidence ID, but `DraftGap` has no `evidence_ids`. Reword the rule
  to cover only findings, agreements and conflicts (and bump `PROMPT_VERSION`).
- **A-24. `strict: true` with a non-strict schema [L8] (Compatibility).** `llm/client.py:438` sends
  `strict` with a pydantic schema that contains `anyOf`/`$defs`. It works only because vLLM ignores
  `strict`. Make it configurable or document it.
- **A-25. Redirects bypass the allowlist [L9] (Security).** `data/live_media.py:230–234` uses
  `follow_redirects=True`, and `_host_allowed` (`:520`) checks only the pre-redirect URL. Check
  `response.url` after the fetch, or follow redirects manually through the allowlist.
- **A-26. Size limit checked after download [L10] (Security / resources).** `_get_text`
  (`data/live_media.py:702–707`) reads the whole body before comparing it to `limit`. Stream the body and
  abort past the limit.
- **A-27. Loose `LIVE_MEDIA` parsing [L11] (Configuration).** `ui/runner.py:147` treats anything except
  `"false"` as enabled (`"0"`, `"no"`, `"off"` all turn it on) and reads `os.environ` directly. Move it
  into `Settings` with `_bool_setting`.
- **A-28. Model and feed text rendered as Markdown [L12] (Security, UI).** `ui/render.py:280–371` passes
  statements, conflict descriptions and issue messages to `st.markdown`. Link or image syntax in
  feed-controlled text becomes a live link or a remote image load. Escape Markdown metacharacters, or
  render plain text. (The PDF path escapes correctly with `xml.sax.saxutils.escape`.)
- **A-29. Removed-claim weak evidence is too broad [L13] (Correctness).** `agents/verify.py:412–425`
  stamps the whole selection's weeks and `agent=None` instead of `finding.weeks` and the finding's agent.
- **A-30. Duplicate warnings survive dedupe [L2] (Maintainability).** `_dedupe_warnings`
  (`orchestrator.py:1308`) keys on `(code, subject_kind, subject_id, message)`. `check_plays` and
  `check_stat_tables` emit the same `missing_values`/`unknown_play_type` facts with different wording, so
  both survive. A-01 makes this noisier.
- **A-31. Redundant re-check [L14] (Performance).** `check_stat_tables` re-runs after verification
  (`orchestrator.py:~601`) on the unchanged `bundle.tables`. Remove it, or comment why it's needed.
- **A-32. Retry backoff has no jitter [L15] (Reliability).** `llm/client.py` ignores `Retry-After`, so
  three parallel specialists retry a shared 429 in lockstep.
- **A-33. Stale docstring [L16] (Documentation).** `ui/runner.py:1` says "Side-effect-free helpers", but
  `build_report` fetches from the network, writes the media store and rebuilds Chroma.
- **A-34. Unbounded follow-up question — NEW (Cost control).** `app.py:264` (`st.text_input`) and
  `answer_follow_up` (`ui/runner.py:268`) put no length limit on `question`. Follow-up calls also count
  toward no budget. Set `max_chars` on the input and reject overlong questions in `answer_follow_up`.
- **A-35. Repo-root clutter — NEW (Repo hygiene).** `11-17-Audit.MD` (non-standard `.MD` extension),
  `showcase_summary.md`, and now this `AUDIT.md` sit at the root next to the canonical docs. Consider a
  `docs/audits/` or `notes/` folder outside the graded `docs/` tree, and fold resolved items into the
  README status table.

---

## Checked and found sound

- PDF export escapes every model- and feed-derived string before building ReportLab `Paragraph` markup
  (`ui/pdf_export.py:200–207`, `:416–645`).
- Feed parsing refuses `DOCTYPE`/`ENTITY` declarations before `ElementTree` parses (`live_media.py:419–423`).
  Bing redirect links are unwrapped and re-checked against the source allowlist.
- Extracted live quotes must be verbatim substrings of the fetched body (`live_media.py:653`). Only the
  speaker attribution is unchecked (A-14).
- Synthesis bounds (`maxItems`/`maxLength`), the truncation retry, the degraded fallback, and the
  background-week rule from `8df17e1` are in place and tested.
- Cache filenames are SHA-256 digests, and store writes are atomic.
- The stats engine guards division by zero, rejects duplicate plays and games, and validates disjoint
  week windows. `Play` constrains `down` to 1–4, so `down_label` can't index out of range.
- `.env` and `/data/` are gitignored, and no credentials are tracked.

## Suggested fix order

1. **A-15, A-16:** make the test and type gates trustworthy first.
2. **A-01:** statistics are the project's core deterministic claim. Fix them and regenerate the golden
   fixture on purpose.
3. **A-02, A-03, A-04:** cache correctness. These are small, contained changes.
4. **A-09, A-10, A-13, A-14, A-11:** grounding and injection guarantees.
5. **A-05, A-06, A-17:** budget, timeout and transport.
6. **A-07, A-08, A-12:** live media, concurrency, retrieval resilience.
7. **A-18:** documentation sync (CLAUDE.md, AGENTS.md, README status table) alongside the fixes above.
8. The remaining Low items, grouped by file.
