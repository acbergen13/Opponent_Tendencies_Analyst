## 1. Title

Opponent Tendencies Analyst: Evidence-Backed NFL Scouting

Computed statistics, cited reporting, and coach quotes merged into one verifiable opponent report.

Zachary and Adam, ADS 5984 Agentic AI in Practice, Virginia Tech.

## 2. The problem

The user is a defensive coordinator, analytics staffer, or fan analyst preparing for an NFL opponent. Today they combine play-by-play queries, press conferences, and beat coverage by hand. This system lets them pick an opponent and played 2026 regular-season weeks and get, within minutes, one report of computed tendencies, cited reporting, and verbatim coach quotes, with agreements, conflicts, and gaps stated. It describes what the opponent does; it does not predict outcomes or recommend game plans.

## 3. Agent personas

1. Statistics Agent (STA). Role: interprets tendency tables, never computes them. Inputs: opponent, weeks, games, and Python-computed tables (run/pass rate, yards per play, third-down conversion by situation). Outputs: a structured agent output with tendencies, observations, evidence IDs, and limitations. Tools: stats engine, play store. Hands off to: Synthesis.
2. Beat-Reporter Agent (BRA). Role: extracts cited tendencies, formations, and recent changes from articles and film breakdowns. Inputs: opponent, weeks, validated retrieved chunks. Outputs: the same structured output, or an explicit unavailable section. Tools: Chroma index, media store. Hands off to: Synthesis.
3. Coach-Quote Agent (CQA). Role: selects verbatim post-game coach quotes. Inputs: opponent, weeks, retrieved exact quote spans. Outputs: the same structured output, with coach explanations forced to "context, not proof." Tools: Chroma index, media store. Hands off to: Synthesis.
4. Synthesis Agent (SYN). Role: merges the three specialist outputs. Inputs: validated specialist outputs, stat tables. Outputs: overview, agreements, conflicts, gaps, weak-evidence flags. Hands off to: the verifier. It also answers follow-up chat from the stored report.

The verifier is a separate LLM call, not a fifth agent; Python applies its verdicts.

## 4. Knowledge stores and tools

1. Play store (local JSON): nflverse play-by-play and schedules keyed by game ID and play ID. Used by STA and the verifier.
2. Media store (local JSON): allowlisted articles, film breakdowns, and coach quotes. Used by BRA, CQA, and the verifier.
3. ChromaDB vector index: chunks and quote spans embedded with a pinned model, metadata-filtered by opponent, season, and week. Used by BRA and CQA.
4. nflverse: external play-by-play source.
5. Allowlisted publisher RSS feeds (ESPN, NBC Sports, NFL.com, Sports Illustrated, CBS Sports): current team articles fetched at report time.
6. VT ARC OpenAI-compatible endpoint: chat for all agents and the verifier, plus embeddings.
7. Report cache (local JSON): successful reports keyed by opponent, weeks, prompt version, and data revision.
8. Streamlit session state: opponent, weeks, report, evidence, and chat turns.

There are no graph databases or MCP servers.

## 5. How the agents interact

Pattern: orchestrator-workers (parallel fan-out/fan-in) followed by a sequential synthesis-and-verify pipeline.

1. The orchestrator sends one validated selection to STA, BRA, and CQA concurrently.
2. Specialists return structured outputs to the orchestrator only; they never talk to each other.
3. The orchestrator re-checks citations and passes validated outputs to Synthesis.
4. The verifier checks Synthesis claims; Python applies verdicts and stamps the report.

## 6. The agentic loop(s)

1. Trigger: the user clicks Build report (or runs the CLI); a matching cached report is returned directly.
2. Python validates the selection and computes statistics once. Validation errors stop the run.
3. STA, BRA, and CQA run in parallel, each with a 360-second timeout.
4. Python drops unknown evidence IDs and marks weak findings. An STA failure ends the run with no report; a BRA or CQA failure becomes an unavailable section.
5. Synthesis merges findings. A truncated reply is retried once; if it still fails, a deterministic fallback keeps findings unmerged in a degraded report.
6. The verifier checks each claim: supported claims stay, partially supported ones are marked weak, unsupported ones are removed and flagged for human review.
7. Termination: a 600-second deadline, a 12-call LLM cap, and a 250,000-token budget, with overruns as hard failures. Structured output gets one repair attempt.
8. Human in the loop: the user reviews warnings and weak-evidence flags, then asks follow-ups answered from the stored report only, with cited IDs re-checked.

## 7. Guardrails

1. Python owns all math, filtering, sorting, and ID checks.
2. Agents may cite only Python-built evidence IDs; unknown IDs are dropped.
3. Quotes must be exact character spans of stored text.
4. Publisher and domain allowlists.
5. Retrieved text is delimited as data to resist prompt injection.
6. Pydantic validation of every model reply.
7. Small samples are suppressed and flagged; missing data is never imputed.
8. Bounded retries, timeouts, and budgets, plus five-run consistency and retrieval evaluations.

## 8. Why multi-agent

Structured play-by-play needs deterministic tools, while articles and quotes need retrieval and reading, so each specialist gets a narrow prompt and toolset and is tested independently. The jobs run in parallel, and a fusion step surfaces conflicts a single prompt would blur.

## 9. Example run

Request: Buffalo (BUF), weeks 5 through 9.

1. The app lists the five games and scores, then computes the tables.
2. STA, BRA, and CQA run in parallel with progress shown; synthesis and verification follow.
3. The user gets stat tables with play counts, cited tendencies, coach quotes labeled as context, agreements, conflicts, gaps, and warnings, exportable as PDF.
4. A follow-up like "What do they do on third and long?" is answered from stored evidence without re-running agents.
