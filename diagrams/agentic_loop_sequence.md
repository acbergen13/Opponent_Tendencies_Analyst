# Agentic loop: sequence diagrams

Mermaid source. The "loop" here is a bounded pipeline, not an open-ended
tool-calling loop: one stats pass, a parallel fan-out to three specialists, a
fan-in to synthesis, one verification call, then deterministic re-checks. The
only retries are bounded ones: HTTP retries inside `ArcLLMClient.chat`, one
structured-output repair per call, and one truncation retry for synthesis. The
run is also capped at `DEFAULT_MAX_LLM_CALLS = 12` calls and
`DEFAULT_TOKEN_BUDGET = 250,000` tokens, both checked after the fan-out and
after synthesis.

## 1. End-to-end report run

`ui/runner.build_report` → `orchestrator.run_report` → `_execute`.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as app.py / report_cli
    participant Run as ui/runner.build_report
    participant Live as data/live_media
    participant Cache as ReportCache
    participant Orc as orchestrator._execute
    participant Val as validation/checks
    participant Eng as stats/engine
    participant STA as Statistics agent
    participant BRA as Beat-reporter agent
    participant CQA as Coach-quote agent
    participant SYN as Synthesis agent
    participant VER as Verifier
    participant LLM as ArcLLMClient (VT ARC)

    User->>UI: choose opponent + weeks
    UI->>Run: build_report(opponent, weeks, on_progress)
    Run->>Run: load_season / load_media / create_index
    opt LIVE_MEDIA enabled (no injected client)
        Run->>Live: refresh_live_media(opponent)
        Live-->>Run: updated MediaData (index rebuilt if changed)
    end
    Run->>Cache: load(cache_key(opponent, weeks, PROMPT_VERSION, data_revision))
    alt cache hit
        Cache-->>Run: Report
        Run-->>UI: ReportRun(cached=True)
    else cache miss
        Run->>Orc: run_report(...)

        rect rgb(235, 245, 255)
        note over Orc,Eng: Stage 1: deterministic validation + stats (hard failures)
        Orc->>Val: validate_selection(season_data, opponent, weeks)
        Orc->>Val: check_plays(plays, opponent, game_ids)
        Orc->>Eng: analyze_opponent(plays, games, opponent, min_sample)
        Eng-->>Orc: StatsBundle (tables, quality)
        Orc->>Val: check_stat_tables(bundle.tables, ...)
        end

        rect rgb(240, 255, 240)
        note over Orc,CQA: Stage 2: parallel fan-out (ThreadPoolExecutor, 3 workers)
        par STA
            Orc->>STA: run_statistics_agent(bundle)
            STA->>LLM: complete_structured("statistics")
            LLM-->>STA: AgentResponse
            STA-->>Orc: AgentResult
        and BRA
            Orc->>BRA: run_beat_reporter_agent(index, media_data)
            BRA->>LLM: complete_structured("beat_reporter")
            LLM-->>BRA: AgentResponse
            BRA-->>Orc: AgentResult
        and CQA
            Orc->>CQA: run_coach_quote_agent(index, media_data)
            CQA->>LLM: complete_structured("coach_quote")
            LLM-->>CQA: AgentResponse
            CQA-->>Orc: AgentResult
        end
        loop for agent in STA, BRA, CQA (bounded wait each)
            Orc->>Orc: _await(future, min(agent_timeout, remaining deadline))
            Orc->>Orc: _agent_problem(result) validation
            alt STA failed / invalid / timed out
                Orc-->>Run: ReportRun(FAILED, STATISTICS_AGENT_FAILED)
            else BRA or CQA failed / timed out
                Orc->>Orc: substitute FAILED / TIMED_OUT section
            end
        end
        Orc->>Orc: _budget_failure(llm_calls, tokens)
        end

        rect rgb(255, 248, 235)
        note over Orc,SYN: Stage 3: synthesis (fan-in)
        Orc->>SYN: run_synthesis_agent(agent_outputs, stat_tables)
        SYN->>LLM: complete_structured("synthesis", max_tokens=SYNTHESIS_MAX_TOKENS)
        LLM-->>SYN: SynthesisResponse
        SYN-->>Orc: SynthesisResult
        alt synthesis error or timeout
            Orc->>SYN: fallback_synthesis(outputs) (no LLM)
            SYN-->>Orc: unmerged specialist findings (degraded)
        end
        Orc->>Orc: _budget_failure(llm_calls, tokens)
        end

        rect rgb(255, 240, 245)
        note over Orc,VER: Stage 4: claim verification
        Orc->>VER: build_verifier_claims(findings, evidence)
        VER-->>Orc: VerifierClaim[] with resolved snippets
        Orc->>VER: run_verifier(claims)
        VER->>LLM: complete_structured("verifier")
        LLM-->>VER: VerifierResponse (verdict per claim)
        alt verification OK
            Orc->>VER: apply_verification(verdicts)
            VER-->>Orc: VerifiedContent (removed / corrected)
        else verification error or timeout
            Orc->>VER: withdraw_unverified()
            VER-->>Orc: all findings withheld, SYN section UNAVAILABLE
        end
        end

        rect rgb(245, 245, 245)
        note over Orc,Val: Stages 5–6: re-check and stamp
        Orc->>Val: check_evidence(final_evidence)
        Orc->>Val: check_stat_tables(bundle.tables)
        Orc->>Orc: build frozen Report (COMPLETED or DEGRADED)
        end

        Orc-->>Run: ReportRun(report)
        opt _cacheable(report)
            Run->>Cache: store(report)
        end
        Run-->>UI: ReportRun
    end
    UI-->>User: render report (ui/render.py)
```

## 2. One specialist run (BRA / CQA; STA skips retrieval)

```mermaid
sequenceDiagram
    autonumber
    participant Orc as orchestrator
    participant Agent as BRA / CQA
    participant Common as agents/common
    participant Index as MediaIndex (Chroma)
    participant Checks as validation.check_retrieval
    participant Prompts as llm/prompts
    participant LLM as LLMCompleter

    Orc->>Agent: run_*_agent(client, index, media_data, games, weeks, opponent)
    Agent->>Agent: query = beat_reporter_query() or coach_quote_query()
    Agent->>Common: retrieve_selected_first(index, query, k=8)
    Common->>Index: retrieve(weeks=selected)
    Index-->>Common: primary units
    opt fewer than k primary units
        Common->>Index: retrieve(max_week=last selected week)
        Index-->>Common: background units (fill remaining slots only)
    end
    Common-->>Agent: RetrievedSource[]
    Agent->>Checks: check_retrieval(sources, media_data, ...)
    alt grounding check fails
        Agent-->>Orc: AgentResult(unavailable_output, no LLM call)
    else no sources
        Agent-->>Orc: AgentResult(empty COMPLETED section + limitation)
    else sources OK
        Agent->>Common: build_media_evidence / build_quote_evidence
        Common-->>Agent: EvidenceRef catalog (sorted, unique IDs)
        Agent->>Common: run_agent_prompt(prompt_name, prompt_context(...))
        Common->>Prompts: get_prompt(name).render(**context)
        Common->>LLM: complete_structured(messages, schema)
        LLM-->>Common: StructuredResult[AgentResponse]
        Common-->>Agent: result
        Agent->>Common: convert_agent_response(response, catalog, weeks, out_of_window_ids)
        note right of Common: drops unknown evidence IDs,<br/>out-of-selection weeks, and<br/>findings backed only by<br/>out-of-window sources
        Common-->>Agent: AgentConversion
        Agent->>Common: build_output(...)
        Common-->>Agent: AgentOutput (Python stamps identity, games, weeks)
        Agent-->>Orc: AgentResult(output, usage, llm_calls, latency)
    end
```

## 3. LLM call with bounded repair (`ArcLLMClient.complete_structured`)

Every agent and the verifier go through this path. Synthesis adds one more
retry when the reply is truncated.

```mermaid
sequenceDiagram
    autonumber
    participant Caller as agent / verifier
    participant Client as ArcLLMClient
    participant API as VT ARC (OpenAI-compatible)

    Caller->>Client: complete_structured(messages, schema)
    Client->>Client: response_format = strict json_schema
    loop chat(): bounded HTTP attempts with backoff
        Client->>API: POST /chat/completions (stream if max_tokens > 8,000)
        API-->>Client: completion or transient error
    end
    Client->>Client: parse + Pydantic-validate
    alt valid
        Client-->>Caller: StructuredResult(llm_calls=1)
    else finish_reason == "length"
        Client-->>Caller: raise LLMTruncationError
    else invalid JSON / schema
        Client->>API: one repair call (prior reply + error summary)
        API-->>Client: repaired completion
        alt valid
            Client-->>Caller: StructuredResult(repaired=True, llm_calls=2)
        else still invalid
            Client-->>Caller: raise StructuredOutputError
        end
    end

    opt caller is synthesis and LLMTruncationError
        Caller->>Client: same prompt + SYNTHESIS_TRUNCATION_RETRY message
        Client-->>Caller: result (usage summed) or LLMTruncationError
    end
```

## 4. Verification verdict application (deterministic)

```mermaid
sequenceDiagram
    autonumber
    participant Orc as orchestrator
    participant V as agents/verify
    participant R as _SnippetResolver
    participant LLM as LLMCompleter

    Orc->>V: build_verifier_claims(tendencies + observations, evidence)
    loop each finding
        loop each evidence_id
            V->>R: text_for(evidence_id)
            R-->>V: play / media / quote / stat snippet (or None)
        end
    end
    V-->>Orc: VerifierClaim[]
    Orc->>V: run_verifier(claims)
    V->>LLM: complete_structured("verifier")
    LLM-->>V: VerifiedClaim[] (verdict, reason, evidence_ids, correction)
    V-->>Orc: VerificationResult
    Orc->>V: apply_verification(verdicts)
    loop each finding
        alt no verdict
            V->>V: remove, record WeakEvidence
        else UNSUPPORTED / CONTRADICTED, or cites unattached evidence
            V->>V: remove, record WeakEvidence
        else PARTIALLY_SUPPORTED without correction
            V->>V: remove, record WeakEvidence
        else PARTIALLY_SUPPORTED with correction
            V->>V: keep, mark partial (corrected += 1)
        else SUPPORTED
            V->>V: keep
        end
    end
    V-->>Orc: VerifiedContent(tendencies, observations, weak_evidence, removed, corrected)
```
