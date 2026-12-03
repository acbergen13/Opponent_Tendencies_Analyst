# Agent UML class diagrams

Mermaid source; GitHub and VS Code (with a Mermaid extension) render it inline.
These diagrams describe `src/opponent_tendencies/agents/`, `orchestrator.py`, and
the parts of `llm/` and `models.py` the agents touch. The agents are module-level
functions, so each is drawn as a `<<module>>` class whose operations are its
public functions.

## 1. Agents and their collaborators

```mermaid
classDiagram
    direction LR

    class Orchestrator {
        <<module orchestrator.py>>
        +run_report(opponent, weeks, season_data, media_data, index, client, ...) ReportRun
        -_execute(...) ReportRun
        -_run_specialists(...) _FanOut
        -_await(future, budget, deadline_at, tick) _Outcome
        -_agent_problem(result, agent, ...) str
        -_call_with_deadline(fn, timeout_seconds, deadline_at, ...) _Call~T~
        -_budget_failure(log, max_llm_calls, token_budget, stage) _StageFailure
    }

    class LLMCompleter {
        <<Protocol>>
        +complete_structured(messages, output, temperature, max_tokens) StructuredResult
    }

    class ArcLLMClient {
        +from_settings(settings) ArcLLMClient
        +model_name str
        +chat(messages, temperature, max_tokens, response_format) LLMResponse
        +complete_structured(messages, output, ...) StructuredResult
        -_send(payload, stream) _Attempt
        -_sleep_backoff(attempt, total_attempts)
    }

    class StatisticsAgent {
        <<module agents/statistics.py  STA>>
        +run_statistics_agent(client, games, weeks, opponent, bundle) AgentResult
        -_validate_bundle(bundle, opponent, games, weeks)
    }

    class BeatReporterAgent {
        <<module agents/beat_reporter.py  BRA>>
        +DEFAULT_RETRIEVAL_K = 8
        +beat_reporter_query(opponent, weeks) str
        +run_beat_reporter_agent(client, index, media_data, games, weeks, opponent, k) AgentResult
        -_background_limitations(sources, weeks) list~str~
    }

    class CoachQuoteAgent {
        <<module agents/coach_quote.py  CQA>>
        +DEFAULT_RETRIEVAL_K = 8
        +coach_quote_query(opponent, weeks) str
        +run_coach_quote_agent(client, index, media_data, games, weeks, opponent, k) AgentResult
    }

    class SynthesisAgent {
        <<module agents/synthesis.py  SYN>>
        +run_synthesis_agent(client, opponent, season, weeks, games, agent_outputs, stat_tables, media_data) SynthesisResult
        +fallback_synthesis(opponent, weeks, games, agent_outputs, stat_tables, reason) SynthesisResult
    }

    class Verifier {
        <<module agents/verify.py>>
        +build_verifier_claims(findings, evidence, season_data, media_data, stat_tables) VerifierClaim[]
        +run_verifier(client, opponent, weeks, claims) VerificationResult
        +apply_verification(tendencies, observations, claims, verdicts, weeks) VerifiedContent
        +withdraw_unverified(tendencies, observations, weeks, reason) VerifiedContent
    }

    class AgentCommon {
        <<module agents/common.py>>
        +stat_evidence(tables) EvidenceRef[]
        +build_media_evidence(sources) EvidenceRef[]
        +build_quote_evidence(sources) EvidenceRef[]
        +retrieve_selected_first(index, query, ..., k) RetrievedSource[]
        +evidence_outside_weeks(evidence, media_data, weeks) frozenset~str~
        +run_agent_prompt(client, prompt_name, context, max_tokens, extra_messages) StructuredResult
        +prompt_context(...) dict
        +convert_agent_response(response, agent, catalog, weeks, ...) AgentConversion
        +build_output(agent, ..., conversion, ...) AgentOutput
        +unavailable_output(agent, ..., limitation, status) AgentOutput
    }

    class PromptLibrary {
        <<module llm/prompts>>
        +PROMPT_VERSION
        +get_prompt(name) Prompt
    }

    class StatsEngine {
        <<module stats/engine.py>>
        +analyze_opponent(plays, games, opponent, min_sample) StatsBundle
    }

    class MediaIndex {
        +build(media_data)
        +retrieve(query, opponent, season, weeks, max_week, source_types, kinds, k) RetrievedSource[]
    }

    class ValidationChecks {
        <<module validation/checks.py>>
        +validate_selection() ValidationResult
        +check_plays() ValidationResult
        +check_stat_tables() ValidationResult
        +check_retrieval() ValidationResult
        +check_evidence() ValidationResult
    }

    LLMCompleter <|.. ArcLLMClient : implements
    Orchestrator --> StatsEngine : computes stats once
    Orchestrator --> ValidationChecks : pre- and post-checks
    Orchestrator --> StatisticsAgent : fan-out (thread)
    Orchestrator --> BeatReporterAgent : fan-out (thread)
    Orchestrator --> CoachQuoteAgent : fan-out (thread)
    Orchestrator --> SynthesisAgent : fan-in
    Orchestrator --> Verifier : after synthesis
    Orchestrator ..> LLMCompleter : injected client

    StatisticsAgent ..> AgentCommon
    BeatReporterAgent ..> AgentCommon
    CoachQuoteAgent ..> AgentCommon
    SynthesisAgent ..> AgentCommon
    BeatReporterAgent ..> MediaIndex : retrieve
    CoachQuoteAgent ..> MediaIndex : retrieve
    BeatReporterAgent ..> ValidationChecks : check_retrieval
    CoachQuoteAgent ..> ValidationChecks : check_retrieval
    AgentCommon ..> PromptLibrary : get_prompt
    AgentCommon ..> LLMCompleter : complete_structured
    Verifier ..> PromptLibrary : get_prompt("verifier")
    Verifier ..> LLMCompleter : complete_structured
```

## 2. Data contracts passed between agents

```mermaid
classDiagram
    direction TB

    class AgentName {
        <<enumeration>>
        STATISTICS = STA
        BEAT_REPORTER = BRA
        COACH_QUOTE = CQA
        SYNTHESIS = SYN
    }

    class SectionStatus {
        <<enumeration>>
        PENDING
        RUNNING
        COMPLETED
        UNAVAILABLE
        FAILED
        TIMED_OUT
    }

    class ClaimVerdict {
        <<enumeration>>
        SUPPORTED
        PARTIALLY_SUPPORTED
        UNSUPPORTED
        CONTRADICTED
    }

    class AgentResult {
        <<dataclass frozen>>
        +output AgentOutput
        +usage TokenUsage
        +llm_calls int
        +latency_seconds float
        +warnings ValidationIssue[]
        +is_available bool
    }

    class AgentOutput {
        <<contract frozen>>
        +agent AgentName
        +opponent Team
        +games Game[]
        +weeks int[]
        +tendencies Tendency[]
        +observations Observation[]
        +evidence EvidenceRef[]
        +limitations str[]
        +stat_tables StatTable[]
        +status SectionStatus
        +prompt_version str
        +model str
    }

    class AgentFinding {
        <<contract frozen>>
        +finding_id str
        +statement str
        +evidence_ids str[]
        +weeks int[]
        +confidence Confidence
        +weak_evidence bool
        +direction TendencyDirection
        +metric str
        +value float
        +treat_as_context bool
    }

    class Tendency {
        +category TendencyCategory
        +direction TendencyDirection
    }

    class Observation {
        +category ObservationCategory
    }

    class EvidenceRef {
        <<contract frozen>>
        +evidence_id str
        +kind EvidenceKind
        +label str
        +game_id / play_id
        +media_id / chunk_id
        +quote_id
        +stat_table_id
        +snippet str
        +source_url HttpUrl
    }

    class SynthesisResult {
        <<dataclass frozen>>
        +overview str
        +tendencies Tendency[]
        +observations Observation[]
        +agreements Agreement[]
        +conflicts Conflict[]
        +gaps Gap[]
        +weak_evidence WeakEvidence[]
        +evidence EvidenceRef[]
        +dropped int
        +usage TokenUsage
        +llm_calls int
    }

    class VerifierClaim {
        +claim_id str
        +statement str
        +snippets ClaimSnippet[]
    }

    class VerifiedClaim {
        <<wire schema>>
        +claim_id str
        +verdict ClaimVerdict
        +reason str
        +evidence_ids str[]
        +correction str
    }

    class VerificationResult {
        <<dataclass frozen>>
        +claims VerifiedClaim[]
        +usage TokenUsage
        +llm_calls int
        +by_claim_id() dict
    }

    class VerifiedContent {
        <<dataclass frozen>>
        +tendencies Tendency[]
        +observations Observation[]
        +weak_evidence WeakEvidence[]
        +warnings ValidationIssue[]
        +removed int
        +corrected int
    }

    class ReportRun {
        <<dataclass frozen>>
        +status RunStatus
        +report Report
        +agent_results AgentResult[]
        +synthesis SynthesisResult
        +verification VerificationResult
        +verified VerifiedContent
        +usage TokenUsage
        +llm_calls int
        +cached bool
    }

    class Report {
        <<contract frozen>>
        +report_id str
        +opponent Team
        +season int
        +weeks int[]
        +data_revision str
        +prompt_version str
        +status RunStatus
        +overview str
        +stat_tables StatTable[]
        +tendencies Tendency[]
        +observations Observation[]
        +agreements / conflicts / gaps
        +weak_evidence WeakEvidence[]
        +evidence EvidenceRef[]
        +agent_outputs AgentOutput[]
    }

    AgentFinding <|-- Tendency
    AgentFinding <|-- Observation
    AgentResult *-- AgentOutput
    AgentOutput --> AgentName
    AgentOutput --> SectionStatus
    AgentOutput *-- Tendency
    AgentOutput *-- Observation
    AgentOutput *-- EvidenceRef
    AgentFinding ..> EvidenceRef : cites by evidence_id
    SynthesisResult *-- Tendency
    SynthesisResult *-- Observation
    SynthesisResult *-- EvidenceRef
    VerifierClaim ..> AgentFinding : built from finding_id
    VerificationResult *-- VerifiedClaim
    VerifiedClaim --> ClaimVerdict
    VerifiedContent *-- Tendency
    VerifiedContent *-- Observation
    ReportRun o-- Report
    ReportRun o-- AgentResult
    ReportRun o-- SynthesisResult
    ReportRun o-- VerificationResult
    ReportRun o-- VerifiedContent
    Report *-- AgentOutput
```

## 3. Section status lifecycle (per agent section)

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> RUNNING : fan-out / synthesis starts
    RUNNING --> COMPLETED : output passes _agent_problem checks
    RUNNING --> UNAVAILABLE : no index/media, retrieval failed grounding,<br/>or verification withheld SYN findings
    RUNNING --> FAILED : exception or invalid output
    RUNNING --> TIMED_OUT : exceeded agent_timeout_seconds
    COMPLETED --> UNAVAILABLE : SYN only, when verification fails
    COMPLETED --> [*]
    UNAVAILABLE --> [*]
    FAILED --> [*] : STA FAILED = hard run failure,<br/>BRA/CQA/SYN = degraded report
    TIMED_OUT --> [*]
```
