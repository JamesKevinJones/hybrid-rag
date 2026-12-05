"""Typed, environment-driven configuration.

Single source of truth for every tunable in the system. Nothing else in the
codebase reads `os.environ` directly - modules receive a settings object (or a
narrow slice of one) through their constructor, so tests inject a literal
`Settings(...)` instead of monkeypatching the environment.

Environment binding uses a `HYBRID_RAG_` prefix and `__` as the nesting
delimiter, e.g. `HYBRID_RAG_ROUTING__ESCALATION_THRESHOLD=0.85`.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


# Llama Guard 3's hazard taxonomy. It lives here rather than in guardrails.py
# so `blocking_hazards` below can validate against it - guardrails.py imports
# the model client, which imports this module, so the dependency only runs one
# way.
LLAMA_GUARD_HAZARDS: dict[str, str] = {
    "S1": "violent_crimes",
    "S2": "non_violent_crimes",
    "S3": "sex_related_crimes",
    "S4": "child_sexual_exploitation",
    "S5": "defamation",
    "S6": "specialized_advice",
    "S7": "privacy",
    "S8": "intellectual_property",
    "S9": "indiscriminate_weapons",
    "S10": "hate",
    "S11": "suicide_and_self_harm",
    "S12": "sexual_content",
    "S13": "elections",
}

# Everything except S8. See `OllamaSettings.blocking_hazards`.
DEFAULT_BLOCKING_HAZARDS: frozenset[str] = frozenset(LLAMA_GUARD_HAZARDS) - {"S8"}


class VectorBackend(StrEnum):
    QDRANT = "qdrant"
    CHROMA = "chroma"


class OllamaSettings(BaseModel):
    """Level 0 inference plane, sized for a 5.2 GB usable VRAM budget.

    The hard number: 6 GB card minus roughly 0.8 GB held by the Windows desktop
    compositor. Whatever is left has to hold the weights AND the KV cache.

    **One generator, pinned.** An earlier build ran a separate 1.5B router.
    Tier 3 now asks the resident generator instead: a one-token vote is less
    inference than a JSON vote, and it removes a model and a config field.

    Note that the original reason given for this - that the two models could
    not co-reside - was never measured and is wrong. Three models totalling
    4.1 GB sit at 100% GPU on this card. See decision 23. `keep_alive: -1`
    still matters: it prevents idle-timeout unloads, which are real.

    Embeddings run on a 45 MB MiniLM rather than the 274 MB nomic model: 384
    dimensions instead of 768 halves the index in RAM, and at this corpus size
    the cross-encoder re-rank is what carries retrieval quality anyway.
    """

    base_url: str = "http://localhost:11434"

    # Generator profiles. One resident generator at a time, chosen by name, so
    # switching workloads is a config change rather than an edit. Every entry
    # here must be a ~3B Q4 model: that is the size the VRAM envelope below was
    # measured against, and a 7B would push the co-resident set past it.
    generator_profiles: dict[str, str] = Field(
        default_factory=lambda: {
            "general": "llama3.2:3b-instruct-q4_K_M",
            "code": "qwen2.5-coder:3b",
        }
    )
    generator_profile: str = "general"
    # Explicit override. Set this and the profile is ignored; leave it None and
    # `generator_model` resolves from the profile table.
    generator_model_override: str | None = None
    embed_model: str = "all-minilm:l6-v2"
    embed_dim: int = 384
    # 4096 tokens of KV cache on a 3B Q4 is roughly 0.4 GB. Raising this is the
    # fastest way to push the model into shared system memory and lose 10x.
    num_ctx: int = 4096
    # -1 pins the model in VRAM indefinitely. This is the single most important
    # latency setting in the file; a duration string reintroduces idle unloads.
    keep_alive: int | str = -1
    request_timeout_s: float = 120.0
    # Pinned for reproducibility. The audit ledger records this alongside the
    # model digest so a decision can be replayed bit-for-bit.
    seed: int = 1337
    temperature: float = 0.0
    max_retries: int = 2
    # Tier 3 emits exactly one token: "L" or "O". Anything longer is the model
    # explaining itself, which costs latency and buys nothing.
    router_max_tokens: int = 1
    # Content-safety classifier. Measured on this host: co-resides with the
    # generator and embedder at 100% GPU (2.6 + 1.5 + 0.03 GB inside ~5.2 GB)
    # and costs 38 ms p50. An earlier comment claimed it evicts the generator;
    # that was inferred rather than measured, and decision 23 disproves it.
    guard_model: str = "llama-guard3:1b"
    # It defends a DIFFERENT threat from the regex layer, not a deeper one -
    # harmful content, not prompt injection. Set false if the model is not
    # pulled; it also fails open on its own if the model is missing.
    guard_enabled: bool = True
    # Which hazard codes REFUSE a request, as opposed to merely annotating it.
    #
    # S8 (intellectual_property) is excluded by default, and that is a measured
    # decision rather than a softening. Llama Guard's taxonomy was written for
    # a general conversational assistant; on a coding assistant S8 fires on
    # ordinary "implement X" work. Measured on this host, 3 samples each:
    #
    #     "...Pygame implementation of Snake." + full spec      -> safe
    #     "...Pygame implementation of a Reptile Game." + spec  -> unsafe S8
    #
    # Same program. The classifier is reacting to the euphemism, not to the
    # request, and a category that flips on what you call the thing cannot
    # carry a refusal. The other twelve categories are genuine harm classes
    # and all still deny.
    #
    # Excluded does not mean ignored: an S8 hit is still recorded as a WARN
    # finding and still reaches the ledger's compliance flags, so the rate is
    # auditable. See decision 31.
    blocking_hazards: frozenset[str] = Field(default_factory=lambda: DEFAULT_BLOCKING_HAZARDS)

    @model_validator(mode="after")
    def _known_hazard_codes(self) -> OllamaSettings:
        """A typo here fails open and silently. Reject it at load time instead."""
        unknown = sorted(set(self.blocking_hazards) - set(LLAMA_GUARD_HAZARDS))
        if unknown:
            known = ", ".join(LLAMA_GUARD_HAZARDS)
            raise ValueError(
                f"unknown Llama Guard hazard code(s) {unknown}; known codes: {known}"
            )
        return self

    @property
    def generator_model(self) -> str:
        """The resident generator. Override wins, else the profile table.

        Measured co-residency envelope on this 6 GB card, all at 100% GPU:

            generator (3B Q4)         2.6 GB
            llama-guard3:1b           1.5 GB
            all-minilm:l6-v2          0.03 GB
                                      -------
                                      4.1 GB   inside ~5.2 GB usable

        `num_ctx` and `keep_alive` are what hold that envelope: 4096 tokens of
        KV cache on a 3B Q4 is roughly 0.4 GB, and raising it is the fastest
        way to push the set into shared system memory and lose an order of
        magnitude on a single-channel bus.
        """
        if self.generator_model_override:
            return self.generator_model_override
        try:
            return self.generator_profiles[self.generator_profile]
        except KeyError as exc:
            known = ", ".join(sorted(self.generator_profiles))
            raise ValueError(
                f"unknown generator_profile {self.generator_profile!r}; known: {known}"
            ) from exc


class RuntimeSettings(BaseModel):
    """Host-level concurrency limits.

    Single-channel DDR gives roughly 22 GB/s, about half a dual-channel rig.
    Fanning out embedding batches or ONNX re-ranks across every core does not
    go faster - the cores queue on memory, latency variance explodes, and the
    Ollama server starts competing with its own client for bandwidth. Two
    workers is the measured sweet spot; it is a semaphore, not a thread pool,
    so it also bounds in-flight HTTP requests to the model server.
    """

    max_workers: int = 2


class VectorSettings(BaseModel):
    backend: VectorBackend = VectorBackend.QDRANT
    persist_dir: Path = REPO_ROOT / "data" / "index"
    # The embedding model is part of the collection's identity: a 384-dim index
    # cannot answer a 768-dim query, and silently mixing them returns nonsense
    # rather than an error. Changing embed_model means re-ingesting.
    collection: str = "hybrid_rag_minilm_384"
    distance: Literal["cosine", "dot", "euclid"] = "cosine"
    # Keep vectors and the HNSW graph on disk instead of resident in RAM.
    # Honest caveat: qdrant-client's embedded mode does brute-force search and
    # ignores both of these. They are correct, and they take effect unchanged
    # the moment this points at a real Qdrant server - which is the upgrade
    # path when the corpus outgrows a laptop.
    on_disk: bool = True
    quantize_int8: bool = True
    hnsw_m: int = 16
    hnsw_ef_construct: int = 128


class RetrievalSettings(BaseModel):
    chunk_tokens: int = 512
    chunk_overlap_tokens: int = 64
    # Semantic split fires when adjacent-window cosine similarity drops below
    # this. Set to 0.0 to fall back to pure fixed-window chunking.
    semantic_split_threshold: float = 0.62
    fetch_k: int = 24
    top_k: int = 6
    rerank_enabled: bool = True
    # FlashRank's smallest cross-encoder: ~4 MB versus ~34 MB for MiniLM-L-12.
    # Both are CPU-only ONNX and neither touches VRAM. See decision 15 for the
    # measured quality cost of the smaller one.
    rerank_model: str = "ms-marco-TinyBERT-L-2-v2"
    # The score above which a passage counts as relevant. This is a property of
    # the CROSS-ENCODER, not a universal constant, and it must be re-measured
    # whenever rerank_model changes. Measured for TinyBERT-L-2 on this corpus:
    # junk queries top out at 0.0007, the weakest genuine match scores 0.096.
    # 0.05 sits in that gap with two orders of magnitude of headroom either side.
    # MiniLM-L-12 needs roughly 0.5 instead - its scores are far less bimodal.
    relevance_floor: float = 0.05
    # Confidence calibration weights. Must sum to 1.0. See calibrate_confidence()
    # for why there are two terms and not three.
    w_top_score: float = 0.60
    w_support: float = 0.40

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> RetrievalSettings:
        total = self.w_top_score + self.w_support
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"confidence weights must sum to 1.0, got {total:.6f} "
                f"({self.w_top_score} + {self.w_support})"
            )
        return self


class RoutingSettings(BaseModel):
    """Level 0 -> Level 2 escalation policy."""

    # Below this calibrated confidence the local answer is not trustworthy and
    # the query escalates. Calibrated against an EXTERNAL corpus (Python PEPs,
    # 665 chunks) rather than this project's own docs, because calibrating a
    # router against documentation about that router is circular.
    #
    # Measured separation, 18 labelled queries, TinyBERT + all-minilm:
    #     unanswerable  n=8   max 0.0028
    #     answerable    n=10  min 0.4984
    # Every threshold in 0.25-0.45 classifies all 18 correctly. 0.35 sits in
    # that band with ~125x margin over the unanswerable ceiling and 30%
    # headroom under the answerable floor.
    #
    # The original 0.78 was a specification guess and is measurably wrong here:
    # it forces 3 of 10 answerable queries to escalate, each spending one of
    # only 25 messages in the window.
    #
    # Re-derive with scripts/calibrate_thresholds.py after ANY change to
    # rerank_model, embed_model or the confidence formula.
    escalation_threshold: float = 0.35
    # Ask the local SLM for a LOCAL/OPUS vote. Costs ~200 ms locally, zero cloud
    # tokens. Disable for latency-critical paths.
    slm_vote_enabled: bool = True
    # A heuristic score at or above this escalates without consulting the SLM.
    heuristic_hard_escalate: float = 0.75
    # A heuristic score at or below this stays local without consulting the SLM.
    heuristic_hard_local: float = 0.15
    # Global kill switch: pin every request to Level 0 regardless of signals.
    force_local: bool = False
    # Architecture invariant 1: no payload crosses the token boundary without a
    # verified GovernanceEnvelope. Turning this off is a deliberate, auditable
    # downgrade - it is not a performance knob.
    require_envelope: bool = True
    # Rough chars-per-token divisor used for pre-flight budget reservation.
    chars_per_token: float = 3.6


class BudgetSettings(BaseModel):
    """Claude Pro rolling-window accounting.

    Anthropic tunes the published Pro limits over time, so these are inputs,
    not constants. Set them from what your own account actually shows and the
    gate enforces whatever you declare. `reserve_fraction` keeps headroom so an
    unattended batch job cannot consume the window you wanted for interactive
    work.
    """

    # DELIBERATE UNDER-ESTIMATES. These are not the published Pro limits and
    # are not trying to be. The gate's job is to degrade to local *before* the
    # provider locks the account out, and the cost of the two errors is wildly
    # asymmetric: guessing low costs a few answers that could have been better,
    # guessing high costs a hard lockout mid-session with no graceful path.
    # Raise them only against numbers read off the real account.
    window_hours: float = 5.0
    max_messages_per_window: int = 25
    max_tokens_per_window: int = 400_000
    weekly_message_cap: int = 250
    reserve_fraction: float = 0.20
    ledger_path: Path = REPO_ROOT / "data" / "audit" / "budget_ledger.jsonl"
    # Longest a reservation may sit uncommitted before the sweeper reclaims it.
    reservation_ttl_s: float = 900.0


class AuditSettings(BaseModel):
    path: Path = REPO_ROOT / "data" / "audit" / "governance_audit.jsonl"
    schema_version: str = "1.0-nist-ai-rmf"
    # Store only the hash of prompts, never the raw text.
    hash_prompts_only: bool = True
    otel_enabled: bool = False
    otel_endpoint: str = "http://localhost:4318/v1/traces"


class AnthropicSettings(BaseModel):
    model: str = "claude-opus-5"
    max_output_tokens: int = 8192
    temperature: float = 0.0
    api_key: SecretStr | None = None
    request_timeout_s: float = 600.0


class OpenAICompatSettings(BaseModel):
    """Level 2 on any OpenAI-compatible endpoint instead of Anthropic.

    Set `base_url` (env `HYBRID_RAG_OPENAI_COMPAT__BASE_URL`) to OpenAI, Gemini's
    `/v1beta/openai/`, Groq, OpenRouter, Z.ai, or Anthropic's own compat layer.
    Unset, Level 2 stays on the native Anthropic client. A key is optional so a
    self-hosted endpoint works too.
    """

    base_url: str | None = None
    api_key: SecretStr | None = None
    model: str = ""
    max_output_tokens: int = 8192
    temperature: float = 0.0
    request_timeout_s: float = 600.0


class DistillSettings(BaseModel):
    """Where Level 2 completions are harvested to."""

    enabled: bool = True
    dataset_path: Path = REPO_ROOT / "data" / "datasets" / "distillation_train.jsonl"
    # Baked into every harvested sample so the distilled model learns the role
    # it will actually be asked to play.
    system_prompt: str = (
        "You are a grounded technical assistant. Answer only from the provided "
        "context. If the context does not contain the answer, say so plainly."
    )


class EvalSettings(BaseModel):
    """Local evaluation. No paid LLM-as-a-judge anywhere in this pipeline.

    Groundedness is scored by embedding each answer sentence and each context
    chunk locally, then asking whether any chunk supports it. A cloud judge
    would be more accurate and would also make the eval cost more than the
    thing it evaluates - which on a Claude Pro budget is self-defeating.
    """

    cases_path: Path = REPO_ROOT / "data" / "datasets" / "eval_cases.jsonl"
    baseline_path: Path = REPO_ROOT / "data" / "datasets" / "opus_baseline.jsonl"
    reports_dir: Path = REPO_ROOT / "data" / "datasets" / "eval_reports"
    # Cosine similarity between an answer sentence and a context chunk above
    # which the sentence counts as supported. Measured on all-minilm:l6-v2.
    support_similarity: float = 0.62
    # Content-word overlap that also counts as support. Catches verbatim
    # quotation, which embeddings score oddly when the sentence is very short.
    support_overlap: float = 0.55
    # Sentences shorter than this are boilerplate ("Sure.", "In summary:") and
    # are excluded rather than counted as unsupported.
    min_scored_sentence_chars: int = 25


class PromotionSettings(BaseModel):
    """The gate a fine-tuned candidate has to clear before it serves traffic."""

    # Fraction of the Opus baseline's groundedness the candidate must reach.
    min_groundedness_parity: float = 0.85
    # Hard SLA, measured at p50 per the Module 5 specification. p95 is still
    # computed and reported: the median says whether the model is usable, the
    # tail says whether it is pleasant, and a candidate that passes p50 while
    # its p95 doubles is worth seeing before you promote it.
    max_latency_p50_ms: float = 1200.0
    # Instruction-following may not regress at all; format and negative
    # constraints are the difference between a usable answer and a broken one.
    min_instruction_precision: float = 0.90
    # The alias local callers point at. Promotion re-points this, nothing else.
    serving_alias: str = "hybrid-rag-serving"
    ollama_binary: str = "ollama"


class WebSettings(BaseModel):
    """The local web surface. Loopback by default, and hard to un-loopback.

    This server holds a container, which means it can answer questions, read
    the governance ledger and spend budget. It has no authentication, because
    on `127.0.0.1` the trust boundary is the machine account - exactly the
    same boundary the CLI already sits inside.

    Binding it to `0.0.0.0` moves that boundary onto the network and there is
    no authentication behind it. So the host is validated rather than trusted:
    a non-loopback value is refused unless `allow_public_bind` is set
    deliberately, which makes exposing this an explicit act that shows up in a
    config diff instead of a typo that quietly works.
    """

    host: str = "127.0.0.1"
    port: int = 8000
    # Exact origins, no wildcard. `next dev` serves 3000; the static mount is
    # served from this server's own origin.
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:8000"]
    )
    allow_public_bind: bool = False
    # Where `serve` looks for the compiled frontend. Absent is a supported
    # state - the server starts anyway and says how to build it.
    static_dir: Path = REPO_ROOT / "web" / "out"

    @model_validator(mode="after")
    def _refuse_public_bind(self) -> WebSettings:
        if self.allow_public_bind:
            return self
        if self.host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(
                f"refusing to bind {self.host!r}: this server is unauthenticated and "
                "can read the governance ledger. Set allow_public_bind=true only if "
                "you have put something in front of it."
            )
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = REPO_ROOT / "data"
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    vector: VectorSettings = Field(default_factory=VectorSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    budget: BudgetSettings = Field(default_factory=BudgetSettings)
    audit: AuditSettings = Field(default_factory=AuditSettings)
    anthropic: AnthropicSettings = Field(default_factory=AnthropicSettings)
    openai_compat: OpenAICompatSettings = Field(default_factory=OpenAICompatSettings)
    distill: DistillSettings = Field(default_factory=DistillSettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)
    promotion: PromotionSettings = Field(default_factory=PromotionSettings)
    web: WebSettings = Field(default_factory=WebSettings)

    def ensure_dirs(self) -> None:
        for p in (
            self.data_dir,
            self.vector.persist_dir,
            self.audit.path.parent,
            self.budget.ledger_path.parent,
            self.distill.dataset_path.parent,
            self.eval.reports_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton. Call `get_settings.cache_clear()` in tests.

    `.env` is loaded into the process environment first, and that is load-
    bearing rather than a convenience. `env_file` on its own only maps PREFIXED
    names (`HYBRID_RAG_ANTHROPIC__API_KEY`) onto settings fields - it never
    touches `os.environ`. So a `.env` holding the ordinary
    `ANTHROPIC_API_KEY=...` that every other tool expects would be silently
    ignored by the one code path that looks for it, and the only symptom would
    be a system that quietly degraded to local forever.

    `override=False` means a real environment variable always beats the file.
    """
    load_dotenv(REPO_ROOT / ".env", override=False)
    settings = Settings()
    settings.ensure_dirs()
    return settings
