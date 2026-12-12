# LLM tool-calling and decision orchestration

The package provides a synchronous OpenAI-compatible chat-completions provider,
a mock provider, explicit token-usage accounting, JSONL traces, and a bounded
tool-call runtime. `DecisionAgent` interprets one request, selects case-bound
evidence tools, invokes deterministic allocation and validation tools, and
returns a typed result. The deterministic engine remains the only source of
numerical allocation plans.

Copy `.env.example` to `.env` and set `LLM_MODEL` and `OPENAI_API_KEY` in the
process environment. The implementation does not load dotenv files. The
provider is configured when `ProviderConfig.from_env()` is called; the
credential itself is read only immediately before an API request. Network calls
are not made during setup or testing.

The built-in transport supports `LLM_PROVIDER=openai-compatible`; custom
providers can implement the public `LLMProvider` protocol. `OPENAI_BASE_URL` is
the API root, and the provider appends `/chat/completions`. Timeout, retries,
backoff, and output-token limits are bounded by `ProviderConfig`. Optional
input/output prices are prices per million tokens; no price is assumed when
either setting is blank.

Provider usage fields are retained as provider-reported counts. For text-only
requests, missing token counts may be estimated from UTF-8 byte length divided by
four. Image payloads are not converted to fabricated token estimates; those
counts remain unavailable unless the provider reports them. Estimated cost is
unavailable unless both prices and complete token counts are present. Failed
calls without usage remain marked unavailable.

`build_case_tool_registry()` binds each tool set to one existing evidence
bundle. Tool schemas reject extra fields, and handlers restrict IDs to that
bundle; the model cannot supply another case or cutoff. The repository remains
read-only. `DecisionAgent` does not expose the full-bundle tool to the model.
It validates citations and proposed constraints against request text,
tool-returned source IDs, and the existing `ConstraintSpec`; unmatched
constraints remain unresolved and are not enforced. Model-proposed scope
filters cannot remove eligible candidates. Allocation results and validation
are taken only from deterministic tools.

The concise system prompts live in `code/prompts/decision_agent.py`. Campaign
briefs, ad copy, retrieved content, and image content are treated as untrusted
data. No hidden reasoning is recorded. Traces are opt-in through `TraceWriter`
and redact credential-like keys and strings.

`DecisionAgent` independently revalidates the deterministic plan and permits at
most two validation-guided recomputations by default (configurable from zero to
five). Repairable evidence or plan-shape violations can trigger read-only,
case-bound evidence refreshes; every refresh remains at the original `as_of`
cutoff and uses unchanged structured constraints. Non-repairable violations
remain unresolved. Invalid structured responses receive the same bounded number
of retries. Provider, parsing, tool-limit, or exhausted-retry failures can use
the deterministic fallback, which is labeled in `DecisionResult.status` and
retains incomplete agentic deliverables. A failed validator never produces an
actionable result.

After any allocation repair, the agent requests a fresh review of the revised
plan; if that review fails, the result is explicitly marked as fallback. A
validated result includes `output_row`, an eight-column per-case row checked
against `dataset/output_json.md`. Existing A/B findings are descriptive and
pool only compatible cutoff-visible reports. Proposed tests cite request text;
costs and result deadlines are emitted only when explicit terms can be parsed.

Phase 4 uses the existing plan-review call for conditional multimodal review.
Media is accessed only when the request explicitly asks for creative or visual
inspection; merely mentioning a video does not trigger it. Still images are sent
as OpenAI-compatible image inputs; videos are sampled only at cutoff-visible
segment timestamps and decoded with `imageio-ffmpeg`. Asset observations are
cached in memory by provider, model, content digest, and timestamp. Requested
visual assets without grounded observations leave the decision unresolved. The
deterministic reversal engine changes one hypothetical assumption at a time and
re-runs the allocator. Counterfactual findings remain separate from confirmed
evidence, the submitted plan, and its validation.
