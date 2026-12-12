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

Provider usage fields are retained as provider-reported counts. When a provider
omits counts, the configured estimator uses UTF-8 byte length divided by four
and labels those counts as estimates. Estimated cost is unavailable unless
both prices and complete token counts are present. Failed calls without usage
remain marked unavailable. Cache counters are available to callers, but this
package does not currently cache model responses.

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
briefs, ad copy, and retrieved content are treated as untrusted data. No hidden
reasoning is recorded. Traces are opt-in through `TraceWriter` and redact
credential-like keys and strings. Creative metadata and video-segment reports
can be retrieved, but this phase does not perform multimodal analysis.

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
Creative suggestions are limited to retrieved copy and CTA text. Requests that
require visual inspection remain unresolved rather than receiving invented
image or video observations.
