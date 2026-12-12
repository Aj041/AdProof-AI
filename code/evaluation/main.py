"""Report observable agent execution and conservatively flag unverified claims."""
from __future__ import annotations

import argparse
import json
import sys
import os
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from code.agent.output import validate_output_row, _comparison_rows, _decision_metrics, _json_text
from code.engine import BudgetAllocator, CandidateBuilder, ConstraintExtractor, PlanValidator
from code.tools import AgentTools, CampaignRepository
from code.agent.provider import ProviderConfig, create_llm_client
from code.evaluation.semantic import semantic_review

ROOT = Path(__file__).resolve().parents[2]


def evaluate(run_dir, report_dir, client_factory=None):
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    verdicts = ['# Evaluation', '', 'Cutoff-visible records and reconstructed decisions are checked deterministically; semantic findings are model assessments and unresolved evidence is not passed.', '']
    usage_lines = ['# Token usage and cost', '']
    totals = {'calls': 0, 'input': 0, 'output': 0}
    cost = Decimal(0)
    incomplete = False
    models = set()
    breakdown = {}
    def add_breakdown(usage, role):
        key = (role, usage['provider'], usage['model'])
        group = breakdown.setdefault(key, {'calls': 0, 'retries': 0, 'input': 0, 'output': 0, 'cost': Decimal(0), 'incomplete': False})
        group['calls'] += usage['model_calls']
        group['retries'] += usage['retries']
        for direction in ('input', 'output'):
            token = usage[direction + '_tokens']
            group[direction] += token['provider_reported'] + token['estimated']
            group['incomplete'] |= bool(token['unavailable_calls'])
        if usage.get('estimated_cost_usd') is None:
            group['incomplete'] = True
        else:
            group['cost'] += Decimal(usage['estimated_cost_usd'])
    structured = []
    with CampaignRepository(ROOT) as repository:
        tools = AgentTools(repository)
        for case_id in manifest['case_ids']:
            path = run_dir / 'cases' / f'{case_id}.json'
            if not path.exists():
                incomplete = True
            record = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            result = record.get('result') or {}
            attempt_paths = sorted((run_dir / 'attempts' / case_id).glob('*.jsonl'))
            if not attempt_paths:
                incomplete = True
            for attempt_path in attempt_paths:
                events = []
                for line in attempt_path.read_text(encoding='utf-8').splitlines():
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        incomplete = True
                starts = sum(event['event'] == 'started' for event in events)
                recorded = [event['usage'] for event in events if event['event'] == 'recorded']
                incomplete |= starts != len(recorded)
                totals['calls'] += max(0, starts - len(recorded))
                usage = recorded[-1] if recorded else None
                if not usage:
                    continue
                models.add((usage['provider'], usage['model']))
                add_breakdown(usage, 'agent')
                totals['calls'] += usage['model_calls']
                for direction in ('input', 'output'):
                    tokens = usage[direction + '_tokens']
                    totals[direction] += tokens['provider_reported'] + tokens['estimated']
                    incomplete |= bool(tokens['unavailable_calls'])
                if usage.get('estimated_cost_usd') is None:
                    incomplete = True
                else:
                    cost += Decimal(usage['estimated_cost_usd'])
            issues = []
            semantic = None
            if not path.exists():
                issues.append('execution record missing')
            if record.get('error'):
                issues.append('execution error: ' + record['error'])
            calls = result.get('tool_calls', [])
            names = {call['name'] for call in calls if call.get('succeeded')}
            for required in ('get_campaign_brief', 'get_eligible_scopes'):
                if required not in names:
                    issues.append('missing recorded retrieval: ' + required)
            if not result.get('validation', {}).get('valid'):
                issues.append('recorded plan validation failed or unavailable')
            if result.get('status') != 'validated':
                issues.append('agent status: ' + str(result.get('status', 'unavailable')))
            try:
                bundle = tools.build_evidence_bundle(case_id, manifest['source'])
                row = result['output_row']
                validate_output_row(row, bundle)
                constraints = ConstraintExtractor().extract(bundle)
                candidates = CandidateBuilder().build(bundle, constraints)
                expected = BudgetAllocator().allocate(bundle, constraints, candidates)
                independent = PlanValidator().validate(bundle, constraints, expected)
                if not independent.valid:
                    issues.append('reconstructed plan failed independent validation')
                expected_allocations = [{'ad_variant_id': a.ad_id, 'scope': {'scope_id': a.scope_id}, 'allocation_usd': a.allocation_usd} for a in expected.allocations]
                if json.loads(row['allocations_json']) != json.loads(_json_text(expected_allocations)) or Decimal(row['unallocated_budget_usd']) != expected.unallocated_budget_usd:
                    issues.append('allocations differ from independently reconstructed plan')
                if json.loads(row['decision_metrics_json']) != json.loads(_json_text(_decision_metrics(bundle, expected.candidates))):
                    issues.append('metrics differ from cutoff-visible reconstruction')
                comparisons = json.loads(row['comparisons_json'])
                actual_completed = [c for c in comparisons if c.get('status') != 'proposed']
                if actual_completed != json.loads(_json_text(_comparison_rows(bundle, constraints))):
                    issues.append('completed comparison differs from reconstructed evidence')
                if client_factory is not None:
                    semantic_dir = run_dir / 'evaluation_attempts' / case_id
                    semantic_dir.mkdir(parents=True, exist_ok=True)
                    number = max((int(p.stem) for p in semantic_dir.glob('*.jsonl') if p.stem.isdigit()), default=0) + 1
                    try:
                        semantic = semantic_review(bundle, row, tools, client_factory(), semantic_dir / f'{number:06d}.jsonl', result.get('plan_review', {}).get('creative_observations', ()))
                    except Exception as error:
                        issues.append('semantic evaluation unavailable: ' + type(error).__name__)
                else:
                    issues.append('semantic evaluation not run')
            except Exception as error:
                issues.append('output check failed: ' + type(error).__name__)
            deterministic_issues = list(issues)
            if semantic:
                for category, finding in semantic.items():
                    if finding['status'] != 'pass':
                        issues.append(f"{category}: {finding['status']} — {finding['reason']} ({', '.join(finding['evidence_refs'])})")
            status = 'FAIL' if semantic and any(item['status'] == 'fail' for item in semantic.values()) else ('REVIEW' if issues else 'PASS')
            dimensions = {
                'evidence': {'status': 'review' if deterministic_issues or not semantic else 'pass', 'reasons': deterministic_issues or ['Cutoff-bound source IDs and retrieval checked.'], 'evidence_refs': [case_id]},
                'reasoning': {'status': 'review' if issues else 'pass', 'reasons': issues or ['Semantic reasoning checks passed.'], 'evidence_refs': sorted({ref for item in (semantic or {}).values() for ref in item['evidence_refs']}) or [case_id]},
                'decision': {'status': 'review' if issues else 'pass', 'reasons': issues or ['Reconstructed allocation and guardrails passed.'], 'evidence_refs': [case_id]},
            }
            structured.append({'case_id': case_id, 'verdict': status, 'dimensions': dimensions,
                               'deterministic_issues': deterministic_issues, 'semantic_findings': semantic})
            detail = '; '.join(issues) if issues else 'deterministic checks and all semantic categories passed'
            if semantic:
                detail += '; semantic checks: ' + '; '.join(f"{name}={item['status']}: {item['reason']} [{', '.join(item['evidence_refs'])}]" for name, item in semantic.items())
            verdicts.append(f'- {case_id}: {status} — {detail}.')
    eval_calls = 0
    eval_retries = 0
    for case_id in manifest['case_ids']:
        for attempt_path in sorted((run_dir / 'evaluation_attempts' / case_id).glob('*.jsonl')):
            events = []
            for line in attempt_path.read_text(encoding='utf-8').splitlines():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    incomplete = True
            starts = sum(event.get('event') == 'started' for event in events)
            recorded = [event['usage'] for event in events if event.get('event') == 'recorded']
            incomplete |= starts != len(recorded)
            unknown = max(0, starts - len(recorded))
            totals['calls'] += unknown
            eval_calls += unknown
            if not recorded:
                continue
            usage = recorded[-1]
            models.add((usage['provider'], usage['model']))
            add_breakdown(usage, 'evaluator')
            totals['calls'] += usage['model_calls']
            eval_calls += usage['model_calls']
            eval_retries += usage['retries']
            for direction in ('input', 'output'):
                tokens = usage[direction + '_tokens']
                totals[direction] += tokens['provider_reported'] + tokens['estimated']
                incomplete |= bool(tokens['unavailable_calls'])
            if usage.get('estimated_cost_usd') is None:
                incomplete = True
            else:
                cost += Decimal(usage['estimated_cost_usd'])
    n = len(manifest['case_ids'])
    usage_lines += [f'Requests in run: {n}', f'Models: {sorted(models)}', f"Model calls: {totals['calls']}", f'Evaluator calls: {eval_calls}', f'Evaluator retries: {eval_retries}',
                    f"Known input tokens: {totals['input']}", f"Known output tokens: {totals['output']}",
                    f"Known total tokens: {totals['input'] + totals['output']}",
                    f"Known tokens per request: {(totals['input'] + totals['output']) / n if n else 0:.2f}",
                    f'Known estimated cost USD: {cost}',
                    f'Estimated total and per-request cost: {"unavailable" if incomplete else str(cost) + " / " + str(cost / n if n else 0)}',
                    'Known counts may include estimates; unavailable usage is excluded. See per-case records for provenance.']
    usage_lines += ['', 'Per-model known usage:']
    for (role, provider, model), group in sorted(breakdown.items()):
        usage_lines.append(f"- {role} / {provider} / {model}: calls={group['calls']}, retries={group['retries']}, input={group['input']}, output={group['output']}, estimated cost USD={'unavailable' if group['incomplete'] else group['cost']}")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / 'evaluation.md').write_text('\n'.join(verdicts) + '\n', encoding='utf-8')
    (report_dir / 'verdicts.json').write_text(json.dumps(structured, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (report_dir / 'usage_report.md').write_text('\n'.join(usage_lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--deterministic-only', action='store_true', help='do not call a semantic evaluator; mark unchecked claims for review')
    args = parser.parse_args()
    factory = None
    if not args.deterministic_only:
        config = ProviderConfig.from_env()
        config = replace(config, model=os.environ.get('EVAL_MODEL', config.model),
                         input_price_per_million=Decimal(os.environ['EVAL_INPUT_PRICE_PER_MILLION']) if os.environ.get('EVAL_INPUT_PRICE_PER_MILLION') else config.input_price_per_million,
                         output_price_per_million=Decimal(os.environ['EVAL_OUTPUT_PRICE_PER_MILLION']) if os.environ.get('EVAL_OUTPUT_PRICE_PER_MILLION') else config.output_price_per_million)
        if not os.environ.get(config.api_key_env):
            parser.error(f'missing credentials in {config.api_key_env}')
        factory = lambda: create_llm_client(config)
    evaluate(args.run_dir, args.report_dir, factory)


if __name__ == '__main__':
    main()
