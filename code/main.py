"""Run cases through the agent, retaining resumable records and traces."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from code.agent import DecisionAgent, TraceWriter, build_case_tool_registry
from code.agent.output import OUTPUT_COLUMNS, validate_output_row
from code.agent.provider import ProviderConfig, create_llm_client
from code.agent.serialization import to_json_value
from code.tools import AgentTools, CampaignRepository

ROOT = Path(__file__).resolve().parents[1]


def run_case(case_id, source, directory, config):
    client = create_llm_client(config)
    attempts = directory / 'attempts' / case_id
    attempts.mkdir(parents=True, exist_ok=True)
    attempt = max((int(p.stem) for p in attempts.glob('*.jsonl') if p.stem.isdigit()), default=0) + 1
    ledger = attempts / f'{attempt:06d}.jsonl'
    def append(event):
        with ledger.open('a', encoding='utf-8', newline='\n') as out:
            out.write(json.dumps(event, ensure_ascii=False) + '\n')
            out.flush()
            os.fsync(out.fileno())
    original_complete = client.provider.complete
    def complete(*args, **kwargs):
        append({'event': 'started'})
        return original_complete(*args, **kwargs)
    client.provider.complete = complete
    original_record = client._record_attempt
    def record(*args, **kwargs):
        original_record(*args, **kwargs)
        append({'event': 'recorded', 'usage': to_json_value(client.usage_tracker.snapshot(case_id))})
    client._record_attempt = record
    try:
        with CampaignRepository(ROOT) as repository:
            tools = AgentTools(repository)
            bundle = tools.build_evidence_bundle(case_id, source)
            registry = build_case_tool_registry(bundle, tools)
            result = DecisionAgent(client, trace_writer=TraceWriter(directory / 'traces' / case_id / f'{attempt:06d}.jsonl')).run(bundle, registry)
            return {'case_id': case_id, 'result': to_json_value(result)}
    except Exception as error:
        try:
            usage = to_json_value(client.usage_tracker.snapshot(case_id))
        except KeyError:
            usage = None
        return {'case_id': case_id, 'error': type(error).__name__, 'usage': usage}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=('sample', 'scored'), default='scored')
    parser.add_argument('--case', action='append', help='case ID; repeat to select a pilot')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 16:
        parser.error('--workers must be between 1 and 16')
    config = ProviderConfig.from_env()
    if not os.environ.get(config.api_key_env):
        parser.error(f'missing credentials in {config.api_key_env}')
    with CampaignRepository(ROOT) as repository:
        requests = repository.get_sample_requests() if args.source == 'sample' else repository.get_scored_requests()
    available = {request.case_id for request in requests}
    selected = set(args.case) if args.case else available
    if not selected <= available:
        parser.error('unknown case ID(s): ' + ', '.join(sorted(selected - available)))
    ids = [request.case_id for request in requests if request.case_id in selected]
    if args.output.resolve() == (ROOT / 'output.csv').resolve() and (args.source != 'scored' or selected != available):
        parser.error('root output.csv is reserved for the complete scored run')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    records = args.run_dir / 'cases'
    records.mkdir(exist_ok=True)
    # Bind checkpoints to data, code and configuration to prevent mixing runs.
    digest = hashlib.sha256()
    for path in sorted((ROOT / 'code').rglob('*.py')):
        digest.update(str(path.relative_to(ROOT)).encode()); digest.update(path.read_bytes())
    for path in sorted((ROOT / 'dataset').rglob('*')):
        if path.is_file():
            digest.update(str(path.relative_to(ROOT)).encode()); digest.update(path.read_bytes())
    identity = {'source': args.source, 'case_ids': ids, 'provider': config.provider,
                'model': config.model, 'base_url': config.base_url, 'config': to_json_value(config),
                'content_sha256': digest.hexdigest()}
    manifest = args.run_dir / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != identity:
            raise SystemExit('Run directory does not match inputs or configuration; choose a new directory.')
    else:
        manifest.write_text(json.dumps(identity, indent=2), encoding='utf-8')
    def completed(case_id):
        path = records / f'{case_id}.json'
        if not path.exists():
            return False
        record = json.loads(path.read_text(encoding='utf-8'))
        result = record.get('result') or {}
        return result.get('status') == 'validated' and result.get('output_row') is not None
    pending = [case_id for case_id in ids if not completed(case_id)]
    def execute(case_id):
        try:
            record = run_case(case_id, args.source, args.run_dir, config)
        except Exception as error:
            record = {'case_id': case_id, 'error': type(error).__name__, 'usage': None}
        path = records / f'{case_id}.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
        temporary.replace(path)
        return record
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(execute, case_id): case_id for case_id in pending}
        for index, future in enumerate(as_completed(futures), 1):
            case_id = futures[future]
            record = future.result()
            print(f'{index}/{len(pending)} {case_id}: {record.get("error", record.get("result", {}).get("status"))}', flush=True)
    rows = []
    with CampaignRepository(ROOT) as repository:
        tools = AgentTools(repository)
        for case_id in ids:
            record = json.loads((records / f'{case_id}.json').read_text(encoding='utf-8'))
            row = record.get('result', {}).get('output_row')
            if row is None or record.get('result', {}).get('status') != 'validated':
                print(f'{case_id}: no validated output row; CSV not written', file=sys.stderr)
                return 1
            validate_output_row(row, tools.build_evidence_bundle(case_id, args.source))
            rows.append(row)
    with args.output.open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=OUTPUT_COLUMNS, lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
