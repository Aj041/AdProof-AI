"""Focused checks for case isolation and preflight safeguards."""
import unittest
import tempfile
import json
import csv
from pathlib import Path
from unittest.mock import MagicMock, patch

from code.main import main, run_case
from code.evaluation.main import evaluate
from code.agent import LLMClient, MockProvider, UsageTracker, ChatResponse
from code.agent.contracts import ProviderUsage
from code.agent.creative import PreparedCreativeInputs, VisualAssetInput
from code.evaluation.semantic import CATEGORIES, semantic_review
from code.agent.provider import ProviderResponseError
from code.tests import test_decision_agent as decision_tests
from code.tools import AgentTools
from code.agent import build_case_tool_registry


class RunnerTests(unittest.TestCase):
    @patch('code.main.CampaignRepository', side_effect=RuntimeError('failure'))
    @patch('code.main.create_llm_client')
    def test_case_failure_is_captured(self, client_factory, _repository):
        client_factory.return_value.usage_tracker.snapshot.side_effect = KeyError('missing')
        with tempfile.TemporaryDirectory() as directory:
            record = run_case('case_01', 'sample', Path(directory), MagicMock())
        self.assertEqual(record, {'case_id': 'case_01', 'error': 'RuntimeError', 'usage': None})

    def test_concurrency_is_bounded_before_provider_setup(self):
        with self.assertRaises(SystemExit):
            main(['--workers', '17', '--run-dir', 'unused', '--output', 'unused.csv'])

    def test_semantic_missing_media_and_fabricated_citation(self):
        fixture = decision_tests.DecisionAgentTests('test_end_to_end_interpretation_tool_selection_plan_and_validation')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        result, _ = fixture._run()
        findings = {category: {'status': 'pass', 'reason': 'Checked.', 'evidence_refs': ['case_01']} for category in CATEGORIES}
        def client(payload):
            return LLMClient(MockProvider([ChatResponse(json.dumps(payload), usage=ProviderUsage(10, 4))]), decision_tests._config(), UsageTracker())
        with tempfile.TemporaryDirectory() as temp, patch('code.evaluation.semantic.prepare_creative_inputs', return_value=PreparedCreativeInputs((), (), ())):
            checked = semantic_review(fixture.bundle, result.output_row, fixture.tools, client(findings), Path(temp) / 'one.jsonl')
            self.assertEqual(checked['creative_observations']['status'], 'unverifiable')
            self.assertEqual(checked['rationale_grounding']['status'], 'unverifiable')
            findings['causal_claims']['evidence_refs'] = ['fabricated_id']
            with self.assertRaises(ValueError):
                semantic_review(fixture.bundle, result.output_row, fixture.tools, client(findings), Path(temp) / 'two.jsonl')

    def test_mock_batch_resume_and_reports(self):
        fixture = decision_tests.DecisionAgentTests('test_end_to_end_interpretation_tool_selection_plan_and_validation')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        responses = []
        for request in fixture.repository.get_sample_requests()[:2]:
            fixture.request = request
            fixture.tools = AgentTools(fixture.repository)
            fixture.bundle = fixture.tools.build_evidence_bundle(request.case_id, 'sample')
            fixture.registry = build_case_tool_registry(fixture.bundle, fixture.tools)
            fixture.eligible_scopes = tuple(s for s in fixture.bundle.scopes if s.eligible is True)
            fixture.client_ads = tuple(a for a in fixture.bundle.client.ads if a.ad_source == 'campaign' and a.campaign_id == request.campaign_id)
            fixture.delivery_ids = [d.delivery_id for d in fixture.bundle.client.deliveries]
            responses.append(fixture._responses())
        responses.insert(1, [ProviderResponseError('mock failure')])
        clients = []
        def client_factory(config):
            client = LLMClient(MockProvider(responses.pop(0)), config, UsageTracker())
            clients.append(client)
            return client
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            argv = ['--source', 'sample', '--case', 'case_01', '--case', 'case_02', '--run-dir', str(folder / 'run'), '--output', str(folder / 'out.csv')]
            with patch('code.main.ProviderConfig.from_env', return_value=decision_tests._config()), patch('code.main.create_llm_client', side_effect=client_factory), patch.dict('os.environ', {'OPENAI_API_KEY': 'mock'}):
                self.assertEqual(main(argv), 1)
                self.assertFalse((folder / 'out.csv').exists())
                self.assertEqual(main(argv), 0)
            self.assertEqual(len(clients), 3)
            with (folder / 'out.csv').open(encoding='utf-8', newline='') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)
            self.assertTrue(list((folder / 'run' / 'traces').rglob('*.jsonl')))
            self.assertTrue(list((folder / 'run' / 'attempts').rglob('*.jsonl')))
            evaluate(folder / 'run', folder / 'reports')
            report = (folder / 'reports' / 'evaluation.md').read_text(encoding='utf-8')
            self.assertIn('case_01', report)
            self.assertIn('case_02', report)
            usage = (folder / 'reports' / 'usage_report.md').read_text(encoding='utf-8')
            self.assertIn('Model calls: 13', usage)
            self.assertIn('unavailable', usage)
            semantic_clients = []
            ids = iter(('case_01', 'case_02'))
            def semantic_client():
                case_id = next(ids)
                findings = {category: {'status': 'pass', 'reason': 'Evidence supports this finding.', 'evidence_refs': [case_id]} for category in CATEGORIES}
                if case_id == 'case_02':
                    findings['rationale_grounding'] = {'status': 'fail', 'reason': 'The claimed outcome is fabricated.', 'evidence_refs': [case_id]}
                provider = MockProvider([ChatResponse(json.dumps(findings), usage=ProviderUsage(100, 20))])
                client = LLMClient(provider, decision_tests._config(), UsageTracker())
                semantic_clients.append(client)
                return client
            asset = VisualAssetInput('ad_mock', 'mock.jpg', None, ('case_01',), 'data:image/jpeg;base64,YQ==', 'mock')
            with patch('code.evaluation.semantic.prepare_creative_inputs', return_value=PreparedCreativeInputs((asset,), (), ())):
                evaluate(folder / 'run', folder / 'reports', semantic_client)
            verdicts = json.loads((folder / 'reports' / 'verdicts.json').read_text(encoding='utf-8'))
            self.assertEqual(verdicts[1]['verdict'], 'FAIL')
            self.assertIn('fabricated', verdicts[1]['semantic_findings']['rationale_grounding']['reason'])
            self.assertTrue(any(part.get('type') == 'image_url' for part in semantic_clients[0].provider.requests[0].messages[1].content))
            usage = (folder / 'reports' / 'usage_report.md').read_text(encoding='utf-8')
            self.assertIn('Model calls: 15', usage)
            self.assertIn('Evaluator calls: 2', usage)
            record_path = folder / 'run' / 'cases' / 'case_01.json'
            record = json.loads(record_path.read_text(encoding='utf-8'))
            metrics = json.loads(record['result']['output_row']['decision_metrics_json'])
            metrics[0]['primary']['value'] = 999999
            record['result']['output_row']['decision_metrics_json'] = json.dumps(metrics)
            record_path.write_text(json.dumps(record), encoding='utf-8')
            ledger = folder / 'run' / 'attempts' / 'case_01' / '000002.jsonl'
            ledger.write_text('{"event":"started"}\n', encoding='utf-8')
            evaluate(folder / 'run', folder / 'reports')
            self.assertIn('metrics differ', (folder / 'reports' / 'evaluation.md').read_text(encoding='utf-8'))
            self.assertIn('Model calls: 16', (folder / 'reports' / 'usage_report.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
