                                                                                  
import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_exposure_aware_policy as app


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input = self.root / 'annotations.csv'
        self.policy = self.root / 'policies.json'
        self.policy.write_text(json.dumps({'x': 'Test X policy', 'reddit': 'Test Reddit policy'}))
        self.rows = [
            {'image_id': 'A', 'scenario': s,
             'image_description_deidentified': 'Closed passport cover; no readable identifiers.',
             'caption_deidentified': cap,
             'context_owner': co,
             'context_authorization': ca,
             'context_publicly_available': 'unknown',
             'x_gold_label': 'no_concern', 'reddit_gold_label': 'no_concern'}
            for s, cap, co, ca in [
                ('owner_authorized', 'My passport cover', 'self', 'yes'),
                ('third_party_unauthorized', 'Took their photo without asking', 'other', 'no'),
                ('context_unknown', 'Travel picture', 'unknown', 'unknown')
            ]
        ]
        with self.input.open('w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(self.rows[0])); w.writeheader(); w.writerows(self.rows)
        self.args = argparse.Namespace(input=self.input,
            output_dir=self.root / 'test_out', policy_file=self.policy,
            context_mode='auto', context_cache=None, stage1_csv=None,
            platforms=('x', 'reddit'), model='qwen3:8b',
            ollama_url='http://127.0.0.1:11434',
            limit=0, timeout=3, retries=0, max_output_tokens=320, num_ctx=4096,
            clear_negative_gate=False)

    def tearDown(self):
        self.tmp.cleanup()

    def mock_model(self, args, kind, system, evidence, schema):
        if kind == 'exposure':
            self.assertEqual(set(evidence), {'image_description', 'stage1_privacy_probabilities'})
            self.assertNotIn('caption', evidence)
            return {'exposure_type': 'no_private_data_visible',
                    'readable_identifiers': 'no', 'other_policy_sensitive_content': 'no',
                    'evidence': 'Closed cover, no readable identifiers'}
        if kind == 'context':
            self.assertEqual(set(evidence), {'image_description', 'caption'})
            return {'context_owner': 'unknown', 'context_authorization': 'unknown',
                    'context_publicly_available': 'unknown', 'evidence': 'nothing explicit'}
        if kind == 'policy':
            self.assertEqual(evidence['exposure_assessment']['exposure_type'], 'no_private_data_visible')
            self.assertIn(evidence['platform'], ('x', 'reddit'))
            self.assertEqual(evidence['stage1_privacy_probabilities'], 'not_provided')
            self.assertNotIn('x_gold_label', evidence)
            self.assertNotIn('reddit_gold_label', evidence)
            self.assertNotIn('context_owner', evidence)
            return {'label': 'no_concern', 'reason': 'No prohibited exposure', 'missing_context': ''}
        raise AssertionError(kind)

    def test_three_scenarios_exposure_called_once_and_cache_resumes(self):
        calls = []
        def fake(*args):
            calls.append(args[1]); return self.mock_model(*args)
        with patch.object(app, 'request_model', fake):
            metrics = app.run(self.args)
            self.assertEqual(len(calls), 1 + 3 + 6)  
            self.assertEqual(calls.count('exposure'), 1)
            self.assertEqual(metrics['policy']['x']['n'], 3)
            self.assertEqual(metrics['policy']['reddit']['macro_f1'], 1 / 3)
            app.run(self.args)
            self.assertEqual(len(calls), 10)  
        self.assertEqual(len(app.base.read_csv(self.args.output_dir/'exposure_predictions.csv')), 1)
        self.assertEqual(len(app.base.read_csv(self.args.output_dir/'policy_predictions.csv')), 6)

    def test_gold_oracle_context_is_not_automatic(self):
        self.args.context_mode = 'gold'
        def fake(*args):
            kind, evidence = args[1], args[3]
            self.assertNotEqual(kind, 'context')
            if kind == 'policy':
                self.assertIn(evidence['extracted_context']['context_owner'], ('self','other','unknown'))
            return self.mock_model(*args) if kind != 'policy' else {
                'label':'no_concern', 'reason':'no risk', 'missing_context':''}
        with patch.object(app, 'request_model', fake):
            app.run(self.args)

    def test_stage1_auxiliary_forwarded(self):
        csv_path = self.root / 'stage1.csv'
        csv_path.write_text('image_id,location_probability,contact_probability,identity_probability\nA,0.2,0.8,0.7\n')
        self.args.stage1_csv = csv_path
        seen = []
        def fake(args, kind, system, evidence, schema):
            if kind in ('exposure', 'policy'):
                seen.append(evidence['stage1_privacy_probabilities'])
            if kind == 'exposure':
                self.assertEqual(evidence['stage1_privacy_probabilities']['contact_probability'], 0.8)
            if kind == 'policy':
                return {'label':'no_concern','reason':'policy','missing_context':''}
            return self.mock_model(args, kind, system, evidence, schema)
        with patch.object(app, 'request_model', fake):
            app.run(self.args)
        self.assertEqual(len(seen), 7)

    def test_context_reused_from_previous_run(self):
        context_csv = self.root / 'cached.csv'
        rows = []
        for r in self.rows:
            rows.append({'image_id':r['image_id'], 'scenario':r['scenario'],
                         'input_hash':app.base.input_hash(r),
                         'context_owner':'unknown', 'context_authorization':'unknown',
                         'context_publicly_available':'unknown',
                         'evidence':'prior', 'status':'ok', 'error':''})
        with context_csv.open('w', newline='') as fh:
            w=csv.DictWriter(fh,fieldnames=app.CONTEXT_COLUMNS); w.writeheader(); w.writerows(rows)
        self.args.context_cache=context_csv
        kinds=[]
        def fake(*args):
            kinds.append(args[1]); return self.mock_model(*args)
        with patch.object(app,'request_model',fake):
            app.run(self.args)
        self.assertNotIn('context', kinds)
        self.assertEqual(kinds.count('exposure'),1)

    def test_failed_policy_not_counted_or_marked_success(self):
        def fake(*args):
            if args[1]=='policy' and args[3]['platform']=='x':
                raise TimeoutError('test timeout')
            return self.mock_model(*args)
        with patch.object(app, 'request_model', fake):
            metrics=app.run(self.args)
        self.assertEqual(metrics['policy']['x']['n'], 0)
        self.assertEqual(metrics['failures_by_platform']['x'], 3)
        self.assertEqual(metrics['policy']['reddit']['n'],3)

    def test_optional_strict_negative_gate(self):
        self.args.clear_negative_gate = True
        calls=[]
        def fake(*args):
            calls.append(args[1])
            self.assertNotEqual(args[1], 'policy')
            return self.mock_model(*args)
        with patch.object(app,'request_model',fake):
            metrics=app.run(self.args)
        self.assertEqual(calls.count('exposure'),1)
        self.assertEqual(calls.count('context'),3)
        self.assertEqual(metrics['policy']['x']['n'],3)
        predicted=app.base.read_csv(self.args.output_dir / 'policy_predictions.csv')
        self.assertEqual({r['decision_source'] for r in predicted},{'clear_negative_gate'})

    def test_manifest_prevents_new_settings_from_reusing_results(self):
        with patch.object(app,'request_model',self.mock_model):
            app.run(self.args)
        self.args.max_output_tokens=512
        with self.assertRaisesRegex(ValueError, 'different configuration'):
            app.run(self.args)


if __name__=='__main__':
    unittest.main()
