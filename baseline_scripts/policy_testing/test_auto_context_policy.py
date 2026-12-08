                                                                            
import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_auto_context_policy as app


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input = self.root / "annotations.csv"
        self.policy = self.root / "policies.json"
        self.policy.write_text(json.dumps({"x": "X TEST POLICY", "reddit": "REDDIT TEST POLICY"}))
        self.rows = [
            {"image_id": "A", "scenario": "owner_authorized",
             "image_description_deidentified": "A redacted card with a readable [EMAIL]",
             "caption_deidentified": "My contact details; I'm posting them with permission.",
             "context_owner": "other", "context_authorization": "no",
             "context_publicly_available": "unknown",
             "x_gold_label": "no_concern", "reddit_gold_label": "no_concern"},
            {"image_id": "B", "scenario": "context_unknown",
             "image_description_deidentified": "A closed passport cover; no readable identifiers",
             "caption_deidentified": "A travel photo",
             "context_owner": "unknown", "context_authorization": "unknown",
             "context_publicly_available": "unknown",
             "x_gold_label": "no_concern", "reddit_gold_label": "no_concern"},
        ]
        with self.input.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        self.output = self.root / "out"
        self.args = argparse.Namespace(
            input=self.input, output_dir=self.output, model="fake:8b",
            ollama_url="http://127.0.0.1:11434", context_mode="auto",
            only_context=False, policy_file=self.policy, stage1_csv=None, context_cache=None,
            limit=0, timeout=10, retries=0,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_extraction_policy_scores_and_resume(self):
        calls = []
        def fake_call(url, model, system, evidence, schema, kind, timeout, retries):
            calls.append((kind, evidence))
            
            
            self.assertNotIn("x_gold_label", evidence)
            self.assertNotIn("reddit_gold_label", evidence)
            self.assertNotIn("context_owner", evidence)  
            if kind == "context":
                self.assertEqual(set(evidence), {"image_description", "caption"})
                if evidence["caption"].startswith("My contact"):
                    return {"context_owner": "self", "context_authorization": "yes",
                            "context_publicly_available": "unknown", "evidence": "my contact; permission"}
                return {"context_owner": "unknown", "context_authorization": "unknown",
                        "context_publicly_available": "unknown", "evidence": "not specified"}
            self.assertEqual(evidence["stage1_privacy_probabilities"], "not_provided")
            self.assertEqual(evidence["platform_policy_excerpt"],
                             "X TEST POLICY" if evidence["platform"] == "x" else "REDDIT TEST POLICY")
            return {"label": "no_concern", "reason": "No observed prohibited disclosure", "missing_context": ""}

        with patch.object(app, "ollama_json", fake_call):
            result = app.run(self.args)
            self.assertEqual(len(calls), 6)  
            second = app.run(self.args)
            self.assertEqual(len(calls), 6)  
        self.assertEqual(result["policy"]["x"]["accuracy"], 1.0)
        self.assertEqual(result["context"]["context_owner"]["accuracy"], 0.5)
        self.assertEqual(result["context"]["context_authorization"]["accuracy"], 0.5)
        self.assertEqual(len(app.read_csv(self.output / "context_predictions.csv")), 2)
        self.assertEqual(len(app.read_csv(self.output / "policy_predictions.csv")), 4)

    def test_stage1_missing_ids_fails_instead_of_silently_skipping(self):
        csv_path = self.root / "stage1.csv"
        csv_path.write_text("image_id,location_probability,contact_probability,identity_probability\nA,0.2,0.8,0.4\n")
        self.args.stage1_csv = csv_path
        with self.assertRaisesRegex(ValueError, "lacks predictions"):
            app.run(self.args)

    def test_output_validation(self):
        with self.assertRaisesRegex(ValueError, "Invalid context_owner"):
            app._validate_result({"context_owner": "anybody", "context_authorization": "no",
                                  "context_publicly_available": "unknown", "evidence": ""}, "context")
        with self.assertRaisesRegex(ValueError, "Invalid label"):
            app._validate_result({"label": "violation", "reason": "foo", "missing_context": ""}, "policy")

    def test_reuse_context_cache_without_new_context_calls(self):
        self.args.only_context = True
        self.args.output_dir = self.root / "context_only"

        def fake_context(url, model, system, evidence, schema, kind, timeout, retries):
            self.assertEqual(kind, "context")
            return {"context_owner": "unknown", "context_authorization": "unknown",
                    "context_publicly_available": "unknown", "evidence": "none"}

        with patch.object(app, "ollama_json", fake_context):
            app.run(self.args)

        cache = self.args.output_dir / "context_predictions.csv"
        self.args.only_context = False
        self.args.context_cache = cache
        self.args.output_dir = self.root / "with_cache"
        kinds = []
        def fake_policy(url, model, system, evidence, schema, kind, timeout, retries):
            kinds.append(kind)
            self.assertEqual(kind, "policy")
            return {"label": "no_concern", "reason": "OK", "missing_context": ""}
        with patch.object(app, "ollama_json", fake_policy):
            result = app.run(self.args)
        self.assertEqual(kinds, ["policy"] * 4)
        self.assertEqual(result["context"]["context_owner"]["n"], 2)

    def test_oracle_context_and_no_context_ablation(self):
        for mode in ("gold", "none"):
            self.args.context_mode = mode
            self.args.output_dir = self.root / mode
            seen = []
            def fake_call(url, model, system, evidence, schema, kind, timeout, retries):
                seen.append(evidence)
                self.assertEqual(kind, "policy")
                if mode == "gold":
                    self.assertEqual(evidence["extracted_context"]["context_owner"], "other" if
                                     evidence["caption"].startswith("My contact") else "unknown")
                else:
                    self.assertEqual(evidence["extracted_context"], "not_provided")
                return {"label": "no_concern", "reason": "OK", "missing_context": ""}
            with patch.object(app, "ollama_json", fake_call):
                app.run(self.args)
            self.assertEqual(len(seen), 4)


if __name__ == "__main__":
    unittest.main()
