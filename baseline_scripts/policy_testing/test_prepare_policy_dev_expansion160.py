import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).with_name("prepare_policy_dev_expansion160.py")
spec = importlib.util.spec_from_file_location("prep160", SOURCE)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def save_csv(path, heads, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=heads)
        writer.writeheader()
        writer.writerows(rows)


class Expand250Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        p = self.root / "outputs/policy_eval_v1/caption_policy_annotations.csv"
        save_csv(p, ["image_id", "scenario"], [{"image_id": f"old{i}", "scenario": "owner_authorized"} for i in range(40)])
        p = self.root / "outputs/policy_eval_heldout50/heldout_50_image_manifest.csv"
        save_csv(p, ["image_id", "image_path"], [{"image_id": f"test{i}", "image_path": f"test{i}.jpg"} for i in range(50)])
        p = self.root / "outputs/policy_pilot_v1/sample_manifest.csv"
        save_csv(p, ["image_id"], [{"image_id": "pilot_0"}])
        rows = []
        manifest = []
        for cat in prep.GROUPS:
            for i in range(50):
                name = f"{cat}_{i}"
                img = f"data/{name}.jpg"
                (self.root / "data").mkdir(exist_ok=True)
                (self.root / img).touch()
                manifest.append({"image_path": img})
                rows.append({"image_id": name,
                             **{f"{c}_true": str(int(c == cat)) for c in prep.CATEGORIES}})
        
        rows.append({"image_id": "pilot_0", "location_true": "1", "contact_true": "0", "identity_document_true": "0"})
        manifest.append({"image_path": "data/pilot_0.jpg"})
        (self.root / "data/pilot_0.jpg").touch()
        save_csv(self.root / "outputs/clip_ocr_mlp/validation_predictions.csv", ["image_id", *(f"{c}_true" for c in prep.CATEGORIES)], rows)
        save_csv(self.root / "outputs/clip_val/image_paths.csv", ["image_path"], manifest)

    def tearDown(self):
        self.temp.cleanup()

    def test_full_250_creation_and_blind_templates(self):
        out = self.root / "outputs/policy_eval_dev160"
        rc = prep.main(["--root", str(self.root)])
        self.assertEqual(rc, 0)
        manifest = prep.read_csv(out / "dev_160_image_manifest.csv")
        template = prep.read_csv(out / "dev_480_annotation_template.csv")
        audit = prep.read_csv(out / "dev_sampling_audit.csv")
        prov = json.loads((out / "dev_sampling_provenance.json").read_text())
        self.assertEqual(len(manifest), 160)
        self.assertEqual(len(template), 480)
        self.assertEqual(len(audit), 160)
        self.assertEqual(prov["image_counts"]["total"], 250)
        self.assertEqual(prov["platform_assessments"]["total"], 1500)
        self.assertEqual(len(set(x["image_id"] for x in manifest)), 160)
        self.assertTrue(all(x["image_description_deidentified"] == "" and x["x_gold_label"] == "" for x in template))
        self.assertNotIn("pilot_0", {r["image_id"] for r in manifest})
        self.assertEqual({cat: sum(x["sampling_stratum"] == cat for x in audit) for cat in prep.GROUPS}, {c: 40 for c in prep.GROUPS})
        with self.assertRaises(FileExistsError):
            prep.main(["--root", str(self.root)])

    def test_dry_run_writes_nothing(self):
        self.assertEqual(prep.main(["--root", str(self.root), "--dry-run"]), 0)
        self.assertFalse((self.root / "outputs/policy_eval_dev160").exists())

    def test_insufficient_rare_group_redistributes_and_keeps_total(self):
        row_path = self.root / "outputs/clip_ocr_mlp/validation_predictions.csv"
        rows = prep.read_csv(row_path)
        rows = [r for r in rows if not r["image_id"].startswith("contact_") or int(r["image_id"].split('_')[1]) < 32]
        save_csv(row_path, ["image_id", *(f"{c}_true" for c in prep.CATEGORIES)], rows)
        self.assertEqual(prep.main(["--root", str(self.root)]), 0)
        audit = prep.read_csv(self.root / "outputs/policy_eval_dev160/dev_sampling_audit.csv")
        counts = {cat: sum(x["sampling_stratum"] == cat for x in audit) for cat in prep.GROUPS}
        self.assertEqual(len(audit), 160)
        self.assertEqual(counts, {"location": 43, "contact": 32, "identity_document": 43, "none": 42})
        prov = json.loads((self.root / "outputs/policy_eval_dev160/dev_sampling_provenance.json").read_text())
        self.assertEqual(prov["selected_per_exclusive_group"], counts)

    def test_total_eligible_shortfall_still_fails(self):
        row_path = self.root / "outputs/clip_ocr_mlp/validation_predictions.csv"
        rows = prep.read_csv(row_path)
        rows = [r for r in rows if r["image_id"].startswith("location_") or r["image_id"] == "pilot_0"]
        save_csv(row_path, ["image_id", *(f"{c}_true" for c in prep.CATEGORIES)], rows)
        with self.assertRaisesRegex(ValueError, "need 160"):
            prep.main(["--root", str(self.root), "--dry-run"])

    def test_reject_duplicate_stage1(self):
        file = self.root / "outputs/clip_ocr_mlp/validation_predictions.csv"
        rows = prep.read_csv(file)
        rows.append(rows[-1].copy())
        save_csv(file, ["image_id", *(f"{c}_true" for c in prep.CATEGORIES)], rows)
        with self.assertRaisesRegex(ValueError, "Duplicate Stage 1"):
            prep.main(["--root", str(self.root), "--dry-run"])


if __name__ == "__main__":
    unittest.main()
