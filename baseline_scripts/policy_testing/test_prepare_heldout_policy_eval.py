import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parent / 'prepare_heldout_policy_eval.py'
spec = importlib.util.spec_from_file_location('heldout', SCRIPT)
heldout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(heldout)


class HeldoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        code = self.root / 'baseline_scripts/OCR_testing/train_ocr_baseline.py'
        code.parent.mkdir(parents=True)
        code.write_text('CATEGORY_LABELS={"location":{"loc"},"contact":{"contact"},"identity_document":{"id_doc"}}\n')
        self.images = self.root / 'datasets/extracted/test2017/test2017'
        self.annos = self.root / 'datasets/extracted/test2017_anno/test2017'
        self.images.mkdir(parents=True)
        self.annos.mkdir(parents=True)
        for name, labels in [('A',['loc']),('B',['contact']),('C',['id_doc']),('D',[]),('E',['loc','contact']),('F',['id_doc']),('G',['contact']),('H',[]),('I',['loc'])]:
            (self.images/f'{name}.jpg').write_bytes(b'img')
            (self.annos/f'{name}.json').write_text(json.dumps({'id':name,'labels':labels,'image_path':'unused'}))
        (self.annos/'MISSING.json').write_text(json.dumps({'id':'MISSING','labels':['loc']}))
        prior = self.root / 'outputs/policy_eval_v1/caption_policy_annotations.csv'
        prior.parent.mkdir(parents=True)
        with prior.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['image_id','scenario']);w.writeheader();w.writerow({'image_id':'I','scenario':'owner_authorized'})

    def args(self, *extra):
        return ['--root',str(self.root),'--quota','location=1','--quota','contact=1','--quota','identity_document=1','--quota','none=1',*extra]

    def test_select_and_schema(self):
        self.assertEqual(heldout.main(self.args()),0)
        out=self.root/'outputs/policy_eval_heldout50'
        with (out/'heldout_50_image_manifest.csv').open() as f:
            manifest=list(csv.DictReader(f))
        self.assertEqual(len(manifest),4)
        self.assertEqual(len({r['image_id'] for r in manifest}),4)
        self.assertNotIn('I',[r['image_id'] for r in manifest])
        with (out/'heldout_150_annotation_template.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),12)
        self.assertEqual({r['stratum'] for r in rows},{''})
        for r in rows:
            for key in ('x_gold_label','reddit_gold_label','caption_deidentified','image_description_deidentified'):
                self.assertEqual(r[key],'')
        with (out/'heldout_sampling_audit.csv').open() as f:
            audit=list(csv.DictReader(f))
        self.assertEqual({r['sampling_stratum'] for r in audit},set(heldout.GROUPS))
        with self.assertRaises(FileExistsError):
            heldout.main(self.args())

    def test_dry_run_creates_nothing(self):
        self.assertEqual(heldout.main(self.args('--dry-run')),0)
        self.assertFalse((self.root/'outputs/policy_eval_heldout50').exists())

    def test_label_extraction(self):
        self.assertEqual(heldout.extract_label_names(['a','b']), {'a','b'})
        self.assertEqual(heldout.extract_label_names({'a':1, 'b':0}), {'a'})
        self.assertEqual(heldout.extract_label_names([{'label':'a'}]), {'a'})
        with self.assertRaises(ValueError):
            heldout.extract_label_names(3)

    def test_reproducible_two_output_directories(self):
        path1=self.root/'first'
        path2=self.root/'second'
        heldout.main(self.args('--output-dir',str(path1)))
        heldout.main(self.args('--output-dir',str(path2)))
        self.assertEqual((path1/'heldout_50_image_manifest.csv').read_bytes(), (path2/'heldout_50_image_manifest.csv').read_bytes())


if __name__=='__main__':
    unittest.main()
