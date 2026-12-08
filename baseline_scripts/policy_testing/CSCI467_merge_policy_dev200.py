import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

COLUMNS = [
    'image_id','stratum','scenario','image_description_deidentified',
    'caption_deidentified','context_owner','context_authorization',
    'context_publicly_available','x_gold_label','x_policy_clause_or_reason',
    'reddit_gold_label','reddit_policy_clause_or_reason'
]
SCENARIOS = {'owner_authorized','third_party_unauthorized','context_unknown'}
LABELS = {'no_concern','potential_concern','insufficient_context'}
CONTEXT_VALUES = {
    'context_owner':{'self','other','unknown'},
    'context_authorization':{'yes','no','unknown'},
    'context_publicly_available':{'yes','no','unknown'},
}

def read_csv(path):
    if not path.is_file():
        raise ValueError(f'Missing CSV: {path}. Check the path before proceeding.')
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f'{path}: columns differ from expected schema. Found: {reader.fieldnames}')
        rows=list(reader)
    return rows

def validate(rows, num_images, name):
    if len(rows) != num_images*3:
        raise ValueError(f'{name}: expected {num_images*3} rows, found {len(rows)}')
    ids=collections.defaultdict(set)
    for n,r in enumerate(rows,2):
        key=(r['image_id'].strip(),r['scenario'].strip())
        if not key[0] or not key[1]:
            raise ValueError(f'{name}:{n}: missing ID or scenario')
        if key[1] in ids[key[0]]:
            raise ValueError(f'{name}:{n}: duplicate image/scenario {key}')
        ids[key[0]].add(key[1])
        for k in ('image_description_deidentified','caption_deidentified','x_policy_clause_or_reason','reddit_policy_clause_or_reason'):
            if not r[k].strip():
                raise ValueError(f'{name}:{n}: blank {k}')
        for k, allowed in CONTEXT_VALUES.items():
            if r[k] not in allowed: raise ValueError(f'{name}:{n}: invalid {k}={r[k]}')
        for k in ('x_gold_label','reddit_gold_label'):
            if r[k] not in LABELS: raise ValueError(f'{name}:{n}: invalid {k}={r[k]}')
    if len(ids)!=num_images:
        raise ValueError(f'{name}: expected {num_images} unique images; found {len(ids)}')
    for image_id, scenarios in ids.items():
        if scenarios!=SCENARIOS:
            raise ValueError(f'{name}: {image_id} has {scenarios}, expected {SCENARIOS}')
    return set(ids)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,default=Path('outputs/policy_eval_v1/caption_policy_annotations.csv'))
    p.add_argument('--expansion',type=Path,default=Path('outputs/policy_eval_dev160/reviewed_dev160.csv'))
    p.add_argument('--heldout',type=Path,default=Path('outputs/policy_eval_heldout50/caption_policy_annotations.csv'))
    p.add_argument('--output',type=Path,default=Path('outputs/policy_eval_dev200/caption_policy_annotations.csv'))
    args=p.parse_args()
    a=read_csv(args.original);b=read_csv(args.expansion)
    ia=validate(a,40,'original40');ib=validate(b,160,'expansion160')
    if ia & ib: raise ValueError(f'Original and expansion overlap ({len(ia&ib)} images).')
    heldout_checked=False
    if args.heldout.exists():
        with args.heldout.open(encoding='utf-8-sig',newline='') as f:
            tests={r['image_id'] for r in csv.DictReader(f)}
        if tests & (ia|ib):
            raise ValueError(f'Data leakage: {len(tests&(ia|ib))} images overlap heldout test!')
        heldout_checked=True
    else:
        print('WARNING: Held-out CSV not found; overlap with test not checked.')
    combined=a+b
    validate(combined,200,'combined200')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=COLUMNS,lineterminator='\n')
        w.writeheader();w.writerows(combined)
    sha=hashlib.sha256(args.output.read_bytes()).hexdigest()
    counts={platform:dict(collections.Counter(r[platform+'_gold_label'] for r in combined)) for platform in ('x','reddit')}
    audit={'images':200,'scenarios':600,'platform_assessments':1200,'heldout_nonoverlap_verified':heldout_checked,'source_files':[str(args.original),str(args.expansion)],'sha256':sha,'label_counts':counts,'note':'The expanded development labels were drafted with AI assistance and selectively human-reviewed.'}
    audit_path=args.output.parent/'dev200_dataset_audit.json'
    audit_path.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(f'Created {args.output} (200 images; 600 scenarios; 1,200 platform labels)')
    print(f'X: {counts["x"]}')
    print(f'Reddit: {counts["reddit"]}')
    print(f'Overlap with held-out: {"none" if heldout_checked else "NOT VERIFIED"}')
    print(f'SHA256: {sha}')
    print(f'Audit: {audit_path}')

if __name__=='__main__':
    try: main()
    except ValueError as e: raise SystemExit('ERROR: '+str(e))
