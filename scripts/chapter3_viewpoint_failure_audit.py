"""Audit frozen BoQ failures for viewpoint changes and limited scene overlap."""

import csv
import hashlib
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from scripts import chapter3_resume_cpu_eval as retrieval
from scripts import chapter3_warm_residual_rules as rules
from scripts.audit_slgd_hard import HARD_POLICY
from scripts.slgd_mid_screen import dataset as gsv_dataset, open_contract
from scripts.train_slgd import MatchedPlaces, code_hash, read, seal, sha, verify, write

SOURCE = Path('logs/chapter3_boq_slot_predictor_v1')
OUT = Path('logs/chapter3_viewpoint_failure_audit_v1')
SIZE = 322
MANUAL_PER_OUTCOME = 8


def image_rows(dataset, outcomes):
    root = SOURCE/f'{dataset.dataset_name}_{SIZE}'/'boq'
    shards = {}

    def describe(i):
        start = i // retrieval.SHARD * retrieval.SHARD
        if start not in shards:
            path, marker = retrieval.paths(root,start)
            if read(marker)['sha256'] != sha(path):
                raise ValueError('Archived base descriptor shard changed')
            shards[start] = np.load(path, mmap_mode='r', allow_pickle=False)
        return shards[start][i-start]

    for q, correct in enumerate(outcomes):
        gt = np.asarray(dataset.ground_truth[q],dtype=np.int64)
        query = describe(dataset.num_references+q)
        scores = np.einsum('ij,j->i',np.stack([describe(j) for j in gt]),query)
        best = int(gt[np.argmax(scores)])
        yield q, correct, gt, best


def compass(path):
    meta = {}
    for city in ('cph','sf'):
        for part in ('query','database'):
            folder = path/city/part
            with (folder/'raw.csv').open(encoding='utf-8-sig') as src:
                for row in csv.DictReader(src):
                    key = city, part, row['key']
                    val = float(row['ca']) if row['ca'].strip() else np.nan
                    meta[key] = dict(angle=val if 0 <= val <= 360 else np.nan,
                                     pano=row['pano'].lower()=='true')
            for filename, fields in (('seq_info.csv',('sequence_key',)),
                                     ('postprocessed.csv',('night','view_direction'))):
                with (folder/filename).open(encoding='utf-8-sig') as src:
                    for row in csv.DictReader(src):
                        key = city,part,row['key']
                        if key in meta:
                            meta[key].update({f:row[f] for f in fields})
    return meta


def msls_metadata(paths, root):
    meta = compass(root)
    keys = [(p.parts[0],p.parts[1],p.stem) for p in map(Path,paths)]
    rows = [meta.get(k,{}) for k in keys]
    return np.asarray([x.get('angle',np.nan) if not x.get('pano',False) else np.nan for x in rows]), [
        x.get('sequence_key') or ':'.join(k) for x,k in zip(rows,keys)]


def pitts_metadata(paths):
    angles, groups = [], []
    for p in map(Path,paths):
        m = re.fullmatch(r'(\d+)_pitch(\d+)_yaw(\d+)',p.stem)
        if not m or not 1<=int(m[3])<=12:
            raise ValueError('Unexpected Pittsburgh perspective image name')
        angles.append((int(m[3])-1)*30.)
        groups.append(str(p.parent/m[1]))
    return np.asarray(angles),groups


def gaps(angle, others):
    return np.abs((others-angle+180.)%360.-180.)


def add_gap(view, candidates, best):
    available = candidates[np.isfinite(candidates)]
    if not np.isfinite(view) or len(available)==0:
        return None,None
    return float(gaps(view,best)) if np.isfinite(best) else None,float(gaps(view,available).min())


def rate(rows, key):
    valid = [r for r in rows if r[key] is not None]
    return {name:dict(total=len(chosen), failures=sum(not r['correct'] for r in chosen),
                      rate=sum(not r['correct'] for r in chosen)/len(chosen) if chosen else None)
            for name,chosen in (('under30',[r for r in valid if r[key]<30]),
                                ('30to60',[r for r in valid if 30<=r[key]<60]),
                                ('atleast60',[r for r in valid if r[key]>=60]))}


def summarize(rows):
    result = dict(queries=len(rows),failures=sum(not r['correct'] for r in rows),
                  groups=len({r['group'] for r in rows}))
    for key in ('highest_scoring_gt_gap','closest_available_gt_gap'):
        result[key] = dict(bins=rate(rows,key), valid=sum(r[key] is not None for r in rows))
    return result


def pictures(dataset, rows):
    rng = np.random.default_rng(41)
    by_result = {ok:[r for r in rows if r['correct']==ok] for ok in (False,True)}
    pick = [v[i] for v in by_result.values()
            for i in rng.choice(len(v),MANUAL_PER_OUTCOME,replace=False)]
    rng.shuffle(pick)
    name = dataset.dataset_name
    for sheet in range(2):
        page = Image.new('RGB',(1060,828),'#20242b')
        draw = ImageDraw.Draw(page)
        for i,r in enumerate(pick[sheet*8:sheet*8+8]):
            x,y = (i%2)*530,(i//2)*207
            draw.text((x+7,y+5),f'{sheet*8+i+1:02d}   Query (left)  /  best ground truth (right)',fill='white')
            for j,index in enumerate((dataset.num_references+r['query'], r['best_gt'])):
                with Image.open(dataset.dataset_path/dataset.image_paths[index]) as image:
                    page.paste(ImageOps.contain(image.convert('RGB'),(258,184)),
                               (x+7+j*261,y+22))
        page.save(OUT/f'{name}_blind_{sheet+1}.jpg',quality=89)
    write(OUT/f'{name}_blind_key.json',pick)


def audit_public(dataset):
    folder = SOURCE/f'{dataset.dataset_name}_{SIZE}'
    original = verify(folder)
    if original['data'] != retrieval.metadata(dataset):
        raise ValueError('Public dataset differs from the sealed benchmark')
    predictions = read(folder/'boq.json')
    if 'msls' in dataset.dataset_name:
        angles, groups = msls_metadata(dataset.image_paths,dataset.dataset_path)
    else:
        angles, groups = pitts_metadata(dataset.image_paths)
    rows = []
    for q, correct, gt, best in image_rows(dataset,predictions['outcomes']):
        idx = dataset.num_references+q
        a,b = add_gap(angles[idx],angles[gt],angles[best])
        rows.append(dict(query=q, correct=correct, best_gt=best, num_gt=len(gt), group=groups[idx],
            predicted=int(predictions['predictions'][q][0]), highest_scoring_gt_gap=a,
            closest_available_gt_gap=b))
    pictures(dataset,rows)
    write(OUT/f'{dataset.dataset_name}_queries.json',rows)
    return summarize(rows)


def gsv_headings(data, plan):
    epoch = HARD_POLICY['sampling_epoch']
    verified = MatchedPlaces(data,plan['dataset_indices'],epoch)
    metadata = np.full(plan['rows'],np.nan)
    for j,idx in enumerate(plan['dataset_indices'][:len(plan['query_places'])]):
        k = data.places_ids[idx]
        frame = data.dataframe.loc[k]
        if data.random_sample_from_each_place:
            seed = int(hashlib.sha256(f'slgd42:{epoch}:{k}'.encode()).hexdigest()[:8],16)
            frame = frame.sample(n=4,random_state=seed)
        else:
            frame = frame.sort_values(by=['year','month','lat'],ascending=False)[:4]
        value = frame['northdeg'].to_numpy(dtype=float)
        metadata[4*j:4*j+4] = value
        if j in (0,255,1023,1535,2047):
            direct = verified[j][2]['headings'].numpy()
            np.testing.assert_allclose(value,direct,rtol=0,atol=1e-4,equal_nan=True)
    return metadata


def audit_gsv():
    verify(SOURCE/'gsv_development')
    plan = read(SOURCE/'gsv_development'/'contract.json')['plan']
    angles = gsv_headings(gsv_dataset(rules.settings(True)),plan)
    values = read(SOURCE/'gsv_development'/'boq.json')['outcomes']
    rows = []
    for q, correct, ref_idx, group in zip(plan['query_rows'],values,plan['positive_gallery_indices'],
                                          plan['query_place_groups']):
        a,b = add_gap(angles[q],angles[[plan['gallery_rows'][ref_idx]]],angles[plan['gallery_rows'][ref_idx]])
        rows.append(dict(query=q,correct=correct,group=group,highest_scoring_gt_gap=a,
                         closest_available_gt_gap=b))
    write(OUT/'gsv_queries.json',rows)
    return summarize(rows)


def main():
    os.chdir(ROOT)
    verify(SOURCE)
    open_contract(OUT,dict(source=sha(SOURCE/'completed.json'), code=code_hash(Path(__file__)),
        size=SIZE, manual_per_outcome=MANUAL_PER_OUTCOME),True)
    if (OUT/'completed.json').exists():
        verify(OUT)
        return
    results = {ds.dataset_name:audit_public(ds) for ds in retrieval.benchmark_datasets(SIZE)}
    results['gsv']=audit_gsv()
    write(OUT/'summary.json',results)
    print(results,flush=True)
    seal(OUT)


if __name__ == '__main__':
    main()
