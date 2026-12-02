"""Rescore 4090 Nordland predictions at four tolerances using NumPy and SciPy.

Start from the local MyVPR research checkout, or set MYVPR_ROOT.
This launcher needs the matching local dataset and experiment artifacts.
GPU evaluation uses the aligned Pillow build on PYTHONPATH.
Set MYVPR_TOP20_ARCHIVE to the imported Top-20 archive root if needed.
"""
import os
from pathlib import Path, PurePosixPath
import json
import numpy as np
from scipy.stats import binomtest

repo=Path(os.environ.get('MYVPR_ROOT', Path.cwd())).resolve()
out=repo/'logs/stage3_nordland_tolerance_3090'
meta=repo/'logs/chapter3_salad_official_spclf_f128_v1/official_nordland'
images=repo/'datasets/nordland/images/test'
archive=Path(os.environ.get('MYVPR_TOP20_ARCHIVE',out/'imported_top20')).resolve()
out=Path(os.environ.get('MYVPR_OUTPUT',out)).resolve()
out.mkdir(parents=True,exist_ok=True)
models={"Base_FP16":"salad_fp16_diag_v1/baseline_preds/nordland-salad.npz","arm2_scdn":"salad_fp16_innov1_v2/arm2_scdn/preds/nordland-salad.npz","s25_scdn_bcd":"salad_fp16_innov1_v2_stage25/s25_scdn_bcd/preds/nordland-salad.npz","Ch3_Final":"salad_fp16_innov1_v2_stage25_scdn_dicw/s25_scdn_bcd_dicw/preds/nordland-salad.npz","R2_c3":"stage3_unified_v1/R2_c3/preds/nordland-salad.npz","R3_base":"stage3_unified_v1/R3_base/preds/nordland-salad.npz","R3_c3":"stage3_unified_v1/R3_c3/preds/nordland-salad.npz","R3_res_flow":"stage3_refine_v1/R3_res_flow/preds/nordland-salad.npz","R3_res_scale_flow":"stage3_refine_v1/R3_res_scale_flow/preds/nordland-salad.npz","R3_scale_flow":"stage3_scale_flow_v1/R3_scale_flow/preds/nordland-salad.npz","R3_res_scale_flow_base":"stage3_opt2_wrapup/R3_res_scale_flow_base/preds/nordland-salad.npz"}
thresholds=(1,2,5,10)
ranks=(1,5,10)
nq,nr=2760,27592
expected={'Base_FP16':2019,'Ch3_Final':2285,'R2_c3':2429,'R3_c3':2499,'R3_res_scale_flow':2418}

def write(name,data):
    (out/name).write_text(json.dumps(data,indent=2)+'\n')

def mirror_ids(p):
    return np.array([int(line.split('@')[7]) for line in p.read_text().splitlines()])

def marks(valid):
    return np.stack([valid[:,:k].any(1) for k in ranks],axis=1)

def exact(a,b):
    result=[]
    for j,k in enumerate(ranks):
        wins=int((~a[:,j]&b[:,j]).sum())
        losses=int((a[:,j]&~b[:,j]).sum())
        p=binomtest(wins,wins+losses,.5,alternative='two-sided').pvalue if wins+losses else 1.
        result.append(dict(rank=k,wins=wins,losses=losses,net=wins-losses,p=p))
    return result

def main():
    official_db=np.load(meta/'Nordland_dbImages.npy')
    official_q=np.load(meta/'Nordland_qImages.npy')
    truth=np.load(meta/'Nordland_gt.npy',allow_pickle=True)
    assert len(official_db)==nr and len(official_q)==len(truth)==nq
    np.testing.assert_array_equal([int(PurePosixPath(v).stem) for v in official_db],np.arange(nr))
    np.testing.assert_array_equal([int(PurePosixPath(v).stem) for v in official_q],np.arange(nq))
    centers=10*np.arange(nq)
    source_ids=mirror_ids(images/'queries_images_paths.txt') # winter gallery
    summer=mirror_ids(images/'database_images_paths.txt')
    assert len(source_ids)==len(summer)==nr
    query_ids=summer[centers]
    gt=[np.asarray(g,dtype=np.int64).reshape(-1) for g in truth]
    for i,c in enumerate(centers):
        np.testing.assert_array_equal(gt[i],np.arange(max(0,c-1),min(nr,c+2)))
    gt_offsets=np.r_[0,np.cumsum([len(v) for v in gt])]
    gt_indices=np.concatenate(gt)
    # Check sets over the entire gallery, not just retrieved candidates.
    audit={}
    distance_is_equal=np.array_equal(source_ids-source_ids[0],np.arange(nr)) and np.array_equal(query_ids-source_ids[0],centers)
    for t in thresholds:
        lows=np.maximum(0,centers-t); highs=np.minimum(nr,centers+t+1)
        if distance_is_equal: diffs=0
        else:
            diffs=sum(not np.array_equal(np.flatnonzero(np.abs(source_ids-frame)<=t),np.arange(lo,hi))
                      for frame,lo,hi in zip(query_ids,lows,highs))
        audit[t]=int(diffs)
    distinct=any(audit.values())
    modes=['A','B'] if distinct else ['A']
    b1=all(np.array_equal(np.flatnonzero(np.abs(source_ids-f)<=1),g) for f,g in zip(query_ids,gt)) if distinct else True
    manifest_count=0
    baselines={}
    registered={}
    ordering={}
    top_by_name={}
    prior_for={'R3_base':'Base_FP16','R3_res_scale_flow_base':'Base_FP16'}
    for name,file in models.items():
        path=archive/file
        manifest=path.with_name('nordland-salad_manifest.json')
        if manifest.exists():
            m=json.loads(manifest.read_text())
            assert (m['nref'],m['nquery'])==(nr,nq)
            for key,reference in [('reference_paths',official_db),('query_paths',official_q)]:
                relative=['/'.join(PurePosixPath(x).parts[-2:]) for x in m[key]]
                np.testing.assert_array_equal(relative,reference)
            manifest_count+=1
        with np.load(path) as saved:
            top=saved['top20_indices']
            assert top.shape==(nq,20) and top.dtype.kind in 'iu'
            assert top.min()>=0 and top.max()<nr
            assert np.all(np.diff(np.sort(top,axis=1),axis=1)>0)
            np.testing.assert_array_equal(saved['query_indices'], np.arange(nq))
            np.testing.assert_array_equal(saved['gt_offsets'],gt_offsets)
            np.testing.assert_array_equal(saved['gt_indices'],gt_indices)
            valid=np.stack([np.isin(row,g) for row,g in zip(top,gt)])
            first=np.where(valid.any(1),valid.argmax(1)+1,-1)
            np.testing.assert_array_equal(first,saved['first_gt_rank_within_top20'])
            h=marks(valid)
            for j,k in enumerate(ranks):
                np.testing.assert_array_equal(h[:,j],saved[f'hit_at_{k}'])
            np.testing.assert_array_equal(valid.any(1),saved['hit_at_20'])
            if name in expected:assert h[:,0].sum()==expected[name],(name,h[:,0].sum())
            if 'candidate_indices' in saved.files:
                front=prior_for.get(name,'Ch3_Final')
                coarse=top_by_name[front]
                np.testing.assert_array_equal(np.sort(top,axis=1),np.sort(coarse,axis=1))
                np.testing.assert_array_equal(saved['candidate_indices'],coarse)
                ordering[name]=front
            top_by_name[name]=top
            d_a=np.abs(top-centers[:,None])
            d_b=np.abs(source_ids[top]-query_ids[:,None])
            if not distinct:
                for t in thresholds:np.testing.assert_array_equal(d_a<=t,d_b<=t)
            bymode={}
            for mode,d in [('A',d_a),('B',d_b)]:
                if mode not in modes:continue
                a=np.stack([marks(d<=t) for t in thresholds])
                if mode=='A' or b1:np.testing.assert_array_equal(a[0],h)
                assert (a[1:]>=a[:-1]).all()
                bymode[mode]=a
            registered[name]=bymode
            baselines[name]=h.sum(0).tolist()
            print(name,{m:a.sum(axis=1).tolist() for m,a in bymode.items()},flush=True)
    assert manifest_count==4
    counts={m:{n:registered[n][m].sum(1).tolist() for n in models} for m in modes}
    contrasts=[('Base_FP16','Ch3_Final'),('Base_FP16','R3_res_scale_flow'),('Base_FP16','R3_c3'),
      ('Ch3_Final','R3_res_scale_flow'),('Ch3_Final','R3_c3'),('R2_c3','R3_res_scale_flow'),
      ('R2_c3','R3_c3'),('R3_c3','R3_res_scale_flow'),('R3_res_scale_flow_base','R3_res_scale_flow')]
    paired={mode:{a+' -> '+b:exact(registered[a][mode][3],registered[b][mode][3]) for a,b in contrasts} for mode in modes}
    write('metrics.json',dict(queries=nq,references=nr,tolerances=thresholds,ranks=ranks,counts=counts))
    write('paired_pm10.json',paired)
    write('protocol_audit.json',dict(all_models_query_Level_pm1_match=True,stage1_full_path_manifests_match=manifest_count,
        gt_offsets_and_indices_exact=True,original_top20_candidate_parents=ordering,pm1_counts=baselines,
        frame_distance_is_exactly_equal_on_available_labels=bool(distance_is_equal),gt_sets_differing_A_vs_B=audit,
        q_frames='Official query filename is a compact index; mapped via fixed 10-frame sampling and verified against GT.',
        provenance='Available mirror frame IDs are processed sequence IDs; original unfiltered video frame metadata was not available.',
        no_training=True,gpu_inference=False,hash_checks=0))
    np.savez_compressed(out/'frame_mapping.npz',center_indices=centers,gallery_mirror_frame_ids=source_ids,query_mirror_frame_ids=query_ids,
        gt_A_lo=np.stack([np.maximum(0,centers-t) for t in thresholds]),
        gt_A_hi_exclusive=np.stack([np.minimum(nr,centers+t+1) for t in thresholds]),tolerances=thresholds)
    np.savez_compressed(out/'all_hits.npz',tolerances=thresholds,ranks=ranks,**{f'{n}_{m}':registered[n][m] for n in models for m in modes})
    lines=['# Nordland-SALAD frame-tolerance evaluation','',
      'CPU rescore of 11 archived RTX 4090 predictions. Fixed winter gallery 27,592 and summer queries 2,760; rankings and Top-20 candidates unchanged. No image transfer, GPU inference, training or hash checks.','',
      '## Exact ±1 archive parity','',
      'For all 11 models the 2,760 query indices, full GT offsets and indices, first positive ranks and R@1/R@5/R@10/R@20 Boolean arrays agree exactly with the archive. All four Stage-1 manifests match the official ordered winter gallery and summer query names. Each Stage-2 candidate array matches its corresponding Stage-1 Top-20 in original order.','',
      '## Frame protocol','',
      'A expands around center index 10*q, with closed distance ≤ T and clipping at gallery endpoints. T=1 reproduces every official GT set. At query 0 the interval contains only frames 0 and 1.','',
      'The official summer file names number the subsampled query sequence, 0..2759. Their corresponding full-sequence frame IDs are 0,10,...27590. The full winter and summer mirrors store contiguous frame IDs in the filename field documented by the local data layout. The raw pre-filter video timestamps/frame IDs are unavailable.','',
      f'B uses the mapped query IDs and gallery filename IDs available in the mirror. Numbers of differing full-gallery GT sets by T are {audit}. '+
        ('The available A and B ground truths coincide, so one result table represents both.' if not distinct else 'A and B are shown separately.'),
      'These results control the frame tolerance with the same SALAD 2,760 queries. Direct comparison with another paper requires matching its exact gallery, queries, sampling and seasonal direction as well as the tolerance.','']
    for mode in modes:
        lines += [f'## Recall, protocol {mode}'+(' = B on supplied mirror-frame IDs' if mode=='A' and not distinct else ''),'',
                  '| Model | Tolerance | R@1 | R@5 | R@10 |','|---|---:|---:|---:|---:|']
        for n in models:
            for t,vs in zip(thresholds,counts[mode][n]):
                cells=' | '.join(f'{v}/{nq} ({100*v/nq:.4f}%)' for v in vs)
                lines.append(f'| {n} | ±{t} | {cells} |')
        lines += ['', f'## ±10 exact paired McNemar, protocol {mode}','',
                  'Two-sided exact tests without multiple-comparison correction. Gains and losses are query counts. Nearby Nordland queries may be correlated.','',
                  '| Contrast | Rank | Wins | Losses | Net | p |','|---|---:|---:|---:|---:|---:|']
        for name,rows in paired[mode].items():
            for r in rows:lines.append(f'| {name} | {r["rank"]} | {r["wins"]} | {r["losses"]} | {r["net"]:+d} | {r["p"]:.10g} |')
        lines.append('')
    (out/'nordland_tolerance_report.md').write_text('\n'.join(lines)+'\n')
    print('COMPLETE',len(models),audit,flush=True)

if __name__=='__main__':main()
