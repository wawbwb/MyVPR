"""Descriptive fixed-checkpoint reporting; no public-data model selection."""
import argparse
import json
from pathlib import Path
import numpy as np


def report(directory):
    directory = Path(directory)
    contract = json.loads((directory/'contract.json').read_text())
    zero = json.loads((directory/'zero_start.json').read_text())
    records = {}
    text = ['# MLGA + SSBI + ICQC：固定末步实验', '',
            '训练仅使用 GSV-Cities 4096 地点的只读原生缓存。五臂各1536步，一次联合反向传播；公开集仅在全部训练完成后评测。', '',
            'A：MLGA，多感受野局部几何适配；B：SSBI，静态地标空间门控与方向保持有界注入；C：ICQC，场景条件化查询自适应校准。', '',
            '官方 BoQ 隐层实际为384维。C共享两个块的场景投影，保留独立的查询/键映射及全部64个查询。',
            '严格零初始化导致B末层第2步获得梯度，B前级第3步解锁；健康检查据此执行，不修改零起点。', '',
            '## 可训练参数', '', '| 训练臂 | A | B | C | 总计 |', '|---|---:|---:|---:|---:|']
    for arm in ('a', 'ab', 'abc'):
        counts = zero[arm]['parameters']; modules = counts['modules']
        text.append(f"| {arm} | {modules.get('MLGA',0)} | {modules.get('SSBI',0)} | {modules.get('ICQC',0)} | {counts['total']} |")
    monotonic = {}
    for size in (322, 280):
        for dataset in ('pitts-val', 'pitts-test', 'msls-val'):
            path = directory/'evaluation'/f'{dataset}_{size}.json'
            if not path.exists(): continue
            payload = json.loads(path.read_text()); records[path.stem] = payload
            text += ['', f'## {dataset}, {size}×{size}', '', '| 模型 | R@1 | R@5 | R@10 | R@20 | ΔR@1 (pp) |', '|---|---:|---:|---:|---:|---:|']
            base = payload['results']['boq']['recall'][0]
            for name, result in payload['results'].items():
                r = result['recall']
                text.append(f'| {name} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.4f} | {r[0]-base:+.4f} |')
            for suffix in ('', '_ema'):
                names = ['boq', 'a42'+suffix, 'ab42'+suffix, 'abc42'+suffix]
                counts = [payload['results'][x]['counts'][0] for x in names]
                monotonic[path.stem+suffix] = dict(counts=counts, strictly_increasing=all(y > x for x, y in zip(counts, counts[1:])))
                recalls = [payload['results']['abc'+str(s)+suffix]['recall'][0] for s in (42, 43, 44)]
                text += ['', f"ABC{suffix or ' online'} 三种子 R@1：{np.mean(recalls):.4f} ± {np.std(recalls,ddof=1):.4f}（样本标准差）。"]
            text += ['', '逐查询翻盘（R@1，精确双侧二项检验）：', '', '| 对比 | 修复 | 损伤 | 净变化 | p |', '|---|---:|---:|---:|---:|---:|']
            for name, result in payload['paired'].items():
                text.append(f"| {name} | {result['win']} | {result['loss']} | {result['net']:+d} | {result['p_two_sided']:.6g} |")
    complete = len(records) == 6
    acceptance = dict(completed=complete, sources=contract['sources'], performance_is_not_a_pipeline_gate=True,
                      parameter_limit=zero['abc']['parameters']['total'] < 300000, monotonic_ablation=monotonic,
                      public_selection=False, final_step=1536,
                      note='单调收益、稳定地标抑制与跨域有效性均为待检验假设；报告真实结果，不因公开集结果重选模型。')
    text += ['', '## 解释边界', '',
             'B没有语义分割监督，静态地标/动态区域的职责是结构假设，单凭检索提升不能证明它学到对应语义。',
             '间隔不退化项是训练约束，不保证每条查询或每个公开数据集单调提升。成对检验为描述性结果，未做多重比较校正。', '',
             '复现：`/home/wt/.conda/envs/VPR/bin/python scripts/run_light_abc_vpr.py`；中断恢复加 `--resume`。',
             '所有历史缓存及封存训练目录只读；新结果独立保存。']
    (directory/'review.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    (directory/'review_analysis.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    (directory/'acceptance.json').write_text(json.dumps(acceptance, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--out', default='logs/chapter3_light_abc_v1')
    report(parser.parse_args().out)
