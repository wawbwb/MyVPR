"""Verify completed B-pilot evidence and write analysis; no model selection changes."""
from pathlib import Path
import json
import hashlib
import numpy as np

OUT = Path(__file__).resolve().parents[1]/'logs/chapter3_light_abc_v3'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    summary = read(OUT/'pilot/b_summary.json'); selection = read(OUT/'b_selection.json')
    status = read(OUT/'status.json'); baseline = read(OUT/'baseline_reproduction.json')
    assert status['phase'] == 'stopped_b_gate' and not selection['passed']
    assert baseline['online']['exact_tensor_equal'] and baseline['ema']['exact_tensor_equal']
    assert hashlib.sha256((OUT/'contract.json').read_bytes()).hexdigest() == selection['contract_sha256']
    assert hashlib.sha256((OUT/'pilot/b_summary.json').read_bytes()).hexdigest() == selection['summary_sha256']
    trace = [json.loads(x) for x in (OUT/'pilot/b_controls/train.jsonl').read_text().splitlines()]
    assert [x['step'] for x in trace] == list(range(1, 1537))
    max_match_error = max(x['arms'][name]['energy_match_max_error'] for x in trace for name in
                          ('ab_pixel_l2match', 'ab_region_l2match', 'ab_region_guided'))
    max_kl_ratio = max(x['arms']['ab_region_guided']['b_kl_to_ret_ratio'] for x in trace)
    assert max_match_error < 1e-5 and max_kl_ratio <= .25+1e-6
    before = read(OUT/'history_before.json')
    for label in ('after_smoke', 'after_b_pilot'):
        after = read(OUT/f'history_{label}.json')
        assert after.pop('matches_before') and after == before
    names = ['a_ref', 'ab_amp_ctrl', 'ab_pixel_l2match', 'ab_region_l2match', 'ab_region_guided']
    evidence = {}; old = read(OUT.parent/'chapter3_light_abc_v2/pilot_summary.json')
    text = ['# v3核查结论：B第一道门槛未通过', '',
            '五个无C对照臂均已完成1536步。三个空间候选全部未通过预注册第一道门槛，流水线按规则停止；没有运行ABC性能pilot、正式五臂或公开集评测。三步ABC冒烟只属于工程检查，权重已丢弃。', '',
            'a_ref在线末步和EMA均与v2 a_v2逐张量完全相等，最大绝对误差0；历史完整内容SHA256一致，排除了基准漂移。', '',
            '## 完整四图库GSV R@1', '',
            '| 模型 | 322 /1536 | 280 /1536 |', '|---|---:|---:|']
    for name in ('boq', *names):
        text.append(f"| {name} | {summary['grids']['23'][name]['r1']} | {summary['grids']['20'][name]['r1']} |")
    text += ['', '五个训练臂不仅R@1条数相同，逐查询首位正确/错误也完全相同：所有B相对A均修复0、损伤0。23网格A相对BoQ修复2个事件；20网格A相对BoQ损伤2个事件，B均未修复。1536事件来自512张图像，每张参与3个图库，不应当成1536个独立样本。', '',
             '## 相对A的边界与尾部变化', '',
             '| 模型 | 322 boundary256差值 | 322固定worst10差值 | 280 boundary256差值 | 双网格安全退化率 |', '|---|---:|---:|---:|---:|']
    for name in names[1:]:
        a23, a20 = summary['grids']['23']['a_ref'], summary['grids']['20']['a_ref']
        r23, r20 = summary['grids']['23'][name], summary['grids']['20'][name]
        text.append(f"| {name} | {r23['boundary256_margin']-a23['boundary256_margin']:+.8f} | {r23['worst10_margin']-a23['worst10_margin']:+.8f} | {r20['boundary256_margin']-a20['boundary256_margin']:+.8f} | {100*r23['safety_vs_a']['rate']:.3f}% / {100*r20['safety_vs_a']['rate']:.3f}% |")
    for grid in ('23', '20'):
        z = np.load(OUT/'pilot/b_controls'/f'gsv_grid{grid}.npz')
        b256 = np.argsort(z['boq_margin'], kind='stable')[:256]
        w154 = np.argsort(z['boq_margin'], kind='stable')[:154]
        assert np.array_equal(b256, z['boundary256_indices']) and np.array_equal(w154, z['worst10_boq_indices'])
        a_margin, a_hit = z['a_ref_margin'], z['a_ref_hits'][:, 0]
        result = {}
        for name in names:
            row = summary['grids'][grid][name]; margin, hit = z[name+'_margin'], z[name+'_hits'][:, 0]
            assert int(hit.sum()) == row['r1']
            assert np.array_equal(z[name+'_query_ids'], z['boq_query_ids'])
            assert np.array_equal(z[name+'_gallery_views'], z['boq_gallery_views'])
            assert np.array_equal(hit, z[name+'_top20'][:, 0] == z[name+'_query_ids']//4)
            assert abs(float(margin[b256].mean())-row['boundary256_margin']) < 1e-8
            assert abs(float(margin[w154].mean())-row['worst10_margin']) < 1e-8
            safe = a_margin > 0
            assert float(((a_margin-margin)[safe] > .008).mean()) == row['safety_vs_a']['rate']
            result[name] = dict(fixes=int((~a_hit & hit).sum()), damage=int((a_hit & ~hit).sum()),
                final_image_ratio_mean=row['diagnostics']['image_ratio']['mean'],
                relative_final_amplitude_vs_a=row['diagnostics']['image_ratio']['mean']/summary['grids'][grid]['a_ref']['diagnostics']['image_ratio']['mean']-1)
        old_a = old['grids'][grid]['a_v2']; old_b = old['grids'][grid]['ab_v2']
        r = summary['grids'][grid]
        old_gain = old_b['boundary64_margin']-old_a['boundary64_margin']
        amp_gain = r['ab_amp_ctrl']['gview0']['boundary64_margin']-r['a_ref']['gview0']['boundary64_margin']
        evidence[grid] = dict(arms=result, v2_compatible384_old_b_gain=old_gain,
                              v2_compatible384_amp_gain=amp_gain, descriptive_gain_ratio=amp_gain/old_gain)
    text += ['', '## 门槛失败的具体原因', '',
        '- 三个空间候选在280均1503条，虽与A持平，但比BoQ的1505少2条；未达到“不低于BoQ”。',
        '- 三个候选在322的boundary256均低于A，没有独立有效性收益。',
        '- 像素版worst10下降0.00017931，区域版下降0.00010847，超过允许下降0.0001；引导版下降0.00009621，单独这一项通过。',
        '- 安全退化率全部为0，说明没有达到阈值的新增大幅损伤；它不能替代正向收益。即使不看280的BoQ条件，三个空间候选仍未通过322近边界改善条件。', '',
        '## 幅度混杂：有线索，不能作完整因果百分比分解', '',
        '均匀幅度对照无需B参数，已经使23/20网格近边界间隔分别改善0.00041132/0.00036575，固定尾部也改善，而R@1没有变化。',
        f"在与v2完全兼容的view0/384查询/旧boundary64子表上，均匀幅度对照的增量约为旧B增量的{100*evidence['23']['descriptive_gain_ratio']:.2f}%（322）和{100*evidence['20']['descriptive_gain_ratio']:.2f}%（280）。这是同一指标的描述性复现比例，不等于旧B全部效果或跨域收益的因果占比；训练后的A、空间分布和局部界仍有区别。", '',
        '## 当前并非最终同幅度对照', '',
        '| 模型 | 322图级残差均值 | 相对A变化 |', '|---|---:|---:|']
    for name in names:
        value = evidence['23']['arms'][name]
        text.append(f"| {name} | {100*value['final_image_ratio_mean']:.5f}% | {100*value['relative_final_amplitude_vs_a']:+.3f}% |")
    text += ['', '三个自适应版本matched/base均值为1、单图误差在数值容差内。但额外0.024平滑局部界再次缩小残差，最后与A相比分别小约5.37%、4.76%、4.43%。因此本轮不能将全部边界下降归因于空间分配错误：给定公式中预先指出的安全界后幅度混杂确实存在。', '',
        '## 跨视角引导没有建立有效独立收益', '',
        '引导版与无引导区域版结构和初始张量相同。引导版在322近边界仅多0.00000844，R@1完全不变，且整体仍低于A。',
        '训练全过程实际KL/B检索梯度范数比最大约0.25000003，满足0.25+1e-6上界；没有预算越界。末128步KL均值约2.114，系数约9.42e-6。系数小不能单独解释为没有作用，因为实际梯度已经使用25%预算。']
    posthoc = read(OUT/'posthoc_guidance_diagnostics.json')
    assert posthoc['model_unchanged'] and posthoc['official_unchanged'] and not posthoc['public_access']
    text += ['',
        f"额外只读诊断在同一组预先固定的最后8个GSV训练批次上比较初始与末步B：KL均值由{posthoc['mean_initial_kl']:.6f}上升到{posthoc['mean_final_kl']:.6f}；当前检索与KL梯度余弦均值为{posthoc['mean_gradient_cosine']:.6f}，{posthoc['conflicting_batches']}/8批方向冲突。这支持目标存在竞争、引导未被有效拟合的判断；不代表所有历史步骤都冲突，也不是对AdamW实际预条件更新方向的直接测量。没有任何优化更新。", '',
        '## 下一步建议（尚未启动）', '',
        '先修正最终幅度不匹配，再评价空间选择本身；不放宽本轮门槛、不跳过B去训练C，也不补跑公开集。',
        '一种有数学依据的下一版方案：保留评分网络与能量匹配，去掉额外平滑局部界，将m限制为1±a。匹配系数最多为1/(1-a)，故逐位置残差不超过0.018*(1+a)/(1-a)倍原特征范数。要求不超过0.024可得a≤1/7，取a=0.14即可给出0.023861<0.024的安全界。此时可用同一整图界保持给定基础残差的最终能量匹配（数值容差内），不需事后描述子加权。',
        '这只是消除已知混杂的可验证设计，不是已经证明的新收益。区域KL还需先核验目标与检索是否一致，不能仅把25%预算调大就宣称会更好。', '',
        '本轮结论：按当前配置，三类空间B均未成立；不能将这等同于所有空间选择网络无效。ABC及公开集没有被测试，故不能回答v2的Pitts-test掉9条是否已解决，也不能比较本轮ABC与历史分阶段性能。', '',
        '原自动报告另存checked_analysis_generated.md；完整指标见review.md，复核证据见b_selection.json、baseline_reproduction.json、pilot/b_controls/*.npz及posthoc_guidance_diagnostics.json。']
    generated = OUT/'checked_analysis_generated.md'
    if not generated.exists(): generated.write_bytes((OUT/'checked_analysis.md').read_bytes())
    (OUT/'checked_analysis.md').write_text('\n'.join(text)+'\n', encoding='utf-8')
    (OUT/'postrun_evidence.json').write_text(json.dumps(dict(
        fixed_subsets_verified=True, complete1536_updates=True, exact_v2_baseline=True, historical_content_unchanged=True,
        max_adaptive_energy_match_error=max_match_error, max_actual_kl_gradient_ratio=max_kl_ratio,
        grids=evidence, guidance_posthoc=posthoc, public_evaluation=False, no_new_training=True), indent=2)+'\n', encoding='utf-8')
    print('POST-RUN VERIFICATION PASSED; analysis saved')


if __name__ == '__main__': main()
