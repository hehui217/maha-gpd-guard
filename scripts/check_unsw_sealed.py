"""独立复核 UNSW-NB15 密封评估的冻结分数与 H1 判定。

只读取 results/unsw_sealed 中的归档文件，不重新训练模型，不接触测试段原始标签。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from route_a_baselines import gpd_tau

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/unsw_sealed'
SEEDS = [42, 123, 456, 789, 1024]
# GPD 由 Nelder-Mead 拟合，跨进程末位差异可使阈值在 ~1e-7 相对量级内漂移；
# 这里用 1e-5 容差，并额外要求所有二分类预测与归档阈值完全一致。
GPD_TAU_RTOL = 1e-5


def recompute(y: np.ndarray, s: np.ndarray, tau: float) -> dict:
    pred = s > tau
    yb = y > 0
    tp = int(np.sum(pred & yb))
    fp = int(np.sum(pred & ~yb))
    fn = int(np.sum(~pred & yb))
    tn = int(np.sum(~pred & ~yb))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                 precision=tp / max(tp + fp, 1), recall=tp / (tp + fn),
                 f1=2 * tp / (2 * tp + fp + fn), fpr=fp / (tn + fp),
                 auc=float(roc_auc_score(yb, s)), ap=float(average_precision_score(yb, s)))


def gpd_tau_from_params(xi: float, beta: float, u: float, p_u: float,
                        target: float = 0.01) -> float:
    ratio = target / p_u
    if abs(xi) < 1e-9:
        return float(u - beta * np.log(ratio))
    return float(u + beta * (ratio ** (-xi) - 1.0) / xi)


def main() -> None:
    m = pd.read_csv(OUT / 'eval_matrix.csv')
    sc = pd.read_csv(OUT / 'eval_scores.csv')
    tw = pd.read_csv(OUT / 'test_windows.csv')
    st = pd.read_csv(OUT / 'eval_stats.csv')
    summary = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    for rel, expected in summary['file_sha256'].items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual == expected, (rel, actual, expected)
    assert len(m) == 45 and len(st) == 9
    assert set(m.groupby(['nodes', 'analysis', 'method', 'rule']).size()) == {5}
    bucket = m[m.analysis == 'bucket_sensitivity']
    assert len(bucket) == 10 and set(bucket.nodes) == {48, 192}
    assert set(bucket.method) == {'rec_maha'} and set(bucket.rule) == {'gpd1'}
    assert len(tw) == 715 and int((tw.label > 0).sum()) == 589
    assert int((tw.label == 0).sum()) == 126 and int((tw.flows == 0).sum()) == 31
    for _, row in m[m.rule == 'gpd1'].iterrows():
        recon = gpd_tau_from_params(float(row.xi), float(row.beta), float(row.u),
                                    float(row.p_u), 0.01)
        assert abs(recon - float(row.tau)) <= 1e-9 * max(1.0, abs(float(row.tau))), \
            (row.seed, row.nodes, row.method, recon, row.tau)
    h1 = m[(m.nodes == 96) & (m.analysis == 'h1_main') &
           (m.method == 'rec_maha') & (m.rule == 'gpd1')].sort_values('seed')
    assert list(h1.seed.astype(int)) == SEEDS, list(h1.seed)
    assert len(sc) == 5 * (124 + 715)
    checked = 0
    h1_re = []
    max_tau_rel = 0.0
    for seed in SEEDS:
        d = sc[sc.seed == seed]
        cal = d[d.part == 'calibration'].sort_values('index')
        tst = d[d.part == 'test'].sort_values('index')
        assert len(cal) == 124 and len(tst) == 715
        assert (cal.label == 0).all()
        assert cal.index.is_unique and tst.index.is_unique
        merged = tst.merge(tw, on='index', suffixes=('', '_tw'), how='left', validate='one_to_one')
        assert len(merged) == 715 and (merged.label == merged.label_tw).all()
        y = merged.label.to_numpy()
        for method in ('rec_maha', 'scalar_rec', 'rec_noK', 'joint_g1', 'ocsvm'):
            rules = ['gpd1', 'p95'] if method in ('rec_maha', 'scalar_rec') else ['gpd1']
            for rule in rules:
                analysis = 'h1_main' if (method == 'rec_maha' and rule == 'gpd1') else 'secondary'
                row = m[(m.nodes == 96) & (m.analysis == analysis) &
                        (m.method == method) & (m.rule == rule) & (m.seed == seed)]
                assert len(row) == 1, (method, rule, seed)
                row = row.iloc[0]
                cal_s = cal[method].to_numpy(float)
                tst_s = merged[method].to_numpy(float)
                assert np.isfinite(cal_s).all() and np.isfinite(tst_s).all()
                if rule == 'gpd1':
                    tau_refit, _ = gpd_tau(cal_s, 0.01)
                else:
                    tau_refit = float(np.quantile(cal_s, 0.95))
                tau_rel = abs(tau_refit - float(row.tau)) / max(1.0, abs(float(row.tau)))
                assert tau_rel <= GPD_TAU_RTOL, (method, rule, seed, tau_refit, row.tau, tau_rel)
                max_tau_rel = max(max_tau_rel, tau_rel)
                rec = recompute(y, tst_s, float(row.tau))
                for k, v in rec.items():
                    assert abs(v - float(row[k])) <= 1e-10, (method, rule, seed, k, v, row[k])
                rec_refit = recompute(y, tst_s, float(tau_refit))
                assert rec_refit == rec, (method, rule, seed, tau_refit, row.tau)
                checked += 1
                if analysis == 'h1_main':
                    h1_re.append(rec)
    f1_mean = float(np.mean([r['f1'] for r in h1_re]))
    fpr_mean = float(np.mean([r['fpr'] for r in h1_re]))
    verdict = summary['h1_verdict']
    assert abs(f1_mean - verdict['mean_f1']) <= 1e-12
    assert abs(fpr_mean - verdict['mean_fpr']) <= 1e-12
    for field, key in (('f1', 'per_seed_f1'), ('fpr', 'per_seed_fpr'),
                       ('tp', 'per_seed_tp'), ('fp', 'per_seed_fp'),
                       ('fn', 'per_seed_fn'), ('tn', 'per_seed_tn')):
        assert np.allclose([r[field] for r in h1_re], verdict[key], rtol=0, atol=1e-12), field
    h1_st = st[(st.nodes == 96) & (st.analysis == 'h1_main') &
               (st.method == 'rec_maha') & (st.rule == 'gpd1')]
    assert len(h1_st) == 1
    assert abs(float(h1_st.f1_mean.iloc[0]) - f1_mean) <= 1e-12
    assert abs(float(h1_st.fpr_mean.iloc[0]) - fpr_mean) <= 1e-12
    assert verdict['f1_pass'] is True and verdict['fpr_pass'] is False
    assert verdict['passed'] is False
    print('frozen file SHA-256: 3/3 matched summary.json')
    print('matrix internal consistency: 45 rows, 9 aggregate rows, 5 seeds per cell')
    print('checked', checked, 'method/rule/seed rows from archived scores; refit threshold max rel diff %.2e; 0 prediction flips'
          % max_tau_rel)
    print('test windows: 715 = 589 positive + 126 negative; empty negative:', int((tw.flows == 0).sum()))
    print('H1 recomputed: mean F1 %.6f (pass), mean FPR %.6f (fail), verdict passed=%s'
          % (f1_mean, fpr_mean, verdict['passed']))
    print('H1 per-seed FP/FN:', [(r['fp'], r['fn']) for r in h1_re])


if __name__ == '__main__':
    main()
