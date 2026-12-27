"""只读核验 results/dpi_baselines/ 归档（不重训、不读原始数据）。"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results/dpi_baselines'
SEEDS = [42, 123, 456, 789, 1024]
METHODS = ['route_a_main', 'mlp_ae', 'cnn_ae']


def main():
    df = pd.read_csv(RES / 'dpi_matrix.csv')
    assert len(df) == len(SEEDS) * len(METHODS) * 2, len(df)
    assert sorted(df.seed.unique().tolist()) == SEEDS
    assert sorted(df.method.unique().tolist()) == sorted(METHODS)
    assert sorted(df.rule.unique().tolist()) == ['gpd1', 'p95']
    assert not df.duplicated(['seed', 'method', 'rule']).any()
    assert np.isfinite(df[['f1', 'fpr', 'recall', 'precision', 'auc', 'ap']]).all().all()
    assert ((df.f1 >= 0) & (df.f1 <= 1) & (df.fpr >= 0) & (df.fpr <= 1)).all()

    # 混淆矩阵自洽
    tp, fp, fn, tn = (df[c].to_numpy() for c in ('tp', 'fp', 'fn', 'tn'))
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    fpr = np.where(fp + tn > 0, fp / (fp + tn), 0.0)
    assert np.allclose(f1, df.f1.to_numpy(), atol=1e-12)
    assert np.allclose(fpr, df.fpr.to_numpy(), atol=1e-12)

    summary = json.loads((RES / 'dpi_summary.json').read_text(encoding='utf-8'))
    for m in METHODS:
        for r in ('gpd1', 'p95'):
            g = df[(df.method == m) & (df.rule == r)]
            assert len(g) == len(SEEDS)
            a = summary['by_method_rule'][m][r]
            assert abs(g.f1.mean() - a['f1_mean']) < 1e-12
            assert abs(g.fpr.mean() - a['fpr_mean']) < 1e-12

    # 主方法 gpd1 必须复现冻结值 0.8513±0.0147（5 种子）
    main_g = df[(df.method == 'route_a_main') & (df.rule == 'gpd1')].sort_values('seed')
    assert abs(main_g.f1.mean() - 0.8513) < 5e-4, main_g.f1.mean()
    assert abs(main_g.f1.std(ddof=1) - 0.0147) < 5e-4

    # 配对检验重算
    pivot = df.pivot_table(index='seed', columns=['method', 'rule'], values='f1')
    for m in ('mlp_ae', 'cnn_ae'):
        tt = stats.ttest_rel(pivot[(m, 'gpd1')].to_numpy(),
                             pivot[('route_a_main', 'gpd1')].to_numpy())
        stored = summary['paired_dpi_vs_main_at_gpd1'][m]
        assert abs(float(tt.pvalue) - stored['p']) < 1e-12
        assert stored['p_holm'] < 0.05 and stored['significant_005']

    print(f'OK: {len(df)} rows; main gpd1 F1 {main_g.f1.mean():.4f}+-%.4f; '
          f'mlp_ae/cnn_ae Holm-significant below main; summary consistent'
          % main_g.f1.std(ddof=1))


if __name__ == '__main__':
    main()
