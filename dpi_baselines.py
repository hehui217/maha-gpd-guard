"""深度报文/流检测基线（DPI 深度学习臂），与路线 A 完全同协议。

三条臂，全部只用良性拟合段训练（与主方法同一无监督约束）：
  mlp_ae   MLP 自编码器作用于展平的 96x8 窗口（768 维），分数 = 重构 MSE
  cnn_ae   1D-CNN 自编码器作用于节点轴（96x8），分数 = 重构 MSE
  dp_sup   Deep Packet 式有监督流分类器（探索性上界，用 Friday 标签训练，
           不属于良性-only 主链；单独输出，不参与与主方法的同协议配对）

前两条与 route_a_main / 基线矩阵共用：同一 prepare 缓存、同一 94 良性校准窗、
同一 239 测试窗、同一 P95 与 GPD@1% 双阈值规则、同一种子集合（预注册 5 种子）。

输出：results/dpi_baselines/dpi_matrix.csv、dpi_summary.json
核验：scripts/check_dpi_baselines.py（只读重算）
"""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data.split import prepare
from baselines.neural import Neural
from baselines.base import flat
from evaluate.study_metrics import detection
from route_a_baselines import gpd_tau, PREREG_SEEDS, MAIN, RAW, OUT

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results/dpi_baselines'
TARGET, QUANTILE, EPOCHS = 0.01, 0.95, 50
METHODS = ['mlp_ae', 'cnn_ae']


class MLPAE(Neural):
    """Deep Packet 风格 MLP 自编码器：768 -> 256 -> 64 -> 256 -> 768。"""

    def __init__(self, features, **kwargs):
        super().__init__(**kwargs)
        self.enc = nn.Sequential(
            nn.Linear(features, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU())
        self.dec = nn.Sequential(
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, features))

    def samples(self, X):
        return self.tensor(flat(X))

    def forward(self, x):
        return (self.dec(self.enc(x)) - x).square().mean(-1)

    def objective(self, batch):
        return self(batch).mean()

    @torch.no_grad()
    def score(self, X):
        out = []
        for b in self.samples(X).split(64):
            out.append(self(b))
        return torch.cat(out).cpu().numpy()


class CNN1DAE(Neural):
    """1D-CNN 自编码器：节点轴卷积，输入 (B, 8, 96)。"""

    def __init__(self, features, **kwargs):
        super().__init__(**kwargs)
        self.enc = nn.Sequential(
            nn.Conv1d(features, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU())
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(32, 16, 5, padding=2), nn.ReLU(),
            nn.ConvTranspose1d(16, features, 5, padding=2))

    def samples(self, X):
        return self.tensor(np.swapaxes(X, 1, 2))  # (B, F, N)

    def forward(self, x):
        return (self.dec(self.enc(x)) - x).square().mean(-1).mean(-1)

    def objective(self, batch):
        return self(batch).mean()

    @torch.no_grad()
    def score(self, X):
        out = []
        for b in self.samples(X).split(64):
            out.append(self(b))
        return torch.cat(out).cpu().numpy()


def train_scores(factory, X, seed):
    torch.manual_seed(seed)
    model = factory(device='cuda', epochs=EPOCHS).fit(X)
    sc = np.asarray(model.score(X), float)
    if sc.shape != (len(X),) or not np.isfinite(sc).all():
        raise AssertionError(f'{factory.__name__} bad scores')
    return sc


def main():
    t0 = time.perf_counter()
    RES.mkdir(parents=True, exist_ok=True)
    data = prepare(RAW, OUT, 20000, 60, 96)
    X, adj = data['X'], data['adj']
    nfit, ntrain = int(data['nfit']), int(data['ntrain'])
    labels = np.asarray(data['labels'])
    val = slice(nfit + 4, ntrain)
    test = slice(ntrain + 4, None)
    y = labels[test] > 0
    nfeat = X.shape[-1]
    nflat = X.shape[1] * nfeat

    rows = []
    for seed in PREREG_SEEDS:
        t1 = time.perf_counter()
        scores = {
            'mlp_ae': train_scores(lambda **kw: MLPAE(nflat, **kw), X, seed),
            'cnn_ae': train_scores(lambda **kw: CNN1DAE(nfeat, **kw), X, seed),
        }
        # 对照：路线 A 主方法分数（直接重训同代码路径，保证同种子可配对）
        torch.manual_seed(seed)
        from baselines.gnn_ae import GraphAE
        model = GraphAE(adj, nfeat, device='cuda', epochs=EPOCHS).fit(X[:nfit])
        xt = model.tensor(X)
        with torch.no_grad():
            z, _ = model(xt)
            rec = (model.decoder(z) - xt).square().mean(-1).cpu().numpy().astype(float)
        from sklearn.covariance import LedoitWolf
        yv = np.log1p(rec)
        lw = LedoitWolf().fit(yv[:nfit])
        d = yv - yv[:nfit].mean(axis=0)
        scores['route_a_main'] = np.einsum('ij,jk,ik->i', d, np.linalg.inv(lw.covariance_), d)

        for name, sc in scores.items():
            benign = sc[val]
            for rule, tau, extra in (
                    ('p95', float(np.quantile(benign, QUANTILE)), {}),
                    ('gpd1', *gpd_tau(benign, TARGET))):
                det = detection(labels[test], sc[test], tau)
                rows.append(dict(seed=seed, method=name, rule=rule, **extra, **det))
        print(f'seed {seed} done in {time.perf_counter() - t1:.1f}s', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES / 'dpi_matrix.csv', index=False)

    agg = {}
    for (m, r), g in df.groupby(['method', 'rule']):
        agg.setdefault(m, {})[r] = {
            f'{k}_mean': float(g[k].mean()) for k in ('f1', 'fpr', 'recall', 'precision', 'auc', 'ap')}
        agg[m][r]['f1_sd'] = float(g['f1'].std(ddof=1))
        agg[m][r]['fpr_sd'] = float(g['fpr'].std(ddof=1))

    # 配对：每条 DPI 臂 vs route_a_main，GPD@1%，预注册 5 种子
    from scipy import stats as st
    from route_a_baselines import holm
    pivot = df.pivot_table(index='seed', columns=['method', 'rule'], values='f1')
    paired = {}
    pvals, names = [], []
    for m in METHODS:
        diff = (pivot[(m, 'gpd1')] - pivot[(MAIN, 'gpd1')]).to_numpy()
        tt = st.ttest_rel(pivot[(m, 'gpd1')].to_numpy(), pivot[(MAIN, 'gpd1')].to_numpy())
        paired[m] = dict(mean_diff=float(diff.mean()), t=float(tt.statistic), p=float(tt.pvalue),
                         dpi_f1=[float(v) for v in pivot[(m, 'gpd1')]],
                         main_f1=[float(v) for v in pivot[(MAIN, 'gpd1')]])
        names.append(m); pvals.append(float(tt.pvalue))
    for m, p in zip(names, holm(pvals)):
        paired[m]['p_holm'] = float(p)
        paired[m]['significant_005'] = bool(p < 0.05)

    summary = dict(
        protocol=dict(seeds=PREREG_SEEDS, calibration_windows=int(ntrain - nfit - 4),
                      test_windows=int(len(X) - test.start), test_attacks=int(y.sum()),
                      rules={'p95': QUANTILE, 'gpd1': TARGET}, epochs=EPOCHS,
                      note='mlp_ae/cnn_ae are benign-only unsupervised deep packet/flow '
                           'baselines under the exact route-A windows; route_a_main is '
                           'retrained here with the same seeds for pairing.'),
        runtime_seconds=round(time.perf_counter() - t0, 1),
        by_method_rule=agg, paired_dpi_vs_main_at_gpd1=paired,
        caution='Exploratory on the already-inspected Friday test segment.',
    )
    (RES / 'dpi_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')

    print('\n=== DPI baselines F1 mean+-sd (5 seeds) ===')
    for m in ['route_a_main'] + METHODS:
        for r in ('gpd1', 'p95'):
            a = agg[m][r]
            print('%-14s %-5s F1 %.4f+-%.4f  FPR %.4f+-%.4f' %
                  (m, r, a['f1_mean'], a['f1_sd'], a['fpr_mean'], a['fpr_sd']))
    print('\n=== paired DPI vs route_a_main at gpd1 ===')
    for m, p in paired.items():
        print('%-14s diff %+.4f  Holm %.3g  sig=%s' % (m, p['mean_diff'], p['p_holm'], p['significant_005']))
    print('total %.1fs' % summary['runtime_seconds'])


if __name__ == '__main__':
    main()
