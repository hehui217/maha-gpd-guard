"""UNSW-NB15 预注册密封评估（唯一一次）。

在 prereg commit 之后单独提交，并在提交后只运行一次。主判定只读取
`rec_maha` + `gpd1` + nodes=96 的 5 个种子结果；其余方法均为预注册 §4.1
描述的次要描述性结果。不得在查看测试结果后修改本脚本、配置或读取器。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.covariance import LedoitWolf

from baselines.gnn_ae import GraphAE
from baselines.ocsvm import OCSVM
from data import unsw
from evaluate.study_metrics import detection
from route_a_baselines import bootstrap_ci, gpd_tau

ROOT = Path(__file__).resolve().parent
CFG_PATH = ROOT / 'configs/unsw.yaml'
OUT = ROOT / 'results/unsw_sealed'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def git_field(*args: str) -> str | None:
    try:
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maha_score(y: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    yf = y[fit_rows]
    if not np.isfinite(yf).all():
        raise FloatingPointError('马氏距离拟合行出现非有限值')
    lw = LedoitWolf().fit(yf)
    d = y - yf.mean(axis=0)
    with np.errstate(invalid='ignore'):
        s = np.einsum('ij,jk,ik->i', d, np.linalg.inv(lw.covariance_), d)
    return s.astype(float)


def rec_score(rec: np.ndarray, nfit: int) -> np.ndarray:
    return maha_score(np.log1p(np.asarray(rec, float)), np.arange(nfit))


def node_energies(model: GraphAE, X: np.ndarray):
    xt = model.tensor(X)
    with torch.no_grad():
        z, _ = model(xt)
        rec = (model.decoder(z) - xt).square().mean(-1).cpu().numpy().astype(float)
        K = model.K.weight
        kz = z @ K.t()
        evo = np.full((len(z), z.shape[1]), np.nan, dtype=float)
        evo[1:] = (z[1:] - kz[:-1]).square().mean(-1).cpu().numpy().astype(float)
    return rec, evo


def evo_score(evo: np.ndarray, nfit: int) -> np.ndarray:
    y = np.log1p(evo)
    s = maha_score(y, np.arange(1, nfit))
    s[~np.isfinite(y).all(axis=1)] = np.nan
    return s


def scalar_score(rec: np.ndarray, nfit: int) -> np.ndarray:
    s = np.log1p(np.asarray(rec, float).mean(axis=1))
    mu = float(s[:nfit].mean())
    sd = float(s[:nfit].std())
    return (s - mu) / max(sd, 1e-12)


def threshold(cal: np.ndarray, rule: str, cfg: dict):
    cal = np.asarray(cal, float)
    if not np.isfinite(cal).all():
        raise FloatingPointError('校准分数出现非有限值')
    if rule == 'gpd1':
        tau, extra = gpd_tau(cal, float(cfg['target_fpr']))
        return float(tau), extra
    if rule == 'p95':
        return float(np.quantile(cal, float(cfg['calibration_quantile']))), {}
    raise ValueError(f'未知阈值规则: {rule}')


def eval_methods(scores: dict, labels: np.ndarray, nfit: int, ntrain: int,
                 rules: dict, cfg: dict, common: dict) -> tuple[list, list]:
    rows = []
    cal_idx = np.arange(nfit + int(cfg['warmup']), ntrain)
    test_idx = np.arange(ntrain + int(cfg['warmup']), len(labels))
    y = labels[test_idx]
    for method, rule_list in rules.items():
        if method not in scores:
            raise KeyError(method)
        s = np.asarray(scores[method], float)
        if not np.isfinite(s[cal_idx]).all() or not np.isfinite(s[test_idx]).all():
            raise FloatingPointError(f'{method}: 校准/测试分数非有限')
        for rule in rule_list:
            tau, extra = threshold(s[cal_idx], rule, cfg)
            det = detection(y, s[test_idx], tau)
            row = dict(**common, method=method, rule=rule, tau=float(tau),
                       n_fit=int(nfit), n_cal=int(len(cal_idx)), n_test=int(len(test_idx)),
                       **extra, **det)
            rows.append(row)
    return rows, test_idx


def train_with_k(data: dict, seed: int, epochs: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    nfit = int(data['nfit'])
    t0 = time.perf_counter()
    set_seed(seed)
    model = GraphAE(data['adj'], data['X'].shape[-1], device='cuda', epochs=epochs).fit(data['X'][:nfit])
    rec, evo = node_energies(model, data['X'])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    K = model.K.weight.detach().cpu().numpy().astype(float)
    radius = float(np.abs(np.linalg.eigvals(K)).max())
    if rec.shape != data['X'].shape[:2] or not np.isfinite(rec).all():
        raise AssertionError('重构能量形状或取值错误')
    if not np.isfinite(evo[1:]).all():
        raise AssertionError('演化能量出现非有限值')
    return rec, evo, elapsed, radius


def train_no_k(data: dict, seed: int, epochs: int) -> tuple[np.ndarray, float]:
    nfit = int(data['nfit'])
    t0 = time.perf_counter()
    set_seed(seed)
    model = GraphAE(data['adj'], data['X'].shape[-1], dynamics=False,
                    device='cuda', epochs=epochs).fit(data['X'][:nfit])
    xt = model.tensor(data['X'])
    with torch.no_grad():
        z, _ = model(xt)
        rec = (model.decoder(z) - xt).square().mean(-1).cpu().numpy().astype(float)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if rec.shape != data['X'].shape[:2] or not np.isfinite(rec).all():
        raise AssertionError('去 K 重构能量形状或取值错误')
    return rec, elapsed


def run_main_nodes(data: dict, cfg: dict, seeds: list[int], nodes: int,
                   include_secondary: bool) -> tuple[list, list, list]:
    nfit, ntrain = int(data['nfit']), int(data['ntrain'])
    labels = np.asarray(data['labels'], dtype=np.int64)
    warmup = int(cfg['warmup'])
    rows, score_rows, diag = [], [], []
    if include_secondary and nodes != 96:
        raise ValueError('次要方法只在主协议 nodes=96 上运行')
    for seed in seeds:
        rec, evo, elapsed, radius = train_with_k(data, seed, int(cfg['epochs']))
        scores = {'rec_maha': rec_score(rec, nfit)}
        if not include_secondary:
            common = dict(dataset='UNSW-NB15', nodes=int(nodes), seed=int(seed),
                          analysis='bucket_sensitivity', fit_seconds=float(elapsed),
                          no_k_seconds=None, spectral_radius=float(radius))
            r_main, _ = eval_methods(scores, labels, nfit, ntrain,
                                     {'rec_maha': ['gpd1']}, cfg, common)
            rows.extend(r_main)
            diag.append(dict(nodes=int(nodes), seed=int(seed), fit_seconds=float(elapsed),
                             no_k_seconds=None, spectral_radius=float(radius)))
            print(f'nodes={nodes} seed={seed}: fit={elapsed:.1f}s rho(K)={radius:.4f}', flush=True)
            continue

        scores['scalar_rec'] = scalar_score(rec, nfit)
        scores['evo_K_maha'] = evo_score(evo, nfit)
        scores['joint_g1'] = scores['rec_maha'] + scores['evo_K_maha']
        rec_no, elapsed_no = train_no_k(data, seed, int(cfg['epochs']))
        scores['rec_noK'] = rec_score(rec_no, nfit)
        oc = OCSVM().fit(data['X'][:nfit])
        scores['ocsvm'] = np.asarray(oc.score(data['X']), float)
        for m, s in scores.items():
            if not np.isfinite(s[ntrain + warmup:]).all():
                raise FloatingPointError(f'{m}: 测试分数非有限')
        common = dict(dataset='UNSW-NB15', nodes=96, seed=int(seed), analysis='h1_main',
                      fit_seconds=float(elapsed), no_k_seconds=float(elapsed_no),
                      spectral_radius=float(radius))
        r_main, _ = eval_methods(scores, labels, nfit, ntrain,
                                 {'rec_maha': ['gpd1', 'p95']}, cfg, common)
        for r in r_main:
            if r['rule'] == 'p95':
                r['analysis'] = 'secondary'
        rows.extend(r_main)
        r_sec, test_idx = eval_methods(
            scores, labels, nfit, ntrain,
            {'scalar_rec': ['gpd1', 'p95'], 'rec_noK': ['gpd1'],
             'joint_g1': ['gpd1'], 'ocsvm': ['gpd1']},
            cfg, dict(common, analysis='secondary'))
        rows.extend(r_sec)
        # 审计用逐窗分数（只写校准与测试行；不含拟合行）。
        cal_idx = np.arange(nfit + warmup, ntrain)
        for idx, part in ((cal_idx, 'calibration'), (test_idx, 'test')):
            for i in idx:
                score_rows.append(dict(
                    seed=int(seed), part=part, index=int(i),
                    timestamp=int(data['timestamps'][i]),
                    wall_clock=pd.Timestamp(int(data['timestamps'][i]), unit='s').strftime('%Y-%m-%d %H:%M:%S'),
                    label=int(labels[i]), flows=int(data['flows'][i]),
                    attack_flows=int(data['attack_flows'][i]),
                    **{m: float(scores[m][i]) for m in
                       ('rec_maha', 'scalar_rec', 'rec_noK', 'joint_g1', 'evo_K_maha', 'ocsvm')}))
        diag.append(dict(nodes=96, seed=int(seed), fit_seconds=float(elapsed),
                         no_k_seconds=float(elapsed_no), spectral_radius=float(radius)))
        print(f'nodes=96 seed={seed}: fit={elapsed:.1f}s noK={elapsed_no:.1f}s '
              f'rho(K)={radius:.4f}', flush=True)
    return rows, score_rows, diag


def aggregate(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(int(cfg['bootstrap_seed']))
    metrics = ['f1', 'fpr', 'recall', 'precision', 'auc', 'ap', 'tp', 'fp', 'fn', 'tn',
               'events', 'detected']
    out = []
    for (nodes, analysis, method, rule), g in df.groupby(['nodes', 'analysis', 'method', 'rule']):
        g = g.sort_values('seed')
        e = dict(nodes=int(nodes), analysis=analysis, method=method, rule=rule, n_seeds=len(g))
        for k in metrics:
            v = g[k].to_numpy(float)
            ok = np.isfinite(v)
            e[f'{k}_mean'] = float(v[ok].mean()) if ok.any() else np.nan
            e[f'{k}_sd'] = float(v[ok].std(ddof=1)) if ok.sum() > 1 else np.nan
            if k in ('f1', 'fpr') and ok.sum() > 1:
                lo, hi = bootstrap_ci(v[ok], rng, b=int(cfg['bootstrap_b']))
                e[f'{k}_ci95_lo'], e[f'{k}_ci95_hi'] = lo, hi
        for col in ('xi', 'beta', 'u', 'shift', 'p_u', 'tau'):
            v = g[col].to_numpy(float) if col in g.columns else np.array([np.nan])
            ok = np.isfinite(v)
            e[f'{col}_mean'] = float(v[ok].mean()) if ok.any() else np.nan
        out.append(e)
    return pd.DataFrame(out)


def sanitize(o):
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def evaluate(data: dict, cfg: dict, nodes: int = 96, include_secondary: bool = True):
    seeds = [int(x) for x in cfg['seeds']]
    rows, score_rows, diag = run_main_nodes(data, cfg, seeds, nodes, include_secondary)
    return rows, score_rows, diag


def self_test() -> None:
    """仅用合成张量做离线自检，不接触 UNSW 数据。"""
    rng = np.random.default_rng(7)
    T, N, F = 330, 12, 8
    X = rng.normal(size=(T, N, F)).astype(np.float32) * 0.2 + 0.1
    X[220:300] += 1.5
    A = rng.uniform(0, 1, size=(N, N))
    A = np.log1p(A + A.T) + np.eye(N)
    sc = A.sum(axis=1) ** -0.5
    A = (sc[:, None] * A * sc[None, :]).astype(np.float32)
    labels = np.zeros(T, dtype=np.int64)
    labels[220:300] = 1
    timestamps = 1_700_000_000 + np.arange(T, dtype=np.int64) * 60
    data = dict(X=X, adj=A, nfit=100, ntrain=200, labels=labels, timestamps=timestamps,
                flows=np.ones(T, dtype=np.int64), attack_flows=labels.copy())
    cfg = dict(seeds=[42, 123], epochs=2, warmup=4, target_fpr=0.05,
               calibration_quantile=0.95, bootstrap_seed=1, bootstrap_b=200)
    rows, score_rows, _ = evaluate(data, cfg, nodes=96, include_secondary=True)
    df = pd.DataFrame(rows)
    assert len(score_rows) == 2 * (96 + 126) * 1
    required = {'rec_maha', 'scalar_rec', 'rec_noK', 'joint_g1', 'ocsvm'}
    assert required <= set(df['method'])
    assert df[(df.analysis == 'h1_main') & (df.method == 'rec_maha') & (df.rule == 'gpd1')].shape[0] == 2
    brows, bscore, _ = evaluate(data, cfg, nodes=48, include_secondary=False)
    bdf = pd.DataFrame(brows)
    assert len(bscore) == 0 and set(bdf['analysis']) == {'bucket_sensitivity'}
    assert len(bdf) == 2 and set(bdf['method']) == {'rec_maha'} and set(bdf['rule']) == {'gpd1'}
    print('self-test ok:', df.shape, 'bucket rows', len(bdf), 'score_rows', len(score_rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding='utf-8'))
    if cfg['sha256'] != unsw.SHA256 or cfg['root'] != str(unsw.RAW_PATH):
        raise ValueError('冻结配置与读取器常量不一致')
    if [int(x) for x in cfg['seeds']] != [42, 123, 456, 789, 1024]:
        raise ValueError('冻结种子不符')
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('密封评估需要 CUDA')
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    data = unsw.load(nodes=96)
    print('loaded', data['X'].shape, data['meta'], flush=True)
    rows, score_rows, diag = run_main_nodes(data, cfg, [int(x) for x in cfg['seeds']], 96, True)
    for n in cfg.get('bucket_sensitivity', []):
        dn = unsw.load(nodes=int(n))
        rn, _, diagn = run_main_nodes(dn, cfg, [int(x) for x in cfg['seeds']], int(n), False)
        rows.extend(rn)
        diag.extend(diagn)
        print('bucket sensitivity finished', n, 'rows', len(rn), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'eval_matrix.csv', index=False)
    pd.DataFrame(score_rows).to_csv(OUT / 'eval_scores.csv', index=False)
    pd.DataFrame(diag).to_csv(OUT / 'fit_diag.csv', index=False)
    test_idx = np.arange(data['ntrain'] + int(cfg['warmup']), len(data['labels']))
    pd.DataFrame(dict(index=test_idx, timestamp=data['timestamps'][test_idx],
                      wall_clock=[pd.Timestamp(int(t), unit='s').strftime('%Y-%m-%d %H:%M:%S')
                                  for t in data['timestamps'][test_idx]],
                      label=data['labels'][test_idx], flows=data['flows'][test_idx],
                      attack_flows=data['attack_flows'][test_idx])).to_csv(
        OUT / 'test_windows.csv', index=False)
    agg = aggregate(df, cfg)
    agg.to_csv(OUT / 'eval_stats.csv', index=False)

    h1 = df[(df.nodes == 96) & (df.analysis == 'h1_main') &
            (df.method == 'rec_maha') & (df.rule == 'gpd1')].sort_values('seed')
    if len(h1) != 5:
        raise AssertionError(f'H1 行数应为 5，实际 {len(h1)}')
    h1_mean_f1 = float(h1.f1.mean())
    h1_mean_fpr = float(h1.fpr.mean())
    verdict = dict(
        hypothesis='H1', method='rec_maha', rule='gpd1', nodes=96,
        seeds=[int(x) for x in h1.seed], n_seeds=int(len(h1)),
        mean_f1=h1_mean_f1, sd_f1=float(h1.f1.std(ddof=1)),
        mean_fpr=h1_mean_fpr, sd_fpr=float(h1.fpr.std(ddof=1)),
        f1_min=float(cfg['h1_f1_min']), fpr_max=float(cfg['h1_fpr_max']),
        f1_pass=bool(h1_mean_f1 >= float(cfg['h1_f1_min'])),
        fpr_pass=bool(h1_mean_fpr <= float(cfg['h1_fpr_max'])),
        passed=bool(h1_mean_f1 >= float(cfg['h1_f1_min']) and
                    h1_mean_fpr <= float(cfg['h1_fpr_max'])),
        per_seed_f1=[float(x) for x in h1.f1],
        per_seed_fpr=[float(x) for x in h1.fpr],
        per_seed_tau=[float(x) for x in h1.tau],
        per_seed_tp=[int(x) for x in h1.tp], per_seed_fp=[int(x) for x in h1.fp],
        per_seed_fn=[int(x) for x in h1.fn], per_seed_tn=[int(x) for x in h1.tn],
    )
    summary = dict(
        generated_by='unsw_sealed_eval.py', runtime_seconds=round(time.perf_counter() - t0, 1),
        config=cfg, data_meta=data['meta'], h1_verdict=verdict,
        prereg_commit=git_field('log', '-1', '--format=%H', '--grep=^prereg:'),
        prereg_time=git_field('log', '-1', '--format=%cI', '--grep=^prereg:'),
        eval_commit=git_field('rev-parse', 'HEAD'),
        eval_time=git_field('show', '-s', '--format=%cI', 'HEAD'),
        file_sha256={'configs/unsw.yaml': sha256_file(CFG_PATH),
                     'data/unsw.py': sha256_file(ROOT / 'data/unsw.py'),
                     'unsw_sealed_eval.py': sha256_file(Path(__file__))},
        aggregate=agg.to_dict('records'), fit_diag=diag,
        notes=[
            'H1 只由 rec_maha + gpd1 + nodes=96 + 5 seeds 判定；其余方法只作描述性报告。',
            '冻结配置与评估脚本的 SHA-256、prereg/eval commit 一并存档。',
            '测试段只评估一次；任何事后分析均须标注为探索性并在报告中披露。',
        ],
    )
    (OUT / 'summary.json').write_text(
        json.dumps(sanitize(summary), indent=1, ensure_ascii=False, allow_nan=False),
        encoding='utf-8')
    print('\nH1 verdict:', json.dumps(sanitize(verdict), ensure_ascii=False), flush=True)
    show = agg[(agg.nodes == 96) & (agg.rule == 'gpd1')]
    print(show[['analysis', 'method', 'f1_mean', 'f1_sd', 'fpr_mean', 'recall_mean',
                'precision_mean', 'auc_mean', 'ap_mean']].to_string(index=False))
    print('total %.1fs' % (time.perf_counter() - t0), flush=True)


if __name__ == '__main__':
    main()
