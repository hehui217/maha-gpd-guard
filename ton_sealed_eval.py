"""TON-IoT 预注册密封评估（唯一一次）。

在 `prereg:` commit（docs/preregistration_ton.md + configs/ton.yaml + data/ton.py
+ 本脚本）之后运行且只运行一次。H1 只由 L1 = rec_maha + gpd1 + nodes=96 +
5 种子判定；L2–L4 为预注册阶梯，同一测试段一次性全部评估，无自适应窥视。
其余方法为描述性次要结果。不得在查看测试结果后修改本脚本、配置或读取器。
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
from data import ton
from evaluate.study_metrics import detection
from route_a_baselines import bootstrap_ci, gpd_tau

ROOT = Path(__file__).resolve().parent
CFG_PATH = ROOT / 'configs/ton.yaml'
OUT = ROOT / 'results/ton_sealed'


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
    # 读取器已应用 warm-up；此处不再丢窗。
    cal_idx = np.arange(nfit, ntrain)
    test_idx = np.arange(ntrain, len(labels))
    y = labels[test_idx]
    for method, rule_list in rules.items():
        if method not in scores:
            raise KeyError(method)
        s = np.asarray(scores[method], float)
        if not np.isfinite(s[cal_idx]).all():
            raise FloatingPointError(f'{method}: 校准分数非有限')
        if not np.isfinite(s[test_idx][np.isfinite(s[test_idx])]).all():
            raise FloatingPointError(f'{method}: 测试分数非有限')
        for rule in rule_list:
            tau, extra = threshold(s[cal_idx], rule, cfg)
            # evo 首窗可能为 NaN：用有限掩码评估（首窗在 test 段为索引 0 之前已由
            # 读取器 warm-up 去除；此处仍防御性过滤）。
            sc_test = s[test_idx]
            m = np.isfinite(sc_test)
            det = detection(y[m], sc_test[m], tau)
            row = dict(**common, method=method, rule=rule, tau=float(tau),
                       n_fit=int(nfit), n_cal=int(len(cal_idx)), n_test=int(m.sum()),
                       **extra, **det)
            rows.append(row)
    return rows, test_idx


def train_with_k(data: dict, seed: int, epochs: int):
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


def train_no_k(data: dict, seed: int, epochs: int):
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


def assemble(raw: dict) -> dict:
    """把读取器的分段张量拼成 UNSW 风格的单一序列（warm-up 已在读取器内应用）。"""
    X = np.concatenate([raw['X_fit'], raw['X_cal'], raw['X_test']], axis=0)
    labels = np.concatenate([
        np.zeros(len(raw['X_fit']) + len(raw['X_cal']), dtype=np.int64),
        np.asarray(raw['y_test'], dtype=np.int64)])
    wr = int(raw.get('window_rows', raw['meta'].get('window_rows', 40)))
    flows = np.concatenate([raw['flows_fit'],
                            np.full(len(raw['X_cal']), wr, dtype=np.int64),
                            raw['flows_test']])
    atk = np.concatenate([raw['atk_fit'],
                          np.zeros(len(raw['X_cal']), dtype=np.int64),
                          raw['atk_test']])
    if X.shape[0] != len(labels) or labels.sum() != int(raw['meta']['n_test_attack']):
        raise AssertionError('拼接后的标签构成与预注册不符')
    if labels[:raw['meta']['n_fit'] + raw['meta']['n_cal']].any():
        raise AssertionError('fit/cal 段混入攻击标签')
    return dict(X=X, adj=raw['adjacency'], labels=labels, flows=flows, attack_flows=atk,
                nfit=int(raw['meta']['n_fit']),
                ntrain=int(raw['meta']['n_fit'] + raw['meta']['n_cal']),
                meta=raw['meta'], window_rows=int(raw['meta']['window_rows']))


def run_once(data: dict, cfg: dict, seeds: list[int], analysis: str,
             rules_main: dict, rules_sec: dict, nodes: int):
    nfit, ntrain = int(data['nfit']), int(data['ntrain'])
    labels = np.asarray(data['labels'], dtype=np.int64)
    rows, score_rows, diag = [], [], []
    for seed in seeds:
        rec, evo, elapsed, radius = train_with_k(data, seed, int(cfg['epochs']))
        scores = {'rec_maha': rec_score(rec, nfit)}
        scores['scalar_rec'] = scalar_score(rec, nfit)
        scores['evo_K_maha'] = evo_score(evo, nfit)
        scores['joint_g1'] = scores['rec_maha'] + scores['evo_K_maha']
        rec_no, elapsed_no = train_no_k(data, seed, int(cfg['epochs']))
        scores['rec_noK'] = rec_score(rec_no, nfit)
        oc = OCSVM().fit(data['X'][:nfit])
        scores['ocsvm'] = np.asarray(oc.score(data['X']), float)
        for m, s in scores.items():
            if not np.isfinite(s[ntrain:]).all():
                raise FloatingPointError(f'{m}: 测试分数非有限')
        common = dict(dataset='TON-IoT', nodes=int(nodes), seed=int(seed), analysis=analysis,
                      fit_seconds=float(elapsed), no_k_seconds=float(elapsed_no),
                      spectral_radius=float(radius))
        r_main, test_idx = eval_methods(scores, labels, nfit, ntrain, rules_main, cfg, common)
        rows.extend(r_main)
        if rules_sec:
            r_sec, _ = eval_methods(scores, labels, nfit, ntrain, rules_sec, cfg,
                                    dict(common, analysis='secondary'))
            rows.extend(r_sec)
        cal_idx = np.arange(nfit, ntrain)
        score_names = ('rec_maha', 'scalar_rec', 'rec_noK', 'joint_g1', 'evo_K_maha', 'ocsvm')
        for idx, part in ((cal_idx, 'calibration'), (test_idx, 'test')):
            for i in idx:
                score_rows.append(dict(
                    seed=int(seed), part=part, index=int(i),
                    row_in_part=int(i - (nfit if part == 'calibration' else ntrain)),
                    label=int(labels[i]), flows=int(data['flows'][i]),
                    attack_flows=int(data['attack_flows'][i]),
                    **{m: float(scores[m][i]) for m in score_names}))
        diag.append(dict(nodes=int(nodes), seed=int(seed), fit_seconds=float(elapsed),
                         no_k_seconds=float(elapsed_no), spectral_radius=float(radius)))
        print(f'seed={seed}: fit={elapsed:.1f}s noK={elapsed_no:.1f}s rho(K)={radius:.4f}',
              flush=True)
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


def ladder_verdict(df: pd.DataFrame, cfg: dict) -> dict:
    """按预注册顺序检查 L1→L4；每档需同时满足 F1 与 FPR 门槛。"""
    f1_min = float(cfg['h1_f1_min'])
    fpr_max = float(cfg['h1_fpr_max'])
    rungs = [
        ('L1', 'rec_maha', 'gpd1'),
        ('L2', 'rec_maha', 'p95'),
        ('L3', 'joint_g1', 'gpd1'),
        ('L4', 'rec_noK', 'gpd1'),
    ]
    out, first_pass = [], None
    for name, method, rule in rungs:
        g = df[(df.nodes == 96) & (df.method == method) & (df.rule == rule)].sort_values('seed')
        if len(g) != len(cfg['seeds']):
            raise AssertionError(f'{name} 行数 {len(g)} != {len(cfg["seeds"])}')
        mf1, mfpr = float(g.f1.mean()), float(g.fpr.mean())
        entry = dict(rung=name, method=method, rule=rule,
                     mean_f1=mf1, sd_f1=float(g.f1.std(ddof=1)),
                     mean_fpr=mfpr, sd_fpr=float(g.fpr.std(ddof=1)),
                     f1_pass=bool(mf1 >= f1_min), fpr_pass=bool(mfpr <= fpr_max),
                     passed=bool(mf1 >= f1_min and mfpr <= fpr_max),
                     per_seed_f1=[float(x) for x in g.f1],
                     per_seed_fpr=[float(x) for x in g.fpr],
                     per_seed_tau=[float(x) for x in g.tau],
                     per_seed_tp=[int(x) for x in g.tp], per_seed_fp=[int(x) for x in g.fp],
                     per_seed_fn=[int(x) for x in g.fn], per_seed_tn=[int(x) for x in g.tn])
        out.append(entry)
        if first_pass is None and entry['passed']:
            first_pass = name
    return dict(rungs=out, h1_passed=bool(out[0]['passed']),
                ladder_pass=first_pass is not None, first_passing_rung=first_pass,
                family_note='4 pre-registered rungs evaluated on one test pass; '
                            'ladder_pass is a family claim, disclosed as multiple attempts.')


def self_test() -> None:
    """仅用合成张量离线自检，不接触 TON 数据。"""
    rng = np.random.default_rng(7)
    T, N, F = 400, 12, 8
    X = rng.normal(size=(T, N, F)).astype(np.float32) * 0.2 + 0.1
    X[300:380] += 1.5
    A = rng.uniform(0, 1, size=(N, N))
    A = np.log1p(A + A.T) + np.eye(N)
    sc = A.sum(axis=1) ** -0.5
    A = (sc[:, None] * A * sc[None, :]).astype(np.float32)
    labels = np.zeros(T, dtype=np.int64)
    labels[300:380] = 1
    raw = dict(
        X_fit=X[:200], X_cal=X[200:260], X_test=X[260:],
        y_test=labels[260:], adjacency=A,
        flows_fit=np.full(200, 40, dtype=np.int64),
        flows_test=np.full(T - 260, 40, dtype=np.int64),
        atk_fit=np.zeros(200, dtype=np.int64),
        atk_test=labels[260:].copy(),
        meta=dict(n_fit=200, n_cal=60, n_test=T - 260, n_test_attack=int(labels[260:].sum()),
                  window_rows=40))
    data = assemble(raw)
    cfg = dict(seeds=[42, 123], epochs=2, target_fpr=0.05, calibration_quantile=0.95,
               bootstrap_seed=1, bootstrap_b=200, h1_f1_min=0.65, h1_fpr_max=0.05)
    rows, score_rows, _ = run_once(data, cfg, [42, 123], 'h1_main',
                                   {'rec_maha': ['gpd1', 'p95']},
                                   {'scalar_rec': ['gpd1'], 'rec_noK': ['gpd1'],
                                    'joint_g1': ['gpd1'], 'ocsvm': ['gpd1']}, 96)
    df = pd.DataFrame(rows)
    required = {'rec_maha', 'scalar_rec', 'rec_noK', 'joint_g1', 'ocsvm'}
    assert required <= set(df['method'])
    assert df[(df.method == 'rec_maha') & (df.rule == 'gpd1')].shape[0] == 2
    assert len(score_rows) == 2 * (60 + (T - 260))
    lv = ladder_verdict(df, cfg)
    assert set(r['rung'] for r in lv['rungs']) == {'L1', 'L2', 'L3', 'L4'}
    print('self-test ok:', df.shape, 'ladder', lv['first_passing_rung'])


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
    if cfg['sha256'] != ton.SHA256 or cfg['root'] != str(ton.RAW_PATH):
        raise ValueError('冻结配置与读取器常量不一致')
    if [int(x) for x in cfg['seeds']] != [42, 123, 456, 789, 1024]:
        raise ValueError('冻结种子不符')
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('密封评估需要 CUDA')
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    raw = ton.load(nodes=96)
    data = assemble(raw)
    print('assembled', data['X'].shape, data['meta'], flush=True)
    seeds = [int(x) for x in cfg['seeds']]
    rules_main = {'rec_maha': ['gpd1', 'p95']}
    rules_sec = {'scalar_rec': ['gpd1', 'p95'], 'rec_noK': ['gpd1'],
                 'joint_g1': ['gpd1'], 'ocsvm': ['gpd1']}
    rows, score_rows, diag = run_once(data, cfg, seeds, 'h1_main', rules_main, rules_sec, 96)
    for n in cfg.get('bucket_sensitivity', []):
        rn = ton.load(nodes=int(n))
        dn = assemble(rn)
        rb, _, diagb = run_once(dn, cfg, seeds, 'bucket_sensitivity',
                                {'rec_maha': ['gpd1']}, {}, int(n))
        rows.extend(rb)
        diag.extend(diagb)
        print('bucket sensitivity finished', n, 'rows', len(rb), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'eval_matrix.csv', index=False)
    pd.DataFrame(score_rows).to_csv(OUT / 'eval_scores.csv', index=False)
    pd.DataFrame(diag).to_csv(OUT / 'fit_diag.csv', index=False)
    test_idx = np.arange(data['ntrain'], len(data['labels']))
    pd.DataFrame(dict(index=test_idx, label=data['labels'][test_idx],
                      flows=data['flows'][test_idx],
                      attack_flows=data['attack_flows'][test_idx])).to_csv(
        OUT / 'test_windows.csv', index=False)
    agg = aggregate(df, cfg)
    agg.to_csv(OUT / 'eval_stats.csv', index=False)

    ladder = ladder_verdict(df, cfg)
    h1 = ladder['rungs'][0]
    summary = dict(
        generated_by='ton_sealed_eval.py', runtime_seconds=round(time.perf_counter() - t0, 1),
        config=cfg, data_meta=data['meta'], h1_verdict=h1, ladder=ladder,
        prereg_commit=git_field('log', '-1', '--format=%H', '--grep=^prereg:'),
        prereg_time=git_field('log', '-1', '--format=%cI', '--grep=^prereg:'),
        eval_commit=git_field('rev-parse', 'HEAD'),
        eval_time=git_field('show', '-s', '--format=%cI', 'HEAD'),
        file_sha256={'configs/ton.yaml': sha256_file(CFG_PATH),
                     'data/ton.py': sha256_file(ROOT / 'data/ton.py'),
                     'ton_sealed_eval.py': sha256_file(Path(__file__))},
        aggregate=agg.to_dict('records'), fit_diag=diag,
        notes=[
            'H1 只由 L1 rec_maha + gpd1 + nodes=96 + 5 seeds 判定。',
            'L2–L4 为预注册阶梯，同一测试段一次性评估；ladder_pass 披露为家族性声明。',
            '测试段只评估一次；任何事后分析均须标注为探索性并披露。',
        ],
    )
    (OUT / 'summary.json').write_text(
        json.dumps(sanitize(summary), indent=1, ensure_ascii=False, allow_nan=False),
        encoding='utf-8')
    print('\nH1/Ladder:', json.dumps(sanitize(ladder), ensure_ascii=False), flush=True)
    show = agg[(agg.nodes == 96) & (agg.rule == 'gpd1')]
    print(show[['analysis', 'method', 'f1_mean', 'f1_sd', 'fpr_mean', 'recall_mean',
                'precision_mean', 'auc_mean', 'ap_mean']].to_string(index=False))
    print('total %.1fs' % (time.perf_counter() - t0), flush=True)


if __name__ == '__main__':
    main()
