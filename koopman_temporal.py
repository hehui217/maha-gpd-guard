"""K-MaGPD: per-node Koopman evolution residual under the temporal protocol.

Why this study exists
---------------------
The route-A main score uses ONLY the per-node reconstruction energy; the learned
Koopman operator K appears only as a training regulariser.  Under the
chronology-faithful split (temporal_split.py) that score loses almost all of its
ranking power (AUC ~0.55), so the question "does K contribute anything a
reviewer can see?" has never been answered on a defensible protocol.

This script answers it with one controlled matrix.  Every method is trained on
the same fit windows, calibrated on the same benign windows and evaluated on the
same test rows under both threshold rules.

Methods (all are window scores, higher = more anomalous)
  rec              per-node reconstruction energy, log1p, fit-only Ledoit-Wolf
                   covariance, squared Mahalanobis            (= route-A main)
  evo_K            per-node ONE-STEP Koopman residual aligned at the predicted
                   time: r^K_t = mean_d (z_t - K z_{t-1})^2, same transform.
                   Causal: uses z_{t-1} and z_t only.
  evo_steady       per-node fixed-point residual mean_d (z_t - K z_t)^2.
  evo_diff         per-node first difference mean_d (z_t - z_{t-1})^2, i.e. the
                   identity-operator control ("is the LEARNED K better than
                   simply differencing the latents?").
  evo_scalar       scalar version of evo_K (mean over nodes, log1p, z-score).
                   Control for "the gain needs per-node Mahalanobis, not a
                   scalar evolution term".
  joint_g<g>       rec + g * evo_K for g in {0.3, 1, 3}.  g = 1 is the
                   pre-registered primary; the other two are a sensitivity axis.
  rec_noK          reconstruction score of the SAME architecture trained with
                   dynamics=False (K removed from training).
  evo_rand         evo_K computed with a random 16x16 operator scaled to the
                   learned K's spectral radius, applied to the dynamics=False
                   latents.  Control for "any linear mixing works".
  evo_rand_steady  fixed-point version of evo_rand.

Causality and leakage
  * fit statistics (mean, Ledoit-Wolf covariance) use ONLY rows inside the fit
    segment; the first window of each fit day is excluded because its
    predecessor belongs to another capture day.
  * thresholds use benign calibration windows only; the first calibration
    window is excluded for evolution scores because its predecessor is the last
    fit window of another day.
  * test rows are the SAME for every method: each test day's first window is
    dropped because its predecessor is not inside the evaluated buffer.  The
    reconstruction baseline is therefore also re-scored on that common subset;
    the full-set numbers stay in results/temporal_split/ as published.
  * labels are used only to build the benign view before the split (inside
    data/cic_temporal.py) and to score the frozen test rows.

Outputs
  results/koopman_temporal/matrix.csv          seed x fold x method x rule x scope
  results/koopman_temporal/stats.csv           aggregates + bootstrap CIs
  results/koopman_temporal/summary.json        aggregates, paired tests, config
  results/koopman_temporal/scores_<which>.csv  per-window scores (audit)
  results/koopman_temporal/operators.csv       learned K spectral diagnostics
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.covariance import LedoitWolf

import temporal_split as ts
from baselines.gnn_ae import GraphAE
from data.cic_temporal import ID_LABEL, RAW_DEFAULT, SECONDS, WARMUP, load_all
from evaluate.study_metrics import detection
from route_a_baselines import bootstrap_ci, gpd_tau

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/koopman_temporal'
SEEDS = [42, 123, 456, 789, 1024]
EPOCHS = 50
TARGET = 0.01
QUANTILE = 0.95
GAMMAS = (0.3, 1.0, 3.0)
PRIMARY_GAMMA = 1.0
LATENT = 16
BOOTSTRAP_SEED, BOOTSTRAP_B = 20261222, 10000
# Paired contrasts that decide the paper's claims (method - reference).
CONTRASTS = [
    ('evo_K', 'rec'),            # does the evolution residual add ranking power?
    ('evo_K', 'evo_diff'),       # learned operator vs identity operator
    ('evo_K', 'evo_rand'),       # learned operator vs random operator
    ('evo_K', 'evo_scalar'),     # per-node Mahalanobis vs scalar evolution term
    ('rec', 'rec_noK'),          # does K in training help the reconstruction score?
    ('joint_g1', 'rec'),         # joint score vs the current main score
]


def maha(y, fit_rows):
    """Squared Mahalanobis distance with mean/covariance from `fit_rows` only.

    Rows containing NaN keep NaN so callers can mask them out explicitly.
    """
    yf = y[fit_rows]
    if not np.isfinite(yf).all():
        raise FloatingPointError('non-finite fit rows for Mahalanobis fit')
    lw = LedoitWolf().fit(yf)
    d = y - yf.mean(axis=0)
    with np.errstate(invalid='ignore'):
        return np.einsum('ij,jk,ik->i', d, np.linalg.inv(lw.covariance_), d)


def per_node_energies(model, X, operator=None):
    """Per-node reconstruction / evolution / difference energies (T, N)."""
    xt = model.tensor(X)
    with torch.no_grad():
        z, _ = model(xt)
        rec = (model.decoder(z) - xt).square().mean(-1).cpu().numpy().astype(float)
        T = z.shape[0]
        if operator is not None:
            K = torch.as_tensor(operator, device=z.device, dtype=z.dtype)
        elif model.K is not None:
            K = model.K.weight
        else:
            K = None
        evo = np.full((T, z.shape[1]), np.nan)
        steady = np.full((T, z.shape[1]), np.nan)
        if K is not None:
            kz = z @ K.t()
            evo[1:] = (z[1:] - kz[:-1]).square().mean(-1).cpu().numpy()
            steady[:] = (z - kz).square().mean(-1).cpu().numpy()
        zd = z.cpu().numpy()
        diff = np.full((T, z.shape[1]), np.nan)
        diff[1:] = ((zd[1:] - zd[:-1]) ** 2).mean(-1)
    return dict(rec=rec, evo=evo, steady=steady, diff=diff)


def fit_rows_mask(buf, days, spec):
    """Rows usable for fit-only statistics: inside the fit segment and preceded
    by a window of the SAME capture day."""
    mask = np.zeros(len(buf['X']), dtype=bool)
    mask[:buf['nfit']] = True
    offset = 0
    for day in spec['fit_days']:
        mask[offset] = False          # first window of a day: predecessor is another day
        offset += len(days[day].X_benign)
    mask[0] = False                   # row 0 has no predecessor at all
    return mask


def eval_rows(buf):
    """Common evaluated test rows: every test day minus its first window."""
    rows = []
    for day, (a, b, idx) in buf['test_slices'].items():
        rows.append((day, a + 1, b, idx[1:]))
    return rows


def cal_rows(buf):
    """Calibration rows with a causal predecessor: the first one is dropped."""
    s = buf['cal_slice']
    return np.arange(s.start + 1, s.stop)


def score_set(energies, fit_mask):
    """All window scores for one trained pair of models."""
    out = {}
    for name, key in (('rec', 'rec'), ('evo_K', 'evo'), ('evo_steady', 'steady'), ('evo_diff', 'diff')):
        e = energies[key]
        y = np.log1p(e)
        rows = fit_mask & np.isfinite(y).all(axis=1)
        if rows.sum() < 30:
            out[name] = np.full(len(y), np.nan)
            continue
        out[name] = maha(y, rows)
    # scalar evolution control: mean over nodes, log1p, fit-only z-score
    sc = np.log1p(energies['evo'].mean(axis=1))
    rows = fit_mask & np.isfinite(sc)
    out['evo_scalar'] = np.full(len(sc), np.nan)
    if rows.sum() >= 30:
        mu, sd = sc[rows].mean(), sc[rows].std()
        finite = np.isfinite(sc)
        out['evo_scalar'][finite] = (sc[finite] - mu) / max(sd, 1e-12)
    return out


def run_spec(spec, days, which):
    buf = ts.build(spec, days)
    X, A, nfit = buf['X'], buf['A'], buf['nfit']
    fmask = fit_rows_mask(buf, days, spec)
    crows = cal_rows(buf)
    erows = eval_rows(buf)
    labels = {day: days[day].labels[idx] for day, _, _, idx in erows}
    rows, score_rows, ops = [], [], []
    for seed in SEEDS:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        with_k = GraphAE(A, X.shape[-1], device='cuda', epochs=EPOCHS).fit(X[:nfit])
        e_with = per_node_energies(with_k, X)
        torch.manual_seed(seed + 7777)
        no_k = GraphAE(A, X.shape[-1], dynamics=False, device='cuda', epochs=EPOCHS).fit(X[:nfit])
        e_no = per_node_energies(no_k, X)

        K = with_k.K.weight.detach().cpu().numpy().astype(np.float64)
        radius = float(np.abs(np.linalg.eigvals(K)).max())
        rng = np.random.default_rng(seed)
        rand = rng.normal(size=(LATENT, LATENT)) / np.sqrt(LATENT)
        rand = rand / max(np.abs(np.linalg.eigvals(rand)).max(), 1e-12) * radius
        e_rand = per_node_energies(no_k, X, operator=rand)

        scores = {}
        for name, energies in (('with', e_with), ('no', e_no)):
            s = score_set(energies, fmask)
            if name == 'with':
                scores.update(s)
            else:
                scores['rec_noK'] = s['rec']
        rs = score_set(e_rand, fmask)
        scores['evo_rand'] = rs['evo_K']
        scores['evo_rand_steady'] = rs['evo_steady']
        for g in GAMMAS:
            scores[f'joint_g{g:g}'] = scores['rec'] + g * scores['evo_K']
        elapsed = time.perf_counter() - t0

        for method, s in scores.items():
            cal = s[crows]
            cal = cal[np.isfinite(cal)]
            if len(cal) < 50:
                raise AssertionError(f'{method}: too few finite calibration scores')
            tau_p95 = float(np.quantile(cal, QUANTILE))
            tau_gpd, extra = gpd_tau(cal, TARGET)
            scopes = (['pooled'] + [d for d, _, _, _ in erows]) if len(erows) > 1 else [erows[0][0]]
            for rule, tau, ex in (('p95', tau_p95, {}), ('gpd1', tau_gpd, extra)):
                for scope in scopes:
                    if scope == 'pooled':
                        y = np.concatenate([labels[d] for d, _, _, _ in erows])
                        sc = np.concatenate([s[a:b] for _, a, b, _ in erows])
                    else:
                        a, b = [(a, b) for d, a, b, _ in erows if d == scope][0]
                        y, sc = labels[scope], s[a:b]
                    ok = np.isfinite(sc)
                    if not ok.all():
                        raise AssertionError(f'{method}/{scope}: non-finite test scores')
                    det = ts.detect(y, sc, tau)
                    rows.append(dict(protocol=spec['protocol'], fold=spec['fold'], seed=seed,
                                     method=method, rule=rule, scope=scope, tau=float(tau),
                                     **ex, **det))
        # audit trail: per-window scores of the calibration and test rows
        for k, i in enumerate(crows):
            dd = days[spec['cal_day']]
            score_rows.append(dict(protocol=spec['protocol'], fold=spec['fold'], seed=seed,
                                   part='calibration', day=spec['cal_day'], index=int(i),
                                   label='BENIGN', attack_flows=0,
                                   **{m: float(s[i]) for m, s in scores.items()}))
        for day, a, b, idx in erows:
            dd = days[day]
            for k, i in enumerate(idx):
                score_rows.append(dict(protocol=spec['protocol'], fold=spec['fold'], seed=seed,
                                       part=f'test:{day}', day=day, index=int(i),
                                       label=ID_LABEL.get(int(dd.labels[int(i)]), 'BENIGN'),
                                       attack_flows=int(dd.attack_flows[int(i)]),
                                       **{m: float(s[a + k]) for m, s in scores.items()}))
        ops.append(dict(protocol=spec['protocol'], fold=spec['fold'], seed=seed,
                        spectral_radius=radius, trace=float(np.trace(K)),
                        min_abs_eig=float(np.abs(np.linalg.eigvals(K)).min()),
                        mean_abs_offdiag=float(np.abs(K - np.diag(np.diag(K))).mean()),
                        fit_windows=int(fmask.sum()), cal_windows=len(crows),
                        eval_windows=int(sum(b - a for _, a, b, _ in erows)),
                        seconds=elapsed))
        print(f"{spec['protocol']}/{spec['fold']} seed {seed}: {elapsed:.1f}s  "
              f"rho(K)={radius:.4f}", flush=True)
    return rows, score_rows, ops


def aggregate(df, rng):
    metrics = ['f1', 'fpr', 'recall', 'precision', 'auc', 'ap', 'tp', 'fp', 'fn', 'events', 'detected']
    out = []
    for (proto, fold, method, rule, scope), g in df.groupby(
            ['protocol', 'fold', 'method', 'rule', 'scope']):
        g = g.sort_values('seed')
        e = dict(protocol=proto, fold=fold, method=method, rule=rule, scope=scope, n_seeds=len(g))
        for k in metrics:
            v = g[k].to_numpy(float)
            ok = np.isfinite(v)
            if not ok.any():
                e[f'{k}_mean'] = e[f'{k}_sd'] = np.nan
                continue
            e[f'{k}_mean'] = float(v[ok].mean())
            e[f'{k}_sd'] = float(v[ok].std(ddof=1)) if ok.sum() > 1 else np.nan
            if k in ('f1', 'fpr', 'auc') and ok.sum() > 1:
                lo, hi = bootstrap_ci(v[ok], rng)
                e[f'{k}_ci95_lo'], e[f'{k}_ci95_hi'] = lo, hi
        for col in ('xi', 'beta', 'tau'):
            v = g[col].to_numpy(float) if col in g.columns else np.array([np.nan])
            ok = np.isfinite(v)
            e[f'{col}_mean'] = float(v[ok].mean()) if ok.any() else np.nan
        out.append(e)
    return pd.DataFrame(out)


def contrasts(df, rng):
    """Paired per-seed contrasts (method - reference) with t-test and bootstrap CI."""
    res = []
    for (proto, fold, scope, rule), g in df.groupby(['protocol', 'fold', 'scope', 'rule']):
        piv = g.pivot_table(index='seed', columns='method', values=['f1', 'fpr', 'auc', 'ap'],
                            dropna=False)
        levels = set(piv.columns.get_level_values(0))
        for a, b in CONTRASTS:
            for metric in ('f1', 'auc', 'ap', 'fpr'):
                if metric not in levels or a not in piv[metric].columns or b not in piv[metric].columns:
                    continue
                x = piv[metric][a].to_numpy(float)
                y = piv[metric][b].to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 2:
                    continue
                d = x[ok] - y[ok]
                sd = float(d.std(ddof=1))
                tt = stats.ttest_rel(x[ok], y[ok])
                lo, hi = bootstrap_ci(d, rng)
                res.append(dict(protocol=proto, fold=fold, scope=scope, rule=rule,
                                method=a, reference=b, metric=metric, n=int(ok.sum()),
                                mean_diff=float(d.mean()), sd=sd,
                                ci95_lo=lo, ci95_hi=hi,
                                t=float(tt.statistic), p=float(tt.pvalue),
                                cohen_dz=float(d.mean() / sd) if sd > 0 else None,
                                wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                                ties=int((d == 0).sum()),
                                values_method=[float(v) for v in x[ok]],
                                values_reference=[float(v) for v in y[ok]]))
    return res


def sanitize(o):
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, list):
        return [sanitize(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(o, np.integer):
        return int(o)
    return o


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'AB'
    if which not in ('A', 'B', 'AB'):
        raise SystemExit('usage: koopman_temporal.py [A|B|AB]')
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    days = load_all(RAW_DEFAULT)
    print(f'loaded {sum(len(d.grid) for d in days.values())} windows '
          f'in {time.perf_counter() - t0:.1f}s', flush=True)
    specs = [s for s in ts.protocol_specs() if s['protocol'] in which]
    rows, score_rows, ops = [], [], []
    for spec in specs:
        r, sr, o = run_spec(spec, days, which)
        rows.extend(r)
        score_rows.extend(sr)
        ops.extend(o)
        pd.DataFrame(rows).to_csv(OUT / f'matrix_{which}.csv', index=False)
        print(f'  checkpoint: {len(rows)} rows written', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / f'matrix_{which}.csv', index=False)
    pd.DataFrame(score_rows).to_csv(OUT / f'scores_{which}.csv', index=False)
    pd.DataFrame(ops).to_csv(OUT / f'operators_{which}.csv', index=False)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    agg = aggregate(df, rng)
    agg.to_csv(OUT / f'stats_{which}.csv', index=False)
    con = contrasts(df, rng)
    summary = dict(
        generated_by='koopman_temporal.py', which=which,
        config=dict(seeds=SEEDS, epochs=EPOCHS, target_gpd=TARGET, quantile_p95=QUANTILE,
                    warmup=WARMUP, seconds=SECONDS, nodes=96, latent=LATENT,
                    gammas=list(GAMMAS), primary_gamma=PRIMARY_GAMMA,
                    raw_root=RAW_DEFAULT, torch=str(torch.__version__), device='cuda',
                    encoder='GraphAE(32,16), dynamics=True and dynamics=False',
                    score='log1p -> fit-only LedoitWolf -> squared Mahalanobis',
                    rules=['p95: empirical Q0.95 of benign calibration scores',
                           'gpd1: GPD Q90 tail, target FPR 1%'],
                    eval_rows='each test day minus its first window (common to all methods)',
                    calibration_rows='benign calibration windows minus the first (causal predecessor)'),
        runtime_seconds=round(time.perf_counter() - t0, 1),
        aggregate=agg.to_dict('records'), contrasts=con,
        operators=ops,
        notes=[
            'The route-A main score is reproduced here as `rec`; it is evaluated on the common '
            'test subset (one window fewer per test day) so every method shares identical rows.',
            'evo_K is causal: score at t uses z_{t-1} and z_t only.',
            'evo_diff is the identity-operator control; evo_rand is a random operator with the '
            "learned K's spectral radius applied to the dynamics=False latents.",
            'joint_g1 is the pre-registered primary joint weighting; 0.3 and 3 are sensitivity only.',
            'Labels are used to build the benign view before the split and to score frozen rows.',
        ])
    (OUT / f'summary_{which}.json').write_text(
        json.dumps(sanitize(summary), indent=1, ensure_ascii=False), encoding='utf8')
    print('total %.1fs' % (time.perf_counter() - t0))
    show = agg[(agg.rule == 'gpd1') & (agg.scope == 'pooled')]
    print(show[['method', 'f1_mean', 'f1_sd', 'fpr_mean', 'recall_mean', 'auc_mean', 'ap_mean']]
          .to_string(index=False))


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    main()
