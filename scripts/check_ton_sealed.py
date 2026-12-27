"""只读核验 results/ton_sealed/ 归档（不重训、不读原始标签文件做指标）。"""
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results/ton_sealed'
SEEDS = [42, 123, 456, 789, 1024]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    summary = json.loads((RES / 'summary.json').read_text(encoding='utf-8'))
    # 冻结文件哈希
    for rel, want in summary['file_sha256'].items():
        got = sha256_file(ROOT / rel)
        assert got == want, f'{rel}: {got} != {want}'
    # 结构
    df = pd.read_csv(RES / 'eval_matrix.csv')
    scores = pd.read_csv(RES / 'eval_scores.csv')
    tw = pd.read_csv(RES / 'test_windows.csv')
    assert len(tw) == 296 and int(tw.label.sum()) == 50
    h1 = df[(df.nodes == 96) & (df.method == 'rec_maha') & (df.rule == 'gpd1')].sort_values('seed')
    assert len(h1) == 5 and h1.seed.tolist() == SEEDS
    # 混淆矩阵自洽
    tp, fp, fn, tn = (h1[c].to_numpy() for c in ('tp', 'fp', 'fn', 'tn'))
    f1 = 2 * tp / (2 * tp + fp + fn)
    fpr = fp / (fp + tn)
    assert np.allclose(f1, h1.f1.to_numpy(), atol=1e-12)
    assert np.allclose(fpr, h1.fpr.to_numpy(), atol=1e-12)
    # H1 与 summary 一致
    v = summary['h1_verdict']
    assert abs(v['mean_f1'] - float(h1.f1.mean())) < 1e-12
    assert abs(v['mean_fpr'] - float(h1.fpr.mean())) < 1e-12
    assert v['passed'] == (v['f1_pass'] and v['fpr_pass'])
    # 阶梯一致性
    lad = summary['ladder']
    assert len(lad['rungs']) == 4
    for e in lad['rungs']:
        g = df[(df.nodes == 96) & (df.method == e['method']) & (df.rule == e['rule'])]
        assert len(g) == 5
        assert abs(g.f1.mean() - e['mean_f1']) < 1e-12
        assert abs(g.fpr.mean() - e['mean_fpr']) < 1e-12
        assert e['passed'] == (e['f1_pass'] and e['fpr_pass'])
    # 校准分与测试分可从 eval_scores 重建阈值附近的排序（GPD 行）
    for seed in SEEDS:
        s = scores[scores.seed == seed]
        cal = s[s.part == 'calibration'].sort_values('row_in_part')
        assert len(cal) == 121 and cal.label.sum() == 0
        test = s[s.part == 'test']
        assert len(test) == 296 and int(test.label.sum()) == 50
        row = h1[h1.seed == seed].iloc[0]
        # 阈值必须是校准分的函数：gpd 阈值 > 校准 max 不必成立，但校准分有限
        assert np.isfinite(cal.rec_maha).all() and np.isfinite(test.rec_maha).all()
        # 指标按分数>tau 重算
        sc = test.rec_maha.to_numpy()
        y = test.label.to_numpy() > 0
        flags = sc > float(row.tau)
        tp2 = int((flags & y).sum()); fp2 = int((flags & ~y).sum())
        fn2 = int((~flags & y).sum()); tn2 = int((~flags & ~y).sum())
        assert (tp2, fp2, fn2, tn2) == (int(row.tp), int(row.fp), int(row.fn), int(row.tn)), \
            (seed, tp2, fp2, fn2, tn2, row.tp, row.fp, row.fn, row.tn)
    print(f'OK: H1 mean F1 {v["mean_f1"]:.4f} (pass={v["f1_pass"]}), '
          f'FPR {v["mean_fpr"]:.4f} (pass={v["fpr_pass"]}), passed={v["passed"]}; '
          f'ladder_pass={lad["ladder_pass"]} first={lad["first_passing_rung"]}; '
          f'hashes 3/3, scores 5x(121+296) verified')


if __name__ == '__main__':
    main()
