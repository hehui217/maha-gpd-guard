"""UNSW-NB15 预注册密封验证的固定读取器。

协议来源于 docs/preregistration.md 与 configs/unsw.yaml。原始 parquet 是一个文件，
但包含两个由 26 天空档分隔的采集段；预注册修订将每个采集段视为一个逻辑文件，
各自按 stime 稳定排序后等距抽样最多 20,000 行（含首尾）。

时间切分只使用 2015-01-22/23 采集段：
  * 正常期自该段最后一个攻击流之后的第一个整分钟 2015-01-22 13:48:00 UTC
    开始，到 2015-01-23 00:25:00 UTC，共 638 个 60 秒窗；
  * 前 510 窗为拟合段，后 128 窗为校准段（评估时丢弃校准段前 4 个 warm-up 窗）；
  * 2015-02-18 采集段为 719 窗测试段（评估时丢弃前 4 个 warm-up 窗）。
标签仅用于在时间切分前确定正常期边界，以及冻结阈值后计算窗口标签。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW_PATH = Path(r'E:\datasets\UNSW-NB15\rdpahalavan\UNSW_Flow.parquet')
SHA256 = '8129db1cef95763a45072052af30a4c954af18b48abb6176f3d8ab732eb7d274'
RAW_BYTES = 183_375_358
RAW_ROWS = 2_059_415
MAX_ROWS = 20_000
SECONDS = 60
NODES = 96
ALLOWED_NODES = (48, 96, 192)
WARMUP = 4
SESSION_GAP = 12 * 3600
NORMAL_START = 1421934480
NORMAL_END = 1421972700
TEST_START = 1424218980
TEST_END = 1424262060
N_FIT = 510
N_TRAIN = 638
N_TEST = 719
READ_COLUMNS = [
    'flow_id', 'source_ip', 'destination_ip', 'destination_port', 'protocol',
    'dur', 'sbytes', 'dbytes', 'spkts', 'dpkts', 'stime', 'attack_label',
    'binary_label',
]


def file_sha256(path: Path = RAW_PATH) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _validate_raw(path: Path) -> None:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.stat().st_size != RAW_BYTES:
        raise ValueError(f'UNSW 原始文件字节数不符: {p.stat().st_size} != {RAW_BYTES}')
    got = file_sha256(p)
    if got != SHA256:
        raise ValueError(f'UNSW 原始文件 SHA-256 不符: {got} != {SHA256}')


def _sample(block: pd.DataFrame, max_rows: int = MAX_ROWS) -> pd.DataFrame:
    if len(block) <= max_rows:
        return block.copy().reset_index(drop=True)
    idx = np.unique(np.linspace(0, len(block) - 1, int(max_rows)).astype(int))
    if idx.size != max_rows or idx[0] != 0 or idx[-1] != len(block) - 1:
        raise AssertionError('等距抽样索引不符合含首尾约定')
    return block.iloc[idx].reset_index(drop=True)


def _finalize(raw: np.ndarray) -> np.ndarray:
    X = raw.copy()
    X[:, :, 3:7] /= np.maximum(X[:, :, 7:], 0.5)
    X[:, :, :3] = np.log1p(X[:, :, :3])
    X[:, :, 7] = np.log1p(X[:, :, 7])
    return X.astype(np.float64)


def _flow_rows(flows: pd.DataFrame) -> dict:
    proto = flows['protocol'].astype(str).str.strip().str.lower().to_numpy()
    rows = np.empty((len(flows), 8), dtype=np.float64)
    rows[:, 0] = (np.maximum(0.0, flows['sbytes'].to_numpy(float))
                  + np.maximum(0.0, flows['dbytes'].to_numpy(float)))
    rows[:, 1] = np.maximum(1.0, np.maximum(0.0, flows['spkts'].to_numpy(float))
                           + np.maximum(0.0, flows['dpkts'].to_numpy(float)))
    rows[:, 2] = np.maximum(0.0, flows['dur'].to_numpy(float))
    rows[:, 3] = proto == 'tcp'
    rows[:, 4] = proto == 'udp'
    rows[:, 5] = proto == 'icmp'
    rows[:, 6] = flows['destination_port'].to_numpy(float) / 65535.0
    rows[:, 7] = 1.0
    if not np.isfinite(rows).all():
        raise FloatingPointError('UNSW 流特征出现非有限值')
    return {
        'rows': rows,
        'src': flows['source_ip'].astype(str).str.strip().to_numpy(),
        'dst': flows['destination_ip'].astype(str).str.strip().to_numpy(),
        'atk': flows['binary_label'].to_numpy() == 1,
        'sec': flows['stime'].to_numpy(np.int64),
    }


def _buckets(ip_values: np.ndarray, nodes: int) -> np.ndarray:
    @lru_cache(maxsize=None)
    def bucket(ip: str) -> int:
        return int.from_bytes(hashlib.blake2b(ip.encode('utf-8'), digest_size=8).digest(),
                              'big') % nodes

    return np.fromiter((bucket(x) for x in ip_values), dtype=np.int64, count=len(ip_values))


def _windows(flows: pd.DataFrame, grid: np.ndarray, nodes: int, *, adjacency_fit: int | None = None):
    meta = _flow_rows(flows)
    sec = meta['sec']
    win = (sec // SECONDS * SECONDS - int(grid[0])) // SECONDS
    if win.min() < 0 or win.max() >= len(grid):
        raise AssertionError('流窗口索引越界')
    a = _buckets(meta['src'], nodes)
    b = _buckets(meta['dst'], nodes)
    T = len(grid)
    raw = np.zeros((T, nodes, 8), dtype=np.float64)
    np.add.at(raw, (win.astype(np.int64), a), meta['rows'])
    np.add.at(raw, (win.astype(np.int64), b), 0.5 * meta['rows'])
    X = _finalize(raw)
    flows_n = np.bincount(win, minlength=T).astype(np.int64)
    atk_n = np.bincount(win[meta['atk']], minlength=T).astype(np.int64)
    labels = (atk_n > 0).astype(np.int64)
    adj = None
    if adjacency_fit is not None:
        mask = win < adjacency_fit
        adj = np.zeros((nodes, nodes), dtype=np.float64)
        np.add.at(adj, (a[mask], b[mask]), 1.0)
    return X, flows_n, atk_n, labels, adj


def load(nodes: int = NODES, path: str | Path = RAW_PATH) -> dict:
    """读取 UNSW-NB15 并返回预注册窗口张量、标签与元数据。"""
    if nodes not in ALLOWED_NODES:
        raise ValueError(f'nodes 只允许 {ALLOWED_NODES}（96 为主协议，48/192 为预注册次要敏感性）')
    p = Path(path)
    _validate_raw(p)
    df = pq.read_table(p, columns=READ_COLUMNS).to_pandas()
    if len(df) != RAW_ROWS:
        raise ValueError(f'UNSW 行数不符: {len(df)} != {RAW_ROWS}')
    for col in ('source_ip', 'destination_ip', 'destination_port', 'protocol',
                'dur', 'sbytes', 'dbytes', 'spkts', 'dpkts', 'stime',
                'attack_label', 'binary_label'):
        if df[col].isna().any():
            raise ValueError(f'UNSW 列 {col} 存在缺失值')
    if (df['source_ip'].astype(str).str.strip() == '').any() or (
            df['destination_ip'].astype(str).str.strip() == '').any():
        raise ValueError('UNSW IP 列存在空字符串')
    if (df['dur'] < 0).any() or (df['sbytes'] < 0).any() or (df['dbytes'] < 0).any():
        raise ValueError('UNSW 数值列存在负值')
    if (df['destination_port'] < 0).any() or (df['destination_port'] > 65535).any():
        raise ValueError('UNSW 目的端口越界')
    if not df['flow_id'].is_unique:
        raise ValueError('UNSW flow_id 不唯一')
    df = df.sort_values('stime', kind='stable').reset_index(drop=True)
    sec = df['stime'].to_numpy(np.int64)
    cuts = np.flatnonzero(np.diff(sec) > SESSION_GAP) + 1
    if len(cuts) != 1:
        raise AssertionError(f'预期 1 个采集段空档，得到 {len(cuts)}')
    bounds = [0, int(cuts[0]), len(df)]
    blocks = [df.iloc[bounds[i]:bounds[i + 1]].reset_index(drop=True) for i in range(2)]
    if [len(x) for x in blocks] != [1_023_197, 1_036_218]:
        raise AssertionError(f'采集段行数不符: {[len(x) for x in blocks]}')
    if (int(blocks[0]['stime'].min()) != 1421927377
            or int(blocks[0]['stime'].max()) != 1421972724
            or int(blocks[1]['stime'].min()) != 1424219008
            or int(blocks[1]['stime'].max()) != 1424262068):
        raise AssertionError('采集段时间范围与预注册不符')

    b0, b1 = blocks
    last_attack = int(b0.loc[b0['binary_label'] == 1, 'stime'].max())
    if (last_attack // SECONDS + 1) * SECONDS != NORMAL_START:
        raise AssertionError('正常期起点与最后攻击流不衔接')
    if int((b0.loc[b0['stime'] >= NORMAL_START, 'binary_label'] == 1).sum()) != 0:
        raise AssertionError('正常期仍含攻击流')

    s0 = _sample(b0)
    s1 = _sample(b1)
    normal_flows = s0.loc[s0['stime'] >= NORMAL_START].reset_index(drop=True)
    if len(normal_flows) == 0:
        raise AssertionError('抽样后正常期为空')
    grid_normal = np.arange(NORMAL_START, NORMAL_END + SECONDS, SECONDS, dtype=np.int64)
    grid_test = np.arange(TEST_START, TEST_END + SECONDS, SECONDS, dtype=np.int64)
    if len(grid_normal) != N_TRAIN or len(grid_test) != N_TEST:
        raise AssertionError('正常期或测试段窗数与预注册不符')
    if N_FIT != N_TRAIN * 4 // 5:
        raise AssertionError('拟合/校准比例与预注册不符')
    if np.any(np.diff(grid_normal) != SECONDS) or np.any(np.diff(grid_test) != SECONDS):
        raise AssertionError('时间网格不连续')

    Xn, flow_n, atk_n, lab_n, adj = _windows(normal_flows, grid_normal, nodes, adjacency_fit=N_FIT)
    Xt, flow_t, atk_t, lab_t, _ = _windows(s1, grid_test, nodes)
    if atk_n.any() or lab_n.any():
        raise AssertionError('正常期窗口出现攻击标签')
    if not (lab_t[WARMUP:] > 0).any() or (lab_t[WARMUP:] > 0).all():
        raise AssertionError('测试段必须同时含正窗与负窗')

    fit_X = Xn[:N_FIT]
    mu = fit_X.mean(axis=(0, 1))
    sd = fit_X.std(axis=(0, 1))
    sd = np.where(sd > 1e-8, sd, 1.0)

    def norm(x):
        return ((x - mu) / sd).astype(np.float32)

    fit_s = norm(Xn[:N_FIT])
    cal_s = norm(Xn[N_FIT:])
    test_s = norm(Xt)
    X = np.concatenate([fit_s, cal_s, test_s], axis=0)
    A = np.log1p(adj + adj.T) + np.eye(nodes)
    scale = A.sum(axis=1) ** -0.5
    A = (scale[:, None] * A * scale[None, :]).astype(np.float32)
    if not (np.isfinite(X).all() and np.isfinite(A).all()):
        raise FloatingPointError('标准化后 UNSW 张量出现非有限值')
    if not np.allclose(A, A.T, atol=1e-6):
        raise AssertionError('邻接矩阵不对称')
    if X.shape != (N_TRAIN + N_TEST, nodes, 8):
        raise AssertionError('UNSW 张量形状不符')

    timestamps = np.concatenate([grid_normal, grid_test])
    labels = np.concatenate([np.zeros(N_TRAIN, dtype=np.int64), lab_t])
    flows = np.concatenate([flow_n, flow_t])
    attack_flows = np.concatenate([np.zeros(N_TRAIN, dtype=np.int64), atk_t])
    meta = dict(
        dataset='UNSW-NB15', path=str(p), sha256=SHA256, bytes=RAW_BYTES, rows=RAW_ROWS,
        max_rows=MAX_ROWS, seconds=SECONDS, nodes=nodes, warmup=WARMUP,
        normal_start=NORMAL_START, normal_end=NORMAL_END,
        test_start=TEST_START, test_end=TEST_END,
        normal_grid_windows=int(len(grid_normal)), test_grid_windows=int(len(grid_test)),
        nfit=int(N_FIT), ntrain=int(N_TRAIN),
        sampled_normal_rows=int(len(normal_flows)), sampled_test_rows=int(len(s1)),
        sampled_test_attack_rows=int(atk_t.sum()),
        cal_eval_windows=int(N_TRAIN - N_FIT - WARMUP),
        test_eval_windows=int(N_TEST - WARMUP),
        test_eval_positive_windows=int((lab_t[WARMUP:] > 0).sum()),
        test_eval_negative_windows=int((lab_t[WARMUP:] == 0).sum()),
        test_eval_empty_windows=int((flow_t[WARMUP:] == 0).sum()),
        sampled_test_types={str(k): int(v) for k, v in
                            s1.loc[s1['binary_label'] == 1, 'attack_label'].value_counts().items()},
    )
    return dict(X=X, adj=A, nfit=N_FIT, ntrain=N_TRAIN, timestamps=timestamps,
                labels=labels, flows=flows, attack_flows=attack_flows, meta=meta)


if __name__ == '__main__':
    d = load()
    print(d['meta'])
    print('X', d['X'].shape, 'adj', d['adj'].shape, 'labels_test_eval',
          int((d['labels'][d['ntrain'] + WARMUP:] > 0).sum()))
