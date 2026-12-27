"""TON-IoT 预注册密封验证的固定读取器。

协议来源：docs/preregistration_ton.md 与 configs/ton.yaml。原始 CSV 是单一文件，
标签按类别分块（攻击1 | 正常 | 攻击2），无时间列；预注册以行序近似时间序。

行窗口协议（全部先验写死）：
  * 窗口 = 连续 40 行（window_rows=40），段内不重叠、不跨段
  * 正常块 [81043, 131043) 共 50,000 行：
      fit  = [0, 35000)    -> 875 窗
      cal  = [35000, 40000) -> 125 窗，评估时丢弃前 4 个 warm-up -> 121 窗
      test_benign = [40000, 50000) -> 250 窗，丢弃前 4 个 warm-up -> 246 窗
  * 攻击块：每块 linspace 取 25 个窗起点（含首尾），共 50 个攻击窗，
    不做 warm-up（跨块独立抽样，无段前驱）
  * test = 246 良性 + 50 攻击 = 296 窗，攻击占比 16.89%
标签仅用于：(a) 切分前确定块边界与窗口级标签映射；(b) 阈值冻结后一次性算指标。
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RAW_PATH = Path(r'E:\datasets\TON-IoT\train_test_network.csv')
SHA256 = '26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974'
RAW_BYTES = 29_902_775
RAW_ROWS = 211_043
BLOCK_ATTACK1 = (0, 81_043)
BLOCK_NORMAL = (81_043, 131_043)
BLOCK_ATTACK2 = (131_043, 211_043)
WINDOW_ROWS = 40
FIT_ROWS = 35_000
CAL_ROWS = 5_000
TEST_BENIGN_ROWS = 10_000
ATTACK_WINDOWS_PER_BLOCK = 25
WARMUP = 4
NODES = 96
ALLOWED_NODES = (48, 96, 192)
N_FIT = FIT_ROWS // WINDOW_ROWS          # 875
N_CAL = CAL_ROWS // WINDOW_ROWS          # 125
N_TEST_BENIGN = TEST_BENIGN_ROWS // WINDOW_ROWS  # 250
N_TEST_ATTACK = 2 * ATTACK_WINDOWS_PER_BLOCK     # 50
N_CAL_EVAL = N_CAL - WARMUP              # 121
N_TEST_EVAL = (N_TEST_BENIGN - WARMUP) + N_TEST_ATTACK  # 296
READ_COLUMNS = [
    'src_ip', 'dst_ip', 'dst_port', 'proto', 'duration',
    'src_bytes', 'dst_bytes', 'src_pkts', 'dst_pkts', 'label',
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
        raise ValueError(f'TON 原始文件字节数不符: {p.stat().st_size} != {RAW_BYTES}')
    got = file_sha256(p)
    if got != SHA256:
        raise ValueError(f'TON 原始文件 SHA-256 不符: {got} != {SHA256}')


def _flow_rows(flows: pd.DataFrame) -> dict:
    proto = flows['proto'].astype(str).str.strip().str.lower().to_numpy()
    rows = np.empty((len(flows), 8), dtype=np.float64)
    rows[:, 0] = (np.maximum(0.0, flows['src_bytes'].to_numpy(float))
                  + np.maximum(0.0, flows['dst_bytes'].to_numpy(float)))
    rows[:, 1] = np.maximum(1.0, np.maximum(0.0, flows['src_pkts'].to_numpy(float))
                           + np.maximum(0.0, flows['dst_pkts'].to_numpy(float)))
    rows[:, 2] = np.maximum(0.0, flows['duration'].to_numpy(float))
    rows[:, 3] = proto == 'tcp'
    rows[:, 4] = proto == 'udp'
    rows[:, 5] = proto == 'icmp'
    rows[:, 6] = flows['dst_port'].to_numpy(float) / 65535.0
    rows[:, 7] = 1.0
    if not np.isfinite(rows).all():
        raise FloatingPointError('TON 流特征含非有限值')
    return {
        'rows': rows,
        'src': flows['src_ip'].astype(str).str.strip().to_numpy(),
        'dst': flows['dst_ip'].astype(str).str.strip().to_numpy(),
        'atk': flows['label'].to_numpy() == 1,
    }


def _buckets(ip_values: np.ndarray, nodes: int) -> np.ndarray:
    @lru_cache(maxsize=None)
    def bucket(ip: str) -> int:
        return int.from_bytes(hashlib.blake2b(ip.encode('utf-8'), digest_size=8).digest(),
                              'big') % nodes

    return np.fromiter((bucket(x) for x in ip_values), dtype=np.int64, count=len(ip_values))


def _window_matrix(flows: pd.DataFrame, starts: np.ndarray, nodes: int,
                   adjacency_flows: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按行窗口聚合。starts 为各窗首行在 flows 内的下标（段内局部）。"""
    meta = _flow_rows(flows)
    T = len(starts)
    raw = np.zeros((T, nodes, 8), dtype=np.float64)
    flows_n = np.zeros(T, dtype=np.int64)
    atk_n = np.zeros(T, dtype=np.int64)
    a_all = _buckets(meta['src'], nodes)
    b_all = _buckets(meta['dst'], nodes)
    for t, s0 in enumerate(starts):
        s1 = s0 + WINDOW_ROWS
        if s1 > len(flows):
            raise AssertionError('行窗口越界')
        sl = slice(int(s0), int(s1))
        np.add.at(raw[t], a_all[sl], meta['rows'][sl])
        np.add.at(raw[t], b_all[sl], 0.5 * meta['rows'][sl])
        flows_n[t] = WINDOW_ROWS
        atk_n[t] = int(meta['atk'][sl].sum())
    X = raw.copy()
    X[:, :, 3:7] /= np.maximum(X[:, :, 7:], 0.5)
    X[:, :, :3] = np.log1p(X[:, :, :3])
    X[:, :, 7] = np.log1p(X[:, :, 7])
    X = X.astype(np.float64)
    labels = (atk_n > 0).astype(np.int64)
    adj = None
    if adjacency_flows is not None:
        am = _flow_rows(adjacency_flows)
        aa = _buckets(am['src'], nodes)
        bb = _buckets(am['dst'], nodes)
        adj = np.zeros((nodes, nodes), dtype=np.float64)
        np.add.at(adj, (aa, bb), 1.0)
    return X, flows_n, atk_n, labels, adj


def load(nodes: int = NODES, path: str | Path = RAW_PATH) -> dict:
    """读取 TON-IoT 并构造预注册窗级张量与标签元数据。"""
    if nodes not in ALLOWED_NODES:
        raise ValueError(f'nodes 只允许 {ALLOWED_NODES}，96 为预注册协议')
    p = Path(path)
    _validate_raw(p)
    df = pd.read_csv(p, usecols=READ_COLUMNS)
    if len(df) != RAW_ROWS:
        raise ValueError(f'TON 行数不符: {len(df)} != {RAW_ROWS}')
    for col in READ_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f'TON 列 {col} 存在缺失值')
    if (df['src_ip'].astype(str).str.strip() == '').any() or (
            df['dst_ip'].astype(str).str.strip() == '').any():
        raise ValueError('TON IP 存在空字符串')
    if (df['duration'] < 0).any() or (df['src_bytes'] < 0).any() or (df['dst_bytes'] < 0).any():
        raise ValueError('TON 存在负值')
    if (df['dst_port'] < 0).any() or (df['dst_port'] > 65535).any():
        raise ValueError('TON 目的端口越界')

    lab = df['label'].to_numpy()
    cuts = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    if cuts.tolist() != [BLOCK_ATTACK1[1], BLOCK_NORMAL[1]]:
        raise AssertionError(f'标签分块与预注册不符: {cuts.tolist()}')
    if int(lab[0]) != 1 or int(lab[BLOCK_ATTACK1[1]]) != 0 or int(lab[BLOCK_NORMAL[1]]) != 1:
        raise AssertionError('标签分块方向与预注册不符')
    if int((lab[BLOCK_NORMAL[0]:BLOCK_NORMAL[1]] == 0).sum()) != BLOCK_NORMAL[1] - BLOCK_NORMAL[0]:
        raise AssertionError('正常块内混入攻击标签')

    normal = df.iloc[BLOCK_NORMAL[0]:BLOCK_NORMAL[1]].reset_index(drop=True)
    atk1 = df.iloc[BLOCK_ATTACK1[0]:BLOCK_ATTACK1[1]].reset_index(drop=True)
    atk2 = df.iloc[BLOCK_ATTACK2[0]:BLOCK_ATTACK2[1]].reset_index(drop=True)

    fit_flows = normal.iloc[:FIT_ROWS].reset_index(drop=True)
    cal_flows = normal.iloc[FIT_ROWS:FIT_ROWS + CAL_ROWS].reset_index(drop=True)
    testb_flows = normal.iloc[FIT_ROWS + CAL_ROWS:].reset_index(drop=True)
    if (len(fit_flows), len(cal_flows), len(testb_flows)) != (FIT_ROWS, CAL_ROWS, TEST_BENIGN_ROWS):
        raise AssertionError('正常块切分长度与预注册不符')
    if cal_flows['label'].ne(0).any() or testb_flows['label'].ne(0).any() or fit_flows['label'].ne(0).any():
        raise AssertionError('fit/cal/test 良性段混入攻击')

    fit_starts = np.arange(0, FIT_ROWS, WINDOW_ROWS, dtype=np.int64)
    cal_starts = np.arange(0, CAL_ROWS, WINDOW_ROWS, dtype=np.int64)
    testb_starts = np.arange(0, TEST_BENIGN_ROWS, WINDOW_ROWS, dtype=np.int64)
    if (len(fit_starts), len(cal_starts), len(testb_starts)) != (N_FIT, N_CAL, N_TEST_BENIGN):
        raise AssertionError('窗数与预注册不符')

    def _atk_starts(block: pd.DataFrame) -> np.ndarray:
        n = len(block) - WINDOW_ROWS
        raw = np.linspace(0, n, ATTACK_WINDOWS_PER_BLOCK)
        st = np.unique(np.round(raw).astype(np.int64))
        if st.size != ATTACK_WINDOWS_PER_BLOCK or st[0] != 0 or st[-1] != n:
            raise AssertionError('攻击窗 linspace 抽样与预注册不符')
        return st

    atk1_starts = _atk_starts(atk1)
    atk2_starts = _atk_starts(atk2)

    X_fit, f_fit, a_fit, lab_fit, adj = _window_matrix(fit_flows, fit_starts, nodes,
                                                       adjacency_flows=fit_flows)
    X_cal, f_cal, a_cal, lab_cal, _ = _window_matrix(cal_flows, cal_starts, nodes)
    X_tb, f_tb, a_tb, lab_tb, _ = _window_matrix(testb_flows, testb_starts, nodes)
    X_a1, f_a1, a_a1, lab_a1, _ = _window_matrix(atk1, atk1_starts, nodes)
    X_a2, f_a2, a_a2, lab_a2, _ = _window_matrix(atk2, atk2_starts, nodes)

    if lab_fit.any() or lab_cal.any() or lab_tb.any():
        raise AssertionError('良性段窗口标签非全零')
    if not (lab_a1.all() and lab_a2.all()):
        raise AssertionError('攻击段窗口标签非全一')

    cal_eval = slice(WARMUP, None)
    testb_eval = slice(WARMUP, None)
    X_test = np.concatenate([X_tb[testb_eval], X_a1, X_a2], axis=0)
    lab_test = np.concatenate([lab_tb[testb_eval], lab_a1, lab_a2])
    flows_test = np.concatenate([f_tb[testb_eval], f_a1, f_a2])
    atk_test = np.concatenate([a_tb[testb_eval], a_a1, a_a2])
    if len(X_test) != N_TEST_EVAL or int(lab_test.sum()) != N_TEST_ATTACK:
        raise AssertionError('测试窗构成与预注册不符')

    X_cal_eval = X_cal[cal_eval]
    lab_cal_eval = lab_cal[cal_eval]
    if len(X_cal_eval) != N_CAL_EVAL or lab_cal_eval.any():
        raise AssertionError('校准段与预注册不符')

    return {
        'X_fit': X_fit, 'y_fit': lab_fit, 'flows_fit': f_fit, 'atk_fit': a_fit,
        'X_cal': X_cal_eval, 'y_cal': lab_cal_eval,
        'X_test': X_test, 'y_test': lab_test, 'flows_test': flows_test, 'atk_test': atk_test,
        'adjacency': adj, 'nodes': nodes,
        'meta': {
            'dataset': 'ton_iot', 'sha256': SHA256, 'window_rows': WINDOW_ROWS,
            'n_fit': int(len(X_fit)), 'n_cal': int(len(X_cal_eval)),
            'n_test': int(len(X_test)), 'n_test_attack': int(lab_test.sum()),
            'warmup': WARMUP, 'blocks': {
                'attack1': list(BLOCK_ATTACK1), 'normal': list(BLOCK_NORMAL),
                'attack2': list(BLOCK_ATTACK2),
            },
        },
    }
