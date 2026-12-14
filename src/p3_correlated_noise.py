"""
Phase 3 邻近双比特关联噪声：精确枚举、标度假设对照与盈亏平衡全局扫描

模型（主参数为独立的边触发概率 p_corr，而非预设的 eta 标度）：
  * 单比特独立退极化背景：每比特以概率 p 发生均匀 Pauli 错误 (X/Y/Z 各 p/3)；
  * 一维开链 M = n - 1 条近邻边各自独立以概率 p_corr 触发，触发时施加指定的
    双比特 Pauli 对（如 X_i X_{i+1}、Z_i Z_{i+1}、Y_i Y_{i+1}），与背景 XOR 叠加。

eta 只是 p_corr 的一种标度假设 p_corr = eta * p（另对照 eta * p^2 与常数
p_corr）。O(p^2) -> O(p) 的指数退化是该标度假设的直接推论，不是独立发现；
本脚本的作用是把假设的后果（系数、交叉尺度、盈亏平衡移动、轴向依赖、
边际错误率口径）精确算清，并用全局扫描代替硬编码的阈值坍缩结论。

精确方法：n <= 9 时预计算联合计数 N[w, k]（背景 Pauli 权重 w、激活边数 k、
组合后逻辑失败的组合数），则对任意独立的 (p, p_corr)

    p_L(p, p_corr) = sum_{w,k} N[w,k] (p/3)^w (1-p)^(n-w)
                                      p_corr^k (1-p_corr)^(M-k)

精确成立。蒙特卡洛仅保留作独立校验，原始点与标准误全部落盘。
"""

from __future__ import annotations

import json
import time
from math import comb
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar

from stabilizer_codes import StabilizerCode, get_all_codes
from p2_iid_scaling import exact_failure_counts, exact_logical_error_rate, sample_iid_pauli

# Pauli 单字母 -> (x 分量, z 分量)
PAULI_XZ: Dict[str, Tuple[int, int]] = {"X": (1, 0), "Z": (0, 1), "Y": (1, 1)}
AXIS_PAIR_TYPES = ("XX", "ZZ", "YY")
ALL_PAIR_TYPES = tuple(a + b for a in "XYZ" for b in "XYZ")  # 9 种有序 Pauli 对


# ---------------------------------------------------------------------------
# 精确枚举：c1、联合计数 N[w, k]、任意 (p, p_corr) 的 p_L
# ---------------------------------------------------------------------------

def exact_c1(code: StabilizerCode, pair_type: str = "XX") -> int:
    """精确测试 M 条开链近邻边上的单次双比特错误，统计致命边数 c1。

    c1 是展开式 p_L = c1 * p_corr + c2 * p^2 + O(p*p_corr, p_corr^2, p^3)
    中 p_corr 一阶项的系数（无背景、恰一条边触发且致命的边数）。
    """
    (ax, az), (bx, bz) = PAULI_XZ[pair_type[0]], PAULI_XZ[pair_type[1]]
    fatal = 0
    for i in range(code.n - 1):
        ex = np.zeros(code.n, dtype=np.uint8)
        ez = np.zeros(code.n, dtype=np.uint8)
        ex[i], ez[i] = ax, az
        ex[i + 1], ez[i + 1] = bx, bz
        _, _, err_any = code.logical_error_flags(ex, ez)
        fatal += int(err_any)
    return fatal


def exact_c1_nearest_neighbor_xx(code: StabilizerCode) -> int:
    """兼容旧接口：XX 对的 c1。"""
    return exact_c1(code, "XX")


_JOINT_CACHE: Dict[Tuple[str, str], np.ndarray] = {}


def joint_failure_counts(code: StabilizerCode, pair_type: str = "XX") -> np.ndarray:
    """预计算联合计数 N[w, k]，形状 (n+1, M+1)，M = n-1。

    N[w, k] = 背景 Pauli 权重恰为 w、恰有 k 条边激活、且组合错误
    （背景 XOR 边 Pauli 对）解码后逻辑失败的 (背景, 边掩码) 组合数。
    背景共 4^n 种、边掩码共 2^M 种；n=9 时利用“失败只依赖组合 Pauli”
    把枚举化为对失败指示数组的 XOR 置换，避免 4^n * 2^M 双重循环。
    """
    key = (code.short_name, pair_type)
    if key in _JOINT_CACHE:
        return _JOINT_CACHE[key]

    n, m_edges = code.n, code.n - 1
    (ax, az), (bx, bz) = PAULI_XZ[pair_type[0]], PAULI_XZ[pair_type[1]]

    # 全部 4^n 种背景 Pauli（base-4 编码 0=I, 1=X, 2=Z, 3=Y，与 p2 一致）
    total = 1 << (2 * n)
    idx = np.arange(total, dtype=np.int64)
    shifts = 2 * np.arange(n - 1, -1, -1, dtype=np.int64)
    paulis = (idx[:, None] >> shifts[None, :]) & 3
    ex = ((paulis == 1) | (paulis == 3)).astype(np.uint8)
    ez = ((paulis == 2) | (paulis == 3)).astype(np.uint8)
    _, _, fail = code.logical_error_flags(ex, ez)

    # 组合 Pauli 的二元编码：低 n 位为 ex、高 n 位为 ez；XOR 即 Pauli 乘法。
    ex_bits = np.sum(ex.astype(np.int64) << np.arange(n, dtype=np.int64)[None, :], axis=1)
    ez_bits = np.sum(ez.astype(np.int64) << np.arange(n, dtype=np.int64)[None, :], axis=1)
    fail_by_pattern = np.zeros(total, dtype=bool)
    fail_by_pattern[ex_bits | (ez_bits << n)] = fail

    # 每个编码（作为背景时）的 Pauli 权重 = popcount(ex | ez)
    patterns = np.arange(total, dtype=np.int64)
    union = (patterns & ((1 << n) - 1)) | (patterns >> n)
    weights = np.zeros(total, dtype=np.int64)
    for b in range(n):
        weights += (union >> b) & 1

    counts = np.zeros((n + 1, m_edges + 1), dtype=np.int64)
    for mask in range(1 << m_edges):
        pattern = 0
        k = 0
        for i in range(m_edges):
            if (mask >> i) & 1:
                k += 1
                pattern ^= (ax << i) | (az << (n + i)) | (bx << (i + 1)) | (bz << (n + i + 1))
        failed = fail_by_pattern[patterns ^ pattern]
        counts[:, k] += np.bincount(weights[failed], minlength=n + 1)

    _JOINT_CACHE[key] = counts
    return counts


def exact_logical_error_rate_correlated(
    joint_counts: np.ndarray,
    n: int,
    p: float | np.ndarray,
    p_corr: float | np.ndarray,
) -> float | np.ndarray:
    """由联合计数精确求值 p_L(p, p_corr)；p 与 p_corr 可广播。"""
    p_arr, pc_arr = np.broadcast_arrays(
        np.asarray(p, dtype=np.float64), np.asarray(p_corr, dtype=np.float64)
    )
    scalar = p_arr.ndim == 0
    p_flat, pc_flat = p_arr.ravel(), pc_arr.ravel()
    m_edges = joint_counts.shape[1] - 1
    w_idx = np.arange(n + 1)
    k_idx = np.arange(m_edges + 1)
    # A[:, w] = (p/3)^w (1-p)^(n-w)；B[:, k] = p_corr^k (1-p_corr)^(M-k)
    a_mat = (p_flat[:, None] / 3.0) ** w_idx[None, :] * (1.0 - p_flat[:, None]) ** (n - w_idx)[None, :]
    b_mat = pc_flat[:, None] ** k_idx[None, :] * (1.0 - pc_flat[:, None]) ** (m_edges - k_idx)[None, :]
    out = np.einsum("pw,wk,pk->p", a_mat, joint_counts.astype(np.float64), b_mat)
    out = out.reshape(p_arr.shape)
    return float(out) if scalar else out


def exact_alpha_eff_eta(
    joint_counts: np.ndarray, n: int, p: np.ndarray, eta: float
) -> np.ndarray:
    """沿 p_corr = eta*p 路径的局部斜率 alpha_eff = d ln p_L / d ln p（解析导数）。

    展开式每一项 T_{w,k} 满足 d ln T / d ln p =
    w - p(n-w)/(1-p) + k - eta*p*(M-k)/(1-eta*p)，alpha 为其按 T 加权平均。
    """
    p = np.asarray(p, dtype=np.float64)
    pc = eta * p
    m_edges = joint_counts.shape[1] - 1
    w_idx = np.arange(n + 1)
    k_idx = np.arange(m_edges + 1)
    a_mat = (p[:, None] / 3.0) ** w_idx[None, :] * (1.0 - p[:, None]) ** (n - w_idx)[None, :]
    b_mat = pc[:, None] ** k_idx[None, :] * (1.0 - pc[:, None]) ** (m_edges - k_idx)[None, :]
    terms = a_mat[:, :, None] * joint_counts[None, :, :].astype(np.float64) * b_mat[:, None, :]
    u_w = w_idx[None, :] - p[:, None] * (n - w_idx)[None, :] / (1.0 - p[:, None])          # (P, n+1)
    v_k = k_idx[None, :] - pc[:, None] * (m_edges - k_idx)[None, :] / (1.0 - pc[:, None])  # (P, M+1)
    deriv = u_w[:, :, None] + v_k[:, None, :]
    return np.sum(terms * deriv, axis=(1, 2)) / np.sum(terms, axis=(1, 2))


# ---------------------------------------------------------------------------
# 边际错误率：关联边抬高了每比特实际错误率，盈亏平衡基准须声明口径
# ---------------------------------------------------------------------------

def marginal_error_rates(n: int, p: float, p_corr: float) -> np.ndarray:
    """每比特组合 Pauli != I 的边际概率（XX 对；ZZ/YY 由对称性同式）。

    比特 i 的边图案比特 a_i = 相邻激活边数的奇偶。a_i=0 时边际非 I 概率为 p；
    a_i=1 时背景 I/X/Y/Z 分别变为 X/I/Z/Y，非 I 概率为 1 - p/3。故
        p_marg,i = p + P(a_i=1) * (1 - 4p/3)，
    端点 P(a=1)=p_corr，内点 P(a=1)=2 p_corr (1-p_corr)（小 p_corr 时约 +2 p_corr）。
    X 分量边际同理：2p/3 + P(a_i=1)(1 - 4p/3)。
    """
    degrees = np.array([1] + [2] * (n - 2) + [1], dtype=np.float64)
    p_a1 = np.where(degrees == 1, p_corr, 2.0 * p_corr * (1.0 - p_corr))
    return p + p_a1 * (1.0 - 4.0 * p / 3.0)


def average_marginal_rate(n: int, p: float | np.ndarray, p_corr: float | np.ndarray) -> float | np.ndarray:
    """全码平均边际错误率 p_marg_avg（可广播）。"""
    p_arr, pc_arr = np.broadcast_arrays(
        np.asarray(p, dtype=np.float64), np.asarray(p_corr, dtype=np.float64)
    )
    mean_p_a1 = (2.0 * pc_arr + (n - 2) * 2.0 * pc_arr * (1.0 - pc_arr)) / n
    out = p_arr + mean_p_a1 * (1.0 - 4.0 * p_arr / 3.0)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------
# 蒙特卡洛校验（独立 p_corr；eta 仅为兼容包装）
# ---------------------------------------------------------------------------

def simulate_correlated_point(
    code: StabilizerCode,
    p: float,
    p_corr: float,
    rng: np.random.Generator,
    shots: int = 45_000,
    pair_type: str = "XX",
) -> Tuple[float, float]:
    """无偏分层蒙特卡洛估计 p_L(p, p_corr)，返回 (est, se)。

    全空间划分：Branch A（>=1 条边激活：按精确边掩码分布抽样 + 独立背景）与
    Branch B（0 条边激活且背景权重 w>=2：按二项权重分层；w<=1 时 d=3 码
    必纠正、失败概率为 0）。p_corr 是独立参数，不预设与 p 的标度关系。
    shots 为 Branch A 抽样数；Branch B 每权重层抽 max(6000, shots//n) 个。
    """
    if not (0.0 <= p <= 1.0 and 0.0 <= p_corr <= 1.0):
        raise ValueError(f"p 与 p_corr 须在 [0,1] 内，得到 p={p}, p_corr={p_corr}")
    n, m_edges = code.n, code.n - 1
    (ax, az), (bx, bz) = PAULI_XZ[pair_type[0]], PAULI_XZ[pair_type[1]]

    # --- Branch B: 0 条边触发, 背景权重 w >= 2 ---
    p_edge0 = (1.0 - p_corr) ** m_edges
    per_w = max(6_000, shots // n)
    est_b, var_b = 0.0, 0.0
    for w in range(2, n + 1):
        pw = comb(n, w) * (p ** w) * ((1.0 - p) ** (n - w))
        if pw == 0.0:
            continue
        top_w = np.argpartition(rng.random((per_w, n)), w - 1, axis=1)[:, :w]
        rows, cols = np.repeat(np.arange(per_w), w), top_w.ravel()
        ex = np.zeros((per_w, n), dtype=np.uint8)
        ez = np.zeros((per_w, n), dtype=np.uint8)
        types = rng.integers(1, 4, size=per_w * w)
        ex[rows, cols] = ((types == 1) | (types == 3)).astype(np.uint8)
        ez[rows, cols] = ((types == 2) | (types == 3)).astype(np.uint8)
        _, _, err_any = code.logical_error_flags(ex, ez)
        rate = float(np.mean(err_any))
        est_b += pw * rate
        var_b += (pw ** 2) * rate * (1.0 - rate) / per_w

    if p_corr <= 0.0:
        return est_b, float(np.sqrt(var_b))

    # --- Branch A: 至少 1 条近邻关联边触发 ---
    p_edge_ge1 = 1.0 - p_edge0
    masks = np.arange(1, 1 << m_edges, dtype=np.int32)
    bits = ((masks[:, None] >> np.arange(m_edges, dtype=np.int32)[None, :]) & 1).astype(np.uint8)
    k_edges = np.sum(bits, axis=1)
    weights = (p_corr ** k_edges) * ((1.0 - p_corr) ** (m_edges - k_edges))
    weights /= np.sum(weights)

    chosen = bits[rng.choice(len(masks), size=shots, p=weights)]
    ex_bg, ez_bg = sample_iid_pauli(rng, shots, n, p, "depolarizing")
    ex_corr, ez_corr = ex_bg.copy(), ez_bg.copy()
    ex_corr[:, :-1] ^= (chosen * ax).astype(np.uint8)
    ex_corr[:, 1:] ^= (chosen * bx).astype(np.uint8)
    ez_corr[:, :-1] ^= (chosen * az).astype(np.uint8)
    ez_corr[:, 1:] ^= (chosen * bz).astype(np.uint8)
    _, _, err_a = code.logical_error_flags(ex_corr, ez_corr)
    rate_a = float(np.mean(err_a))
    var_a = rate_a * (1.0 - rate_a) / shots

    total_est = p_edge_ge1 * rate_a + p_edge0 * est_b
    total_se = float(np.sqrt((p_edge_ge1 ** 2) * var_a + (p_edge0 ** 2) * var_b))
    return total_est, total_se


def simulate_correlated_point_eta(
    code: StabilizerCode, p: float, eta: float, rng: np.random.Generator,
    shots: int = 45_000, pair_type: str = "XX",
) -> Tuple[float, float]:
    """兼容包装：p_corr = eta * p 标度假设下的 MC 点。"""
    return simulate_correlated_point(code, p, min(1.0, eta * p), rng, shots=shots, pair_type=pair_type)


# ---------------------------------------------------------------------------
# 盈亏平衡全局扫描（无硬编码：无交叉记 None，并报告 min 差值/比值）
# ---------------------------------------------------------------------------

def scan_breakeven(
    joint_counts: np.ndarray,
    n: int,
    eta: float,
    p_scan: np.ndarray,
    benchmark: str = "p",
) -> Dict[str, object]:
    """在 p_scan 全域上精确扫描 diff(p) = p_L(p, eta*p) - bench(p)。

    bench 为 "p"（背景单比特率）或 "marginal"（平均边际率 p_marg_avg）。
    返回全部交叉点（Brent 精修）、p_break（最大的由负变正交叉，即增益区间的
    上沿；无交叉为 None）、min_diff 与 p_at_min、min_ratio 与 p_at_min_ratio、
    以及 diff<0 的增益区间（网格分辨率）。结论只覆盖扫描域，不外推。
    """
    def bench(p: float | np.ndarray) -> float | np.ndarray:
        if benchmark == "p":
            return p
        if benchmark == "marginal":
            return average_marginal_rate(n, p, eta * np.asarray(p, dtype=np.float64))
        raise ValueError(f"未知 benchmark: {benchmark}")

    def diff_fn(p: float) -> float:
        return float(exact_logical_error_rate_correlated(joint_counts, n, p, eta * p)) - float(bench(p))

    p_l = exact_logical_error_rate_correlated(joint_counts, n, p_scan, eta * p_scan)
    bench_vals = np.asarray(bench(p_scan), dtype=np.float64)
    diffs = p_l - bench_vals
    ratios = p_l / bench_vals

    crossings: List[Dict[str, object]] = []
    for i in range(len(p_scan) - 1):
        if diffs[i] == 0.0 or diffs[i] * diffs[i + 1] < 0.0:
            root = float(brentq(diff_fn, p_scan[i], p_scan[i + 1], xtol=1e-13))
            crossings.append({
                "p": root,
                "direction": "neg_to_pos" if diffs[i] < diffs[i + 1] else "pos_to_neg",
            })
    upward = [c["p"] for c in crossings if c["direction"] == "neg_to_pos"]
    p_break: Optional[float] = max(upward) if upward else None

    def refined_min(values: np.ndarray, fn) -> Tuple[float, float]:
        j = int(np.argmin(values))
        if 0 < j < len(p_scan) - 1:
            res = minimize_scalar(fn, bounds=(p_scan[j - 1], p_scan[j + 1]), method="bounded",
                                  options={"xatol": 1e-12})
            if res.fun < values[j]:
                return float(res.fun), float(res.x)
        return float(values[j]), float(p_scan[j])

    min_diff, p_at_min = refined_min(diffs, diff_fn)
    min_ratio, p_at_min_ratio = refined_min(
        ratios,
        lambda p: float(exact_logical_error_rate_correlated(joint_counts, n, p, eta * p)) / float(bench(p)),
    )

    gain_intervals: List[List[float]] = []
    in_gain = diffs < 0.0
    start: Optional[int] = None
    for i, flag in enumerate(in_gain):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(in_gain) - 1):
            end = i if flag and i == len(in_gain) - 1 else i - 1
            gain_intervals.append([float(p_scan[start]), float(p_scan[end])])
            start = None

    return {
        "eta": float(eta),
        "benchmark": benchmark,
        "p_break": p_break,
        "crossings": crossings,
        "has_gain_window_in_scan": bool(min_diff < 0.0),
        "gain_intervals_grid": gain_intervals,
        "min_diff": min_diff,
        "p_at_min_diff": p_at_min,
        "min_ratio_pL_over_bench": min_ratio,
        "p_at_min_ratio": p_at_min_ratio,
    }


def _loglog_slope(p: np.ndarray, y: np.ndarray, p_lo: float, p_hi: float) -> float:
    mask = (p >= p_lo) & (p <= p_hi)
    return float(np.polyfit(np.log10(p[mask]), np.log10(y[mask]), 1)[0])


# ---------------------------------------------------------------------------
# 主程序：图 3 四面板 + 原始点全量落盘
# ---------------------------------------------------------------------------

def run_phase3_correlated() -> None:
    t_start = time.time()
    rng = np.random.default_rng(20261214)
    codes = get_all_codes()
    code5 = codes[0]
    shots = 45_000

    p_mc_grid = np.geomspace(1e-4, 0.20, 18)          # MC 原始点网格
    p_dense = np.geomspace(1e-4, 0.20, 240)           # 精确曲线网格
    p_scan = np.geomspace(1e-4, 0.45, 6000)           # 盈亏平衡全局扫描网格
    etas_family = [0.0, 1e-3, 1e-2, 5e-2, 0.25]
    eta_grid = sorted(set([round(0.01 * i, 10) for i in range(31)] + [1.0 / 6.0]))  # 0..0.30

    root = Path(__file__).resolve().parent.parent
    data_dir, fig_dir = root / "results" / "data", root / "results" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- 精确预计算：联合计数、c1 轴向表、系数与近似对账 ---
    joints: Dict[Tuple[str, str], np.ndarray] = {}
    for code in codes:
        for pair in AXIS_PAIR_TYPES:
            joints[(code.short_name, pair)] = joint_failure_counts(code, pair)

    summary: Dict[str, object] = {
        "metadata": {
            "model": "depolarizing background p + independent nearest-neighbour pair events "
                     "with probability p_corr per edge (open chain, M=n-1 edges); "
                     "eta denotes the scaling assumption p_corr = eta*p only",
            "primary_pair_type": "XX",
            "seed": 20261214,
            "mc_shots_branch_a": shots,
            "mc_shots_branch_b_per_weight": "max(6000, shots//n)",
            "p_mc_grid": p_mc_grid.tolist(),
            "p_scan_range": [float(p_scan[0]), float(p_scan[-1])],
            "p_scan_points": int(len(p_scan)),
            "eta_grid": eta_grid,
            "p_break_definition": "largest neg_to_pos crossing of p_L(p,eta*p)-bench(p) "
                                  "on the scan domain; null if no crossing (see min_diff)",
            "benchmarks": {
                "p": "background single-qubit depolarizing rate p",
                "marginal": "average per-qubit marginal non-identity rate p_marg_avg "
                            "including pair events",
            },
        },
        "joint_counts_N_wk": {
            f"{name}_{pair}": joints[(name, pair)].tolist()
            for name in [c.short_name for c in codes] for pair in AXIS_PAIR_TYPES
        },
    }

    validation: Dict[str, object] = {"pc0_vs_p2_polynomial": {}, "joint_count_checks": {}}
    coefficients: Dict[str, dict] = {}
    axis_table: Dict[str, dict] = {}
    for code in codes:
        counts_iid = exact_failure_counts(code, "depolarizing")
        c2 = float(counts_iid[2]) / 9.0
        joint_xx = joints[(code.short_name, "XX")]
        # 校验 1：N[w,0] 应等于 p2 的 A_w；每列失败组合数不超过总组合数 4^n*C(M,k)
        col_sums_ok = all(
            0 <= int(joint_xx[:, k].sum()) <= (4 ** code.n) * comb(code.n - 1, k)
            for k in range(code.n)
        )
        # 校验 2：p_corr=0 时精确 p_L 与 p2 多项式一致
        exact_pc0 = exact_logical_error_rate_correlated(joint_xx, code.n, p_dense, 0.0)
        p2_poly = exact_logical_error_rate(p_dense, counts_iid, "depolarizing")
        validation["joint_count_checks"][code.short_name] = {
            "N_w0_equals_A_w": bool(np.array_equal(joint_xx[:, 0], counts_iid)),
            "column_failure_counts_within_total_combinations": bool(col_sums_ok),
            "c1_from_N01_equals_direct": bool(int(joint_xx[0, 1]) == exact_c1(code, "XX")),
        }
        validation["pc0_vs_p2_polynomial"][code.short_name] = {
            "max_abs_diff": float(np.max(np.abs(exact_pc0 - p2_poly))),
            "max_rel_diff": float(np.max(np.abs(exact_pc0 - p2_poly) / p2_poly)),
        }

        # 轴向敏感性：XX/ZZ/YY 与 9 种有序 Pauli 对均匀平均的 c1 / eta_crit
        axis_entry: Dict[str, dict] = {}
        for pair in AXIS_PAIR_TYPES:
            c1_pair = exact_c1(code, pair)
            axis_entry[pair] = {
                "c1": c1_pair,
                "eta_crit_small_p": (1.0 / c1_pair) if c1_pair > 0 else None,
                "p_break_at_eta_0.05": scan_breakeven(
                    joints[(code.short_name, pair)], code.n, 0.05, p_scan)["p_break"],
                "scan_at_eta_0.20": scan_breakeven(
                    joints[(code.short_name, pair)], code.n, 0.20, p_scan),
            }
        c1_by_pair = {pair: exact_c1(code, pair) for pair in ALL_PAIR_TYPES}
        c1_avg = float(np.mean(list(c1_by_pair.values())))
        axis_entry["AVG9"] = {
            "definition": "mean c1 over 9 ordered pair types (each activation picks a "
                          "uniform ordered Pauli pair); leading-order coefficient only, "
                          "no exact curve claimed for per-edge random types",
            "c1_by_pair_type": c1_by_pair,
            "c1": c1_avg,
            "eta_crit_small_p": (1.0 / c1_avg) if c1_avg > 0 else None,
        }
        axis_table[code.short_name] = axis_entry

        c1_xx = axis_entry["XX"]["c1"]
        p_break_0 = scan_breakeven(joint_xx, code.n, 0.0, p_scan)["p_break"]
        approx_rows = []
        for eta in (0.0, 0.01, 0.05, 0.10):
            exact_pb = scan_breakeven(joint_xx, code.n, eta, p_scan)["p_break"]
            approx_rows.append({
                "eta": eta,
                "p_break_exact_scan": exact_pb,
                "approx_(1-c1_eta)/c2": (1.0 - c1_xx * eta) / c2,
                "approx_p_break0*(1-c1_eta)": p_break_0 * (1.0 - c1_xx * eta),
            })
        coefficients[code.short_name] = {
            "n": code.n,
            "c1_xx": c1_xx,
            "c2": c2,
            "eta_crit_xx_small_p": 1.0 / c1_xx,
            "eta_crit_marginal_small_p": 1.0 / (c1_xx - 2.0 * (code.n - 1) / code.n),
            "p_break_eta0_exact": p_break_0,
            "one_over_c2": 1.0 / c2,
            "one_over_c2_rel_err_vs_p_break0": (1.0 / c2 - p_break_0) / p_break_0,
            "breakeven_approx_reconciliation": approx_rows,
        }
        print(f"[Exact] {code.short_name:8s} | c1(XX/ZZ/YY/AVG9)="
              f"{axis_entry['XX']['c1']}/{axis_entry['ZZ']['c1']}/{axis_entry['YY']['c1']}/{c1_avg:.3f}, "
              f"c2={c2:.3f}, eta_crit(XX)={1.0/c1_xx:.4f}, p_break(0)={p_break_0:.5f} (1/c2={1.0/c2:.5f})")

    summary["coefficients"] = coefficients
    summary["c1_axis_table"] = axis_table
    # 兼容旧键（数值已改为精确扫描结果）
    summary["c1_coefficients"] = {
        name: {"c1": coefficients[name]["c1_xx"], "c2": coefficients[name]["c2"],
               "eta_crit": coefficients[name]["eta_crit_xx_small_p"]}
        for name in coefficients
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.8))
    (ax1, ax2), (ax3, ax4) = axes
    mc_zscores: List[float] = []

    def mc_points(code: StabilizerCode, eta: float) -> List[dict]:
        """在 p_mc_grid 上跑 MC 并与精确值配对落盘；收集 z 分数做校验。"""
        joint = joints[(code.short_name, "XX")]
        rows = []
        for p in p_mc_grid:
            pc = eta * float(p)
            est, se = simulate_correlated_point(code, float(p), pc, rng, shots=shots)
            exact = float(exact_logical_error_rate_correlated(joint, code.n, float(p), pc))
            if se > 0:
                mc_zscores.append((est - exact) / se)
            rows.append({
                "p": float(p), "p_corr": pc, "p_L_exact": exact,
                "mc_est": est, "mc_se": se, "shots_branch_a": shots,
                "shots_branch_b_per_weight": max(6_000, shots // code.n),
            })
        return rows

    # --- 面板 (a): [[5,1,3]] eta 族精确曲线 + MC 误差棒 ---
    joint5 = joints[(code5.short_name, "XX")]
    c1_5, c2_5 = coefficients[code5.short_name]["c1_xx"], coefficients[code5.short_name]["c2"]
    ax1.plot(p_dense, p_dense, "k--", lw=1.1, label=r"Unencoded bench ($p_L=p$)")
    cmap = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
    eta_family_data: Dict[str, dict] = {}
    mc_cache: Dict[Tuple[str, float], List[dict]] = {}
    for eta, col in zip(etas_family, cmap):
        exact_dense = exact_logical_error_rate_correlated(joint5, code5.n, p_dense, eta * p_dense)
        rows = mc_points(code5, eta)
        mc_cache[(code5.short_name, eta)] = rows
        lbl = rf"$\eta={eta:g}$" if eta > 0 else r"$\eta=0$ (i.i.d.)"
        ax1.plot(p_dense, exact_dense, "-", color=col, lw=1.5, label=lbl + " exact")
        ax1.errorbar([r["p"] for r in rows], [r["mc_est"] for r in rows],
                     yerr=[1.96 * r["mc_se"] for r in rows], fmt="o", color=col, ms=3.6,
                     capsize=2.0, elinewidth=0.8, ls="none")
        if 0 < eta < 0.2:
            p_star = (c1_5 / c2_5) * eta
            if p_dense[0] <= p_star <= p_dense[-1]:
                y_star = float(exact_logical_error_rate_correlated(joint5, code5.n, p_star, eta * p_star))
                ax1.scatter([p_star], [y_star], marker="*", s=90, color=col, edgecolors="k", zorder=6)
        eta_family_data[str(eta)] = {
            "eta": eta,
            "p_star_analytic_c1eta_over_c2": (c1_5 / c2_5) * eta,
            "low_p_slope_exact_fit_1e-4_to_1e-3": _loglog_slope(p_dense, exact_dense, 1e-4, 1e-3),
            "dense_exact_curve": {"p": p_dense.tolist(), "p_corr": (eta * p_dense).tolist(),
                                  "p_L_exact": exact_dense.tolist()},
            "mc_points": rows,
        }
    summary["eta_family_5qubit"] = eta_family_data
    summary["eta_scans_5qubit"] = {
        k: {"low_p_slope": v["low_p_slope_exact_fit_1e-4_to_1e-3"],
            "p_star_analytic": v["p_star_analytic_c1eta_over_c2"]}
        for k, v in eta_family_data.items()
    }
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(8e-5, 0.22); ax1.set_ylim(5e-8, 0.4)
    ax1.set_xlabel(r"Background rate $p$  ($p_{\mathrm{corr}}=\eta p$ assumed)")
    ax1.set_ylabel(r"Logical error rate $p_L$")
    ax1.set_title(r"(a) [[5,1,3]] $\eta$ family: exact curves + MC (95% bars)", fontsize=10.5)
    ax1.grid(True, which="both", ls="--", lw=0.45, alpha=0.5)
    ax1.legend(fontsize=7.8, loc="lower right")

    # --- 面板 (b): eta=0.01 三码 alpha_eff 精确曲线 + MC 有限差分误差传播 ---
    eta_fixed = 1e-2
    code_cols = {"5-qubit": "#1f77b4", "Steane-7": "#d62728", "Shor-9": "#2ca02c"}
    alpha_data: Dict[str, dict] = {}
    log_p = np.log(p_mc_grid)
    for code in codes:
        joint = joints[(code.short_name, "XX")]
        c1 = coefficients[code.short_name]["c1_xx"]
        rows = mc_cache.get((code.short_name, eta_fixed)) or mc_points(code, eta_fixed)
        mc_cache[(code.short_name, eta_fixed)] = rows
        alpha_exact_dense = exact_alpha_eff_eta(joint, code.n, p_dense, eta_fixed)
        alpha_exact_grid = exact_alpha_eff_eta(joint, code.n, p_mc_grid, eta_fixed)
        est = np.array([r["mc_est"] for r in rows])
        se = np.array([r["mc_se"] for r in rows])
        # 中心差分 alpha_MC 与独立点误差传播：
        # Var(alpha_i) = [(se_{i+1}/est_{i+1})^2 + (se_{i-1}/est_{i-1})^2] / (ln p_{i+1}-ln p_{i-1})^2
        alpha_mc = np.full(len(rows), np.nan)
        alpha_mc_se = np.full(len(rows), np.nan)
        for i in range(1, len(rows) - 1):
            dlogp = log_p[i + 1] - log_p[i - 1]
            alpha_mc[i] = (np.log(est[i + 1]) - np.log(est[i - 1])) / dlogp
            alpha_mc_se[i] = np.sqrt((se[i + 1] / est[i + 1]) ** 2
                                     + (se[i - 1] / est[i - 1]) ** 2) / abs(dlogp)
        col = code_cols[code.short_name]
        ax2.plot(p_dense, alpha_exact_dense, "-", color=col, lw=1.5,
                 label=f"{code.short_name} exact ($c_1={c1}$)")
        ok = np.isfinite(alpha_mc)
        ax2.errorbar(p_mc_grid[ok], alpha_mc[ok], yerr=1.96 * alpha_mc_se[ok], fmt="o",
                     color=col, ms=3.8, capsize=2.0, elinewidth=0.8, ls="none",
                     label=f"{code.short_name} MC")
        alpha_data[code.short_name] = {
            "eta": eta_fixed,
            "p_star_analytic": (c1 / coefficients[code.short_name]["c2"]) * eta_fixed,
            "points": [{
                "p": float(p_mc_grid[i]), "alpha_exact": float(alpha_exact_grid[i]),
                "alpha_mc": (float(alpha_mc[i]) if np.isfinite(alpha_mc[i]) else None),
                "alpha_mc_se": (float(alpha_mc_se[i]) if np.isfinite(alpha_mc_se[i]) else None),
                "mc_est": float(est[i]), "mc_se": float(se[i]), "shots_branch_a": shots,
            } for i in range(len(rows))],
            "dense_exact_curve": {"p": p_dense.tolist(),
                                  "alpha_exact": alpha_exact_dense.tolist()},
        }
    summary["alpha_eff_eta_0.01"] = alpha_data
    ax2.set_xscale("log"); ax2.set_ylim(0.85, 2.15)
    ax2.axhline(2.0, color="gray", ls="--", lw=0.9); ax2.axhline(1.0, color="gray", ls=":", lw=0.9)
    ax2.set_xlabel(r"Background rate $p$  ($p_{\mathrm{corr}}=0.01\,p$)")
    ax2.set_ylabel(r"$\alpha_{\mathrm{eff}} = \mathrm{d}\ln p_L / \mathrm{d}\ln p$")
    ax2.set_title(r"(b) Exponent transition at $\eta=10^{-2}$ (XX pairs)", fontsize=10.5)
    ax2.grid(True, which="both", ls="--", lw=0.45, alpha=0.5)
    ax2.legend(fontsize=7.6, ncol=2)

    # --- 面板 (c): p_break(eta) 全局精确扫描（两种基准）+ min_diff 证据 ---
    breakeven_data: Dict[str, dict] = {}
    threshold_collapse: Dict[str, dict] = {}
    ax3b = ax3.twinx()
    for code in codes:
        joint = joints[(code.short_name, "XX")]
        scans_p = [scan_breakeven(joint, code.n, eta, p_scan, "p") for eta in eta_grid]
        scans_m = [scan_breakeven(joint, code.n, eta, p_scan, "marginal") for eta in eta_grid]
        breakeven_data[code.short_name] = {"vs_p": scans_p, "vs_marginal": scans_m}
        threshold_collapse[code.short_name] = {
            "eta": eta_grid,
            "p_break": [s["p_break"] for s in scans_p],
            "min_diff": [s["min_diff"] for s in scans_p],
        }
        col = code_cols[code.short_name]
        etas_arr = np.array(eta_grid)
        pb = np.array([s["p_break"] if s["p_break"] is not None else np.nan for s in scans_p])
        pb_m = np.array([s["p_break"] if s["p_break"] is not None else np.nan for s in scans_m])
        min_diff = np.array([s["min_diff"] for s in scans_p])
        ax3.plot(etas_arr, pb, "s-", color=col, ms=3.6, lw=1.5, label=f"{code.short_name} vs $p$")
        ax3.plot(etas_arr, pb_m, "s--", color=col, ms=3.0, lw=1.0, alpha=0.75,
                 label=f"{code.short_name} vs $p_{{\\mathrm{{marg,avg}}}}$")
        ax3b.plot(etas_arr, min_diff, ":", color=col, lw=1.3, marker=".", ms=4,
                  label=f"{code.short_name} min diff")
        first_null = next((s for s in scans_p if s["p_break"] is None), None)
        print(f"[Breakeven XX] {code.short_name:8s} | first no-crossing eta="
              f"{first_null['eta'] if first_null else None}, "
              f"min_diff there={first_null['min_diff']:.3e}, "
              f"at eta=0.30 min_diff={scans_p[-1]['min_diff']:.3e} "
              f"(p_at_min={scans_p[-1]['p_at_min_diff']:.2e}), "
              f"min_ratio={scans_p[-1]['min_ratio_pL_over_bench']:.4f}")
    summary["breakeven_scan_xx"] = breakeven_data
    summary["threshold_collapse"] = threshold_collapse
    # eta_crit 是小 p 渐近判据（lim p_L/p = c1*eta），竖线与全局扫描结果分开标注
    ax3.axvline(1.0 / 6.0, color="gray", ls="-.", lw=1.0)
    ax3.axvline(0.25, color="gray", ls="-.", lw=1.0)
    ax3.annotate(r"$\eta_{\mathrm{crit}}=1/6$" + "\n(Steane/Shor XX,\nsmall-$p$ criterion)",
                 xy=(1.0 / 6.0, 0.115), xytext=(0.175, 0.108), fontsize=7.6, color="dimgray")
    ax3.annotate(r"$\eta_{\mathrm{crit}}=1/4$" + "\n(5-qubit)",
                 xy=(0.25, 0.115), xytext=(0.256, 0.108), fontsize=7.6, color="dimgray")
    ax3b.axhline(0.0, color="gray", lw=0.8)
    ax3.set_xlim(0.0, 0.30); ax3.set_ylim(-0.005, 0.145)
    ax3.set_xlabel(r"Assumed ratio $\eta = p_{\mathrm{corr}} / p$")
    ax3.set_ylabel(r"$p_{\mathrm{break}}(\eta)$ (exact global scan, $p\leq0.45$)")
    ax3b.set_ylabel(r"$\min_p\,[p_L(p,\eta p)-p]$ (dotted, right axis)", fontsize=9)
    ax3.set_title(r"(c) Breakeven vs $\eta$: no-crossing from scan, not hardcoded", fontsize=10.5)
    ax3.grid(True, ls="--", lw=0.45, alpha=0.5)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=6.8, loc="lower right", ncol=1)

    # --- 面板 (d): 三档 p_corr 标度对照（指数是假设输入，不是发现） ---
    eta_scale, pc_const = 0.05, 1e-4
    scalings = [
        ("iid_p_corr_0", r"i.i.d. ($p_{\mathrm{corr}}=0$)", np.zeros_like(p_dense), "#7f7f7f"),
        ("eta_p_squared", rf"$p_{{\mathrm{{corr}}}}=\eta p^2$, $\eta={eta_scale:g}$",
         eta_scale * p_dense ** 2, "#2ca02c"),
        ("eta_p", rf"$p_{{\mathrm{{corr}}}}=\eta p$, $\eta={eta_scale:g}$",
         eta_scale * p_dense, "#d62728"),
        ("const", rf"$p_{{\mathrm{{corr}}}}={pc_const:g}$ (const)",
         np.full_like(p_dense, pc_const), "#9467bd"),
    ]
    ax4.plot(p_dense, p_dense, "k--", lw=1.1, label=r"Unencoded bench ($p_L=p$)")
    scaling_data: Dict[str, dict] = {
        "code": code5.short_name,
        "parameter_choice": "same eta=0.05 for eta*p^2 vs eta*p isolates the assumed exponent; "
                            "const p_corr=1e-4 sits between them near p=1e-2 "
                            "(eta*p=5e-4, eta*p^2=5e-6) and produces a floor",
        "curves": {},
    }
    for key, label, pc_curve, col in scalings:
        y = exact_logical_error_rate_correlated(joint5, code5.n, p_dense, pc_curve)
        slope = _loglog_slope(p_dense, y, 1e-4, 1e-3)
        ax4.plot(p_dense, y, "--" if key == "iid_p_corr_0" else "-", color=col, lw=1.6,
                 label=label + rf" (slope {slope:.2f})")
        scaling_data["curves"][key] = {
            "low_p_slope_exact_fit_1e-4_to_1e-3": slope,
            "p_L_at_p_1e-4": float(exact_logical_error_rate_correlated(
                joint5, code5.n, 1e-4, float(np.interp(1e-4, p_dense, pc_curve)))),
            "p_L_at_p_1e-3": float(exact_logical_error_rate_correlated(
                joint5, code5.n, 1e-3, float(np.interp(1e-3, p_dense, pc_curve)))),
            "p_L_at_p_1e-2": float(exact_logical_error_rate_correlated(
                joint5, code5.n, 1e-2, float(np.interp(1e-2, p_dense, pc_curve)))),
            "dense_exact_curve": {"p": p_dense.tolist(), "p_corr": pc_curve.tolist(),
                                  "p_L_exact": y.tolist()},
        }
    scaling_data["const_floor_p_L_at_p0"] = float(
        exact_logical_error_rate_correlated(joint5, code5.n, 0.0, pc_const))
    scaling_data["asymptotic_coefficients"] = {
        "eta_p_squared": f"p_L ~ (c2 + c1*eta) p^2 = {c2_5 + c1_5 * eta_scale:.3f} p^2",
        "eta_p": f"p_L ~ c1*eta p = {c1_5 * eta_scale:.3f} p",
        "const": f"p_L -> exact floor {scaling_data['const_floor_p_L_at_p0']:.6e} "
                 f"(~ c1*p_corr = {c1_5 * pc_const:.6e}) as p -> 0",
    }
    summary["scaling_comparison_5qubit"] = scaling_data
    for key, curve in scaling_data["curves"].items():
        print(f"[Scaling 5q] {key:16s} | slope[1e-4,1e-3]={curve['low_p_slope_exact_fit_1e-4_to_1e-3']:.4f}, "
              f"p_L(1e-4)={curve['p_L_at_p_1e-4']:.4e}, p_L(1e-2)={curve['p_L_at_p_1e-2']:.4e}")
    ax4.set_xscale("log"); ax4.set_yscale("log")
    ax4.set_xlim(8e-5, 0.22); ax4.set_ylim(5e-8, 0.4)
    ax4.set_xlabel(r"Background rate $p$")
    ax4.set_ylabel(r"Logical error rate $p_L$ ([[5,1,3]], XX pairs)")
    ax4.set_title(r"(d) $p_{\mathrm{corr}}$ scaling is an assumption: exponent in, exponent out",
                  fontsize=10.5)
    ax4.grid(True, which="both", ls="--", lw=0.45, alpha=0.5)
    ax4.legend(fontsize=7.8, loc="lower right")

    # --- 边际错误率数值示例与 MC 校验汇总 ---
    summary["marginal_examples"] = {
        code.short_name: {
            "p": 0.01, "eta": 0.05, "p_corr": 0.0005,
            "p_marg_per_qubit": marginal_error_rates(code.n, 0.01, 0.0005).tolist(),
            "p_marg_avg": float(average_marginal_rate(code.n, 0.01, 0.0005)),
            "eta_crit_marginal_small_p": coefficients[code.short_name]["eta_crit_marginal_small_p"],
        } for code in codes
    }
    z = np.array(mc_zscores)
    validation["mc_vs_exact"] = {
        "n_points": int(len(z)),
        "max_abs_z": float(np.max(np.abs(z))),
        "rms_z": float(np.sqrt(np.mean(z ** 2))),
        "fraction_abs_z_le_2": float(np.mean(np.abs(z) <= 2.0)),
        "note": "z = (mc_est - p_L_exact)/mc_se over all panel (a)/(b) MC points",
    }
    summary["validation"] = validation
    print(f"[Validation] MC vs exact: {len(z)} points, max|z|={np.max(np.abs(z)):.2f}, "
          f"rms z={np.sqrt(np.mean(z ** 2)):.2f}, frac|z|<=2={np.mean(np.abs(z) <= 2.0):.3f}; "
          f"pc=0 vs p2 max rel diff="
          f"{max(v['max_rel_diff'] for v in validation['pc0_vs_p2_polynomial'].values()):.2e}")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_correlated_degradation.pdf")
    fig.savefig(fig_dir / "fig3_correlated_degradation.png", dpi=300)
    plt.close(fig)

    summary["metadata"]["runtime_sec"] = time.time() - t_start
    (data_dir / "p3_correlated_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Phase 3 关联噪声数据与配图已输出至 {fig_dir / 'fig3_correlated_degradation.png'}"
          f"（耗时 {summary['metadata']['runtime_sec']:.1f} s）")


if __name__ == "__main__":
    run_phase3_correlated()
