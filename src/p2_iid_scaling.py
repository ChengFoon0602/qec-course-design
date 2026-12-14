"""
Phase 2 独立同分布 (i.i.d.) Pauli 噪声标度律仿真与解析校验
Part 1/2: 精确权重枚举多项式、向量化噪声信道采样与自适应蒙特卡洛主循环
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from scipy.optimize import brentq

from stabilizer_codes import StabilizerCode, get_all_codes


def exact_failure_counts(code: StabilizerCode, channel: str = "depolarizing") -> np.ndarray:
    """精确穷举全部错误空间，统计各权重 w=0..n 下触发逻辑错误的样本数 A_w。"""
    n = code.n
    if channel == "depolarizing":
        # 4^n 种 Pauli 串: 0->I(0,0), 1->X(1,0), 2->Z(0,1), 3->Y(1,1)
        total = 1 << (2 * n)
        idx = np.arange(total, dtype=np.int32)
        shifts = 2 * np.arange(n - 1, -1, -1, dtype=np.int32)
        paulis = (idx[:, None] >> shifts[None, :]) & 3
        ex = ((paulis == 1) | (paulis == 3)).astype(np.uint8)
        ez = ((paulis == 2) | (paulis == 3)).astype(np.uint8)
        weights = np.sum(paulis > 0, axis=1)
    elif channel in ("bit_flip", "phase_flip"):
        total = 1 << n
        idx = np.arange(total, dtype=np.int32)
        shifts = np.arange(n - 1, -1, -1, dtype=np.int32)
        bits = ((idx[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
        zeros = np.zeros_like(bits)
        ex, ez = (bits, zeros) if channel == "bit_flip" else (zeros, bits)
        weights = np.sum(bits, axis=1)
    else:
        raise ValueError(f"未知噪声信道: {channel}")

    _, _, err_any = code.logical_error_flags(ex, ez)
    counts = np.zeros(n + 1, dtype=np.int64)
    for w in range(n + 1):
        counts[w] = int(np.sum(err_any & (weights == w)))
    return counts


def exact_logical_error_rate(
    p: np.ndarray | float, counts: np.ndarray, channel: str = "depolarizing"
) -> np.ndarray:
    """由精确组合计数 A_w 计算闭式逻辑错误率多项式 p_L^exact(p)。"""
    p_arr = np.asarray(p, dtype=np.float64)
    n = len(counts) - 1
    p_single = (p_arr / 3.0) if channel == "depolarizing" else p_arr
    total = np.zeros_like(p_arr, dtype=np.float64)
    for w in range(2, n + 1):
        if counts[w] > 0:
            total = total + counts[w] * (p_single ** w) * ((1.0 - p_arr) ** (n - w))
    return total


def find_breakeven_point(counts: np.ndarray, channel: str = "depolarizing") -> float:
    """用 Brent 根搜索精确求解盈亏平衡点 p_L^exact(p_break) = p_break。"""
    f = lambda x: float(exact_logical_error_rate(x, counts, channel)) - x
    # 在 [1e-5, 0.5] 内扫描符号变化区间
    grid = np.linspace(1e-4, 0.45, 500)
    vals = [f(g) for g in grid]
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] <= 0:
            return float(brentq(f, grid[i], grid[i + 1], xtol=1e-12))
    return float("nan")


def sample_iid_pauli(
    rng: np.random.Generator, n_shots: int, n_qubits: int, p: float, channel: str
) -> Tuple[np.ndarray, np.ndarray]:
    """向量化采样独立同分布单比特 Pauli 噪声，返回 (ex, ez)。"""
    u = rng.random((n_shots, n_qubits))
    if channel == "depolarizing":
        p3 = p / 3.0
        ex = ((u < p3) | ((u >= 2.0 * p3) & (u < p))).astype(np.uint8)
        ez = (u >= p3) & (u < p)
        return ex, ez.astype(np.uint8)
    elif channel == "bit_flip":
        ex = (u < p).astype(np.uint8)
        return ex, np.zeros_like(ex)
    elif channel == "phase_flip":
        ez = (u < p).astype(np.uint8)
        return np.zeros_like(ez), ez
    raise ValueError(f"未知噪声信道: {channel}")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """计算二项分布命中率 k/n 的 Wilson 95% 置信区间下上界 (lo, hi)。"""
    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
    return max(0.0, float(center - half)), min(1.0, float(center + half))


def simulate_iid_curve(
    code: StabilizerCode,
    p_grid: np.ndarray,
    channel: str,
    rng: np.random.Generator,
    target_hits: int = 400,
    min_shots: int = 200_000,
    max_shots: int = 6_000_000,
    batch_size: int = 200_000,
) -> Dict[str, np.ndarray]:
    """对给定物理错误率网格执行自适应分批蒙特卡洛仿真，控制低噪区统计方差。"""
    m = len(p_grid)
    p_mc = np.zeros(m, dtype=np.float64)
    ci_lo = np.zeros(m, dtype=np.float64)
    ci_hi = np.zeros(m, dtype=np.float64)
    shots_used = np.zeros(m, dtype=np.int64)
    hits_arr = np.zeros(m, dtype=np.int64)

    for i, p in enumerate(p_grid):
        shots, hits = 0, 0
        while shots < min_shots or (hits < target_hits and shots < max_shots):
            step = min(batch_size, max_shots - shots)
            ex, ez = sample_iid_pauli(rng, step, code.n, float(p), channel)
            _, _, err_any = code.logical_error_flags(ex, ez)
            hits += int(np.sum(err_any))
            shots += step
        p_mc[i] = hits / shots
        ci_lo[i], ci_hi[i] = wilson_ci(hits, shots)
        shots_used[i], hits_arr[i] = shots, hits

    return {"p": p_grid, "p_mc": p_mc, "ci_lo": ci_lo, "ci_hi": ci_hi, "shots": shots_used, "hits": hits_arr}


# ---------------------------------------------------------------------------
# Part 2/2: 低噪罕见事件条件采样、双对数拟合、学术配图与主程序入口
# ---------------------------------------------------------------------------

import json
from pathlib import Path
from math import comb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def simulate_rare_event_mc(
    code: StabilizerCode, p_grid: np.ndarray, channel: str, rng: np.random.Generator, shots: int = 80_000
) -> Dict[str, np.ndarray]:
    """
    针对极低错误率 (p < 3e-3) 的无偏分层条件蒙特卡洛 (Subset Sampling, W >= 2)：
    精确计算 P(W=w) 二项权重，在各权重层 w >= 2 随机抽样错误位置与 Pauli 类型送入解码器。
    """
    n = code.n
    # 预采样各权重 w=2..n 的无偏解码失效率 P(err | W=w) 及其二项标准误
    cond_fail = np.zeros(n + 1, dtype=np.float64)
    cond_var = np.zeros(n + 1, dtype=np.float64)
    per_w_shots = max(20_000, shots // max(1, n - 1))

    for w in range(2, n + 1):
        # 向量化随机生成 per_w_shots 个权重恰为 w 的错误样本
        scores = rng.random((per_w_shots, n))
        top_w = np.argpartition(scores, w - 1, axis=1)[:, :w]
        rows = np.repeat(np.arange(per_w_shots), w)
        cols = top_w.ravel()
        ex = np.zeros((per_w_shots, n), dtype=np.uint8)
        ez = np.zeros((per_w_shots, n), dtype=np.uint8)
        if channel == "depolarizing":
            types = rng.integers(1, 4, size=per_w_shots * w)  # 1:X, 2:Z, 3:Y
            ex[rows, cols] = ((types == 1) | (types == 3)).astype(np.uint8)
            ez[rows, cols] = ((types == 2) | (types == 3)).astype(np.uint8)
        elif channel == "bit_flip":
            ex[rows, cols] = 1
        else:
            ez[rows, cols] = 1
        _, _, err_any = code.logical_error_flags(ex, ez)
        rate = float(np.mean(err_any))
        cond_fail[w] = rate
        cond_var[w] = rate * (1.0 - rate) / per_w_shots

    p_mc = np.zeros_like(p_grid, dtype=np.float64)
    ci_lo = np.zeros_like(p_grid, dtype=np.float64)
    ci_hi = np.zeros_like(p_grid, dtype=np.float64)
    for i, p in enumerate(p_grid):
        probs_w = np.array([comb(n, w) * (p ** w) * ((1.0 - p) ** (n - w)) for w in range(n + 1)])
        est = float(np.sum(probs_w * cond_fail))
        se = float(np.sqrt(np.sum((probs_w ** 2) * cond_var)))
        p_mc[i] = est
        ci_lo[i] = max(0.0, est - 1.96 * se)
        ci_hi[i] = min(1.0, est + 1.96 * se)
    return {"p": p_grid, "p_mc": p_mc, "ci_lo": ci_lo, "ci_hi": ci_hi}


def hybrid_mc_scan(
    code: StabilizerCode, p_grid: np.ndarray, channel: str, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """p < 1.5e-2 采用无偏分层条件 MC，p >= 1.5e-2 采用直接朴素自适应 MC（确保每点 >= 500 命中）。"""
    low_mask = p_grid < 1.5e-2
    res_low = simulate_rare_event_mc(code, p_grid[low_mask], channel, rng, shots=160_000)
    res_high = simulate_iid_curve(
        code, p_grid[~low_mask], channel, rng, target_hits=600, min_shots=150_000, max_shots=1_500_000
    )
    return {
        "p": p_grid,
        "p_mc": np.concatenate([res_low["p_mc"], res_high["p_mc"]]),
        "ci_lo": np.concatenate([res_low["ci_lo"], res_high["ci_lo"]]),
        "ci_hi": np.concatenate([res_low["ci_hi"], res_high["ci_hi"]]),
    }


def run_phase2() -> None:
    rng = np.random.default_rng(20261213)
    codes = get_all_codes()
    # 覆盖手册要求的 [1e-4, 1e-1] 并延伸至 0.25 以完整展示全部盈亏平衡点交点
    p_grid = np.geomspace(1e-4, 0.25, 25)
    p_dense = np.geomspace(1e-4, 0.28, 300)
    colors = {"5-qubit": "#1f77b4", "Steane-7": "#d62728", "Shor-9": "#2ca02c"}
    markers = {"5-qubit": "o", "Steane-7": "s", "Shor-9": "^"}

    root = Path(__file__).resolve().parent.parent
    data_dir, fig_dir = root / "results" / "data", root / "results" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, dict] = {}

    # --- 图 1: 对称退极化信道标度律与盈亏平衡点 ---
    fig1, ax1 = plt.subplots(figsize=(7.2, 5.4))
    ax1.plot(p_dense, p_dense, "k--", lw=1.3, label=r"Unencoded ($p_L = p$)")

    for code in codes:
        counts = exact_failure_counts(code, "depolarizing")
        c2_exact = float(counts[2]) / 9.0
        p_break = find_breakeven_point(counts, "depolarizing")
        mc = hybrid_mc_scan(code, p_grid, "depolarizing", rng)
        p_exact = exact_logical_error_rate(p_dense, counts, "depolarizing")

        # 低噪区 (p <= 1e-3) 双对数线性拟合
        fit_mask = p_grid <= 1e-3
        slope, intercept = np.polyfit(np.log10(p_grid[fit_mask]), np.log10(mc["p_mc"][fit_mask]), 1)
        c2_fit = float(10.0 ** intercept)

        col = colors[code.short_name]
        ax1.plot(p_dense, p_exact, color=col, lw=1.8, label=f"{code.name} (exact, $c_2={c2_exact:.2f}$)")
        ax1.plot(p_dense, c2_exact * (p_dense ** 2), color=col, lw=1.0, ls=":", alpha=0.8)
        yerr = np.vstack([mc["p_mc"] - mc["ci_lo"], mc["ci_hi"] - mc["p_mc"]])
        ax1.errorbar(
            p_grid, mc["p_mc"], yerr=yerr, fmt=markers[code.short_name], color=col,
            ms=4.8, capsize=2.2, elinewidth=0.9, ls="none", label=f"{code.short_name} MC (slope={slope:.3f})"
        )
        ax1.scatter([p_break], [p_break], color=col, edgecolors="k", zorder=6, s=55)

        summary[code.short_name] = {
            "depolarizing": {
                "A_w": counts.tolist(),
                "c2_analytic": c2_exact,
                "c2_mc_fit": c2_fit,
                "low_p_slope_mc": float(slope),
                "breakeven_p": p_break,
                "mc_curve": {"p": p_grid.tolist(), "p_mc": mc["p_mc"].tolist(),
                             "ci_lo": mc["ci_lo"].tolist(), "ci_hi": mc["ci_hi"].tolist(),
                             "note": "p<1.5e-2 分层条件 MC（共享 cond_fail 估计，各点误差相关）；p>=1.5e-2 直接 MC，Wilson CI"},
                "decoder": "LUT (code-specific; c2 is a property of code+decoder, not code alone)",
                "max_rel_err_mc_vs_exact": float(
                    np.max(np.abs(mc["p_mc"] - exact_logical_error_rate(p_grid, counts, "depolarizing"))
                           / exact_logical_error_rate(p_grid, counts, "depolarizing"))
                ),
            }
        }
        print(
            f"[Depolarizing] {code.short_name:8s} | A2={counts[2]:3d}, c2={c2_exact:6.3f} (MC fit {c2_fit:6.3f}), "
            f"slope={slope:.4f}, p_break={p_break:.5f}"
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(8e-5, 0.28)
    ax1.set_ylim(5e-8, 0.5)
    ax1.set_xlabel(r"Physical depolarization error rate $p$", fontsize=11)
    ax1.set_ylabel(r"Logical error rate $p_L(p)$", fontsize=11)
    ax1.set_title(r"Stabilizer Codes under Symmetric Depolarizing Noise ($O(p^2)$ Scaling & Breakeven)", fontsize=11.5)
    ax1.grid(True, which="both", ls="--", lw=0.5, alpha=0.5)
    ax1.legend(fontsize=8.2, loc="lower right", ncol=1)
    fig1.tight_layout()
    fig1.savefig(fig_dir / "fig1_depolarizing_scaling.pdf")
    fig1.savefig(fig_dir / "fig1_depolarizing_scaling.png", dpi=300)
    plt.close(fig1)

    # --- 图 2: 偏置噪声对比（纯比特翻转 X vs 纯相位翻转 Z） ---
    fig2, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True)
    for ax, ch, title in zip(
        axes, ("bit_flip", "phase_flip"),
        (r"(a) Pure Bit-Flip ($X$) Channel", r"(b) Pure Phase-Flip ($Z$) Channel")
    ):
        ax.plot(p_dense, p_dense, "k--", lw=1.2, label=r"Unencoded ($p_L = p$)")
        for code in codes:
            counts = exact_failure_counts(code, ch)
            c2_ch = float(counts[2])
            p_break_ch = find_breakeven_point(counts, ch)
            mc_ch = hybrid_mc_scan(code, p_grid[::2], ch, rng)
            col = colors[code.short_name]
            ax.plot(
                p_dense, exact_logical_error_rate(p_dense, counts, ch), color=col, lw=1.7,
                label=f"{code.short_name} ($c_2={int(c2_ch)}$, $p_{{\\mathrm{{break}}}}={p_break_ch:.3f}$)"
            )
            ax.plot(p_grid[::2], mc_ch["p_mc"], markers[code.short_name], color=col, ms=4.5)
            summary[code.short_name][ch] = {
                "A_w": counts.tolist(), "c2_analytic": c2_ch, "breakeven_p": p_break_ch
            }
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(8e-5, 0.28)
        ax.set_ylim(5e-8, 0.5)
        ax.set_xlabel(r"Single-qubit channel error probability $p$", fontsize=10.5)
        ax.set_title(title, fontsize=11)
        ax.grid(True, which="both", ls="--", lw=0.5, alpha=0.5)
        ax.legend(fontsize=8.5, loc="lower right")
    axes[0].set_ylabel(r"Logical error rate $p_L(p)$", fontsize=10.5)
    fig2.tight_layout()
    fig2.savefig(fig_dir / "fig2_noise_bias_comparison.pdf")
    fig2.savefig(fig_dir / "fig2_noise_bias_comparison.png", dpi=300)
    plt.close(fig2)

    (data_dir / "p2_iid_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Phase 2 数据与图表已输出至 {data_dir} 与 {fig_dir}")


if __name__ == "__main__":
    run_phase2()
