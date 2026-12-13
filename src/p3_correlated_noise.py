"""
Phase 3 邻近双比特关联噪声标度退化 (O(p^2) -> O(p)) 与盈亏平衡阈值坍缩仿真
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stabilizer_codes import StabilizerCode, get_all_codes
from p2_iid_scaling import exact_failure_counts, sample_iid_pauli


def exact_c1_nearest_neighbor_xx(code: StabilizerCode) -> int:
    """精确测试 M = n - 1 条开链近邻耦合边上的双比特关联错误 X_i X_{i+1}，统计致命边数 c_1。"""
    fatal = 0
    for i in range(code.n - 1):
        ex = np.zeros(code.n, dtype=np.uint8)
        ez = np.zeros(code.n, dtype=np.uint8)
        ex[i], ex[i + 1] = 1, 1
        _, _, err_any = code.logical_error_flags(ex, ez)
        fatal += int(err_any)
    return fatal


def simulate_correlated_point(
    code: StabilizerCode, p: float, eta: float, rng: np.random.Generator, shots: int = 50_000
) -> Tuple[float, float]:
    """
    无偏全空间划分条件蒙特卡洛（单比特独立退极化 p + 近邻边 X_i X_{i+1} 关联噪声 p_c = min(1, eta*p)）：
      Branch A: 至少 1 条关联边触发 (精确枚举 2^M - 1 种非零边配置分布 + 独立采样单比特背景)
      Branch B: 0 条关联边触发 且 至少 2 个单比特触发 (按二项权重 w>=2 分层采样)
    返回 (逻辑错误率无偏估计 est, 标准误 se)。
    """
    n, m_edges = code.n, code.n - 1
    pc = min(1.0, eta * p)

    # --- Branch B: 0 条边触发, 单比特权重 w >= 2 ---
    p_edge0 = (1.0 - pc) ** m_edges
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

    if pc <= 0.0:
        return est_b, float(np.sqrt(var_b))

    # --- Branch A: 至少 1 条近邻关联边触发 ---
    p_edge_ge1 = 1.0 - p_edge0
    masks = np.arange(1, 1 << m_edges, dtype=np.int32)
    bits = ((masks[:, None] >> np.arange(m_edges, dtype=np.int32)[None, :]) & 1).astype(np.uint8)
    k_edges = np.sum(bits, axis=1)
    weights = (pc ** k_edges) * ((1.0 - pc) ** (m_edges - k_edges))
    weights /= np.sum(weights)

    chosen = bits[rng.choice(len(masks), size=shots, p=weights)]
    ex_bg, ez_bg = sample_iid_pauli(rng, shots, n, p, "depolarizing")
    # 将激活边 (i, i+1) 的双比特 X_i X_{i+1} 叠加 (XOR) 到单比特背景错误上
    ex_corr = ex_bg.copy()
    ex_corr[:, :-1] ^= chosen
    ex_corr[:, 1:] ^= chosen
    _, _, err_a = code.logical_error_flags(ex_corr, ez_bg)
    rate_a = float(np.mean(err_a))
    var_a = rate_a * (1.0 - rate_a) / shots

    total_est = p_edge_ge1 * rate_a + p_edge0 * est_b
    total_se = float(np.sqrt((p_edge_ge1 ** 2) * var_a + (p_edge0 ** 2) * var_b))
    return total_est, total_se


def find_correlated_breakeven(code: StabilizerCode, eta: float, rng: np.random.Generator) -> float:
    """扫描物理错误率网格并通过线性插值定位有效盈亏平衡点 p_L(p_break, eta) = p_break。"""
    c1 = exact_c1_nearest_neighbor_xx(code)
    if c1 * eta >= 1.0:
        return 0.0
    p_scan = np.geomspace(5e-4, 0.22, 26)
    diffs = np.array([simulate_correlated_point(code, float(p), eta, rng, shots=25_000)[0] - p for p in p_scan])
    for i in range(len(p_scan) - 1):
        if diffs[i] <= 0.0 < diffs[i + 1]:
            t = -diffs[i] / (diffs[i + 1] - diffs[i])
            return float(p_scan[i] + t * (p_scan[i + 1] - p_scan[i]))
    return 0.0


def run_phase3_correlated() -> None:
    rng = np.random.default_rng(20261214)
    codes = get_all_codes()
    code5 = codes[0]
    p_grid = np.geomspace(1e-4, 0.20, 22)
    etas = [0.0, 1e-3, 1e-2, 5e-2, 0.25]

    root = Path(__file__).resolve().parent.parent
    data_dir, fig_dir = root / "results" / "data", root / "results" / "figures"
    summary: Dict[str, dict] = {"c1_coefficients": {}, "eta_scans_5qubit": {}, "threshold_collapse": {}}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.4))

    # 面板 (a): [[5,1,3]] 在不同关联强度 eta 下的 O(p^2) -> O(p) 退化
    ax1.plot(p_grid, p_grid, "k--", lw=1.2, label=r"Unencoded ($p_L=p$)")
    cmap = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
    c1_5 = exact_c1_nearest_neighbor_xx(code5)
    c2_5 = float(exact_failure_counts(code5, "depolarizing")[2]) / 9.0
    for eta, col in zip(etas, cmap):
        vals = np.array([simulate_correlated_point(code5, float(p), eta, rng, shots=45_000)[0] for p in p_grid])
        asymp = c1_5 * eta * p_grid + c2_5 * (p_grid ** 2)
        lbl = rf"$\eta={eta:g}$" if eta > 0 else r"$\eta=0$ (i.i.d.)"
        ax1.plot(p_grid, vals, "o-", color=col, ms=3.8, lw=1.4, label=lbl)
        ax1.plot(p_grid, asymp, ":", color=col, lw=1.0, alpha=0.85)
        if 0 < eta < 0.2:
            p_star = (c1_5 / c2_5) * eta
            if p_grid[0] <= p_star <= p_grid[-1]:
                ax1.scatter([p_star], [2.0 * c2_5 * (p_star ** 2)], marker="*", s=85, color=col, edgecolors="k", zorder=6)
        low_slope = float(np.polyfit(np.log10(p_grid[:5]), np.log10(vals[:5]), 1)[0])
        summary["eta_scans_5qubit"][str(eta)] = {"low_p_slope": low_slope, "p_star_analytic": (c1_5 / c2_5) * eta}

    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(8e-5, 0.22); ax1.set_ylim(5e-8, 0.4)
    ax1.set_xlabel(r"Single-qubit error rate $p$"); ax1.set_ylabel(r"Logical error rate $p_L(p,\eta)$")
    ax1.set_title(r"(a) [[5,1,3]] Scaling Degradation ($O(p^2)\to O(p)$)", fontsize=10.5)
    ax1.grid(True, which="both", ls="--", lw=0.45, alpha=0.5); ax1.legend(fontsize=8.0, loc="lower right")

    # 面板 (b): 固定 eta = 0.01 时三种码的局部有效幂律斜率 d(ln p_L)/d(ln p)
    eta_fixed = 1e-2
    code_cols = {"5-qubit": "#1f77b4", "Steane-7": "#d62728", "Shor-9": "#2ca02c"}
    for code in codes:
        c1 = exact_c1_nearest_neighbor_xx(code)
        c2 = float(exact_failure_counts(code, "depolarizing")[2]) / 9.0
        summary["c1_coefficients"][code.short_name] = {"c1": c1, "c2": c2, "eta_crit": 1.0 / c1}
        vals = np.array([simulate_correlated_point(code, float(p), eta_fixed, rng, shots=45_000)[0] for p in p_grid])
        d_log_y = np.gradient(np.log10(vals), np.log10(p_grid))
        p_star = (c1 / c2) * eta_fixed
        th_slope = 1.0 + 1.0 / (1.0 + p_star / p_grid)
        ax2.plot(p_grid, d_log_y, "o", color=code_cols[code.short_name], ms=4.0, label=f"{code.short_name} MC ($c_1={c1}$)")
        ax2.plot(p_grid, th_slope, "-", color=code_cols[code.short_name], lw=1.4, alpha=0.85)
        print(f"[Correlated] {code.short_name:8s} | c1={c1}, c2={c2:6.3f}, eta_crit={1.0/c1:.4f}, p*(0.01)={p_star:.5f}")

    ax2.set_xscale("log"); ax2.set_ylim(0.92, 2.08)
    ax2.axhline(2.0, color="gray", ls="--", lw=0.9); ax2.axhline(1.0, color="gray", ls=":", lw=0.9)
    ax2.set_xlabel(r"Single-qubit error rate $p$"); ax2.set_ylabel(r"Effective exponent $\alpha_{\mathrm{eff}} = \mathrm{d}\ln p_L / \mathrm{d}\ln p$")
    ax2.set_title(r"(b) Exponent Transition at $\eta = 10^{-2}$", fontsize=10.5)
    ax2.grid(True, which="both", ls="--", lw=0.45, alpha=0.5); ax2.legend(fontsize=8.2)

    # 面板 (c): 盈亏平衡阈值随关联强度 eta 的线性压缩与坍缩
    eta_grid = np.linspace(0.0, 0.26, 14)
    for code in codes:
        bks = [find_correlated_breakeven(code, float(e), rng) for e in eta_grid]
        summary["threshold_collapse"][code.short_name] = {"eta": eta_grid.tolist(), "p_break": bks}
        ax3.plot(eta_grid, bks, "s-", color=code_cols[code.short_name], ms=4.0, lw=1.5, label=code.short_name)
    ax3.set_xlabel(r"Correlation ratio $\eta = p_{\mathrm{corr}} / p$")
    ax3.set_ylabel(r"Effective breakeven threshold $p_{\mathrm{break}}(\eta)$")
    ax3.set_title(r"(c) Breakeven Threshold Compression & Collapse", fontsize=10.5)
    ax3.grid(True, ls="--", lw=0.45, alpha=0.5); ax3.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_correlated_degradation.pdf")
    fig.savefig(fig_dir / "fig3_correlated_degradation.png", dpi=300)
    plt.close(fig)
    (data_dir / "p3_correlated_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Phase 3 关联噪声数据与配图已输出至 {fig_dir / 'fig3_correlated_degradation.png'}")


if __name__ == "__main__":
    run_phase3_correlated()
