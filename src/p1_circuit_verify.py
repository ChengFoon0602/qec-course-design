"""
Phase 1 确定性验证与全态矢错误离散化实验

物理目标：
    1. 验证 [[5,1,3]]、[[7,1,3]] Steane、[[9,1,3]] Shor 三种稳定子码的代数完备性
       （生成元两两对易、线性独立、逻辑算符对易/反对易、LUT 满覆盖自洽）。
    2. 穷举全部单比特 Pauli 错误（3n 种），验证辛空间查表解码 100% 恢复，
       并显式检验 Shor 码的简并恢复现象（残余错误属于稳定子群 S 时逻辑无错）。
    3. 在完整 2^n 维 Hilbert 空间（n=5: 32 维, n=7: 128 维, n=9: 512 维）中：
       - 精确投影构造编码逻辑基态 |0_L>, |1_L>；
       - 对随机逻辑叠加态施加任意连续单比特旋转误差 U(theta, n_hat)；
       - 执行严格量子伴随式投影测量与查表恢复，以机器精度实证“错误离散化定理”；
       - 补充双比特权重-2 不可纠错误对照，明确 d=3 单纠错码的物理边界。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from stabilizer_codes import StabilizerCode, get_all_codes, xz_to_pauli_str


# ---------------------------------------------------------------------------
# 全态矢（2^n 维）无矩阵化精确量子操作原语
# ---------------------------------------------------------------------------

def _popcount_array(arr: np.ndarray) -> np.ndarray:
    """对整型一维数组向量化计算二进制 1 的个数（兼容低版本 NumPy）。"""
    x = arr.astype(np.uint32, copy=True)
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    return (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24


def apply_pauli(psi: np.ndarray, x_vec: np.ndarray, z_vec: np.ndarray) -> np.ndarray:
    """
    将 n 比特 Pauli 算符 P = (i)^{n_Y} X^{x_vec} Z^{z_vec} 精确作用于态矢 psi。
    时间复杂度 O(2^n)，无需构造稠密 2^n x 2^n 矩阵。
    """
    n = len(x_vec)
    dim = 1 << n
    bit_shifts = np.arange(n - 1, -1, -1, dtype=np.int32)
    x_mask = int(np.sum(x_vec.astype(np.int32) << bit_shifts))
    z_mask = int(np.sum(z_vec.astype(np.int32) << bit_shifts))
    n_y = int(np.sum((x_vec & z_vec) == 1))

    j = np.arange(dim, dtype=np.int32)
    k = j ^ x_mask  # |k> 经 X 映射到 |j>
    z_parity = _popcount_array(k & z_mask) & 1
    phases = np.where(z_parity == 0, 1.0, -1.0)
    global_phase = (1j) ** (n_y % 4)
    return (global_phase * phases * psi[k]).astype(np.complex128)


def apply_single_qubit_unitary(psi: np.ndarray, q: int, U: np.ndarray, n: int) -> np.ndarray:
    """将 2x2 单比特矩阵 U 精确作用于 n 比特态矢 psi 的第 q 个比特（0-indexed）。"""
    tensor = psi.reshape((2,) * n)
    out = np.tensordot(U, tensor, axes=([1], [q]))
    out = np.moveaxis(out, 0, q)
    return out.reshape(1 << n)


def random_single_qubit_rotation(rng: np.random.Generator) -> Tuple[np.ndarray, float, np.ndarray]:
    """生成随机轴 n_hat 与随机角度 theta in (0.2, pi-0.2) 的连续单比特旋转门 U = exp(-i theta/2 n.sigma)。"""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    theta = float(rng.uniform(0.25, np.pi - 0.25))
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    nx, ny, nz = axis
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    U = c * I2 - 1j * s * (nx * X + ny * Y + nz * Z)
    return U, theta, axis


def build_logical_basis(code: StabilizerCode, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    通过稳定子与 L_Z 的 +1 投影算符构造精确逻辑基态 |0_L>, |1_L> = L_X |0_L>，
    并严格校验本征值与正交归一性。
    """
    dim = 1 << code.n
    # 使用固定种子随机初始矢量投影，避免恰好与码空间正交
    for _ in range(10):
        vec = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        # 逐一投影到各稳定子生成元的 +1 本征子空间
        for j in range(code.r):
            vec = 0.5 * (vec + apply_pauli(vec, code.Hx[j], code.Hz[j]))
        # 投影到 L_Z = +1 子空间得到 |0_L>
        vec = 0.5 * (vec + apply_pauli(vec, code.Lz_x, code.Lz_z))
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            ket0 = vec / norm
            # 固定最大分量相位为正实数，便于复现
            idx_max = int(np.argmax(np.abs(ket0)))
            ket0 *= np.exp(-1j * np.angle(ket0[idx_max]))
            ket1 = apply_pauli(ket0, code.Lx_x, code.Lx_z)
            # 严格校验编码基态满足全部稳定子与逻辑算符关系
            for j in range(code.r):
                assert np.allclose(apply_pauli(ket0, code.Hx[j], code.Hz[j]), ket0, atol=1e-12)
                assert np.allclose(apply_pauli(ket1, code.Hx[j], code.Hz[j]), ket1, atol=1e-12)
            assert np.allclose(apply_pauli(ket0, code.Lz_x, code.Lz_z), ket0, atol=1e-12)
            assert np.allclose(apply_pauli(ket1, code.Lz_x, code.Lz_z), -ket1, atol=1e-12)
            assert np.isclose(np.vdot(ket0, ket1), 0.0, atol=1e-12)
            return ket0, ket1
    raise RuntimeError(f"未能成功投影构造 {code.name} 的逻辑基态。")


def syndrome_project_and_recover(
    code: StabilizerCode, psi_err: np.ndarray, psi_ideal: np.ndarray, prob_tol: float = 1e-14
) -> Dict[str, float]:
    """
    对错误态 psi_err 执行完整稳定子伴随式投影测量（二叉树剪枝，只保留非零概率分支），
    在每个分支施加 LUT 恢复算符 R_s，返回分支数、总概率、最小分支保真度与平均恢复保真度。
    """
    branches: List[Tuple[int, np.ndarray]] = [(0, psi_err)]
    for j in range(code.r):
        next_branches: List[Tuple[int, np.ndarray]] = []
        gx, gz = code.Hx[j], code.Hz[j]
        for syn_prefix, state in branches:
            g_state = apply_pauli(state, gx, gz)
            plus_state = 0.5 * (state + g_state)   # 本征值 +1 => s_j = 0
            minus_state = 0.5 * (state - g_state)  # 本征值 -1 => s_j = 1
            if np.vdot(plus_state, plus_state).real > prob_tol:
                next_branches.append(((syn_prefix << 1) | 0, plus_state))
            if np.vdot(minus_state, minus_state).real > prob_tol:
                next_branches.append(((syn_prefix << 1) | 1, minus_state))
        branches = next_branches

    total_prob = 0.0
    avg_fidelity = 0.0
    min_fidelity = 1.0
    for syn_idx, proj_state in branches:
        prob = float(np.vdot(proj_state, proj_state).real)
        norm_state = proj_state / np.sqrt(prob)
        rx, rz = code.lut_x[syn_idx], code.lut_z[syn_idx]
        recovered = apply_pauli(norm_state, rx, rz)
        fid = float(np.abs(np.vdot(psi_ideal, recovered)) ** 2)
        total_prob += prob
        avg_fidelity += prob * fid
        min_fidelity = min(min_fidelity, fid)

    return {
        "nonzero_branches": len(branches),
        "total_prob": total_prob,
        "min_branch_fidelity": min_fidelity,
        "avg_fidelity": avg_fidelity,
    }


# ---------------------------------------------------------------------------
# Phase 1 三项核心验证流程
# ---------------------------------------------------------------------------

def run_phase1_verification() -> Dict[str, dict]:
    rng = np.random.default_rng(20261212)
    summary: Dict[str, dict] = {}

    print("=" * 76)
    print("Phase 1 确定性验证：稳定子代数、单比特 Pauli 穷举与全态矢错误离散化")
    print("=" * 76)

    for code in get_all_codes():
        print(f"\n>>> [{code.name}] (n={code.n}, k={code.k}, d={code.d}, r={code.r}, Hilbert dim={1<<code.n})")

        # 1. 代数自检
        alg = code.verify_algebra()
        alg_ok = all(alg.values())
        print(f"  [1] 代数与 LUT 自检: {'PASS' if alg_ok else 'FAIL'}")
        if not alg_ok:
            raise AssertionError(f"{code.name} 代数校验失败: {alg}")

        # 2. 穷举全部 1 + 3n 种权重 <= 1 的 Pauli 错误
        total_w1 = 1 + 3 * code.n
        failures_w1 = 0
        # 权重 0
        _, _, err_any = code.logical_error_flags(
            np.zeros(code.n, dtype=np.uint8), np.zeros(code.n, dtype=np.uint8)
        )
        failures_w1 += int(err_any)
        # 权重 1
        degenerate_examples = []
        for q in range(code.n):
            for ex_bit, ez_bit in ((1, 0), (0, 1), (1, 1)):
                ex = np.zeros(code.n, dtype=np.uint8)
                ez = np.zeros(code.n, dtype=np.uint8)
                ex[q], ez[q] = ex_bit, ez_bit
                rx, rz = code.decode(ex, ez)
                _, _, err_any = code.logical_error_flags(ex, ez)
                failures_w1 += int(err_any)
                dx, dz = ex ^ rx, ez ^ rz
                if (not err_any) and (np.any(dx) or np.any(dz)):
                    degenerate_examples.append(
                        f"E={xz_to_pauli_str(ex, ez)}, R={xz_to_pauli_str(rx, rz)}, residual={xz_to_pauli_str(dx, dz)} in S"
                    )

        print(f"  [2] 权重<=1 Pauli 穷举 ({total_w1}/{total_w1}): 失败数 = {failures_w1} -> {'PASS' if failures_w1 == 0 else 'FAIL'}")
        assert failures_w1 == 0
        if degenerate_examples:
            print(f"      检测到简并恢复实例 ({len(degenerate_examples)} 例)，示例: {degenerate_examples[0]}")

        # 3. 全态矢错误离散化测试：随机逻辑态 + 遍历每个物理比特施加任意连续单比特旋转误差
        ket0, ket1 = build_logical_basis(code, rng)
        alpha = rng.normal() + 1j * rng.normal()
        beta = rng.normal() + 1j * rng.normal()
        norm_ab = np.sqrt(abs(alpha) ** 2 + abs(beta) ** 2)
        alpha, beta = alpha / norm_ab, beta / norm_ab
        psi_ideal = alpha * ket0 + beta * ket1

        worst_min_fid = 1.0
        worst_prob_err = 0.0
        max_branches = 0
        for q in range(code.n):
            U_rot, theta, axis = random_single_qubit_rotation(rng)
            psi_err = apply_single_qubit_unitary(psi_ideal, q, U_rot, code.n)
            res = syndrome_project_and_recover(code, psi_err, psi_ideal)
            worst_min_fid = min(worst_min_fid, res["min_branch_fidelity"])
            worst_prob_err = max(worst_prob_err, abs(res["total_prob"] - 1.0))
            max_branches = max(max_branches, res["nonzero_branches"])

        disc_ok = (worst_min_fid > 1.0 - 1e-12) and (worst_prob_err < 1e-12)
        print(
            f"  [3] 全态矢连续旋转误差离散化 ({code.n} 比特遍历): "
            f"min F = {worst_min_fid:.15f}, max|sum(p)-1| = {worst_prob_err:.2e}, "
            f"最多非零分支 = {max_branches} -> {'PASS' if disc_ok else 'FAIL'}"
        )
        assert disc_ok

        # 4. 边界对照：权重 2 相邻双比特错误 X_0 X_1 或 Z_0 Z_1 展示 d=3 不可纠边界
        # 选一个能触发逻辑错误的权重-2 相邻错误（如 5/7 码选 X_0 X_1；Shor 码块内 X_0 X_1 触发块内反判，Z_0 Z_3 触发块间反判）
        ex2 = np.zeros(code.n, dtype=np.uint8)
        ez2 = np.zeros(code.n, dtype=np.uint8)
        ex2[0] = 1
        ex2[1] = 1
        psi_w2 = apply_pauli(psi_ideal, ex2, ez2)
        res_w2 = syndrome_project_and_recover(code, psi_w2, psi_ideal)
        print(
            f"  [4] d=3 边界对照 (注入双比特错误 X_0 X_1): "
            f"恢复平均保真度 F = {res_w2['avg_fidelity']:.6f}（不可纠逻辑翻转）"
        )

        summary[code.short_name] = {
            "name": code.name,
            "n": code.n,
            "k": code.k,
            "d": code.d,
            "r": code.r,
            "algebra_checks": alg,
            "weight_le_1_total": total_w1,
            "weight_le_1_failures": failures_w1,
            "degenerate_recovery_count": len(degenerate_examples),
            "continuous_rotation_min_fidelity": worst_min_fid,
            "continuous_rotation_max_prob_error": worst_prob_err,
            "continuous_rotation_max_branches": max_branches,
            "weight2_X0X1_avg_fidelity": res_w2["avg_fidelity"],
        }

    # 保存验证摘要 JSON
    out_dir = Path(__file__).resolve().parent.parent / "results" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "p1_verification_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 76)
    print(f"Phase 1 全部验证通过！结果已保存至: {out_path}")
    print("=" * 76)
    return summary


if __name__ == "__main__":
    run_phase1_verification()
