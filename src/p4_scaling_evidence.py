r"""
Phase 4: 把 O(p^2) -> O(p) 主结论的论证分层并加强证据链。

逻辑地位（本脚本严格区分三层，不把任何一层冒充另一层）：
  1. 定理层：若权重-2 致命关联错误概率 p_corr = eta * p 且 c1 > 0，
     则 p_L = c1*eta*p + c2*p^2 + ...，指数退化是展开式的直接推论，
     仿真不能"证明"它，只能核对系数与有限 p 修正。
  2. 机制层：构造微观共同模控制噪声模型，其中 p_corr \propto p 不是
     注入的，而是从含两体项的误差哈密顿量涌现的（见下）。
  3. 定量层：系数 c1、交叉尺度 p*、有效指数 alpha 的标度塌缩、
     样本外预测与竞争标度假设（gamma=1 / 2 / 0）的模型比较。

微观模型（共同模分数控制误差）：
  每 shot 抽取公共分数控制误差 delta ~ N(0, s^2)（同一控制电子学/磁通
  噪声使各比特的分数幅度误差完全相关）。误差哈密顿量（作用时间已吸收）

      A(delta) = delta * [ (Theta/2) * sum_i X_i
                           + (beta/2) * sum_{<ij>} Z_i Z_j ],
      U(delta) = exp(-i A(delta)),

  其中 Theta = pi/2 为名义单比特门转角，beta = rho * Theta，
  rho = 0.15 为条件相位对分数控制误差的无量纲灵敏度（ZZ 相位误差
  phi = beta * delta，与过旋转角 epsilon = Theta * delta 同源）。
  定义 p := Theta^2 s^2 / 4（单比特过旋转的 Pauli 概率领头阶），
  则 s = 2 sqrt(p) / Theta。Pauli 展开中：
    * 单比特 X 分量振幅 ~ Theta*delta/2        -> 概率 ~ p；
    * 近邻 Z_i Z_j 分量振幅 ~ beta*delta/2     -> 概率 ~ rho^2 * p，
      即 p_corr = eta_eff * p，eta_eff = rho^2 = 0.0225 是涌现的，
      不是注入的权重-2 事件率；
    * X_i X_j 等分量振幅为 O(delta^2)         -> 概率 O(p^2)。
  关键物理点：两体哈密顿量项的振幅对噪声强度是一阶的，故其 Pauli
  概率与单比特错误同为噪声方差量级；这与"共享随机相位
  exp(-i theta (Z_i+Z_j)/2)"不同，后者的 Z_iZ_j 分量振幅为
  O(theta^2)、概率 O(p^2)，不产生退化（报告中明确区分）。

  计算方法：A 的本征分解一次完成；对每个 p 用 Gauss-Hermite 求积
  对 delta 精确平均 Pauli 分布 q_P = E_delta |c_P(delta)|^2
  （c_P 为 U 的 Pauli 系数，随机编译/Pauli twirl 口径），再与独立
  退极化背景 p 卷积（XOR 群上的 Walsh-Hadamard 变换精确完成），
  最后按 LUT 解码器的致命指示求和得 p_L。无蒙特卡洛误差；
  求积节点数收敛性在 validation 中报告。

竞争假设比较的"观测"来自上述微观模型的精确 p_L（合成二项观测，
shots 与种子全部落盘并注明），不是唯象模型自生成自拟合。
真实器件的 p_corr 标度仍须实验表征，本脚本不声称证明它。
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize, minimize_scalar

from stabilizer_codes import StabilizerCode, get_all_codes
from p2_iid_scaling import exact_failure_counts, exact_logical_error_rate
from p3_correlated_noise import (
    PAULI_XZ,
    exact_alpha_eff_eta,
    exact_c1,
    exact_logical_error_rate_correlated,
    joint_failure_counts,
)

THETA = np.pi / 2.0          # 名义单比特门转角
RHO = 0.15                   # ZZ 条件相位对分数控制误差的灵敏度比 beta/Theta
GH_NODES = 9                 # Gauss-Hermite 求积节点（收敛性见 validation）
SEED = 20261215


# ---------------------------------------------------------------------------
# Pauli 图案基础量：致命指示、权重、伴随式/逻辑类分组、FWHT
# ---------------------------------------------------------------------------

def pattern_arrays(code: StabilizerCode):
    """全部 4^n 个 Pauli 图案的 (ex, ez, 权重, 致命指示, 伴随式索引, 逻辑类)。

    图案编码与 p3 一致：pattern = ex_bits | (ez_bits << n)，bit i 对应比特 i。
    逻辑类为残余错误 (err_x, err_z) 编码 err_x*2+err_z（相对 LUT 恢复）。
    """
    n = code.n
    total = 1 << (2 * n)
    pat = np.arange(total, dtype=np.int64)
    ex = np.stack([(pat >> i) & 1 for i in range(n)], axis=1).astype(np.uint8)
    ez = np.stack([(pat >> (n + i)) & 1 for i in range(n)], axis=1).astype(np.uint8)
    err_x, err_z, fail = code.logical_error_flags(ex, ez)
    union = (pat & ((1 << n) - 1)) | (pat >> n)
    weight = np.zeros(total, dtype=np.int64)
    for b in range(n):
        weight += (union >> b) & 1
    syn_idx = code.syndrome_indices(ex, ez)
    logical_class = err_x.astype(np.int64) * 2 + err_z.astype(np.int64)
    return {
        "ex": ex, "ez": ez, "weight": weight, "fail": fail,
        "syn_idx": syn_idx, "logical_class": logical_class, "total": total,
    }


def fwht(a: np.ndarray) -> np.ndarray:
    """XOR 群上的 Walsh-Hadamard 变换（未归一化，自逆除以 N）。"""
    a = np.asarray(a, dtype=np.float64).copy()
    n_total = len(a)
    h = 1
    while h < n_total:
        a = a.reshape(-1, 2 * h)
        x = a[:, :h].copy()
        y = a[:, h:].copy()
        a[:, :h] = x + y
        a[:, h:] = x - y
        a = a.reshape(n_total)
        h *= 2
    return a


# ---------------------------------------------------------------------------
# 微观共同模控制噪声模型
# ---------------------------------------------------------------------------

# 单比特 Pauli 系数变换：行 r=2x+z，列 c=2*out+in，Tm[r,c]=conj(P_{out,in})/2
def _pauli_transform_matrix() -> np.ndarray:
    pm = np.zeros((2, 2, 2, 2), dtype=complex)  # [x, z, out, in]
    pm[0, 0] = [[1, 0], [0, 1]]
    pm[1, 0] = [[0, 1], [1, 0]]
    pm[0, 1] = [[1, 0], [0, -1]]
    pm[1, 1] = [[0, -1j], [1j, 0]]
    tm = np.zeros((4, 4), dtype=complex)
    for x in range(2):
        for z in range(2):
            for o in range(2):
                for i in range(2):
                    tm[2 * x + z, 2 * o + i] = np.conj(pm[x, z, o, i]) / 2.0
    return tm


_TM4 = _pauli_transform_matrix()


def pauli_coefficients(unitary: np.ndarray, n: int) -> np.ndarray:
    """U 的全部 Pauli 系数 c_P，索引为 pattern = ex_bits | (ez_bits << n)。

    比特 i 对应计算基索引的第 (n-1-i) 位（qubit 0 为最高位，与 kron 顺序一致）。
    """
    tensor = unitary.reshape([2] * (2 * n))
    perm: List[int] = []
    for i in range(n):
        perm += [i, n + i]
    tensor = np.transpose(tensor, perm).reshape([4] * n)
    for i in range(n):
        tensor = np.moveaxis(tensor, i, 0).reshape(4, -1)
        tensor = _TM4 @ tensor
        tensor = tensor.reshape([4] + [4] * (n - 1))
        tensor = np.moveaxis(tensor, 0, i)
    tensor = tensor.reshape([2, 2] * n)  # 轴 x0,z0,x1,z1,...
    order = [2 * i + 1 for i in range(n - 1, -1, -1)] + [2 * i for i in range(n - 1, -1, -1)]
    return np.transpose(tensor, order).reshape(-1)


class MicroscopicModel:
    """共同模分数控制误差模型：U(delta)=exp(-i delta A)，delta~N(0,s^2)。

    A = (Theta/2) sum_i X_i + (beta/2) sum_{<ij>} Z_i Z_j，beta = rho*Theta。
    p := Theta^2 s^2 / 4 为单比特过旋转 Pauli 概率（领头阶定义）。
    """

    def __init__(self, code: StabilizerCode, rho: float = RHO):
        self.code = code
        self.n = code.n
        self.rho = rho
        self.beta = rho * THETA
        self.patterns = pattern_arrays(code)
        self.fail_hat = fwht(self.patterns["fail"].astype(np.float64))
        # 构造 A（实对称）：qubit i 对应基索引 bit (n-1-i)
        dim = 1 << self.n
        idx = np.arange(dim)
        a_mat = np.zeros((dim, dim), dtype=np.float64)
        for i in range(self.n):
            bit = 1 << (self.n - 1 - i)
            a_mat[idx, idx ^ bit] += THETA / 2.0
        diag = np.zeros(dim, dtype=np.float64)
        for i in range(self.n - 1):
            b1, b2 = 1 << (self.n - 1 - i), 1 << (self.n - 2 - i)
            s1 = np.where(idx & b1, -1.0, 1.0)
            s2 = np.where(idx & b2, -1.0, 1.0)
            diag += (self.beta / 2.0) * s1 * s2
        a_mat[idx, idx] += diag
        self.eigvals, self.eigvecs = np.linalg.eigh(a_mat)

    def pauli_distribution(self, p: float, gh_nodes: int = GH_NODES) -> np.ndarray:
        """q_P = E_delta |c_P(delta)|^2，Gauss-Hermite 求积精确平均。"""
        s = 2.0 * np.sqrt(p) / THETA
        nodes, weights = np.polynomial.hermite_e.hermegauss(gh_nodes)
        q = np.zeros(self.patterns["total"], dtype=np.float64)
        vec = self.eigvecs
        for delta, w in zip(s * nodes, weights / np.sqrt(2.0 * np.pi)):
            unitary = (vec * np.cos(delta * self.eigvals)) @ vec.T \
                - 1j * ((vec * np.sin(delta * self.eigvals)) @ vec.T)
            coeffs = pauli_coefficients(unitary, self.n)
            q += w * np.abs(coeffs) ** 2
        return q

    def logical_error_rate(self, p: float, q: np.ndarray | None = None,
                           p_bg: float | None = None) -> float:
        """微观分布与独立退极化背景 p_bg（默认 =p）卷积后的逻辑错误率。

        背景退极化的 Walsh 特征值：每比特非平凡特征为 (1 - 4p_bg/3)，
        故卷积在变换域为逐点乘 (1-4p_bg/3)^{wt(chi)}。
        p_bg=0 给出纯相干共同模噪声的逻辑错误率（级数分解用）。
        """
        if q is None:
            q = self.pauli_distribution(p)
        if p_bg is None:
            p_bg = p
        lam = (1.0 - 4.0 * p_bg / 3.0) ** self.patterns["weight"]
        return float(np.sum(self.fail_hat * fwht(q) * lam) / self.patterns["total"])

    def diagnostics(self, p: float, q: np.ndarray) -> Dict[str, float]:
        """有效 p_corr（每边 ZZ 分量概率）、致命权重-2 概率、边际错误率。"""
        n = self.n
        zz_edge = float(np.mean([
            q[(1 << (n + i)) | (1 << (n + i + 1))] for i in range(n - 1)
        ]))
        fatal_w2 = float(np.sum(q[(self.patterns["weight"] == 2) & self.patterns["fail"]]))
        pat = np.arange(self.patterns["total"], dtype=np.int64)
        marginals = []
        for i in range(n):
            mask = (((pat >> i) & 1) | ((pat >> (n + i)) & 1)).astype(bool)
            marginals.append(float(np.sum(q[mask])))
        return {
            "p_corr_eff_per_edge_zz": zz_edge,
            "eta_eff": zz_edge / p,
            "fatal_weight2_prob": fatal_w2,
            "mean_marginal_pauli_error": float(np.mean(marginals)),
            "q_sum": float(np.sum(q)),
        }


# ---------------------------------------------------------------------------
# 唯象模型：标度塌缩（定量层证据一）
# ---------------------------------------------------------------------------

def collapse_analysis(codes: List[StabilizerCode]) -> Dict[str, object]:
    """alpha_eff 与归一化 p_L 对 x=p/p* 的塌缩质量（三码 x 三轴 x 四 eta）。

    两项展开预言 alpha(x) = (1+2x)/(1+x)，p_L/(c1*eta*p) = 1+x。
    精确曲线由联合计数求值，残差量化高阶项对塌缩的破坏程度。
    """
    etas = [0.003, 0.01, 0.03, 0.1]
    x_grid = np.geomspace(0.01, 100.0, 200)
    per_curve: Dict[str, object] = {}
    alpha_resid_all: List[np.ndarray] = []
    rel_resid_all: List[np.ndarray] = []
    for code in codes:
        counts2 = exact_failure_counts(code, "depolarizing")
        c2 = float(counts2[2] / 9.0)
        for axis in ("XX", "ZZ", "YY"):
            c1 = exact_c1(code, axis)
            if c1 == 0:
                continue
            joint = joint_failure_counts(code, axis)
            for eta in etas:
                p_star = c1 * eta / c2
                p_vals = x_grid * p_star
                keep = p_vals <= 0.02
                x_k, p_k = x_grid[keep], p_vals[keep]
                alpha = exact_alpha_eff_eta(joint, code.n, p_k, eta)
                alpha_theory = (1.0 + 2.0 * x_k) / (1.0 + x_k)
                p_l = exact_logical_error_rate_correlated(joint, code.n, p_k, eta * p_k)
                norm = p_l / (c1 * eta * p_k)
                mid = (x_k >= 0.03) & (x_k <= 30.0)
                key = f"{code.short_name}/{axis}/eta={eta:g}"
                per_curve[key] = {
                    "c1": c1, "c2": c2, "eta": eta, "p_star": float(p_star),
                    "alpha_rms_resid_mid": float(np.sqrt(np.mean((alpha[mid] - alpha_theory[mid]) ** 2))),
                    "alpha_max_abs_resid_mid": float(np.max(np.abs(alpha[mid] - alpha_theory[mid]))),
                    "norm_pl_rel_rms_resid_mid": float(np.sqrt(np.mean(((norm[mid] - (1.0 + x_k[mid])) / (1.0 + x_k[mid])) ** 2))),
                }
                alpha_resid_all.append(alpha[mid] - alpha_theory[mid])
                rel_resid_all.append((norm[mid] - (1.0 + x_k[mid])) / (1.0 + x_k[mid]))
    alpha_resid = np.concatenate(alpha_resid_all)
    rel_resid = np.concatenate(rel_resid_all)
    return {
        "etas": etas,
        "x_range_mid": [0.03, 30.0],
        "n_curves": len(per_curve),
        "alpha_rms_resid_all": float(np.sqrt(np.mean(alpha_resid ** 2))),
        "alpha_max_abs_resid_all": float(np.max(np.abs(alpha_resid))),
        "norm_pl_rel_rms_resid_all": float(np.sqrt(np.mean(rel_resid ** 2))),
        "per_curve": per_curve,
        "_plot": {"x_grid": x_grid},
    }


# ---------------------------------------------------------------------------
# 解码器敏感性：ML 陪集解码 vs LUT（稳健性）
# ---------------------------------------------------------------------------

def ml_decoder_analysis(codes: List[StabilizerCode]) -> Dict[str, object]:
    """ML（最大似然陪集）解码下 c2、c1(eta) 与 LUT 对照。

    c2_ML：p->0 时每伴随式由最低权重陪集胜出，A2_ML 为权重-2 错误中
    不在胜出陪集内的个数。c1_ML(eta)：p_corr=eta*p、p->0 时线性概率
    竞争——权重-1 背景错误（每图案 p/3）与 ZZ 边事件（每边 eta*p）
    在同一伴随式的不同陪集间比较，ML 取概率大者。
    """
    out: Dict[str, object] = {}
    eta_grid = [0.01, 0.0225, 0.05, 0.1, 0.2, 0.34, 0.5, 1.0]
    for code in codes:
        pat = pattern_arrays(code)
        n_syn = 1 << code.r
        group = pat["syn_idx"].astype(np.int64) * 4 + pat["logical_class"]
        # c2_ML
        a2_ml = 0
        for s in range(n_syn):
            in_syn = pat["syn_idx"] == s
            w_min = int(np.min(pat["weight"][in_syn]))
            counts_w2 = np.bincount(
                pat["logical_class"][in_syn & (pat["weight"] == 2)], minlength=4)
            if w_min < 2:
                win_classes = pat["logical_class"][in_syn & (pat["weight"] == w_min)]
                win = int(np.bincount(win_classes, minlength=4).argmax())
                a2_ml += int(np.sum(counts_w2) - counts_w2[win])
            else:
                a2_ml += int(np.sum(counts_w2) - np.max(counts_w2))
        counts2 = exact_failure_counts(code, "depolarizing")
        # c1_ML(eta)：ZZ 轴
        zz_patterns = [(1 << (code.n + i)) | (1 << (code.n + i + 1))
                       for i in range(code.n - 1)]
        c1_ml: Dict[str, float] = {}
        for eta in eta_grid:
            # 每 (伴随式, 陪集) 的线性概率系数（除以 p）
            lin = np.zeros(n_syn * 4, dtype=np.float64)
            w1 = pat["weight"] == 1
            np.add.at(lin, group[w1], 1.0 / 3.0)
            np.add.at(lin, group[zz_patterns], eta)
            lin = lin.reshape(n_syn, 4)
            fail_lin = float(np.sum(np.sum(lin, axis=1) - np.max(lin, axis=1)))
            c1_ml[f"eta={eta:g}"] = fail_lin / eta
        out[code.short_name] = {
            "c2_lut": float(counts2[2] / 9.0),
            "a2_ml": int(a2_ml),
            "c2_ml": float(a2_ml / 9.0),
            "c1_zz_lut": exact_c1(code, "ZZ"),
            "c1_zz_ml_over_eta": c1_ml,
        }
    return out


# ---------------------------------------------------------------------------
# 布局敏感性：全部哈密顿路径的 c1 分布（稳健性，精确 DP 计数）
# ---------------------------------------------------------------------------

def layout_analysis(codes: List[StabilizerCode]) -> Dict[str, object]:
    """比特在链上全部 n! 种排布下 c1 的精确分布（子集 DP 计数）。

    c1 只依赖相邻对集合，故先算致命对矩阵 fatal[i,j]，再 DP 数路径。
    """
    out: Dict[str, object] = {}
    for code in codes:
        n = code.n
        per_axis: Dict[str, object] = {}
        for axis in ("XX", "ZZ", "YY"):
            (ax, az), (bx, bz) = PAULI_XZ[axis[0]], PAULI_XZ[axis[1]]
            fatal_pair = np.zeros((n, n), dtype=int)
            for i, j in itertools.permutations(range(n), 2):
                ex = np.zeros(n, dtype=np.uint8)
                ez = np.zeros(n, dtype=np.uint8)
                ex[i], ez[i] = ax, az
                ex[j], ez[j] = bx, bz
                _, _, err = code.logical_error_flags(ex, ez)
                fatal_pair[i, j] = int(err)
            # dp[mask][last] = {c1: 路径数}
            dp: Dict[Tuple[int, int], Dict[int, int]] = {
                (1 << i, i): {0: 1} for i in range(n)
            }
            for mask in range(1 << n):
                for last in range(n):
                    cur = dp.get((mask, last))
                    if not cur:
                        continue
                    for nxt in range(n):
                        if mask & (1 << nxt):
                            continue
                        add = int(fatal_pair[last, nxt])
                        tgt = dp.setdefault((mask | (1 << nxt), nxt), {})
                        for c1v, cnt in cur.items():
                            tgt[c1v + add] = tgt.get(c1v + add, 0) + cnt
            dist: Dict[int, int] = {}
            full = (1 << n) - 1
            for last in range(n):
                for c1v, cnt in dp.get((full, last), {}).items():
                    dist[c1v] = dist.get(c1v, 0) + cnt
            total_paths = sum(dist.values())
            vals = np.array(sorted(dist.keys()), dtype=np.float64)
            probs = np.array([dist[int(v)] for v in vals], dtype=np.float64) / total_paths
            mean = float(np.sum(vals * probs))
            var = float(np.sum(probs * (vals - mean) ** 2))
            per_axis[axis] = {
                "c1_chain_order": exact_c1(code, axis),
                "c1_min": int(vals.min()), "c1_max": int(vals.max()),
                "c1_mean": mean, "c1_sd": float(np.sqrt(var)),
                "frac_layouts_c1_zero": float(dist.get(0, 0) / total_paths),
                "distribution": {str(int(v)): int(dist[int(v)]) for v in vals},
            }
        out[code.short_name] = per_axis
    return out


# ---------------------------------------------------------------------------
# 竞争假设模型比较（定量层证据二）：微观模型为观测来源
# ---------------------------------------------------------------------------

def _binomial_nll(params: np.ndarray, model: str, p_vals: np.ndarray,
                  failures: np.ndarray, shots: np.ndarray, c1: float) -> float:
    """p_L = c1*A*p^gamma + b*p^2 的二项负对数似然（略常数项）。

    b 为冗余二次系数（吸收微观模型共模相干对等增强，见级数分解），
    各竞争假设共享同一冗余参数结构，比较才公平。model: free/1/2/0。
    """
    if model == "free":
        log_a, gamma, log_b = params
    else:
        log_a, log_b = params
        gamma = float(model)
    a, b = np.exp(log_a), np.exp(log_b)
    p_l = c1 * a * p_vals ** gamma + b * p_vals ** 2
    p_l = np.clip(p_l, 1e-15, 1.0 - 1e-12)
    return float(-np.sum(failures * np.log(p_l) + (shots - failures) * np.log1p(-p_l)))


def model_comparison(code: StabilizerCode, p_obs: np.ndarray,
                     p_l_exact: np.ndarray, rng: np.random.Generator) -> Dict[str, object]:
    """以微观模型精确 p_L 生成合成二项观测，拟合竞争标度假设。

    每点 shots 按目标命中数 ~400 自适应（稀有事件采样预算，全部落盘）。
    gamma 的 95% CI 由剖面似然（Delta NLL = 1.92）给出。
    """
    c1 = exact_c1(code, "ZZ")
    target_hits = 400
    shots = np.ceil(target_hits / p_l_exact).astype(np.int64)
    shots = np.minimum(shots, 50_000_000)
    failures = rng.binomial(shots, p_l_exact)
    results: Dict[str, object] = {}
    for model in ("free", "1", "2", "0"):
        best = None
        for gamma0 in ([0.5, 1.0, 1.5] if model == "free" else [float(model)]):
            x0 = ([np.log(0.02), gamma0, np.log(30.0)] if model == "free"
                  else [np.log(0.02), np.log(30.0)])
            res = minimize(_binomial_nll, x0, args=(model, p_obs, failures, shots, c1),
                           method="Nelder-Mead",
                           options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 4000})
            if best is None or res.fun < best.fun:
                best = res
        k_par = 3 if model == "free" else 2
        if model == "free":
            log_a, gamma, log_b = best.x
        else:
            log_a, log_b = best.x
            gamma = float(model)
        results[model] = {
            "gamma": float(gamma), "A": float(np.exp(log_a)),
            "b_quad": float(np.exp(log_b)), "nll": float(best.fun),
            "aic": float(2 * best.fun + 2 * k_par),
            "bic": float(2 * best.fun + k_par * np.log(np.sum(shots))),
            "k_params": k_par,
        }
    # gamma 剖面似然 CI
    nll_min = results["free"]["nll"]  # type: ignore[index]

    def profile_nll(gamma: float) -> float:
        res = minimize(lambda x: _binomial_nll(
            np.array([x[0], gamma, x[1]]), "free", p_obs, failures, shots, c1),
            x0=np.array([np.log(results["free"]["A"]), np.log(results["free"]["b_quad"])]),  # type: ignore[index]
            method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8})
        return float(res.fun)

    gamma_hat = float(results["free"]["gamma"])  # type: ignore[index]
    ci = {}
    for side, bracket in (("lo", (gamma_hat - 1.0, gamma_hat)),
                          ("hi", (gamma_hat, gamma_hat + 1.0))):
        try:
            root = minimize_scalar(
                lambda g: abs(profile_nll(g) - nll_min - 1.9207),
                bounds=bracket, method="bounded", options={"xatol": 1e-4})
            ci[side] = float(root.x)
        except Exception:
            ci[side] = None
    return {
        "code": code.short_name, "c1_zz": c1,
        "observation_source": "microscopic common-mode model exact p_L, "
                              "synthetic binomial draws (seeded)",
        "p_obs": p_obs.tolist(), "p_l_exact": p_l_exact.tolist(),
        "shots": shots.tolist(), "failures": failures.tolist(),
        "fits": results,
        "gamma_hat": gamma_hat, "gamma_ci95_profile": ci,
        "delta_aic_gamma2_minus_free": float(results["2"]["aic"] - results["free"]["aic"]),  # type: ignore[index]
        "delta_aic_gamma0_minus_free": float(results["0"]["aic"] - results["free"]["aic"]),  # type: ignore[index]
        "delta_aic_gamma1_minus_free": float(results["1"]["aic"] - results["free"]["aic"]),  # type: ignore[index]
    }


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------

def _alpha_from_curve(p_vals: np.ndarray, p_l: np.ndarray) -> np.ndarray:
    """对数中心差分局部斜率（精确曲线，无 MC 误差，误差为差分截断）。"""
    return np.gradient(np.log(p_l), np.log(p_vals))


def _crossing_p(p_vals: np.ndarray, alpha: np.ndarray, level: float = 1.5) -> float | None:
    for i in range(len(p_vals) - 1):
        if (alpha[i] - level) * (alpha[i + 1] - level) < 0:
            frac = (level - alpha[i]) / (alpha[i + 1] - alpha[i])
            return float(np.exp(np.log(p_vals[i]) + frac * (np.log(p_vals[i + 1]) - np.log(p_vals[i]))))
    return None


def run_phase4() -> None:
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    codes = get_all_codes()
    root = Path(__file__).resolve().parent.parent
    data_dir, fig_dir = root / "results" / "data", root / "results" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, object] = {
        "metadata": {
            "purpose": "strengthen O(p^2)->O(p) argument: theorem / mechanism / "
                       "quantitative layers separated",
            "microscopic_model": "common-mode fractional control error "
                                 "delta~N(0,s^2), U=exp(-i delta[(Theta/2)sum X_i "
                                 "+ (beta/2)sum_<ij> Z_iZ_j]), Theta=pi/2, "
                                 "beta=rho*Theta, rho=0.15, p=Theta^2 s^2/4; "
                                 "Pauli-twirled distribution convolved with "
                                 "independent depolarizing background p",
            "eta_eff_predicted_rho_squared": RHO ** 2,
            "gh_nodes": GH_NODES, "seed": SEED,
        }
    }

    # --- 微观模型扫描 ---
    p_micro = np.geomspace(1e-5, 0.05, 25)
    micro: Dict[str, object] = {}
    micro_curves: Dict[str, Dict[str, np.ndarray]] = {}
    for code in codes:
        model = MicroscopicModel(code)
        p_l_vals, eta_vals, pcorr_vals, fatal2_vals, marg_vals = [], [], [], [], []
        for p in p_micro:
            q = model.pauli_distribution(float(p))
            diag = model.diagnostics(float(p), q)
            p_l_vals.append(model.logical_error_rate(float(p), q))
            eta_vals.append(diag["eta_eff"])
            pcorr_vals.append(diag["p_corr_eff_per_edge_zz"])
            fatal2_vals.append(diag["fatal_weight2_prob"])
            marg_vals.append(diag["mean_marginal_pauli_error"])
        p_l_arr = np.array(p_l_vals)
        alpha = _alpha_from_curve(p_micro, p_l_arr)
        c1_zz = exact_c1(code, "ZZ")
        counts2 = exact_failure_counts(code, "depolarizing")
        c2 = float(counts2[2] / 9.0)
        # p_corr 标度指数拟合（窗口敏感性）
        gamma_fits = {}
        for lo, hi in [(1e-5, 1e-3), (1e-5, 1e-2), (1e-4, 1e-2), (1e-3, 3e-2)]:
            mask = (p_micro >= lo) & (p_micro <= hi)
            gamma_fits[f"[{lo:g},{hi:g}]"] = float(np.polyfit(
                np.log(p_micro[mask]), np.log(np.array(pcorr_vals)[mask]), 1)[0])
        # alpha 窗口拟合斜率敏感性
        slope_fits = {}
        for lo, hi in [(1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 5e-2)]:
            mask = (p_micro >= lo) & (p_micro <= hi)
            slope_fits[f"[{lo:g},{hi:g}]"] = float(np.polyfit(
                np.log(p_micro[mask]), np.log(p_l_arr[mask]), 1)[0])
        micro[code.short_name] = {
            "c1_zz": c1_zz, "c2_depolarizing": c2,
            "p": p_micro.tolist(), "p_l": p_l_vals,
            "alpha_eff": alpha.tolist(),
            "eta_eff": eta_vals, "p_corr_eff": pcorr_vals,
            "fatal_weight2_prob": fatal2_vals,
            "mean_marginal_pauli_error": marg_vals,
            "gamma_pcorr_window_fits": gamma_fits,
            "loglog_slope_window_fits": slope_fits,
            "alpha_at_p_1e-4": float(np.interp(np.log(1e-4), np.log(p_micro), alpha)),
            "alpha_at_p_1e-2": float(np.interp(np.log(1e-2), np.log(p_micro), alpha)),
            "p_alpha_1p5_crossing": _crossing_p(p_micro, alpha),
            "p_star_two_term_predicted": float(c1_zz * RHO ** 2 / c2),
        }
        # 级数系数分解：p_L = a p + b p^2 + O(p^3)，小 p 精确拟合。
        # b 远大于退极化 c2 的原因是共同 delta 使单比特相干旋转彼此
        # 正相关（权重-2 Pauli 分量概率含 E[delta^4]=3(E[delta^2])^2
        # 增强）且与背景交叉；分解为纯相干 / 纯背景 / 交叉三部分，
        # 交叉尺度应由 a/b 而非 c1*eta/c2 预言。
        p_small = np.geomspace(1e-6, 3e-5, 7)
        pl_total_small, pl_coh_small = [], []
        for p_s in p_small:
            q_s = model.pauli_distribution(float(p_s))
            pl_total_small.append(model.logical_error_rate(float(p_s), q_s))
            pl_coh_small.append(model.logical_error_rate(float(p_s), q_s, p_bg=0.0))
        def _series_ab(p_arr: np.ndarray, pl_arr: List[float]) -> Tuple[float, float]:
            # pl/p = a + b p 线性拟合
            coef = np.polyfit(p_arr, np.array(pl_arr) / p_arr, 1)
            return float(coef[1]), float(coef[0])
        a_tot, b_tot = _series_ab(p_small, pl_total_small)
        a_coh, b_coh = _series_ab(p_small, pl_coh_small)
        micro[code.short_name]["series"] = {  # type: ignore[index]
            "a_total": a_tot, "b_total": b_tot,
            "a_coherent_only": a_coh, "b_coherent_only": b_coh,
            "b_background_only_c2": c2,
            "b_cross_term": float(b_tot - b_coh - c2),
            "a_predicted_c1_eta": float(c1_zz * RHO ** 2),
            "p_crossing_predicted_a_over_b": float(a_tot / b_tot),
            "fit_p_range": [float(p_small.min()), float(p_small.max())],
        }
        micro_curves[code.short_name] = {
            "p": p_micro, "p_l": p_l_arr, "alpha": alpha,
            "p_corr": np.array(pcorr_vals),
        }
        print(f"[micro] {code.short_name}: alpha(1e-4)="
              f"{micro[code.short_name]['alpha_at_p_1e-4']:.3f} "  # type: ignore[index]
              f"alpha(1e-2)={micro[code.short_name]['alpha_at_p_1e-2']:.3f} "  # type: ignore[index]
              f"eta_eff(1e-4)~{eta_vals[6]:.5f}")
    summary["microscopic"] = micro

    # --- rho 灵敏度：eta_eff 应正比于 rho^2（5 比特码全扫，Shor 抽查）---
    rho_scan: Dict[str, object] = {}
    for rho in (0.05, 0.15, 0.30):
        entry: Dict[str, object] = {}
        for code in (codes[0], codes[2]):
            model = MicroscopicModel(code, rho=rho)
            p_test = 1e-4
            q = model.pauli_distribution(p_test)
            entry[code.short_name] = {
                "eta_eff_at_1e-4": model.diagnostics(p_test, q)["eta_eff"],
                "rho_squared": rho ** 2,
            }
        rho_scan[f"rho={rho:g}"] = entry
    summary["rho_sensitivity"] = rho_scan

    # --- 唯象塌缩 ---
    collapse = collapse_analysis(codes)
    plot_x = collapse.pop("_plot")["x_grid"]  # type: ignore[attr-defined]
    summary["collapse"] = collapse
    print(f"[collapse] alpha RMS resid={collapse['alpha_rms_resid_all']:.4f} "
          f"max={collapse['alpha_max_abs_resid_all']:.4f}")

    # --- 样本外预测 ---
    # (i) 微观：用低 p 区 (p<=1e-3) 估 eta_eff 与二次系数 b，预测高 p 区
    oos: Dict[str, object] = {}
    for code in codes:
        curve = micro_curves[code.short_name]
        p_vals, p_l_arr = curve["p"], curve["p_l"]
        c1_zz = exact_c1(code, "ZZ")
        eta_est = float(np.mean(curve["p_corr"][p_vals <= 1e-3] / p_vals[p_vals <= 1e-3]))
        train = p_vals <= 1e-3
        # 拟合 p_L = a p + b p^2（a 固定为 c1*eta_est，只拟合 b）
        resid = p_l_arr[train] - c1_zz * eta_est * p_vals[train]
        b_fit = float(np.sum(resid * p_vals[train] ** 2) / np.sum(p_vals[train] ** 4))
        test = p_vals >= 5e-3
        pred_two_term = c1_zz * eta_est * p_vals[test] + b_fit * p_vals[test] ** 2
        joint_zz = joint_failure_counts(code, "ZZ")
        pred_phenom = exact_logical_error_rate_correlated(
            joint_zz, code.n, p_vals[test], eta_est * p_vals[test])
        oos[code.short_name] = {
            "eta_est_from_low_p": eta_est, "b_quad_fit_low_p": b_fit,
            "c2_depolarizing_nominal": float(exact_failure_counts(code)[2] / 9.0),
            "test_p": p_vals[test].tolist(),
            "p_l_exact_micro": p_l_arr[test].tolist(),
            "pred_two_term": pred_two_term.tolist(),
            "rel_err_two_term": ((pred_two_term - p_l_arr[test]) / p_l_arr[test]).tolist(),
            "pred_phenomenological_exact": np.asarray(pred_phenom).tolist(),
            "rel_err_phenomenological": (
                (np.asarray(pred_phenom) - p_l_arr[test]) / p_l_arr[test]).tolist(),
            "max_abs_rel_err_two_term": float(np.max(np.abs(
                (pred_two_term - p_l_arr[test]) / p_l_arr[test]))),
            "max_abs_rel_err_phenomenological": float(np.max(np.abs(
                (np.asarray(pred_phenom) - p_l_arr[test]) / p_l_arr[test]))),
            # 两项 Taylor 预测的适用域：p<=0.01 内误差与全域误差分开报告，
            # 大 p 处高阶饱和使两项近似系统性高估，不掩盖。
            "max_abs_rel_err_two_term_p_le_0p01": float(np.max(np.abs(
                ((pred_two_term - p_l_arr[test]) / p_l_arr[test])[p_vals[test] <= 0.01]))),
            "p_crossing_predicted_from_train": float(c1_zz * eta_est / b_fit),
        }
    # (ii) 唯象两项近似跨 eta 预测（解析系数，无拟合）
    phenom_oos: Dict[str, object] = {}
    for code in codes:
        c1 = exact_c1(code, "XX")
        c2 = float(exact_failure_counts(code)[2] / 9.0)
        joint = joint_failure_counts(code, "XX")
        entry = {}
        for eta in (0.1, 0.2):
            p_test = np.geomspace(1e-4, 0.05, 13)
            exact = exact_logical_error_rate_correlated(joint, code.n, p_test, eta * p_test)
            approx = c1 * eta * p_test + c2 * p_test ** 2
            entry[f"eta={eta:g}"] = {
                "max_abs_rel_err": float(np.max(np.abs((approx - exact) / exact))),
                "rel_err_at_p_star": float(np.interp(
                    np.log(c1 * eta / c2), np.log(p_test), (approx - exact) / exact)),
            }
        phenom_oos[code.short_name] = entry
    summary["out_of_sample"] = {"microscopic": oos, "phenomenological_two_term": phenom_oos}

    # --- 竞争假设模型比较（5 比特码为主，Steane 对照）---
    mc: Dict[str, object] = {}
    for code in (codes[0], codes[1]):
        curve = micro_curves[code.short_name]
        mask = (curve["p"] >= 3e-4) & (curve["p"] <= 0.01)
        mc[code.short_name] = model_comparison(
            code, curve["p"][mask], curve["p_l"][mask], rng)
        print(f"[model-cmp] {code.short_name}: gamma="
              f"{mc[code.short_name]['gamma_hat']:.3f} "  # type: ignore[index]
              f"CI={mc[code.short_name]['gamma_ci95_profile']} "  # type: ignore[index]
              f"dAIC(g2)={mc[code.short_name]['delta_aic_gamma2_minus_free']:.1f} "  # type: ignore[index]
              f"dAIC(g0)={mc[code.short_name]['delta_aic_gamma0_minus_free']:.1f}")  # type: ignore[index]
    summary["model_comparison"] = mc

    # --- 稳健性：ML 解码器 + 布局 ---
    summary["ml_decoder"] = ml_decoder_analysis(codes)
    summary["layout"] = layout_analysis(codes)

    # --- validation ---
    code5 = codes[0]
    model5 = MicroscopicModel(code5)
    q_test = model5.pauli_distribution(0.01)
    # 退极化单独作用与 Phase 2 精确多项式对照（q = delta_I）
    q_delta = np.zeros(model5.patterns["total"])
    q_delta[0] = 1.0
    depol_only = model5.logical_error_rate(0.01, q_delta)
    depol_exact = float(exact_logical_error_rate(
        0.01, exact_failure_counts(code5), "depolarizing"))
    # GH 节点收敛（Shor, p=0.03）
    model9 = MicroscopicModel(codes[2])
    gh_conv = {}
    for nn in (7, 9, 13):
        gh_conv[f"nodes={nn}"] = model9.logical_error_rate(
            0.03, model9.pauli_distribution(0.03, gh_nodes=nn))
    summary["validation"] = {
        "q_sum_at_p_0p01_5qubit": float(np.sum(q_test)),
        "depol_only_fwht_vs_exact_poly_rel_diff": abs(depol_only - depol_exact) / depol_exact,
        "gh_convergence_shor_p_0p03": gh_conv,
    }

    # --- 图 5：四面板 ---
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.6))
    colors = {"5-qubit": "#1f77b4", "Steane-7": "#d62728", "Shor-9": "#2ca02c"}
    ax = axes[0, 0]
    for code in codes:
        curve = micro_curves[code.short_name]
        ax.plot(curve["p"], curve["alpha"], "o-", ms=3,
                color=colors[code.short_name], label=code.short_name)
    ax.axhline(1.0, color="gray", ls=":")
    ax.axhline(2.0, color="gray", ls=":")
    ax.axhline(1.5, color="gray", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"$p$ (single-qubit over-rotation Pauli prob.)")
    ax.set_ylabel(r"$\alpha_{\mathrm{eff}}=d\ln p_L/d\ln p$")
    ax.set_title("(a) Microscopic model: exponent transition")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[0, 1]
    for code in codes:
        curve = micro_curves[code.short_name]
        ax.plot(curve["p"], curve["p_corr"], "o-", ms=3,
                color=colors[code.short_name], label=code.short_name)
    p_ref = np.geomspace(1e-5, 0.05, 10)
    ax.plot(p_ref, RHO ** 2 * p_ref, "k--", lw=1,
            label=r"$\rho^2 p$ ($\rho=0.15$)")
    ax.plot(p_ref, RHO ** 2 * p_ref ** 2 / 1e-3, "gray", ls=":", lw=1,
            label=r"$\propto p^2$ (ref.)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$p$")
    ax.set_ylabel(r"$p_{\mathrm{corr,eff}}$ per edge ($ZZ$ component)")
    ax.set_title(r"(b) Emergent $p_{\mathrm{corr}}\propto p$")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1, 0]
    x_theory = np.geomspace(0.01, 100, 200)
    ax.plot(x_theory, (1 + 2 * x_theory) / (1 + x_theory), "k-", lw=1.5,
            label=r"two-term $(1+2x)/(1+x)$")
    for code in codes:
        c1 = exact_c1(code, "XX")
        c2 = float(exact_failure_counts(code)[2] / 9.0)
        joint = joint_failure_counts(code, "XX")
        for eta, ls in [(0.003, ":"), (0.03, "--"), (0.1, "-.")]:
            p_star = c1 * eta / c2
            p_vals = plot_x * p_star
            keep = p_vals <= 0.02
            alpha = exact_alpha_eff_eta(joint, code.n, p_vals[keep], eta)
            ax.plot(plot_x[keep], alpha, ls, color=colors[code.short_name], lw=1)
    ax.set_xscale("log")
    ax.set_xlabel(r"$x=p/p^*$, $p^*=(c_1/c_2)\eta$")
    ax.set_ylabel(r"$\alpha_{\mathrm{eff}}$")
    ax.set_title("(c) Scaling collapse (3 codes x 3 etas, XX)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1, 1]
    mc5 = mc["5-qubit"]
    p_obs = np.array(mc5["p_obs"])  # type: ignore[arg-type]
    shots = np.array(mc5["shots"], dtype=float)  # type: ignore[arg-type]
    failures = np.array(mc5["failures"], dtype=float)  # type: ignore[arg-type]
    rate = failures / shots
    rate_err = np.sqrt(rate * (1 - rate) / shots)
    ax.errorbar(p_obs, rate, yerr=rate_err, fmt="o", ms=4, capsize=2,
                label="synthetic obs. (micro model)")
    c1_5 = exact_c1(code5, "ZZ")
    p_line = np.geomspace(p_obs.min(), p_obs.max(), 100)
    for model_key, style in [("free", "-"), ("1", "--"), ("2", ":"), ("0", "-.")]:
        fit = mc5["fits"][model_key]  # type: ignore[index]
        y = c1_5 * fit["A"] * p_line ** fit["gamma"] + fit["b_quad"] * p_line ** 2
        label = (f"gamma={fit['gamma']:.2f} (free)" if model_key == "free"
                 else f"gamma={model_key}")
        ax.plot(p_line, y, style, lw=1.2, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$p$")
    ax.set_ylabel(r"$p_L$")
    ax.set_title("(d) Competing scaling hypotheses (5-qubit)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig5_scaling_evidence.{ext}", dpi=300)
    plt.close(fig)

    summary["runtime_seconds"] = time.time() - t_start
    with open(data_dir / "p4_scaling_evidence.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"[done] {summary['runtime_seconds']:.1f}s -> "
          f"results/data/p4_scaling_evidence.json, fig5_scaling_evidence.png/pdf")


if __name__ == "__main__":
    run_phase4()
