"""
Phase 3：二维平面表面码 [[2d^2-2d+1, 1, d]] 的 MWPM 阈值、误差抑制因子
Lambda 与局域关联暴发（burst）仿真。

模型口径（重要，结论只在此口径下成立）：
- 单扇区 code-capacity 模型：只模拟 X 错误、由 Z 稳定子给出的理想伴随式；
  不含测量错误、电路级错误或 Y/Z 扇区耦合。
- 平面码参数为 [[2d^2-2d+1, 1, d]]（d 为奇数）；逻辑判定取左边界奇偶性。
- 解码器为精确最小权重完美匹配（MWPM）：小团簇用分支定界，大团簇用
  NetworkX Blossom；团簇分解与等号/tie-breaking 规则见
  PlanarSurfaceCode._solve_component_flip 的注释。

实验设计（避免循环论证）：
- 阈值不是预先写死的常数：对 d=3,5,7 在阈值附近加密扫描后做有限尺寸
  标度拟合 p_L = a0 + a1*x + a2*x^2, x = (p-p_th)*d^(1/nu)，报告拟合
  p_th、nu、bootstrap 置信区间与拟合优度；10.31% 仅作图上文献参考线。
- Burst 主模型是固定物理尺度的局域圆盘：随机中心、半径 r=1.0/1.5
  （晶格间距单位，不随 d 放大），盘内每比特以 q=0.5 独立翻转，事件率
  p_burst=0.004。旧的“整行翻转”只保留为 logical_row 对照模式：整行水平
  比特恰是一个逻辑 X 算符（伴随式为零、左边界奇偶性翻转），其逻辑错误率
  恒满足恒等式 p_L = p_L^clean + p_burst*(1-2*p_L^clean)，因此它只能作
  恒等式对照，不能作为“关联错误地板”的证据，图中也不画硬编码地板线。
- 四种模式（clean / disk_r1_0 / disk_r1_5 / logical_row）共用同一批背景
  误差样本与同一批 burst 事件指示（共同随机数、配对比较）；两种半径还
  共用同一中心与同一组逐比特翻转均匀随机数，故 r=1.0 的翻转掩码是
  r=1.5 的子集。无事件的样本在四种模式下逐样本相同，代码只对事件样本
  重新解码，这是精确的计算捷径而非近似。
- 阈值扫描与阈值下 clean/Lambda 实验使用独立的随机流与不同 shots，
  不合并、不共用样本；工作点 p=3.5% 不在扫描网格内，两处数字不可直接
  当作同一点的重复测量。
"""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy
from scipy.optimize import least_squares

from stabilizer_codes import gf2_rank

# ----------------------------- 实验参数（固定并写入 JSON 元数据） -----------------------------
SEED_THRESHOLD = 20261215
SEED_BOOTSTRAP = 20261216
SEED_BURST = 20261217

THRESHOLD_DISTANCES = [3, 5, 7]
P_GRID = [0.06, 0.07, 0.08, 0.09, 0.095, 0.10, 0.105, 0.11, 0.12, 0.13]
SHOTS_THRESHOLD = 12_000
BOOTSTRAP_RESAMPLES = 500
LITERATURE_P_TH = 0.1031  # 仅作图上文献参考线，不参与任何拟合/判定

BURST_DISTANCES = [3, 5, 7, 9]
P_OPERATING = 0.035
P_BURST = 0.004  # burst 事件率（不是逻辑错误地板）
SHOTS_BURST = 120_000  # 使 d=9 clean 期望命中数约 110（>=~80）
DISK_RADII = {"disk_r1_0": 1.0, "disk_r1_5": 1.5}
DISK_Q = 0.5
MODE_ORDER = ["clean", "disk_r1_0", "disk_r1_5", "logical_row"]
MODE_LABELS = {
    "clean": "Clean (i.i.d. only)",
    "disk_r1_0": "Disk burst $r=1.0$",
    "disk_r1_5": "Disk burst $r=1.5$",
    "logical_row": "Logical-row injection (identity control)",
}

Z95 = 1.959963984540054


def wilson_ci(failures: int, shots: int) -> Tuple[float, float]:
    """二项比例的 Wilson 95% 置信区间。"""
    if shots <= 0:
        raise ValueError("shots must be positive")
    phat = failures / shots
    denom = 1.0 + Z95 * Z95 / shots
    centre = (phat + Z95 * Z95 / (2.0 * shots)) / denom
    half = (
        Z95
        * math.sqrt(phat * (1.0 - phat) / shots + Z95 * Z95 / (4.0 * shots * shots))
        / denom
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def point_stats(failures: int, shots: int) -> dict:
    lo, hi = wilson_ci(int(failures), int(shots))
    return {
        "failures": int(failures),
        "shots": int(shots),
        "p_L": float(failures / shots),
        "wilson95_ci": [float(lo), float(hi)],
    }


def lambda_ci(f_small_d: int, n_small_d: int, f_large_d: int, n_large_d: int) -> dict:
    """Lambda = p_L(d)/p_L(d+2) 及其对数比 delta 法 95% CI。

    不同 d 的样本相互独立。Var(log Lambda) 近似为
    (1-p1)/(N1 p1) + (1-p2)/(N2 p2) = 1/f1 - 1/N1 + 1/f2 - 1/N2。
    """
    if f_small_d <= 0 or f_large_d <= 0:
        raise ValueError("Lambda CI requires positive failure counts")
    lam = (f_small_d / n_small_d) / (f_large_d / n_large_d)
    var_log = (
        1.0 / f_small_d - 1.0 / n_small_d + 1.0 / f_large_d - 1.0 / n_large_d
    )
    se_log = math.sqrt(max(var_log, 0.0))
    return {
        "value": float(lam),
        "se_log": float(se_log),
        "ci95": [
            float(math.exp(math.log(lam) - Z95 * se_log)),
            float(math.exp(math.log(lam) + Z95 * se_log)),
        ],
        "method": "log-ratio delta method, independent samples across d",
    }


class PlanarSurfaceCode:
    """距离为奇数 d 的平面表面码 [[2d^2-2d+1, 1, d]] 及精确 MWPM 解码器。

    比特坐标（供局域 disk burst 使用，单位为晶格间距，坐标为 (y, x)）：
    水平比特 (row, col)，row/col in 0..d-1；垂直比特 (r+0.5, c+0.5)，
    r/c in 0..d-2。
    """

    def __init__(self, d: int) -> None:
        assert d >= 3 and d % 2 == 1, "码距 d 必须为 >=3 的奇数"
        self.d = d
        self.n_h = d * d
        self.n_v = (d - 1) * (d - 1)
        self.n = self.n_h + self.n_v
        self.m_z = d * (d - 1)
        self.m_x = (d - 1) * d

        # 比特坐标：水平比特在整数格点，垂直比特在面元中心。
        coords = [(float(r), float(c)) for r in range(d) for c in range(d)]
        coords += [
            (r + 0.5, c + 0.5) for r in range(d - 1) for c in range(d - 1)
        ]
        self.qubit_coords = np.array(coords, dtype=np.float64)

        # Z-稳定子面元 (r in 0..d-1, c in 0..d-2) 检测 X 错误
        self.Hz = np.zeros((self.m_z, self.n), dtype=np.uint8)
        self.plaq_rc = np.zeros((self.m_z, 2), dtype=np.int32)
        for r in range(d):
            for c in range(d - 1):
                p_idx = r * (d - 1) + c
                self.plaq_rc[p_idx] = (r, c)
                self.Hz[p_idx, r * d + c] = 1
                self.Hz[p_idx, r * d + (c + 1)] = 1
                if r > 0:
                    self.Hz[p_idx, self.n_h + (r - 1) * (d - 1) + c] = 1
                if r < d - 1:
                    self.Hz[p_idx, self.n_h + r * (d - 1) + c] = 1

        # X-稳定子顶点 (r in 0..d-2, c in 0..d-1) 用于代数自检
        self.Hx = np.zeros((self.m_x, self.n), dtype=np.uint8)
        for r in range(d - 1):
            for c in range(d):
                v_idx = r * d + c
                self.Hx[v_idx, r * d + c] = 1
                self.Hx[v_idx, (r + 1) * d + c] = 1
                if c > 0:
                    self.Hx[v_idx, self.n_h + r * (d - 1) + (c - 1)] = 1
                if c < d - 1:
                    self.Hx[v_idx, self.n_h + r * (d - 1) + c] = 1

        # 面元间曼哈顿距离、最近粗糙边界距离及是否归属左边界。
        # b_is_left 的等距情形（d_left == d_right）固定判为右边界（0）：
        # 这是又一处简并约定，必须固定并声明，否则等权解的左奇偶性不唯一。
        dr = np.abs(self.plaq_rc[:, None, 0] - self.plaq_rc[None, :, 0])
        dc = np.abs(self.plaq_rc[:, None, 1] - self.plaq_rc[None, :, 1])
        self.dist_mat = (dr + dc).astype(np.int32)
        d_left = self.plaq_rc[:, 1] + 1
        d_right = (d - 1) - self.plaq_rc[:, 1]
        self.b_cost = np.minimum(d_left, d_right).astype(np.int32)
        self.b_is_left = (d_left < d_right).astype(np.int32)
        self.left_boundary_qubits = np.arange(0, self.n_h, d, dtype=np.int32)

        # 团簇分解邻接表：D[u,v] <= B[u]+B[v] 时连边（等号保留配对边，
        # 与 m=2 的判定规则一致；见 _solve_component_flip 注释）。
        self._cluster_neighbors: Tuple[Tuple[int, ...], ...] = tuple(
            tuple(
                v
                for v in range(self.m_z)
                if v != u
                and self.dist_mat[u, v] <= self.b_cost[u] + self.b_cost[v]
            )
            for u in range(self.m_z)
        )
        # 团簇解码缓存：键为排序后的缺陷节点元组。tie-breaking 完全确定后，
        # 缓存不改变语义，只避免重复求解相同团簇。
        self._component_cache: Dict[Tuple[int, ...], int] = {}

    def verify_css_algebra(self) -> bool:
        comm = (self.Hx.astype(np.int32) @ self.Hz.astype(np.int32).T) & 1
        rank_ok = (gf2_rank(self.Hz) + gf2_rank(self.Hx)) == (self.n - 1)
        return bool(np.all(comm == 0) and rank_ok)

    def _solve_component_flip(self, comp_nodes: Sequence[int]) -> int:
        """对单个缺陷团簇精确求解 MWPM，返回其左边界奇偶性贡献。

        Tie-breaking 规则（固定并声明；等权简并下逻辑判定依赖此规则，
        “权重最优”不等于“判定唯一”，故必须把规则写死）：
        1. 一级目标：总权重最小（MWPM 本义）。
        2. 二级目标：在等权解中内部配对数最多，即 D == B_u+B_v 时优先
           内部配对而非双双连边界。团簇邻接、m=2 判定、分支定界的
           short_edges/neigh、Blossom 边集统一使用 <= 保留等号配对边；
           分支定界/Blossom 用缩放权重 (m+1)*W - (#内部配对) 实现该
           字典序目标（配对数 <= m/2 < m+1，不改变一级最优性）。
        3. 三级目标：仍等权等配对数时，分支定界保留确定性遍历先到的
           最优叶（节点先按编号排序、再按 B 降序 stable argsort；邻居
           按 (D, 节点编号) 排序；配对分支先于边界分支；剪枝用 >=，
           只在严格更优时替换）。Blossom 分支（m>12）三级 tie 由固定
           的节点/边插入顺序与 NetworkX 实现决定，依赖版本已写入 JSON
           元数据；一级/二级目标与分支定界一致。
        另：缺陷到左右边界等距时 b_is_left 固定为 0（判右边界）。
        """
        comp = tuple(sorted(int(v) for v in comp_nodes))
        cached = self._component_cache.get(comp)
        if cached is not None:
            return cached

        m = len(comp)
        if m == 1:
            flip = int(self.b_is_left[comp[0]])
            self._component_cache[comp] = flip
            return flip
        if m == 2:
            u, v = comp
            # 等号保留配对：D <= B_u+B_v 时内部配对，左奇偶性贡献为 0。
            if self.dist_mat[u, v] <= self.b_cost[u] + self.b_cost[v]:
                flip = 0
            else:
                flip = int(self.b_is_left[u] ^ self.b_is_left[v])
            self._component_cache[comp] = flip
            return flip

        # comp 已按节点编号升序；stable argsort 使 B 相同者保持编号顺序。
        order_idx = np.argsort(-self.b_cost[list(comp)], kind="stable")
        order = [comp[int(i)] for i in order_idx]
        D = self.dist_mat[np.ix_(order, order)].tolist()
        B = self.b_cost[order].tolist()
        BL = self.b_is_left[order].tolist()
        scale = m + 1  # 缩放因子：实现“最小权重、其次最多内部配对”

        if m > 12:
            # Blossom：节点 0..2m-1 按序插入；边按 i 升序、j 升序插入
            # （先边界边 (i, m+i)，再哑节点边 (m+i, m+j)，再内部边 (i, j)）。
            # 内部边权重 scale*D-1、边界边 scale*B、哑边 0，字典序目标同上。
            graph = nx.Graph()
            graph.add_nodes_from(range(2 * m))
            for i in range(m):
                graph.add_edge(i, m + i, weight=scale * B[i])
                for j in range(i + 1, m):
                    graph.add_edge(m + i, m + j, weight=0)
                    if D[i][j] <= B[i] + B[j]:
                        graph.add_edge(i, j, weight=scale * D[i][j] - 1)
            matching = sorted(
                nx.algorithms.matching.min_weight_matching(graph, weight="weight")
            )
            flip = 0
            for u, v in matching:
                lo, hi = (u, v) if u < v else (v, u)
                if lo < m and hi >= m:
                    flip ^= BL[lo]
            self._component_cache[comp] = int(flip)
            return int(flip)

        # 分支定界。目标分数取整数 score2 = 2*scale*W - 2*(#内部配对)，
        # 字典序等价于 (W, -#配对)。贪心只提供上界（best 初始化为
        # greedy_score2+1），不预先决定等权时的 flip：DFS 按固定顺序
        # 遍历、剪枝用 >=、仅严格更优时替换，故保留遍历先到的最优叶。
        short_edges = sorted(
            (D[i][j], i, j)
            for i in range(m)
            for j in range(i + 1, m)
            if D[i][j] <= B[i] + B[j]
        )
        partner = [-1] * m
        for _, i, j in short_edges:
            if partner[i] == -1 and partner[j] == -1:
                partner[i], partner[j] = j, i
        greedy_score2 = 0
        for i in range(m):
            if partner[i] == -1:
                greedy_score2 += 2 * scale * B[i]
            elif i < partner[i]:
                greedy_score2 += 2 * scale * D[i][partner[i]] - 2

        # half_lb2[i] = 2*scale*min(B_i, min_j D_ij / 2)（整数下界分量）；
        # 未来配对奖励至多 2*floor(剩余节点数/2)，在 dfs 中扣除。
        half_lb2 = [
            scale * min(2 * B[i], min(D[i][j] for j in range(m) if j != i))
            for i in range(m)
        ]
        neigh = [
            sorted(
                (j for j in range(i + 1, m) if D[i][j] <= B[i] + B[j]),
                key=lambda j: (D[i][j], order[j]),
            )
            for i in range(m)
        ]

        best_score2 = greedy_score2 + 1
        best_flip: int | None = None

        def dfs(mask: int, cur_score2: int, cur_flip: int, rem_lb2: int) -> None:
            nonlocal best_score2, best_flip
            # >= 剪枝：等分分支不再探索，保留先到的最优叶。
            if cur_score2 + rem_lb2 - 2 * (mask.bit_count() // 2) >= best_score2:
                return
            if mask == 0:
                best_score2, best_flip = cur_score2, cur_flip
                return
            lsb = mask & -mask
            i = lsb.bit_length() - 1
            rest = mask ^ lsb
            lb_rest = rem_lb2 - half_lb2[i]
            # 配对分支先于边界分支；邻居顺序已按 (D, 节点编号) 固定。
            for j in neigh[i]:
                bit_j = 1 << j
                if rest & bit_j:
                    dfs(
                        rest ^ bit_j,
                        cur_score2 + 2 * scale * D[i][j] - 2,
                        cur_flip,
                        lb_rest - half_lb2[j],
                    )
            dfs(rest, cur_score2 + 2 * scale * B[i], cur_flip ^ BL[i], lb_rest)

        dfs((1 << m) - 1, 0, 0, sum(half_lb2))
        if best_flip is None:  # 贪心叶本身可达，理论上不会发生
            raise RuntimeError("branch-and-bound found no feasible matching")
        self._component_cache[comp] = int(best_flip)
        return int(best_flip)

    def decode_left_parity(self, syn: np.ndarray) -> int:
        """按 D[u,v] <= B[u]+B[v] 分解独立团簇（等号边保留），逐团精确求解。

        若 D > B_u+B_v，u/v 内部配对严格劣于双双连边界，故跨团簇配对
        不可能出现在最优解中，分解精确；等号情形保留在同一团簇内，
        由二级目标（优先内部配对）统一裁决。
        """
        defects = tuple(int(v) for v in np.flatnonzero(syn))
        if not defects:
            return 0
        if len(defects) <= 2:
            return self._solve_component_flip(defects)

        defect_set = set(defects)
        visited: set[int] = set()
        total_flip = 0
        for start in defects:  # defects 已升序，遍历顺序确定
            if start in visited:
                continue
            visited.add(start)
            stack = [start]
            comp: List[int] = []
            while stack:
                curr = stack.pop()
                comp.append(curr)
                for nxt in self._cluster_neighbors[curr]:
                    if nxt in defect_set and nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            total_flip ^= self._solve_component_flip(tuple(sorted(comp)))
        return total_flip

    def decode_error_batch(self, errors: np.ndarray) -> np.ndarray:
        """批量判定逻辑失败，返回逐样本 bool 数组。"""
        errors = np.asarray(errors, dtype=bool)
        shots = errors.shape[0]
        syns = (errors.astype(np.int16) @ self.Hz.T.astype(np.int16)) & 1
        actual = np.sum(errors[:, self.left_boundary_qubits], axis=1) & 1
        decoded = np.empty(shots, dtype=np.int64)
        for s in range(shots):
            decoded[s] = self.decode_left_parity(syns[s])
        return decoded != actual

    def iid_failures(
        self, p: float, shots: int, rng: np.random.Generator
    ) -> np.ndarray:
        """独立比特翻转 p 的逐样本逻辑失败指示。"""
        errors = rng.random((shots, self.n)) < p
        return self.decode_error_batch(errors)

    def disk_flip_masks(
        self,
        centers: np.ndarray,
        radius: float,
        flip_uniforms: np.ndarray,
        q: float = DISK_Q,
    ) -> np.ndarray:
        """局域 disk burst 翻转掩码：距中心 <= radius 的比特以概率 q 翻转。

        centers 形状 (E, 2)（y, x），flip_uniforms 形状 (E, n)；同一组
        centers/flip_uniforms 用于不同半径时，小半径掩码是大半径的子集。
        """
        diff = centers[:, None, :] - self.qubit_coords[None, :, :]
        in_disk = np.sum(diff * diff, axis=2) <= radius * radius
        return in_disk & (flip_uniforms < q)


# ----------------------------- 有限尺寸标度拟合 -----------------------------
def _scaling_model(params: np.ndarray, d: np.ndarray, p: np.ndarray) -> np.ndarray:
    a0, a1, a2, p_th, nu = params
    x = (p - p_th) * d ** (1.0 / nu)
    return a0 + a1 * x + a2 * x * x


def fit_finite_size_scaling(points: List[dict]) -> dict:
    """加权最小二乘拟合 p_L=a0+a1 x+a2 x^2，x=(p-p_th) d^(1/nu)。

    权重为二项方差 p_L(1-p_L)/shots 的倒数。参数不确定度以参数化
    bootstrap 为主：按拟合模型 p_L 从 Binomial(shots, p_L^model) 重采样
    命中数并重拟合（初值取原拟合参数），报告百分位 95% CI；同时报告
    Jacobian 协方差（未缩放与按约化 chi2 缩放）作交叉核对。
    """
    d = np.array([pt["d"] for pt in points], dtype=np.float64)
    p = np.array([pt["p"] for pt in points], dtype=np.float64)
    y = np.array([pt["p_L"] for pt in points], dtype=np.float64)
    shots = np.array([pt["shots"] for pt in points], dtype=np.float64)
    sigma = np.sqrt(y * (1.0 - y) / shots)

    bounds = ([0.0, -np.inf, -np.inf, 0.05, 0.2], [0.5, np.inf, np.inf, 0.15, 5.0])
    x0 = np.array([0.15, 1.0, 0.0, LITERATURE_P_TH, 1.5])

    def residuals(params: np.ndarray, y_obs: np.ndarray, sig: np.ndarray) -> np.ndarray:
        return (_scaling_model(params, d, p) - y_obs) / sig

    result = least_squares(
        residuals,
        x0,
        args=(y, sigma),
        bounds=bounds,
        x_scale=np.array([0.1, 1.0, 1.0, 0.1, 1.0]),
        method="trf",
    )
    if not result.success:
        raise RuntimeError(f"scaling fit failed: {result.message}")
    params = result.x
    model_y = _scaling_model(params, d, p)
    chi2 = float(np.sum(((model_y - y) / sigma) ** 2))
    dof = int(len(points) - len(params))
    reduced_chi2 = chi2 / dof if dof > 0 else float("nan")

    jac = result.jac
    cov_unscaled = np.linalg.pinv(jac.T @ jac)
    cov_scaled = cov_unscaled * reduced_chi2
    param_names = ["a0", "a1", "a2", "p_th", "nu"]

    # 参数化 bootstrap：二项重采样命中数后重拟合。
    rng_boot = np.random.default_rng(SEED_BOOTSTRAP)
    model_p_clip = np.clip(model_y, 1e-9, 1.0 - 1e-9)
    boot_params: List[np.ndarray] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        failures_star = rng_boot.binomial(shots.astype(np.int64), model_p_clip)
        y_star = failures_star / shots
        # 重拟合权重同样取二项方差（以重采样比例代入，防零方差）。
        y_for_var = np.clip(y_star, 0.5 / shots, 1.0 - 0.5 / shots)
        sigma_star = np.sqrt(y_for_var * (1.0 - y_for_var) / shots)
        try:
            refit = least_squares(
                residuals,
                params,
                args=(y_star, sigma_star),
                bounds=bounds,
                x_scale=np.array([0.1, 1.0, 1.0, 0.1, 1.0]),
                method="trf",
            )
        except Exception:
            continue
        if refit.success:
            boot_params.append(refit.x)
    if len(boot_params) < 200:
        raise RuntimeError(f"bootstrap succeeded only {len(boot_params)} times")
    boot = np.array(boot_params)
    boot_ci = {
        name: [
            float(np.percentile(boot[:, i], 2.5)),
            float(np.percentile(boot[:, i], 97.5)),
        ]
        for i, name in enumerate(param_names)
    }
    boot_se = {
        name: float(np.std(boot[:, i], ddof=1))
        for i, name in enumerate(param_names)
    }

    # 敏感性分析（非主结果）：缩小拟合窗口看 p_th 对标度修正的敏感程度。
    # 主结果始终是全部扫描点的拟合；窗口拟合只报告点估计与 chi2。
    sensitivity: Dict[str, dict] = {}
    for label, mask in [
        ("p>=0.08", p >= 0.08),
        ("0.08<=p<=0.12", (p >= 0.08) & (p <= 0.12)),
    ]:
        def residuals_sub(
            params_sub: np.ndarray,
            mask: np.ndarray = mask,
        ) -> np.ndarray:
            return (
                _scaling_model(params_sub, d[mask], p[mask]) - y[mask]
            ) / sigma[mask]

        refit = least_squares(
            residuals_sub,
            x0,
            bounds=bounds,
            x_scale=np.array([0.1, 1.0, 1.0, 0.1, 1.0]),
            method="trf",
        )
        sensitivity[label] = {
            "n_points": int(np.sum(mask)),
            "params": {
                name: float(refit.x[i]) for i, name in enumerate(param_names)
            },
            "chi2": float(np.sum(refit.fun**2)),
            "dof": int(np.sum(mask) - len(params)),
        }

    return {
        "model": "p_L = a0 + a1*x + a2*x^2, x = (p - p_th) * d^(1/nu)",
        "sensitivity_fits_not_primary": sensitivity,
        "weights": "inverse binomial variance, Var = p_L(1-p_L)/shots (observed p_L)",
        "fit_points": "all threshold-scan points (d=3,5,7; p grid as scanned)",
        "n_points": int(len(points)),
        "params": {name: float(params[i]) for i, name in enumerate(param_names)},
        "chi2": chi2,
        "dof": dof,
        "reduced_chi2": float(reduced_chi2),
        "covariance_param_order": param_names,
        "covariance_unscaled": cov_unscaled.tolist(),
        "covariance_scaled_by_reduced_chi2": cov_scaled.tolist(),
        "standard_errors_scaled": {
            name: float(math.sqrt(max(cov_scaled[i, i], 0.0)))
            for i, name in enumerate(param_names)
        },
        "bootstrap": {
            "method": (
                "parametric bootstrap: failures* ~ Binomial(shots, p_L^model), "
                "refit with binomial-variance weights, percentile 95% CI"
            ),
            "seed": SEED_BOOTSTRAP,
            "n_resamples_requested": BOOTSTRAP_RESAMPLES,
            "n_resamples_succeeded": int(len(boot_params)),
            "ci95": boot_ci,
            "standard_errors": boot_se,
            "p_th_mean": float(np.mean(boot[:, 3])),
            "nu_mean": float(np.mean(boot[:, 4])),
        },
        "model_p_L_at_scan_points": [float(v) for v in model_y],
    }


def pairwise_crossings(scan_by_d: Dict[int, List[dict]]) -> List[dict]:
    """两两交叉点：相邻网格点间对 p_L 差值做线性插值求根（报告全部根）。"""
    crossings: List[dict] = []
    distances = sorted(scan_by_d)
    for i, d1 in enumerate(distances):
        for d2 in distances[i + 1 :]:
            pts1, pts2 = scan_by_d[d1], scan_by_d[d2]
            roots: List[float] = []
            for k in range(len(P_GRID) - 1):
                diff_a = pts1[k]["p_L"] - pts2[k]["p_L"]
                diff_b = pts1[k + 1]["p_L"] - pts2[k + 1]["p_L"]
                if diff_a == 0.0:
                    roots.append(float(P_GRID[k]))
                elif diff_a * diff_b < 0.0:
                    frac = diff_a / (diff_a - diff_b)
                    roots.append(
                        float(P_GRID[k] + frac * (P_GRID[k + 1] - P_GRID[k]))
                    )
            crossings.append(
                {
                    "pair": [int(d1), int(d2)],
                    "crossings_p": roots,
                    "method": "linear interpolation of p_L(d1)-p_L(d2) between grid points",
                }
            )
    return crossings


# ----------------------------- 主实验 -----------------------------
def run_surface_code_benchmark() -> None:
    start_time = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    data_dir, fig_dir = root / "results" / "data", root / "results" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    codes = {d: PlanarSurfaceCode(d) for d in sorted(set(THRESHOLD_DISTANCES + BURST_DISTANCES))}
    for d, code in codes.items():
        assert code.verify_css_algebra(), f"d={d} 表面码 CSS 代数自检失败"
    print("[self-check] CSS algebra passed for d =", sorted(codes), flush=True)

    # ---- (a) 阈值扫描：d=3,5,7，阈值附近加密网格，每点 12000 shots ----
    rng_threshold = np.random.default_rng(SEED_THRESHOLD)
    scan_by_d: Dict[int, List[dict]] = {}
    fit_points: List[dict] = []
    for d in THRESHOLD_DISTANCES:
        pts: List[dict] = []
        for p in P_GRID:
            failures_bool = codes[d].iid_failures(p, SHOTS_THRESHOLD, rng_threshold)
            stats = point_stats(int(np.sum(failures_bool)), SHOTS_THRESHOLD)
            stats = {"p": float(p), **stats}
            pts.append(stats)
            fit_points.append({"d": d, **stats})
            print(
                f"[scan] d={d} p={p:.3f} failures={stats['failures']}/{SHOTS_THRESHOLD} "
                f"p_L={stats['p_L']:.5f} elapsed={time.perf_counter()-start_time:.1f}s",
                flush=True,
            )
        scan_by_d[d] = pts

    fit = fit_finite_size_scaling(fit_points)
    crossings = pairwise_crossings(scan_by_d)
    p_th_fit = fit["params"]["p_th"]
    p_th_ci = fit["bootstrap"]["ci95"]["p_th"]
    print(
        f"[fit] p_th={p_th_fit:.5f} bootstrap95%CI=[{p_th_ci[0]:.5f},{p_th_ci[1]:.5f}] "
        f"nu={fit['params']['nu']:.3f} chi2/dof={fit['chi2']:.1f}/{fit['dof']} "
        f"crossings={[(c['pair'], [round(r, 5) for r in c['crossings_p']]) for c in crossings]}",
        flush=True,
    )

    # ---- (b) 阈值下配对 burst 实验：共同随机数比较四种模式 ----
    rng_burst = np.random.default_rng(SEED_BURST)
    burst_by_d: Dict[int, dict] = {}
    mode_failures: Dict[str, Dict[int, int]] = {mode: {} for mode in MODE_ORDER}
    identity_max_residual = 0.0
    logical_negation_ok = True
    disk_subset_ok = True

    for d in BURST_DISTANCES:
        code = codes[d]
        # 抽取顺序固定：背景误差 -> 事件指示 -> 中心 -> 逻辑行号 -> 翻转均匀数。
        background = rng_burst.random((SHOTS_BURST, code.n)) < P_OPERATING
        event = rng_burst.random(SHOTS_BURST) < P_BURST
        event_idx = np.flatnonzero(event)
        n_events = int(len(event_idx))
        # 中心在水平比特格点范围 [0, d-1]^2 内均匀（y, x）；半径固定不随 d 放大，
        # 靠近芯片边缘时圆盘被截断，这是有限芯片的物理效应并在此声明。
        centers = rng_burst.uniform(0.0, float(d - 1), size=(n_events, 2))
        rows = rng_burst.integers(0, d, size=n_events)
        flip_uniforms = rng_burst.random((n_events, code.n))

        clean_fail = code.decode_error_batch(background)
        failures_by_mode: Dict[str, np.ndarray] = {"clean": clean_fail}
        disk_stats: Dict[str, dict] = {}

        masks: Dict[str, np.ndarray] = {}
        for mode, radius in DISK_RADII.items():
            mask = code.disk_flip_masks(centers, radius, flip_uniforms, q=DISK_Q)
            masks[mode] = mask
            diff = centers[:, None, :] - code.qubit_coords[None, :, :]
            in_disk = np.sum(diff * diff, axis=2) <= radius * radius
            event_fail = code.decode_error_batch(background[event_idx] ^ mask)
            full_fail = clean_fail.copy()
            full_fail[event_idx] = event_fail
            failures_by_mode[mode] = full_fail
            disk_stats[mode] = {
                "radius": float(radius),
                "q_flip_in_disk": DISK_Q,
                "mean_qubits_in_disk_per_event": float(np.mean(np.sum(in_disk, axis=1))),
                "mean_flips_per_event": float(np.mean(np.sum(mask, axis=1))),
            }
        disk_subset_ok &= bool(np.all(masks["disk_r1_0"] <= masks["disk_r1_5"]))

        # logical_row 对照：整行水平比特 = 逻辑 X 算符。实际构造误差并解码
        # 验证（而非直接套用恒等式）：事件样本的失败指示应逐样本取反。
        row_mask = np.zeros((n_events, code.n), dtype=bool)
        for e, row in enumerate(rows):
            row_mask[e, int(row) * d : (int(row) + 1) * d] = True
        logical_event_fail = code.decode_error_batch(background[event_idx] ^ row_mask)
        logical_negation_ok &= bool(
            np.all(logical_event_fail == ~clean_fail[event_idx])
        )
        logical_full = clean_fail.copy()
        logical_full[event_idx] = logical_event_fail
        failures_by_mode["logical_row"] = logical_full

        modes_json: Dict[str, dict] = {}
        paired_diff_json: Dict[str, dict] = {}
        for mode in MODE_ORDER:
            fail_bool = failures_by_mode[mode]
            failures = int(np.sum(fail_bool))
            mode_failures[mode][d] = failures
            stats = point_stats(failures, SHOTS_BURST)
            stats["burst_events"] = n_events
            stats["failures_on_event_shots"] = int(np.sum(fail_bool[event_idx]))
            stats["conditional_p_L_given_event"] = (
                float(np.sum(fail_bool[event_idx]) / n_events) if n_events else None
            )
            if mode in disk_stats:
                stats.update(disk_stats[mode])
            if mode == "logical_row":
                stats["flips_per_event"] = int(d)
                stats["note"] = (
                    "逻辑算符注入（恒等式对照）：整行水平比特为逻辑 X 算符，"
                    "伴随式为零、左奇偶性翻转；不构成关联错误地板的证据"
                )
            modes_json[mode] = stats
            if mode != "clean":
                diff = fail_bool.astype(np.float64) - clean_fail.astype(np.float64)
                mean_diff = float(np.mean(diff))
                se_diff = float(np.std(diff, ddof=1) / math.sqrt(SHOTS_BURST))
                paired_diff_json[mode] = {
                    "p_L_minus_clean": mean_diff,
                    "se_paired": se_diff,
                    "ci95_normal": [
                        mean_diff - Z95 * se_diff,
                        mean_diff + Z95 * se_diff,
                    ],
                    "method": "paired per-shot difference (common random numbers)",
                }

        # 恒等式自检：逐样本取反给出精确的计数恒等式
        #   F_logical = F_clean + E - 2*F_clean_on_event_shots；
        # 总体恒等式 p_L^logical = p_L^clean + p_burst*(1-2*p_L^clean)
        # 只在期望意义下成立，样本残差来自事件子集上 clean 失败数的涨落。
        p_event_emp = n_events / SHOTS_BURST
        p_clean = modes_json["clean"]["p_L"]
        exact_expected_failures = (
            modes_json["clean"]["failures"]
            + n_events
            - 2 * modes_json["clean"]["failures_on_event_shots"]
        )
        exact_count_residual = abs(
            modes_json["logical_row"]["failures"] - exact_expected_failures
        )
        identity_rhs_theory = p_clean + P_BURST * (1.0 - 2.0 * p_clean)
        approx_residual = abs(
            modes_json["logical_row"]["p_L"] - identity_rhs_theory
        )
        identity_max_residual = max(identity_max_residual, approx_residual)
        assert exact_count_residual == 0, "logical_row 精确计数恒等式失败"

        burst_by_d[d] = {
            "n_qubits": int(code.n),
            "burst_events": n_events,
            "empirical_event_rate": float(p_event_emp),
            "modes": modes_json,
            "paired_differences_vs_clean": paired_diff_json,
            "logical_row_identity_check": {
                "p_L_logical_row": modes_json["logical_row"]["p_L"],
                "exact_count_identity_residual": int(exact_count_residual),
                "identity_rhs_with_theoretical_p_burst": float(identity_rhs_theory),
                "approx_identity_abs_residual": float(approx_residual),
            },
        }
        print(
            f"[burst] d={d} events={n_events} "
            + " ".join(
                f"{mode}: {modes_json[mode]['failures']}/{SHOTS_BURST} "
                f"p_L={modes_json[mode]['p_L']:.6f}"
                for mode in MODE_ORDER
            )
            + f" elapsed={time.perf_counter()-start_time:.1f}s",
            flush=True,
        )

    assert logical_negation_ok, "logical_row 事件样本未逐样本取反，恒等式自检失败"
    assert disk_subset_ok, "disk r=1.0 掩码不是 r=1.5 的子集，共同随机数自检失败"

    # Lambda（每种模式分别计算；clean 为主结果），带对数比 delta 法 CI。
    lambda_by_mode: Dict[str, dict] = {}
    for mode in MODE_ORDER:
        lambda_by_mode[mode] = {
            f"lambda_{d}_to_{d+2}": lambda_ci(
                mode_failures[mode][d],
                SHOTS_BURST,
                mode_failures[mode][d + 2],
                SHOTS_BURST,
            )
            for d in BURST_DISTANCES[:-1]
        }
    print(
        "[lambda clean] "
        + " ".join(
            f"{k}={v['value']:.3f} CI[{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}]"
            for k, v in lambda_by_mode["clean"].items()
        ),
        flush=True,
    )

    # ---- 图 4 ----
    colors = {3: "#1f77b4", 5: "#ff7f0e", 7: "#2ca02c", 9: "#9467bd"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))

    for d in THRESHOLD_DISTANCES:
        pts = scan_by_d[d]
        y = np.array([pt["p_L"] for pt in pts])
        yerr = np.array(
            [
                [pt["p_L"] - pt["wilson95_ci"][0] for pt in pts],
                [pt["wilson95_ci"][1] - pt["p_L"] for pt in pts],
            ]
        )
        ax1.errorbar(
            np.array(P_GRID) * 100,
            y,
            yerr=yerr,
            fmt="o-",
            color=colors[d],
            lw=1.6,
            ms=4.8,
            capsize=2.5,
            label=f"$d={d}$ ($[[{codes[d].n},1,{d}]]$)",
        )
    ax1.axvspan(
        p_th_ci[0] * 100,
        p_th_ci[1] * 100,
        color="k",
        alpha=0.12,
        label="Fit $p_{\\mathrm{th}}$ 95% CI (bootstrap)",
    )
    ax1.axvline(
        p_th_fit * 100,
        color="k",
        ls="-",
        lw=1.4,
        label=f"Scaling fit $p_{{\\mathrm{{th}}}}={p_th_fit*100:.2f}\\%$",
    )
    ax1.axvline(
        LITERATURE_P_TH * 100,
        color="gray",
        ls="--",
        lw=1.1,
        label="Literature reference 10.31% (not fitted)",
    )
    ax1.set_xlabel(r"Physical bit-flip error rate $p$ (%)")
    ax1.set_ylabel(r"Logical error rate $p_L$")
    ax1.set_title(r"(a) Threshold scan and finite-size scaling fit ($d=3,5,7$)")
    ax1.grid(True, which="both", ls="--", lw=0.45, alpha=0.5)
    ax1.legend(fontsize=8.2, loc="upper left")

    mode_styles = {
        "clean": ("o-", "#1f77b4", -0.18),
        "disk_r1_0": ("s-", "#2ca02c", -0.06),
        "disk_r1_5": ("^-", "#ff7f0e", 0.06),
        "logical_row": ("D--", "#d62728", 0.18),
    }
    for mode in MODE_ORDER:
        fmt, color, offset = mode_styles[mode]
        y = np.array([burst_by_d[d]["modes"][mode]["p_L"] for d in BURST_DISTANCES])
        yerr = np.array(
            [
                [
                    burst_by_d[d]["modes"][mode]["p_L"]
                    - burst_by_d[d]["modes"][mode]["wilson95_ci"][0]
                    for d in BURST_DISTANCES
                ],
                [
                    burst_by_d[d]["modes"][mode]["wilson95_ci"][1]
                    - burst_by_d[d]["modes"][mode]["p_L"]
                    for d in BURST_DISTANCES
                ],
            ]
        )
        ax2.errorbar(
            np.array(BURST_DISTANCES, dtype=np.float64) + offset,
            y,
            yerr=yerr,
            fmt=fmt,
            color=color,
            lw=1.7,
            ms=5.5,
            capsize=2.5,
            label=MODE_LABELS[mode],
        )
    # 事件率参考线：明确标注不是地板（局域 disk 的 p_L 可远低于它）。
    ax2.axhline(
        P_BURST,
        color="gray",
        ls=":",
        lw=1.1,
        label=rf"Burst event rate $p_{{\mathrm{{burst}}}}={P_BURST:g}$ (not a floor)",
    )
    ax2.set_yscale("log")
    ax2.set_xticks(BURST_DISTANCES)
    ax2.set_xlabel(r"Surface code distance $d$")
    ax2.set_ylabel(rf"Logical error rate $p_L$ at $p = {P_OPERATING*100:g}\%$")
    ax2.set_title(r"(b) Localized disk bursts vs logical-row control")
    ax2.grid(True, which="both", ls="--", lw=0.45, alpha=0.5)
    ax2.legend(fontsize=8.2, loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_surface_code_threshold_and_floor.pdf")
    fig.savefig(fig_dir / "fig4_surface_code_threshold_and_floor.png", dpi=300)
    plt.close(fig)

    runtime = time.perf_counter() - start_time
    summary = {
        "metadata": {
            "model_scope": (
                "单扇区 code-capacity：仅 X 错误、理想伴随式（Z 稳定子），"
                "无测量/电路级错误；平面表面码 [[2d^2-2d+1,1,d]]，"
                "逻辑判定为左边界奇偶性，MWPM 精确解码"
            ),
            "code_parameters": {
                f"d={d}": {"n_qubits": int(codes[d].n), "k": 1, "distance": int(d)}
                for d in sorted(codes)
            },
            "tie_breaking": (
                "一级最小权重；二级等权时内部配对数最多（D<=B_u+B_v 保留配对边，"
                "团簇邻接/m=2/short_edges/neigh/Blossom 边集统一用 <=，缩放权重 "
                "(m+1)W-(#配对) 实现字典序）；三级分支定界保留确定性遍历先到的"
                "最优叶（comp 节点排序后处理、stable argsort、邻居按 (D,节点编号)、"
                "配对分支先于边界、>= 剪枝、贪心仅作上界），Blossom 节点/边插入"
                "顺序固定、三级 tie 依赖 NetworkX 版本（见 versions）；"
                "左右边界等距时固定判右边界。等权简并下逻辑判定依赖此规则，"
                "权重最优性不蕴含判定唯一性"
            ),
            "seeds": {
                "threshold_scan": SEED_THRESHOLD,
                "bootstrap": SEED_BOOTSTRAP,
                "burst_paired": SEED_BURST,
                "generator": "numpy PCG64 via default_rng; draw order fixed in code",
            },
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "networkx": nx.__version__,
                "matplotlib": matplotlib.__version__,
            },
            "threshold_scan_design": (
                f"d={THRESHOLD_DISTANCES}, p_grid={P_GRID}, "
                f"shots_per_point={SHOTS_THRESHOLD}; 有限尺寸标度加权最小二乘"
                "拟合全部扫描点，权重=二项方差倒数；参数化 bootstrap "
                f"{BOOTSTRAP_RESAMPLES} 次二项重采样报告 95% CI；"
                "10.31% 仅为文献参考线，不参与拟合"
            ),
            "burst_design": (
                f"p_operating={P_OPERATING}, p_burst_event_rate={P_BURST}, "
                f"shots_per_distance={SHOTS_BURST}, d={BURST_DISTANCES}; "
                "disk 中心在 [0,d-1]^2 均匀、半径 r=1.0/1.5 晶格间距（固定物理"
                "尺度、不随 d 放大，边缘截断），坐标水平比特 (row,col)、垂直比特 "
                "(r+0.5,c+0.5)，盘内（距离<=r）每比特以 q=0.5 翻转；"
                "logical_row 为整行逻辑算符注入（恒等式对照）"
            ),
            "common_random_numbers": (
                "四种模式共用同一背景误差样本与同一 burst 事件指示；两种 disk "
                "半径共用同一中心与逐比特翻转均匀数（r=1.0 掩码为 r=1.5 子集）；"
                "logical_row 行号独立均匀抽取但共用事件指示；无事件样本四模式"
                "逐样本相同，仅事件样本重新解码（精确捷径）"
            ),
            "clean_vs_scan": (
                "阈值扫描与阈值下 clean/Lambda 为独立随机流、不同 shots 的独立"
                "样本，不合并；工作点 p=3.5% 不在扫描网格内。Lambda 由 burst "
                "实验的 clean 模式（与各 burst 模式配对的同一背景）计算"
            ),
            "runtime_seconds_until_json_write": float(runtime),
        },
        "threshold_scan": {
            "distances": THRESHOLD_DISTANCES,
            "p_grid": P_GRID,
            "shots_per_point": SHOTS_THRESHOLD,
            "by_distance": {
                f"d={d}": {"n_qubits": int(codes[d].n), "points": scan_by_d[d]}
                for d in THRESHOLD_DISTANCES
            },
            "pairwise_crossings": crossings,
            "finite_size_scaling_fit": fit,
            "literature_reference_p_th": LITERATURE_P_TH,
        },
        "sub_threshold_suppression": {
            "p_operating": P_OPERATING,
            "p_burst_event_rate": P_BURST,
            "shots_per_distance": SHOTS_BURST,
            "distances": BURST_DISTANCES,
            "by_distance": {f"d={d}": burst_by_d[d] for d in BURST_DISTANCES},
            "modes_p_L": {
                mode: [
                    burst_by_d[d]["modes"][mode]["p_L"] for d in BURST_DISTANCES
                ]
                for mode in MODE_ORDER
            },
            "lambda_by_mode": lambda_by_mode,
            "lambda_clean": lambda_by_mode["clean"],
        },
        "self_checks": {
            "css_algebra_all_distances": True,
            "logical_row_event_failures_exactly_negate_clean": bool(logical_negation_ok),
            "disk_r1_0_mask_subset_of_disk_r1_5": bool(disk_subset_ok),
            "logical_row_exact_count_identity_residual": 0,
            "logical_row_approx_identity_max_abs_residual_theoretical_p_burst": float(
                identity_max_residual
            ),
            "bootstrap_succeeded": fit["bootstrap"]["n_resamples_succeeded"],
        },
    }
    (data_dir / "p3_surface_code_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[done] wrote results/data/p3_surface_code_results.json and "
        f"results/figures/fig4_surface_code_threshold_and_floor.{{pdf,png}}; "
        f"runtime={time.perf_counter()-start_time:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    run_surface_code_benchmark()
