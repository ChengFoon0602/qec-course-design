"""
稳定子量子纠错码核心库（二元辛表示与查表解码器）

物理背景与控制方程：
    基于 Kaye-Laflamme-Mosca《An Introduction to Quantum Computing》第 10 章，
    将 n 量子比特 Pauli 算符映射为 GF(2)^{2n} 上的二元辛向量 v(P) = (x | z)。
    稳定子校验矩阵 H = [Hx | Hz] 满足阿贝尔对易条件：
        Hx @ Hz^T + Hz @ Hx^T = 0 (mod 2)
    物理错误 e = (ex | ez) 的伴随式为：
        s(e) = (Hx @ ez^T + Hz @ ex^T) mod 2
    解码得到恢复算符 r = (rx | rz) 后，残余错误 d = e XOR r 属于中心化子 N(S)，
    是否产生逻辑错误由其与逻辑算符 (Lx, Lz) 的辛内积严格判定（天然兼容 Shor 码等简并码）。

包含编码：
    1. [[5, 1, 3]] Laflamme 最小完美码
    2. [[7, 1, 3]] Steane CSS 码
    3. [[9, 1, 3]] Shor 简并 CSS 码
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


def pauli_str_to_xz(pauli_str: str) -> Tuple[np.ndarray, np.ndarray]:
    """将 Pauli 字符串（如 'XZZXI'）转换为二元辛向量 (x, z)。"""
    n = len(pauli_str)
    x = np.zeros(n, dtype=np.uint8)
    z = np.zeros(n, dtype=np.uint8)
    for i, ch in enumerate(pauli_str.upper()):
        if ch == "I":
            continue
        elif ch == "X":
            x[i] = 1
        elif ch == "Z":
            z[i] = 1
        elif ch == "Y":
            x[i] = 1
            z[i] = 1
        else:
            raise ValueError(f"非法 Pauli 字符 '{ch}'，仅允许 I/X/Y/Z。")
    return x, z


def xz_to_pauli_str(x: np.ndarray, z: np.ndarray) -> str:
    """将二元辛向量 (x, z) 还原为可读 Pauli 字符串。"""
    chars = []
    for xi, zi in zip(x, z):
        if xi == 0 and zi == 0:
            chars.append("I")
        elif xi == 1 and zi == 0:
            chars.append("X")
        elif xi == 0 and zi == 1:
            chars.append("Z")
        else:
            chars.append("Y")
    return "".join(chars)


def gf2_rank(matrix: np.ndarray) -> int:
    """在有限域 GF(2) 上用高斯消元计算二元矩阵的秩。"""
    mat = (np.array(matrix, dtype=np.uint8) & 1).copy()
    rows, cols = mat.shape
    rank = 0
    for c in range(cols):
        pivot = None
        for r in range(rank, rows):
            if mat[r, c] == 1:
                pivot = r
                break
        if pivot is None:
            continue
        if pivot != rank:
            mat[[rank, pivot]] = mat[[pivot, rank]]
        mask = (mat[:, c] == 1)
        mask[rank] = False
        mat[mask] ^= mat[rank]
        rank += 1
        if rank == rows:
            break
    return rank


def symplectic_inner(
    ax: np.ndarray, az: np.ndarray, bx: np.ndarray, bz: np.ndarray
) -> np.ndarray:
    """计算二元辛内积 (ax @ bz^T + az @ bx^T) mod 2。"""
    return ((ax.astype(np.int32) @ bz.astype(np.int32).T) + (az.astype(np.int32) @ bx.astype(np.int32).T)) & 1


@dataclass
class StabilizerCode:
    """[[n, k=1, d]] 稳定子码数据结构与向量化解码器。"""

    name: str
    short_name: str
    n: int
    k: int
    d: int
    generator_strs: List[str]
    logical_x_str: str
    logical_z_str: str
    Hx: np.ndarray          # shape (r, n), uint8
    Hz: np.ndarray          # shape (r, n), uint8
    Lx_x: np.ndarray        # shape (n,), uint8
    Lx_z: np.ndarray        # shape (n,), uint8
    Lz_x: np.ndarray        # shape (n,), uint8
    Lz_z: np.ndarray        # shape (n,), uint8
    lut_x: np.ndarray       # shape (2^r, n), uint8
    lut_z: np.ndarray       # shape (2^r, n), uint8

    @property
    def r(self) -> int:
        return self.n - self.k

    def _bit_weights(self) -> np.ndarray:
        """将 r 位伴随式压缩为整型索引的二进制权重 [2^(r-1), ..., 1]。"""
        return (1 << np.arange(self.r - 1, -1, -1, dtype=np.int32))

    def syndromes(self, ex: np.ndarray, ez: np.ndarray) -> np.ndarray:
        """
        计算 Pauli 错误 (ex, ez) 的伴随式。
        支持单样本 (n,) 或批量 (N, n)，返回 (r,) 或 (N, r) 的 uint8 矩阵。
        """
        single = (ex.ndim == 1)
        ex2 = np.atleast_2d(ex).astype(np.int32)
        ez2 = np.atleast_2d(ez).astype(np.int32)
        # s = (ex @ Hz^T + ez @ Hx^T) mod 2
        syn = ((ex2 @ self.Hz.astype(np.int32).T) + (ez2 @ self.Hx.astype(np.int32).T)) & 1
        syn = syn.astype(np.uint8)
        return syn[0] if single else syn

    def syndrome_indices(self, ex: np.ndarray, ez: np.ndarray) -> np.ndarray:
        """将伴随式压缩为 [0, 2^r - 1] 的整数查表索引。"""
        syn = self.syndromes(ex, ez)
        weights = self._bit_weights()
        if syn.ndim == 1:
            return int(syn.astype(np.int32) @ weights)
        return (syn.astype(np.int32) @ weights).astype(np.int32)

    def decode(self, ex: np.ndarray, ez: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """O(1) 向量化查表解码，返回恢复算符 (rx, rz)。"""
        idx = self.syndrome_indices(ex, ez)
        return self.lut_x[idx], self.lut_z[idx]

    def logical_error_flags(
        self, ex: np.ndarray, ez: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        对批量错误 (ex, ez) 执行伴随式解码，并返回逻辑错误判定标志：
            err_x: 残余错误与 L_Z 反对易（逻辑 X 翻转）
            err_z: 残余错误与 L_X 反对易（逻辑 Z 翻转）
            err_any: 发生任意逻辑错误 (err_x | err_z)
        注：属于稳定子群 S 的简并残余错误与 L_X, L_Z 均对易，严格判为无逻辑错误。
        """
        single = (ex.ndim == 1)
        ex2 = np.atleast_2d(ex).astype(np.uint8)
        ez2 = np.atleast_2d(ez).astype(np.uint8)
        rx, rz = self.decode(ex2, ez2)
        dx = ex2 ^ rx
        dz = ez2 ^ rz

        # 残余错误与 Lz 反对易 => 逻辑 X 错误；与 Lx 反对易 => 逻辑 Z 错误
        err_x = ((dx.astype(np.int32) @ self.Lz_z.astype(np.int32)) + (dz.astype(np.int32) @ self.Lz_x.astype(np.int32))) & 1
        err_z = ((dx.astype(np.int32) @ self.Lx_z.astype(np.int32)) + (dz.astype(np.int32) @ self.Lx_x.astype(np.int32))) & 1
        err_any = (err_x | err_z).astype(bool)
        if single:
            return bool(err_x[0]), bool(err_z[0]), bool(err_any[0])
        return err_x.astype(bool), err_z.astype(bool), err_any

    def verify_algebra(self) -> Dict[str, bool]:
        """验证稳定子代数完备性、逻辑算符独立性及 LUT 满覆盖自洽性。"""
        # 1. 生成元两两对易
        comm_gen = symplectic_inner(self.Hx, self.Hz, self.Hx, self.Hz)
        generators_commute = bool(np.all(comm_gen == 0))

        # 2. 生成元线性独立
        H_full = np.hstack([self.Hx, self.Hz])
        generators_independent = (gf2_rank(H_full) == self.r)

        # 3. 逻辑算符与全部生成元对易
        lx_comm_s = bool(np.all(symplectic_inner(self.Hx, self.Hz, self.Lx_x[None, :], self.Lx_z[None, :]) == 0))
        lz_comm_s = bool(np.all(symplectic_inner(self.Hx, self.Hz, self.Lz_x[None, :], self.Lz_z[None, :]) == 0))

        # 4. 逻辑算符之间反对易 {Lx, Lz} = 0
        logical_anticommute = bool(
            symplectic_inner(self.Lx_x[None, :], self.Lx_z[None, :], self.Lz_x[None, :], self.Lz_z[None, :])[0, 0] == 1
        )

        # 5. 逻辑算符不在稳定子群内且线性独立
        L_rows = np.vstack([
            np.hstack([self.Lx_x, self.Lx_z]),
            np.hstack([self.Lz_x, self.Lz_z]),
        ])
        logical_independent = (gf2_rank(np.vstack([H_full, L_rows])) == self.r + 2)

        # 6. LUT 每个条目都精准还原对应伴随式（保证任意错误恢复后必回到码空间 N(S)）
        lut_syn_idx = self.syndrome_indices(self.lut_x, self.lut_z)
        lut_self_consistent = bool(np.array_equal(lut_syn_idx, np.arange(1 << self.r, dtype=np.int32)))

        return {
            "generators_commute": generators_commute,
            "generators_independent": generators_independent,
            "logical_x_commutes_with_S": lx_comm_s,
            "logical_z_commutes_with_S": lz_comm_s,
            "logical_anticommute": logical_anticommute,
            "logical_outside_S_and_independent": logical_independent,
            "lut_self_consistent": lut_self_consistent,
        }


def _build_check_matrices(generator_strs: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    xs, zs = [], []
    for g in generator_strs:
        x, z = pauli_str_to_xz(g)
        xs.append(x)
        zs.append(z)
    return np.array(xs, dtype=np.uint8), np.array(zs, dtype=np.uint8)


def five_qubit_code() -> StabilizerCode:
    """构造 [[5, 1, 3]] Laflamme 最小完美码及其精确 16 槽单纠错 LUT。"""
    gens = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    lx_str, lz_str = "XXXXX", "ZZZZZ"
    Hx, Hz = _build_check_matrices(gens)
    Lx_x, Lx_z = pauli_str_to_xz(lx_str)
    Lz_x, Lz_z = pauli_str_to_xz(lz_str)

    n, r = 5, 4
    lut_x = np.zeros((1 << r, n), dtype=np.uint8)
    lut_z = np.zeros((1 << r, n), dtype=np.uint8)
    weights = 1 << np.arange(r - 1, -1, -1, dtype=np.int32)

    # 权重 0（全 I）自动对应索引 0；遍历全部 15 个权重 1 Pauli 错误
    for q in range(n):
        for ex_bit, ez_bit in ((1, 0), (0, 1), (1, 1)):
            ex = np.zeros(n, dtype=np.uint8)
            ez = np.zeros(n, dtype=np.uint8)
            ex[q], ez[q] = ex_bit, ez_bit
            syn = ((ex @ Hz.T) + (ez @ Hx.T)) & 1
            idx = int(syn.astype(np.int32) @ weights)
            lut_x[idx] = ex
            lut_z[idx] = ez

    return StabilizerCode(
        name="[[5,1,3]] Five-Qubit Code",
        short_name="5-qubit",
        n=n, k=1, d=3,
        generator_strs=gens,
        logical_x_str=lx_str,
        logical_z_str=lz_str,
        Hx=Hx, Hz=Hz,
        Lx_x=Lx_x, Lx_z=Lx_z,
        Lz_x=Lz_x, Lz_z=Lz_z,
        lut_x=lut_x, lut_z=lut_z,
    )


def steane_code() -> StabilizerCode:
    """构造 [[7, 1, 3]] Steane CSS 码及其 64 槽独立 X/Z 最小权重 CSS LUT。"""
    gens = [
        # X-型生成元（检测 Z 错误）
        "IIIXXXX",
        "IXXIIXX",
        "XIXIXIX",
        # Z-型生成元（检测 X 错误）
        "IIIZZZZ",
        "IZZIIZZ",
        "ZIZIZIZ",
    ]
    lx_str, lz_str = "XXXXXXX", "ZZZZZZZ"
    Hx, Hz = _build_check_matrices(gens)
    Lx_x, Lx_z = pauli_str_to_xz(lx_str)
    Lz_x, Lz_z = pauli_str_to_xz(lz_str)

    n, r = 7, 6
    lut_x = np.zeros((1 << r, n), dtype=np.uint8)
    lut_z = np.zeros((1 << r, n), dtype=np.uint8)

    # 高 3 位是 X-型伴随式 (对应单比特 Z 恢复)，低 3 位是 Z-型伴随式 (对应单比特 X 恢复)
    # Hamming 列设计使得 3-bit 值 1..7 恰好等于 1-indexed 比特位置
    for sx in range(8):      # X-stabilizer syndrome -> corrects Z error
        for sz in range(8):  # Z-stabilizer syndrome -> corrects X error
            idx = (sx << 3) | sz
            if sx > 0:
                lut_z[idx, sx - 1] = 1
            if sz > 0:
                lut_x[idx, sz - 1] = 1

    return StabilizerCode(
        name="[[7,1,3]] Steane Code",
        short_name="Steane-7",
        n=n, k=1, d=3,
        generator_strs=gens,
        logical_x_str=lx_str,
        logical_z_str=lz_str,
        Hx=Hx, Hz=Hz,
        Lx_x=Lx_x, Lx_z=Lx_z,
        Lz_x=Lz_x, Lz_z=Lz_z,
        lut_x=lut_x, lut_z=lut_z,
    )


def shor_code() -> StabilizerCode:
    r"""
    构造 [[9, 1, 3]] Shor 简并 CSS 码及其 256 槽标准多数表决 CSS LUT。
    逻辑基态约定：|0_L> = ((|000>+|111>)/sqrt(2))^{\otimes 3}，对应 L_Z = X^{\otimes 9}, L_X = Z^{\otimes 9}。
    """
    gens = [
        # 6 个块内 Z-型生成元（每块 2 bit 检测块内比特翻转 X）
        "ZZIIIIIII",
        "IZZIIIIII",
        "IIIZZIIII",
        "IIIIZZIII",
        "IIIIIIZZI",
        "IIIIIIIZZ",
        # 2 个块间 X-型生成元（检测块间相位翻转 Z）
        "XXXXXXIII",
        "IIIXXXXXX",
    ]
    lx_str, lz_str = "ZZZZZZZZZ", "XXXXXXXXX"
    Hx, Hz = _build_check_matrices(gens)
    Lx_x, Lx_z = pauli_str_to_xz(lx_str)
    Lz_x, Lz_z = pauli_str_to_xz(lz_str)

    n, r = 9, 8
    lut_x = np.zeros((1 << r, n), dtype=np.uint8)
    lut_z = np.zeros((1 << r, n), dtype=np.uint8)

    # 块内 2-bit (Z_0 Z_1, Z_1 Z_2) 伴随式 -> X 错误位置映射：
    # 00 -> 无错, 10 -> 块内第 0 位, 11 -> 块内第 1 位, 01 -> 块内第 2 位
    block_x_map = {0b00: None, 0b10: 0, 0b11: 1, 0b01: 2}
    # 块间 2-bit (X_{0..5}, X_{3..8}) 伴随式 -> 代表 Z 恢复位置映射：
    # 00 -> 无错, 10 -> 块 0 (Z_0), 11 -> 块 1 (Z_3), 01 -> 块 2 (Z_6)
    block_z_map = {0b00: None, 0b10: 0, 0b11: 3, 0b01: 6}

    for b0 in range(4):
        for b1 in range(4):
            for b2 in range(4):
                for bz in range(4):
                    idx = (b0 << 6) | (b1 << 4) | (b2 << 2) | bz
                    for block_id, b_syn in enumerate((b0, b1, b2)):
                        pos = block_x_map[b_syn]
                        if pos is not None:
                            lut_x[idx, block_id * 3 + pos] = 1
                    z_pos = block_z_map[bz]
                    if z_pos is not None:
                        lut_z[idx, z_pos] = 1

    return StabilizerCode(
        name="[[9,1,3]] Shor Code",
        short_name="Shor-9",
        n=n, k=1, d=3,
        generator_strs=gens,
        logical_x_str=lx_str,
        logical_z_str=lz_str,
        Hx=Hx, Hz=Hz,
        Lx_x=Lx_x, Lx_z=Lx_z,
        Lz_x=Lz_x, Lz_z=Lz_z,
        lut_x=lut_x, lut_z=lut_z,
    )


def get_all_codes() -> List[StabilizerCode]:
    """按码长顺序返回三种经典单纠错稳定子码。"""
    return [five_qubit_code(), steane_code(), shor_code()]
