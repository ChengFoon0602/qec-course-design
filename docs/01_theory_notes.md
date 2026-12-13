# Phase 1 理论基础：稳定子形式、错误离散化与三种经典单纠错码

> **对应教材**：Kaye, Laflamme, Mosca, *An Introduction to Quantum Computing*, Chapter 10  
> **物理目标**：建立严谨的稳定子群与二元辛表示数学框架，证明连续单比特误差的离散化原理，并明确 `[[5,1,3]]`、`[[7,1,3]]`、`[[9,1,3]]` 三种码的生成元、逻辑算符与简并特性。

---

## 1. Pauli 群与二元辛表示（Binary Symplectic Formalism）

$n$ 量子比特 Pauli 群 $\mathcal{G}_n$ 由单比特 Pauli 算符 $\{I, X, Y, Z\}$ 的 $n$ 重张量积附加整体相位 $\{\pm 1, \pm i\}$ 生成。忽略整体相位时，任意 Pauli 算符 $P \in \mathcal{G}_n$ 可唯一映射为二元有限域 $\mathbb{F}_2 = \{0, 1\}$ 上的 $2n$ 维行向量：

$$v(P) = \bigl(x_0, x_1, \dots, x_{n-1} \;\big|\; z_0, z_1, \dots, z_{n-1}\bigr) \in \mathbb{F}_2^{2n}$$

其中第 $j$ 位规则为：$I \mapsto (0|0)$、$X \mapsto (1|0)$、$Z \mapsto (0|1)$、$Y = iXZ \mapsto (1|1)$。

两个 Pauli 算符 $P, Q$ 的对易关系完全由其二元向量的**辛内积（Symplectic Inner Product）**决定：

$$\langle v(P), v(Q) \rangle_{\mathrm{s}} \equiv v(P)\,\Omega\,v(Q)^T = \left(x_P \cdot z_Q + z_P \cdot x_Q\right) \bmod 2, \qquad \Omega = \begin{pmatrix} 0 & I_n \\ I_n & 0 \end{pmatrix}$$

* $\langle v(P), v(Q) \rangle_{\mathrm{s}} = 0 \iff [P, Q] = 0$（对易）；
* $\langle v(P), v(Q) \rangle_{\mathrm{s}} = 1 \iff \{P, Q\} = 0$（反对易）。

---

## 2. 稳定子码定义与码空间结构

一个 $[[n, k, d]]$ 稳定子码由 $\mathcal{G}_n$ 的一个阿贝尔子群 $\mathcal{S}$（满足 $-I \notin \mathcal{S}$）定义，其由 $r = n - k$ 个相互独立且两两对易的生成元 $\{g_1, g_2, \dots, g_r\}$ 生成：

1. **码空间（Codespace）**：所有生成元的 $+1$ 共同本征子空间，维数为 $2^k$：
   $$\mathcal{C} = \bigl\{ |\psi\rangle \in (\mathbb{C}^2)^{\otimes n} \;\big|\; g_j |\psi\rangle = |\psi\rangle,\; \forall j = 1, \dots, r \bigr\}$$
   其正交投影算符为：
   $$\Pi_{\mathcal{C}} = \frac{1}{2^r} \prod_{j=1}^{r} (I + g_j)$$
2. **校验矩阵与对易约束**：将 $r$ 个生成元的二元表示堆叠为校验矩阵 $H = [H_x \mid H_z] \in \mathbb{F}_2^{r \times 2n}$，阿贝尔性与独立性等价于：
   $$H_x H_z^T + H_z H_x^T \equiv 0 \pmod{2}, \qquad \mathrm{rank}_{\mathbb{F}_2}(H) = n - k$$
3. **伴随式（Syndrome）**：当发生 Pauli 错误 $E$（二元向量 $e = (e_x \mid e_z)$）时，第 $j$ 个生成元满足 $g_j E |\psi\rangle = (-1)^{s_j} E |\psi\rangle$，其中 $r$ 位伴随式向量为：
   $$s(e) = \bigl(H_x e_z^T + H_z e_x^T\bigr) \bmod 2 \in \mathbb{F}_2^r$$
4. **逻辑算符与码距**：对 $k=1$ 编码，逻辑算符 $\bar{X}, \bar{Z} \in N(\mathcal{S}) \setminus \mathcal{S}$（属于中心化子但不属于稳定子群），满足：
   $$[g_j, \bar{X}] = [g_j, \bar{Z}] = 0, \qquad \{\bar{X}, \bar{Z}\} = 0$$
   码距 $d$ 定义为 $N(\mathcal{S}) \setminus \mathcal{S}$ 中非平凡逻辑算符的最小权重，可保证纠正任意权重不超过 $t = \lfloor (d-1)/2 \rfloor$ 的错误。本文三种编码均有 $d = 3$，即单纠错能力 $t = 1$。

---

## 3. 错误离散化定理（Discretization of Errors）

连续相干误差（如微波脉冲过旋、环境退相位）看似有无穷多个连续自由度，但量子纠错只需针对离散 Pauli 基 $\{I, X, Y, Z\}$ 设计恢复协议即可。证明如下：

设初始编码态 $|\psi_L\rangle \in \mathcal{C}$，第 $q$ 个物理比特遭受**任意连续单比特误差算符** $U_q$（例如绕轴 $\hat{n}$ 旋转角度 $\theta$ 的酉演化 $U_q = \exp(-i\frac{\theta}{2}\hat{n}\cdot\vec{\sigma}_q)$，或任意 Kraus 算符）。因 Pauli 矩阵构成 $2\times 2$ 矩阵空间的完备基，必可展开为：

$$U_q |\psi_L\rangle = \bigl(c_0 I_q + c_1 X_q + c_2 Y_q + c_3 Z_q\bigr)|\psi_L\rangle = \sum_{\mu=0}^{3} c_\mu E_{q,\mu} |\psi_L\rangle$$

对所有 $r$ 个稳定子生成元执行联合投影测量，对应于伴随式 $s \in \mathbb{F}_2^r$ 的投影算符为：

$$P_s = \frac{1}{2^r}\prod_{j=1}^{r}\bigl(I + (-1)^{s_j} g_j\bigr), \qquad \sum_{s \in \mathbb{F}_2^r} P_s = I$$

由于每个离散错误 $E_{q,\mu}$ 都具有确定的伴随式 $s(E_{q,\mu})$，有 $P_s E_{q,\mu}|\psi_L\rangle = \delta_{s,\,s(E_{q,\mu})} E_{q,\mu}|\psi_L\rangle$。因此：

* **非简并情形**（如 5 比特码、7 比特码中不同单比特 Pauli 错误具有互异伴随式）：测得伴随式 $s = s(E_{q,\mu})$ 的概率为 $p(s) = |c_\mu|^2$，测量后态矢量**瞬间坍缩**为单一离散错误态：
  $$|\phi_s\rangle = \frac{P_s U_q |\psi_L\rangle}{\sqrt{p(s)}} = e^{i\arg(c_\mu)} E_{q,\mu} |\psi_L\rangle$$
  随后施加恢复算符 $R_s = E_{q,\mu}^\dagger$，即精确还原 $|\psi_L\rangle$（保真度 $F = 1$）。
* **简并情形**（如 9 比特 Shor 码的同块内 $Z$ 错误）：若多个单比特错误 $E_a, E_b$ 产生同一伴随式 $s$，因 $E_a^\dagger E_b \in \mathcal{S}$，它们对码空间作用完全等价（$E_a|\psi_L\rangle = E_b|\psi_L\rangle$），施加同一恢复算符 $R_s = E_a^\dagger$ 后仍能以保真度 $F = 1$ 精确还原 $|\psi_L\rangle$。

> **物理本质**：伴随式测量将连续的模拟误差投影到有限维离散 Pauli 错误本征态上，且完全不读取逻辑振幅 $(\alpha, \beta)$ 的任何信息，从而在不破坏量子叠加态的前提下完成纠错。

---

## 4. 三种经典单纠错稳定子码构造对照

| 编码名称 | 参数 $[[n,k,d]]$ | 生成元数 $r$ | 架构类型 | 是否简并 | 物理特征 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Laflamme 最小码** | `[[5, 1, 3]]` | 4 | 非 CSS（循环对称） | 非简并（完美码） | 达到量子 Hamming 界 $1 + 3\times 5 = 2^4 = 16$，编码开销最小 |
| **Steane 码** | `[[7, 1, 3]]` | 6（3 $X$ + 3 $Z$） | CSS（自对偶 Hamming $[7,4,3]$） | 非简并 | $X$ 与 $Z$ 错误独立纠错，支持横向 Clifford 门 |
| **Shor 码** | `[[9, 1, 3]]` | 8（2 $X$ + 6 $Z$） | CSS（三比特相位×比特级联重复码） | **简并码** | 块内 $Z_i Z_j \in \mathcal{S}$ 简并，对单一轴向噪声容错强 |

### 4.1 `[[5, 1, 3]]` 五比特完美码

* **生成元**（4 个权重为 4 的循环移位生成元）：
  $$g_1 = X Z Z X I, \quad g_2 = I X Z Z X, \quad g_3 = X I X Z Z, \quad g_4 = Z X I X Z$$
* **逻辑算符**：$\bar{X} = XXXXX$，$\bar{Z} = ZZZZZ$。
* **解码规则**：15 个非零 4-bit 伴随式与 15 种单比特 Pauli 错误构成严格双射。

### 4.2 `[[7, 1, 3]]` Steane CSS 码

基于经典 $[7, 4, 3]$ Hamming 码校验矩阵（列向量依次为二进制 $1$ 到 $7$）：

$$H_{\text{Ham}} = \begin{pmatrix} 0 & 0 & 0 & 1 & 1 & 1 & 1 \\ 0 & 1 & 1 & 0 & 0 & 1 & 1 \\ 1 & 0 & 1 & 0 & 1 & 0 & 1 \end{pmatrix}$$

* **生成元**（6 个权重为 4 的生成元）：
  $$g_1 = IIIXXXX,\quad g_2 = IXXIIXX,\quad g_3 = XIXIXIX$$
  $$g_4 = IIIZZZZ,\quad g_5 = IZZIIZZ,\quad g_6 = ZIZIZIZ$$
* **逻辑算符**：$\bar{X} = X^{\otimes 7}$，$\bar{Z} = Z^{\otimes 7}$。
* **CSS 解耦解码**：$Z$-型生成元 $(g_4,g_5,g_6)$ 的 3-bit 伴随式直接以二进制给出发生 $X$ 错误的比特编号 $1\text{–}7$；$X$-型生成元 $(g_1,g_2,g_3)$ 的 3-bit 伴随式独立给出发生 $Z$ 错误的比特编号 $1\text{–}7$。因此 Steane 码在独立 $X/Z$ 通道下能同时纠正 1 个 $X$ 错误与 1 个 $Z$ 错误（即便位于不同比特上）。

### 4.3 `[[9, 1, 3]]` Shor 码

将 9 个比特划分为 3 个 3-比特子块 $B_0=(0,1,2)$、$B_1=(3,4,5)$、$B_2=(6,7,8)$，逻辑基态为 $|0_L\rangle = \bigl(\frac{|000\rangle+|111\rangle}{\sqrt{2}}\bigr)^{\otimes 3}$ 与 $|1_L\rangle = \bigl(\frac{|000\rangle-|111\rangle}{\sqrt{2}}\bigr)^{\otimes 3}$：

* **生成元**（6 个权重 2 的块内 $Z$-型 + 2 个权重 6 的块间 $X$-型）：
  $$g_1 = Z_0 Z_1,\; g_2 = Z_1 Z_2,\; g_3 = Z_3 Z_4,\; g_4 = Z_4 Z_5,\; g_5 = Z_6 Z_7,\; g_6 = Z_7 Z_8$$
  $$g_7 = X_0 X_1 X_2 X_3 X_4 X_5,\quad g_8 = X_3 X_4 X_5 X_6 X_7 X_8$$
* **逻辑算符**：$\bar{X} = Z^{\otimes 9}$，$\bar{Z} = X^{\otimes 9}$（在 $|0_L\rangle, |1_L\rangle$ 基下满足 $\bar{Z}|0_L\rangle = +|0_L\rangle, \bar{Z}|1_L\rangle = -|1_L\rangle, \bar{X}|0_L\rangle = |1_L\rangle$）。
* **简并解码与逻辑错误判定关键**：
  * 每个子块内的 2-bit $Z$-伴随式独立定位该块内的单比特 $X$ 错误（允许 3 个块同时各发生 1 个 $X$ 错误而完全无错恢复）；
  * 2-bit $X$-伴随式定位发生相位翻转 $Z$ 的子块（选各块首比特 $Z_0, Z_3, Z_6$ 作为代表恢复算符）。
  * **数值仿真核心注意**：当物理错误为 $Z_1$ 时，恢复算符为 $Z_0$，残余错误 $d = Z_0 Z_1 \ne I$，但 $Z_0 Z_1 = g_1 \in \mathcal{S}$，对码空间为恒等操作！因此在仿真中**严禁以 $d \ne 0$ 判定逻辑错误**，必须计算残余错误与逻辑算符的辛内积：
    $$\text{Logical Error} \iff \langle d, v(\bar{X})\rangle_{\mathrm{s}} = 1 \;\lor\; \langle d, v(\bar{Z})\rangle_{\mathrm{s}} = 1$$
