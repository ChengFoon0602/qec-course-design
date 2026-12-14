# QEC Course Design — Stabilizer Codes, Surface Code Threshold & Correlated Noise

 Quantum error correction course project: an $F_2$ symplectic simulator for `[[5,1,3]]`, `[[7,1,3]]`, `[[9,1,3]]` stabilizer codes, plus a planar surface code ($d = 3, 5, 7, 9$, single-sector X-error code-capacity model) with a minimum-weight MWPM decoder (deterministic tie-breaking), finite-size scaling threshold fit and localized-burst analysis. The experiment design was revised (2026-12-14) to remove circular reasoning identified in audit: no hard-coded threshold/floor/collapse points; see docs/final_report.md.

> **Status**: all four phases completed (2026-12-13). This repo is the existing foundation for a proposed neural-decoder extension targeting correlated noise — see the [Decentralize AI Hackathon proposal](https://github.com/ChengFoon0602) write-up. The extension itself is NOT in this repo yet.

## Highlights

- **Error discretization verified at machine precision**: full-statevector evolution under arbitrary continuous single-qubit rotations collapses to discrete Pauli errors under syndrome projection; minimum recovery fidelity `1.000000000000000` (rounded; raw values in JSON), probability-conservation error $\le 5.55 \times 10^{-16}$ in the pinned environment.
- **Exact low-noise scaling**: analytically derived $c_2 = \{10, 49/3, 16\}$ matched by stratified conditional Monte Carlo; log-log slopes `1.9992 / 1.9987 / 1.9987` vs theory `2.0`; breakeven points `13.76% / 8.11% / 8.48%`.
- **Correlated noise (three-layer argument)**: $p_{\mathrm{corr}}$ is an independent parameter evaluated exactly by joint-count enumeration. Theorem layer: *if* $p_{\mathrm{corr}} = \eta p$, the exponent degrades $O(p^2)\to O(p)$ with crossover $p^*=(c_1/c_2)\eta$ — a consequence of the assumption, with $p_{\mathrm{corr}}\propto p^2$ (no degradation) and $p_{\mathrm{corr}}=\mathrm{const}$ (floor) controls. Mechanism layer (`src/p4_scaling_evidence.py`): a common-mode fractional control-error Hamiltonian $U(\delta)=\exp[-i\delta((\Theta/2)\sum X_i+(\beta/2)\sum_{\langle ij\rangle}Z_iZ_j)]$ makes the per-edge $ZZ$ Pauli probability *emerge* as $p_{\mathrm{corr,eff}}=\rho^2p$ ($\rho=0.15$, $\eta_{\mathrm{eff}}=0.0225$); $\alpha_{\mathrm{eff}}$ transitions $1.06\text{–}1.11$ at $p=10^{-4}$ to $1.66\text{–}1.82$ at $p=10^{-2}$ across the three codes. Quantitative layer: 36-curve scaling collapse (alpha RMS residual $0.020$), out-of-sample prediction, and competing-hypothesis fits on microscopic-model observations giving $\gamma=1.03\ [0.85,1.19]$ (excluding $\gamma=0,2$; $\Delta\mathrm{AIC}>1000$ vs $\gamma=2$). Breakeven loss for $\eta\ge\eta_{\mathrm{crit}}=1/c_1$ is verified by exact global scan (no hard-coded collapse), with axis/layout/decoder sensitivity (Shor $c_1$: ZZ=2, XX=6, YY=8 in chain order; $10.4\%$ of layouts have $c_1^{XX}=0$) and marginal-rate benchmark reported. Real-device $\gamma$ and $\rho$ still require experimental characterization.
- **Surface code**: planar `[[2d²-2d+1, 1, d]]`, single-sector (X errors, ideal syndrome, code-capacity — not circuit-level). Finite-size scaling fit ($d=3,5,7$, 12000 shots/point) gives $p_{\mathrm{th}} = 9.69\%$ (bootstrap 95% CI $[9.50, 9.89]\%$, $\nu=1.61$), below the 10.31% literature reference line and the pairwise crossings (9.88/10.01/10.23%); the offset indicates unabsorbed finite-size corrections at $d\le7$, so this is not claimed as a reproduction of the asymptotic threshold. At $p=3.5\%$, $\Lambda = 2.36\,[2.20,2.53]$, $2.94\,[2.62,3.30]$, $2.36\,[1.97,2.83]$. Fixed-radius localized disk bursts ($r=1.0,1.5$) show **no distance-independent floor** (conditional failure falls 37.8%→1.4% from $d=3$ to $9$ for $r=1.5$); the old full-row injection is kept only as a logical-operator identity control.

## Structure

```
.
├── README.md                       # this file
├── docs/
│   ├── 01_theory_notes.md          # error discretization + stabilizer algebra
│   ├── 02_phase2_iid_theory.md     # i.i.d. scaling law derivation
│   ├── 03_phase3_correlated_theory.md # correlated noise derivation
│   └── final_report.md             # full report: 4 experiments, Willow benchmark, pitfall appendix
├── src/
│   ├── stabilizer_codes.py         # F2 symplectic engine + 5/7/9 qubit codes + LUT decoder
│   ├── p1_circuit_verify.py        # Phase 1: statevector verification
│   ├── p2_iid_scaling.py           # Phase 2: i.i.d. threshold & breakeven scan
│   ├── p3_correlated_noise.py      # Phase 3: correlated-noise degradation
│   └── p3_surface_code_mwpm.py     # Phase 3 bonus: planar surface code, MWPM, threshold & burst floor
└── results/
    ├── data/*.json                 # raw outputs from every experiment
    └── figures/*.pdf / *.png       # 300 DPI plots, vector + bitmap
```

## Reproduce

Requirements: Python 3.12; pinned versions in `requirements.txt` (`numpy`, `scipy`, `matplotlib`, `networkx`). Decoder tie-breaking can depend on numpy/networkx versions, hence the pin.

```bash
python src/p1_circuit_verify.py
python src/p2_iid_scaling.py
python src/p3_correlated_noise.py
python src/p3_surface_code_mwpm.py
python src/p4_scaling_evidence.py
```

All scripts use fixed seeds and write outputs (raw counts, CIs, metadata) into `results/`. Measured runtimes in the pinned environment: p1 ~0.3 s, p2 ~8 s, p3 correlated ~14 s, p3 surface code ~3 min 15 s, p4 scaling evidence ~1 min 52 s. Figures are regenerated at 300 DPI in both PDF and PNG.

## Proposed extension (not implemented here)

Turn this into a benchmarked neural decoder for correlated QEC noise: Stim circuit-level sampling, a neural decoder trained on correlated bursts, MWPM/Union-Find baselines on identical syndromes, p50/p99 latency metrics, cross-noise generalization tests, and a containerized one-command benchmark. Trained weights and datasets would be archived on Arweave. Compute for the bursty training workload is the subject of a Nosana decentralized-GPU credit claim.

## Reference

Acharya et al. (Google Quantum AI), *Quantum error correction below the surface code threshold*, Nature / arXiv:2408.13687 (2024).

Course: Quantum Computing, South China University of Technology, 2026.
