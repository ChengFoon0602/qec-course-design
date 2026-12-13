# QEC Course Design — Stabilizer Codes, Surface Code Threshold & Correlated Noise

 Quantum error correction course project: an $F_2$ symplectic simulator for `[[5,1,3]]`, `[[7,1,3]]`, `[[9,1,3]]` stabilizer codes, plus a planar surface code ($d = 3, 5, 7, 9$) with an exact Edmonds Blossom MWPM decoder, threshold scan and correlated-burst-noise floor analysis.

> **Status**: all four phases completed (2026-12-13). This repo is the existing foundation for a proposed neural-decoder extension targeting correlated noise — see the [Decentralize AI Hackathon proposal](https://github.com/ChengFoon0602) write-up. The extension itself is NOT in this repo yet.

## Highlights

- **Error discretization verified at machine precision**: full-statevector evolution under arbitrary continuous single-qubit rotations collapses to discrete Pauli errors under syndrome projection; minimum recovery fidelity `1.000000000000000`, probability-conservation error $\le 4.44 \times 10^{-16}$.
- **Exact low-noise scaling**: analytically derived $c_2 = \{10, 49/3, 16\}$ matched by stratified conditional Monte Carlo; log-log slopes `1.9992 / 1.9987 / 1.9987` vs theory `2.0`; breakeven points `13.76% / 8.11% / 8.48%`.
- **Correlated noise degradation**: with adjacent-pair correlation $p_{\mathrm{corr}} = \eta p$ and row-wise bursts, $p_L$ degrades from $O(p^2)$ to $O(p)$ at $p^*(\eta) = (c_1/c_2)\eta$; breakeven collapses at $\eta_{\mathrm{crit}} = 1/c_1$.
- **Surface code**: zero-dependency NumPy + NetworkX implementation of `[[2d²-2d+1, 1, d]]` with connected-cluster decomposition feeding exact branch-and-bound (small clusters) and Edmonds Blossom MWPM (>12 defects). Reproduces $p_{\mathrm{th}} \approx 10.31\%$ and suppression factor $\Lambda \in [2.22, 2.68]$; correlated bursts produce a distance-independent error floor, matching the physics behind Google Willow's $d=29$ rare-event floor.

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

Requirements: Python 3.12 with `numpy`, `scipy`, `matplotlib`, `networkx`. No external QEC libraries needed for the existing code.

```bash
python src/p1_circuit_verify.py
python src/p2_iid_scaling.py
python src/p3_correlated_noise.py
python src/p3_surface_code_mwpm.py
```

All scripts use fixed seeds and write their outputs into `results/`. Every command finishes in seconds on CPU. Figures are regenerated at 300 DPI in both PDF and PNG.

## Proposed extension (not implemented here)

Turn this into a benchmarked neural decoder for correlated QEC noise: Stim circuit-level sampling, a neural decoder trained on correlated bursts, MWPM/Union-Find baselines on identical syndromes, p50/p99 latency metrics, cross-noise generalization tests, and a containerized one-command benchmark. Trained weights and datasets would be archived on Arweave. Compute for the bursty training workload is the subject of a Nosana decentralized-GPU credit claim.

## Reference

Acharya et al. (Google Quantum AI), *Quantum error correction below the surface code threshold*, Nature / arXiv:2408.13687 (2024).

Course: Quantum Computing, South China University of Technology, 2026.
