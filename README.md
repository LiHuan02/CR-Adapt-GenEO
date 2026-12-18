# Inertia-Certified Reuse and Repair of GenEO Coarse Spaces for Sequences of High-Contrast Problems (CR-Adapt)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Template: Springer svjour3](https://img.shields.io/badge/Springer-svjour3-blue.svg)]()
[![Figures: 10/10 Vector PDF](https://img.shields.io/badge/Publication%20Figures-10%2F10%20Vector%20PDF-blue.svg)]()
[![Tests: 93/93 Passing](https://img.shields.io/badge/Tests-93%2F93%20Passing-success.svg)]()

> **Manuscript Title**: *Inertia-Certified Reuse and Repair of GenEO Coarse Spaces for Sequences of High-Contrast Problems*  
> **Target Venue**: *Journal of Scientific Computing* (Springer, formatted with official `svjour3.cls` `smallextended` + `spmpsci.bst`)  
> **Author**: Huanhuan Li (School of Mathematics and Statistics, Wuhan University, Wuhan 430072, China)

---

## Overview & Mathematical Foundations

Solving sequences of high-contrast multiscale elliptic PDEs and linear elasticity systems with extreme coefficient contrast ($\gamma \in [10^2, 10^7]$) is a central bottleneck in parametric studies, time-stepping, and inverse problems. Two-level overlapping Schwarz preconditioners with Generalized Eigenproblems in the Overlap (GenEO) coarse spaces achieve contrast-independent convergence by solving local generalized eigenvalue problems (GEVPs) on each overlapping subdomain $\Omega_i^\delta$:
$$B_i v = \lambda \widetilde{A}_i v, \qquad B_i := D_i A_i D_i,$$
and retaining modes with $\lambda > \tau$. Reusing cached coarse spaces across related queries can amortize eigensolve cost, yet uncertified reuse risks silently dropping a single high-contrast interface mode and triggering severe Krylov stagnation.

### Core Contributions of CR-Adapt

1. **Neumann-Type Local Operators, Exact Energy Partition & Tight BAS Bound (Lemma 3.2, Theorem 3.4)**:
   For symmetrically diagonally dominant M-matrix (SDDM) scalar discretizations, using Neumann-type local matrices $\widetilde{A}_i = A_i - \operatorname{diag}(s_i)$ with $\mathcal{O}(\operatorname{nnz}(A_i))$ graph-component kernel extraction in 2D and 3D ($k_m = 4$ in 2D, $k_m = 8$ in 3D) and elementwise SPSD Neumann assembly with analytic $n_{0,i} = 3$ rigid-body modes for 2D linear elasticity guarantees $\sum_{i=1}^M (R_i u)^T \widetilde{A}_i (R_i u) \le k_m u^T A u$ for all $u$ and the tight Balanced Additive Schwarz condition bound $\kappa(M_{\mathrm{BAS}}^{-1} A) \le k_c k_m \tau_{\max}$.
2. **Gould Bordered Matrix Inertia Certificate, Rank Oracle & Sparse MKL PARDISO Haynsworth Engine (Theorems 4.1 and 4.3, Corollary 4.2)**:
   For any candidate basis $W_i = [K_i, W_i^+]$ with $K_i = \operatorname{ker} \widetilde{A}_i$, threshold satisfaction $\hat{\tau}_i(W_i) \le \tau$ is certified via a single equilibrated block $LDL^T$ factorization of
   $$\mathcal{K}_i(\tau) = \begin{bmatrix} \tau \widetilde{A}_i - B_i & C_i \\ C_i^T & 0 \end{bmatrix}, \qquad C_i = \begin{bmatrix} B_i K_i & \widetilde{A}_i W_i^+ \end{bmatrix} \in \mathbb{R}^{n_i \times r'_i}.$$
   Small subdomains ($n_i \le 400$) use dense LAPACK `dsytrf`/`dsycon`, while large 2D/3D subdomains ($n_i > 400$) dispatch automatically to our sparse symmetric indefinite Haynsworth engine powered by **Intel MKL PARDISO (`mtype=-2`)**:
   $$\operatorname{In}(\mathcal{K}_i(\tau)) = \operatorname{In}(H_i(\tau)) + \operatorname{In}(-C_i^T H_i(\tau)^{-1} C_i),$$
   outperforming PARDISO shift-invert ARPACK by $4.32\times$ (2D, $n_i = 10{,}000$) and $2.49\times$ (3D, $n_i = 10{,}648$) and genuinely warm-started PARDISO LOBPCG ($5\%$ $A$-norm perturbation, equal rank $r_i^+ = k = 6$) by $1.46\times$ (2D, rising to $6.54\times$ under a real $5\%$ lognormal physical perturbation) and $2.68\times$ (3D), as well as floating $n_0 = 1$ subdomains ($2.67\times$/$3.56\times$ vs. ARPACK and $1.06\times$/$1.90\times$ vs. synthetic LOBPCG).
3. **Audited Floating-Point Stability & Conservative Guard Margin (Theorem 5.1, Proposition 5.2)**:
   Combines power-of-2 diagonal equilibration $\mathcal{K}_s = S_{\mathrm{eq}} \mathcal{K}_i S_{\mathrm{eq}}$ with a computable Weyl stability ratio $\eta_{\mathrm{Weyl}, i} < 1$ (incorporating $H_i$ and border-block $C_i$ assembly cancellation, 2-step Hager--Higham $\mathrm{rcond}_1(H_s)$, product Schur-cancellation monitoring, and strict $r'\times r'$ saddle-block inverse lower bound $\max(\|S_i^{-1}\|_2, \|X S_i^{-1}\|_2)$ on the PARDISO path), audited against exact reconstructed backward errors and Rump's verified SPD test up to $\gamma = 10^{12}$ (`0%` FN in E7), plus a conservative guard-margin fail-safe proposition ($\tau_{\mathrm{cert}} = \tau(1 - \varepsilon_{\mathrm{guard}})$) providing a safety buffer under near-threshold eigenvalue clustering within double-precision conditioning limits.
4. **Contrast-Independent $s$-Step Angle Bound & Shared Sparse Bordered Repair (Theorem 6.1, Algorithm 1)**:
   Pre-smoothing a cached basis via $s \ge 1$ sparse exact bordered saddle-point power steps ($T_i := (\widetilde{A}_i|_{U_i})^{-1}(B_i|_{U_i})$ with exact $B_i$-orthogonal projection onto $U_i$) satisfies
   $$\hat{\tau}_i(\widehat{W}^{(s)}) \le \lambda_{r+1} + \Phi_s \tan^2 \theta_{\max}, \qquad \Phi_s \le \lambda_{r+1} \frac{(2s-1)^{2s-1}}{(2s)^{2s}},$$
   eliminating the $\mathcal{O}(\gamma^{-1/2})$ collapse of the critical pass angle $\theta_{\mathrm{crit}}$ uniformly across all $r$ modes, while reusing the same sparse bordered factorization for deflated block-Krylov repair.
5. **2D & 3D High-Contrast Verification (Experiments E1–E11)**:
   - **3D Weak Scaling ($M \in \{8, 27, 64\}$, up to $48^3 = 110{,}592$ DOFs, $\gamma = 10^6$)**: Flat $22$–$24$ PCG iterations and $1.11\times$–$1.25\times$ end-to-end speedups over fresh PARDISO GenEO ($1.14\times$–$1.19\times$ over warm-start preconditioned LOBPCG), plus $95.2\%$ post-initialization immediate pass rate and $1.25\times$ cumulative speedup ($1.20\times$ vs. LOBPCG) across an 8-step 3D sequential multi-event topology-jump sequence.
   - **Adversarial Percolation Bridging Counterexample (E11)**: A $1.24\%$ local Frobenius perturbation blinds coefficient-norm heuristic triggers ($\delta_{\mathrm{heur}} \in \{2\%, 5\%, 10\%\}$) into $100\%$ silent false negatives and a $4.2\times$ PCG blowup vs. CR-Adapt ($71$ vs. $17$ iters; $4.4\times$ vs. B2's $16$ iters), while CR-Adapt repairs the exact $12/16$ affected subdomains (8 fractured + 4 overlap-halo) with $0/20$ false negatives in the Proposition 5.2 true-FN audit and $20/20$ guard-band captures.
   - **2D Composite Plane-Strain Elasticity (E6)**: Converges in $\le 15$ iterations ($\nu \in \{0.35, 0.48\}$, $E_{\max}/E_{\min} = 10^6$) where rigid-body-equipped PyAMG-SA stalls (verified by exact relative $A$-norm errors up to $4.51 \times 10^{-2}$).

---

## Repository Structure

```text
CR-Adapt-GenEO/
├── manuscript/                     # Springer svjour3 manuscript & build pipeline (JSC)
│   ├── main.tex                    # Complete Journal of Scientific Computing manuscript source
│   ├── references.bib              # Audited 41-entry BibTeX bibliography (all cited; DOIs where assigned)
│   ├── cover_letter_jsc.md         # Journal of Scientific Computing submission cover letter
│   ├── svjour3.cls                 # Official Springer Nature journal class (with svglov3.clo & spmpsci.bst)
│   ├── tables/                     # Auto-generated metrics_macros.tex & tab1..tab10.tex
│   ├── build_paper.py              # Integrity validator & pdflatex/bibtex compiler
│   ├── package_submission.py       # Springer Editorial Manager flat-ZIP & submission kit packager
│   └── main.pdf                    # Compiled JSC PDF (0 warnings, 0 overfull hboxes, 0 Type-3 fonts)
├── src/                            # Core numerical library
│   ├── sparse_inertia.py           # Intel MKL PARDISO (mtype=-2/+2) sparse Haynsworth & Hager rcond engine
│   ├── mesh3d.py                   # Vectorized 3D 7-point FD solver, OverlappingPartition3D & 3D generators
│   ├── geneo.py                    # NeumannGenEOOperator (dense + sparse shift-invert), Lemma 3.2
│   ├── certify.py                  # BorderedInertiaCertificate (dense/sparse auto-dispatch), Thm 4.1–6.1, Rump
│   ├── repair.py                   # TargetedCoarseRepairer & shared sparse bordered pre-smoothing/repair
│   ├── two_level_solver.py         # Factored sparse BalancedAdditiveSchwarzPreconditioner & PCG (Gauss–Radau)
│   ├── elasticity.py               # 2D Q1 high-contrast composite elasticity & analytic rigid-body modes
│   ├── baselines.py                # Baselines: PyAMG-SA/RBM/RS, B1/B2, Warm-LOBPCG, B4, B6, Heuristic B7
│   ├── bench.py                    # Single-thread BLAS/MKL benchmark suite (E1–E11)
│   ├── generate_tables.py          # JSON -> LaTeX macros & Tables 1–10 (100% single-source)
│   ├── paper_figures.py            # JSON -> 10 TrueType vector PDF figures (pdf.fonttype=42) + PNG previews
│   ├── overlapping_geneo.py        # 2D overlapping subdomain partitions & partition of unity
│   ├── pde_problems.py             # 2D high-contrast benchmarks (Channels, Inclusions, GRF, Percolation Bridge)
│   └── mesh.py                     # Structured 2D mesh utilities
├── tests/                          # Active unit & regression test suite (93/93 passing)
│   ├── test_audit_regressions.py
│   ├── test_baselines.py
│   ├── test_cradapt_restructured.py
│   ├── test_mesh.py
│   ├── test_mesh3d.py
│   ├── test_overlapping_geneo.py
│   ├── test_pde_problems.py
│   └── test_sparse_inertia.py
├── output/
│   ├── experiments_data.json       # Single-source empirical benchmark log (E1–E11)
│   └── paper_figures/              # Generated vector PDF figures (fig1..fig10.pdf) + PNG previews
├── pyproject.toml                  # Package & Intel MKL dependency configuration
├── uv.lock                         # Pinned lockfile for exact reproducible environment
└── README.md                       # Project documentation
```

---

## Reproduction & Verification Workflow

### 1. Environment Setup

```bash
# Exact lockfile reproduction (recommended)
uv sync --frozen --extra dev
# Or editable install in a fresh Python 3.12 virtualenv
uv venv --python 3.12
uv pip install -e ".[dev]"
```

### 2. Run Active Test Suite (93 Tests)

```bash
uv run pytest -v
```

### 3. Full JSON-to-PDF Automated Pipeline

Every number in the manuscript text, tables, and vector figures is generated automatically from `output/experiments_data.json` with single-threaded BLAS/MKL (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`):

```bash
# Step 1: Run all numerical experiments (E1–E11) -> output/experiments_data.json
python -m src.bench

# Step 2: Generate LaTeX macros and Tables 1–10 -> manuscript/tables/
python -m src.generate_tables

# Step 3: Generate 10 TrueType vector PDF figures -> output/paper_figures/
python -m src.paper_figures

# Step 4: Validate integrity and compile manuscript/main.pdf (svjour3)
python manuscript/build_paper.py

# Step 5 (Optional): Build flat Springer Editorial Manager submission bundle -> output/submission_jsc/
python manuscript/package_submission.py
```
