# Cover Letter — Journal of Scientific Computing (Springer)

**To:** Prof. Chi-Wang Shu, Editor-in-Chief, and Editorial Board, *Journal of Scientific Computing*  
**Manuscript Title:** *Inertia-Certified Reuse and Repair of GenEO Coarse Spaces for Sequences of High-Contrast Problems*  
**Article Type:** Original Paper (MSC 2020: 65N55, 65F08, 65F15, 65N22)  

Dear Prof. Shu and Editorial Board,

Please consider the manuscript *"Inertia-Certified Reuse and Repair of GenEO Coarse Spaces for Sequences of High-Contrast Problems"* for publication as an Original Paper in the *Journal of Scientific Computing*. This work is original, has not been published previously, is not under consideration elsewhere, and is approved for submission by the sole author.

---

### 1. Motivation and Fit with *Journal of Scientific Computing*
Two-level overlapping Schwarz preconditioners equipped with GenEO (Generalized Eigenproblems in the Overlap) spectral coarse spaces—an active research topic in the *Journal of Scientific Computing* (e.g., Bootland, Dolean, Nataf, and Tournier, *J. Sci. Comput.* 105:67, 2025)—guarantee contrast-independent convergence for multiscale high-contrast elliptic PDEs and heterogeneous linear elasticity. However, repeatedly solving localized generalized eigenvalue problems (GEVPs) on every subdomain dominates setup time in multi-query scientific computing workflows (parametric sweeps, time stepping, and inverse problems). Reusing cached coarse bases from prior queries or surrogate predictors can amortize setup cost, but uncertified reuse carries a critical vulnerability: silently omitting even a single newly emerging high-contrast interface mode destroys the two-level spectral guarantee and causes Krylov stagnation.

Building upon abstract GenEO theory (Spillane et al., 2014; Spillane, 2025), algebraic two-level Schwarz methods (Al Daas et al., 2023, 2025), Gould's bordered inertia theorem (1985), and Haynsworth inertia additivity (1968), we introduce **CR-Adapt**: an algebraic inertia-certification, pre-smoothing, and targeted repair framework that decides—without computing eigenvectors—whether any candidate subdomain basis satisfies the exact GenEO threshold $\tau$, returns the exact count of missing deficit modes $n_e$, and repairs only deficient subdomains while preserving tight Balanced Two-Level Additive Schwarz preconditioning bounds.

---

### 2. Core Mathematical and Algorithmic Contributions
1. **Neumann Local Operators & Tight BAS Condition Bound (Lemma 3.2, Theorem 3.4):** For 2D and 3D symmetric diagonally dominant M-matrix (SDDM) scalar discretizations (with $\mathcal{O}(\operatorname{nnz}(A_i))$ graph-component kernel extraction) and elementwise SPSD finite element assemblies (analytic $n_0 = 3$ rigid-body modes for 2D linear elasticity), we prove an exact energy partition lemma and the tight Balanced Two-Level Additive Schwarz bound $\kappa(M_{\mathrm{BAS}}^{-1} A) \le k_c k_m \tau_{\max}$.
2. **Bordered Matrix Inertia Certificate & Sparse Haynsworth Engine (Theorems 4.1 and 4.3, Corollary 4.2):** Applying Gould's bordered inertia theorem to a single power-of-2 equilibrated symmetric indefinite saddle-point matrix $\mathcal{K}_i(\tau)$ certifies $\hat{\tau}_i(W_i) \le \tau$, counts exact missing modes $n_e$, and yields an exact rank oracle $r_i^*$. For large 2D/3D subdomains ($n_i > 400$), our Haynsworth inertia engine (Intel MKL PARDISO `mtype=-2`) eliminates the $\mathcal{O}(n_i^3)$ dense bottleneck and outperforms PARDISO-backed shift-invert ARPACK and genuinely warm-started preconditioned LOBPCG (5% $A$-norm perturbation, equal rank $r_i^+ = k = 6$) up to $n_i = 10{,}648$ on Dirichlet-pinned subdomains (and on floating $n_0 = 1$ subdomains against ARPACK in 2D/3D and against synthetic warm-start LOBPCG in 3D, with near-parity in 2D).
3. **Audited Floating-Point Stability & Conservative Guard Margin (Theorem 5.1, Proposition 5.2):** Combining Weyl's perturbation theorem with observed Bunch--Kaufman pivot growth $\rho_{\mathrm{obs}}$, $H_i$ and border-block $C_i$ assembly cancellation bounds, and $\mathrm{rcond}_1$ (augmented on the PARDISO Haynsworth path by a 2-step Hager--Higham estimator, product Schur-cancellation monitoring, and the strict $r'\times r'$ saddle-block inverse lower bound $\max(\|S_i^{-1}\|_2, \|X S_i^{-1}\|_2)$) yields a sharp stability diagnostic audited against exact reconstructed backward errors and Rump's verified SPD test up to contrast $\gamma = 10^{12}$ ($0.0\%$ false negatives in E7 tests), paired with a conservative guard-margin fail-safe proposition providing a safety buffer under near-threshold eigenvalue clustering within double-precision conditioning limits.
4. **General Rank-$r$, Contrast-Independent $s$-Step Angle Bound & Shared Sparse Repair (Theorem 6.1, Algorithm 1):** We prove that $s \ge 1$ steps of sparse exact bordered saddle-point block power ($T_i := (\widetilde{A}_i|_{U_i})^{-1}(B_i|_{U_i})$ with exact $B_i$-orthogonal projection onto $U_i$) eliminate the $\mathcal{O}(\gamma^{-1/2})$ collapse of the critical pass angle uniformly across all $r$ target modes ($\Phi_1 \le \lambda_{r+1}/4$, independent of $\gamma$, yielding a $115\times$ critical-angle gain), while reusing the identical sparse bordered factorization for deflated block-Krylov repair.

---

### 3. Reproducible Numerical Evidence
In accordance with the *Journal of Scientific Computing*'s reproducibility standards, all source code, unit tests (93/93 passing), tables, TrueType-embedded vector PDF figures (`pdf.fonttype=42`), and inline metrics are openly archived at https://github.com/LiHuan02/CR-Adapt-GenEO and generated automatically from a single JSON benchmark log under single-threaded BLAS/MKL across 11 experiments (E1–E11):
- **Exact Algebraic Verification (E1):** $100.0\%$ exact agreement with full-space GEVPs on $200$ independent random high-contrast PDEs for certification, deficit counts, and rank oracle dimensions.
- **2D & 3D Sparse Haynsworth Scaling (E5):** Equal-rank ($r_i^+ = k = 6$) MKL PARDISO benchmarks up to $n_i = 10{,}000$ (2D) and $n_i = 10{,}648$ (3D) achieve $4.32\times$ (2D) and $2.49\times$ (3D) speedups over PARDISO shift-invert ARPACK and $1.46\times$ (2D, rising to $6.54\times$ under a real $5\%$ lognormal physical perturbation) and $2.68\times$ (3D) over $5\%$ $A$-norm warm-started LOBPCG (and $2.67\times$/$3.56\times$ vs.\ ARPACK and $1.06\times$/$1.90\times$ vs.\ synthetic LOBPCG on floating $n_0 = 1$ subdomains).
- **3D Weak Scaling & Sequential Topology-Jump Sequence (E10):** Flat $22$--$24$ PCG iterations across $M \in \{8, 27, 64\}$ up to $48^3 = 110{,}592$ DOFs ($\gamma = 10^6$, $1.11\times$--$1.25\times$ vs.\ fresh sparse GenEO and $1.14\times$--$1.19\times$ vs.\ warm-started LOBPCG), plus an 8-step 3D sequential multi-event topology-jump sequence ($95.2\%$ post-initialization immediate pass rate with BP1, $1.25\times$ cumulative speedup vs.\ fresh sparse GenEO and $1.20\times$ vs.\ warm-started LOBPCG).
- **2D Composite Elasticity & Adversarial Bridging Counterexample (E6, E11):** Converges in $13$--$15$ iterations on high-contrast plane-strain elasticity ($\nu \in \{0.35, 0.48\}$) where rigid-body-equipped PyAMG-SA stalls (relative $A$-error up to $4.51 \times 10^{-2}$), and defeats coefficient-norm heuristic triggers on a thin-fracture percolation counterexample ($1.24\%$ local Frobenius perturbation causes a $4.2\times$ PCG blowup vs.\ CR-Adapt while CR-Adapt repairs all $12/16$ affected subdomains with $0/20$ true false negatives and $20/20$ guard-band captures).

We also transparently discuss regimes where single-threaded AMG or post-detection caching remain faster and outline distributed-memory MPI and unstructured 3D elasticity extensions. We believe this combination of rigorous domain decomposition analysis, audited finite-precision linear algebra, and fully reproducible scientific software makes this manuscript an ideal fit for the *Journal of Scientific Computing*.

---

### 4. Declarations
- **Competing Interests:** The author has no relevant financial or non-financial interests to disclose.
- **Funding:** The author declares that no funds, grants, or other support were received during the preparation of this manuscript.
- **Authorship & Originality:** This manuscript is original, has not been published previously, is not under consideration elsewhere, and is approved for submission by the sole author.
- **Code and Data Availability:** All source code, unit tests, benchmark scripts, and experimental data are openly available at https://github.com/LiHuan02/CR-Adapt-GenEO.

Sincerely,

**Huanhuan Li** (Corresponding Author)  
School of Mathematics and Statistics, Wuhan University  
Wuhan 430072, China  
Email: huanli@whu.edu.cn  
ORCID: https://orcid.org/0009-0006-6822-3499  
Code Repository: https://github.com/LiHuan02/CR-Adapt-GenEO
