# DTWA Hamiltonian Solver



This repository contains numerical simulations of the CTACT and OAT (One-Axis Twisting) spin Hamiltonians using the Discrete Truncated Wigner Approximation (DTWA), accelerated with the JAX library.



## Repository Structure



```text

.

├── effective/

│   ├── ctact_jax.py

│   └── oat_jax.py

└── exact/

    ├── dtwa.py

    ├── coefficients.py

    └── matrices.py

```



## Directory Overview



### `effective/`

Contains JAX-based implementations for simulating the effective dynamics of the two Hamiltonians:

* **`ctact_jax.py`** — Simulation of the effective CTACT Hamiltonian.

* **`oat_jax.py`** — Simulation of the effective OAT Hamiltonian.



### `exact/`

Contains the Discrete Truncated Wigner Approximation (DTWA) framework for simulating the exact terms of both Hamiltonians:

* **`dtwa.py`** — Core DTWA solver handling the exact terms for both the CTACT and OAT Hamiltonians. Imports interaction decompositions and basis utilities from the supporting modules below.

* **`coefficients.py`** — Defines the Hamiltonian interaction terms decomposed into the Gell-Mann matrix basis.

* **`matrices.py`** — Provides utilities for:

  * Constructing the proper Gell-Mann matrix basis.

  * Transforming matrices from the canonical Gell-Mann basis into the form used in this implementation.

  * Initial state preparation, including generating a specified number of initial trajectories for DTWA sampling.



## Installation



Install the required dependencies via `pip`:



```bash

pip install numpy scipy sympy jax matplotlib tqdm

```



## Usage



Run the effective JAX-accelerated simulations:



```bash


python3 effective/oat_jax.py <s> <log10(N)> <q>

python3 effective/ctact_jax.py <s> <log10(N)> <q>

```



Run the exact DTWA solver:



```bash

python3 exact/dtwa.py <s> <log10(N)> <q> <n_t> <T> <name>

```



## Physics Behind the Software



The main idea of the DTWA program is to simulate the evolution of the Gell-Mann operators in the Heisenberg picture [2]. Since they form a complete basis for the spin system, any operator can be constructed in terms of Gell-Mann operators. The core approximation of the method is to sample a statistical ensemble of eigenvalues of the Gell-Mann operators rather than evolving the full matrix representation. A single set of real numbers representing the entire basis is called a trajectory, and each trajectory is evolved classically. Averaging over trajectories yields the expectation value of the desired observable.



### Gell-Mann Matrices



The standard Gell-Mann implementation is used [1]. However, this choice of basis leads to negative sign problems. This can be easily overcome by rotating the basis so that the exact spin matrices $`S_x`$, $`S_y`$, and $`S_z`$ are part of the new basis. This also means that the basis is not orthonormal—the normalization factor is instead absorbed into the commutation relations. These preliminaries are handled in **`matrices.py`**.



Any two-body interaction Hamiltonian can be written in the form:



```math

\hat{H} = \sum_j \sum_\sigma h_\sigma \hat{\Lambda}_j^\sigma + \frac{1}{2} \sum_{i \ne j} \sum_{\sigma, \mu} v_{\sigma \mu} \hat{\Lambda}_i^\sigma \hat{\Lambda}_j^\mu + \mathrm{const},

```



where $`h_\sigma = \mathrm{Tr}(\hat{h}\Lambda^\sigma)`$ for the one-body light shift $`\hat{h}`$, and $`v_{\sigma \mu}`$ are the expansion coefficients of the two-body interaction.



Operators undergo the standard Heisenberg evolution equation:



```math

\hbar \frac{d\lambda_j^\sigma}{dt} = \sum_{\mu, \nu} f_{\sigma \mu \nu} \frac{\partial H}{\partial \lambda_j^\mu} \lambda_j^\nu,

```



where $`f_{\sigma \mu \nu}`$ is the antisymmetric structure constant.



### Hamiltonians



The general form of the Hamiltonian is given by:



```math

\hat{H} = \hat{H}_{\mathrm{SMA}} + \hat{H}_{\mathrm{beam}}

```



where $`\hat{H}_{\mathrm{SMA}}`$ is the contact interaction in the single-mode approximation defined in [3]. This interaction is trivial for spin-1: $`\hat{H}_{\mathrm{SMA}} = -\frac{1}{2N} \hat{S}^2`$ (the same form is used for spin-8, as no interaction structure constants have been measured for it). For spin-2, $`{}^{87}\mathrm{Rb}`$ is simulated by default, and for spin-3, $`{}^{52}\mathrm{Cr}`$ is used with coefficients from [3].



$`\hat{H}_{\mathrm{beam}}`$ is the laser beam interaction term:



```math

\frac{\hat{H}_{\mathrm{beam}}}{c} = \frac{1}{c} \sum_{m, n} \hat{a}_m^\dagger \left[q^{(1)}_{\mathrm{opt}}(f_y^2)_{mn} + q^{(2)}_{\mathrm{opt}}(f_z^2)_{mn}\right] \hat{a}_n

```



For OAT simulations, $`q^{(1)}_{\mathrm{opt}} = 0`$ and the interaction reduces to a quadratic Zeeman term. For CTACT simulations, $`q^{(2)}_{\mathrm{opt}} = -q^{(1)}_{\mathrm{opt}}`$.



### Probabilities



The probability for an initial state is evaluated over the eigenvectors of the Gell-Mann matrices:



```math

\Lambda^\sigma = \sum_\alpha a^\sigma_\alpha |x^\sigma_\alpha\rangle\langle x^\sigma_\alpha|

```



```math

p_\alpha^\sigma = \mathrm{Tr}(\hat{\rho}_j |x_\alpha^\sigma\rangle\langle x_\alpha^\sigma|)

```



for the corresponding eigenvalue $`a^\sigma_\alpha`$.



## References



1. R. A. Bertlmann and P. Krammer, *Bloch vectors for qudits*, Journal of Physics A: Mathematical and Theoretical **41**, 235303 (2008).

2. J. Schachenmayer, A. Pikovski, and A. M. Rey, *Many-body quantum spin dynamics with Monte Carlo trajectories on a discrete phase space*, Phys. Rev. X **5**, 011022 (2015).

3. Y. Kawaguchi and M. Ueda, *Spinor Bose–Einstein condensates*, Physics Reports **520**, 253 (2012).
