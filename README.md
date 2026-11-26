# Effective & Exact (DTWA) Hamiltonian Simulations



This repository contains numerical simulations of the CTACT and OAT Hamiltonians, organized into two main approaches: effective Hamiltonian simulations accelerated with JAX, and exact-term simulations using the Discrete Truncated Wigner Approximation (DTWA).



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



## References



1. J. Schachenmayer, A. Pikovski, and A. M. Rey, *Many-body quantum spin dynamics with Monte Carlo trajectories on a discrete phase space*, Phys. Rev. X **5**, 011022 (2015).

2. Y. Kawaguchi and M. Ueda, *Spinor Bose–Einstein condensates*, Physics Reports **520**, 253 (2012).
