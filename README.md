# DFT MACE something something

Made this thingy to learn introductory QM and computational quantum chemistry, a MACE recreation combined with DFT inspired energy calculation from precomputed atomic pair integrals.

## Method overview

The workflow has two stages:

1. **Preprocessing:** For each ordered element pair and each
   internuclear distance, PySCF evaluates selects the furthest out orbitals and calculates pairwise core hamiltonian and "coulomb" integrals
2. **Model:** A MACE type model performs equivariant message passing and finally projects values to low rank P matrix to interact with and compute energy from spline matrices.

Graph courtesy of Chat Gerald Patrick Thomas

```text
atomic numbers + positions
          │
          ├── radius graph ──► distances and directions
          │                         │
          │                         ├── spline table ──► H, J
          │                         │
          └── equivariant interactions ──► edge invariants ──► U, V ──► P
                                                                    │
                                                        sum P · (H + J)
                                                                    │
                 atomic references + node term + auxiliary pair term
                                      │
                                      └──► molecular energy ──∂/∂R──► forces
```

## Spline generation

### Fixed-width valence basis

`extract_valence_basis` retrieves the requested basis from Basis Set Exchange,
splits combined shells such as Pople S/P shells into separate contractions, and
keeps the last `n_shells` contractions (not shells (maybe I shouldn't have named it that)).The default is four contractions per element from 6-31G.

Elements with fewer contractions are padded with zero coefficient ghost s
shells. The shell list is sorted by angular momentum before it is passed to PySCF so the model's
shell indices agree with PySCF's internal shell order.


### Two-center geometry and integral channels

For each ordered pair `(Z_A, Z_B)`, atom A is placed at the origin and atom B at
`(0, 0, R)` in Angstrom. The bond therefore defines the local z axis. PySCF
computes

$$
H_{\mu\nu}(R) = T_{\mu\nu}(R) + V^{\mathrm{nuc}}_{\mu\nu}(R)
$$

and the diagonal two-electron proxy

$$
J_{\mu\nu}(R) = (\mu\mu\mid\nu\nu).
$$

`J` is only one selected electron-repulsion integral per shell/component pair.
It is not the usual Coulomb matrix
$$J_{\mu\nu}[P]=\sum_{\lambda\sigma}P_{\lambda\sigma}
(\mu\nu\mid\lambda\sigma)$$.

Up to three real-spherical representative channels are retained:

| Channel index | Label | Representative component for a z-aligned bond |
| ---: | --- | --- |
| 0 | sigma | s, pz, or dz2 |
| 1 | pi | px or dxz |
| 2 | delta | dx2-y2 |

Only channels available to both shells are populated. The mapping follows
[PySCF's documented real-spherical AO ordering](https://pyscf.org/user/gto.html#ordering-of-basis-functions).
The generator currently supports s, p, and d shells.

An overlap table `S` can also be emitted with `--include-overlap`, but the
current model energy does not consume it.

### Cubic coefficient table

The default distance grid contains 120 points from 0.5 to 5.0 Angstrom, giving
119 intervals. For each scalar sequence, SciPy's `CubicSpline` stores four
coefficients in descending polynomial order:

$$
f(R) = c_0\Delta R^3 + c_1\Delta R^2 + c_2\Delta R + c_3,
\qquad
\Delta R = R-R_i.
$$

For each field, the saved dense tensor has shape

```text
[Z_max + 1, Z_max + 1, K, K, 3, interval_count, 4]
```

The first two axes are indexed directly by atomic number. With H, C, N, and O, the new default uses `Z_max = 8`.


## Runtime model

### Spline lookup

For an edge distance `R`, `ValenceSplines` clamps the value to the tabulated
domain, computes, `H`, `J`, or `S` matrices.

### MACE Summary

Atoms begin with learned scalar element embeddings. Higher order irreducible
representation channels are initialized to zero and populated by equivariant
tensor products between source node features and spherical harmonics of edge
directions. A radial Bessel basis and source/target scalar embeddings make 
tensor product weights.

### Learned density proxy P

The final equivariant tensor product emits scalar edge invariants. Two linear
projections produce factors

```text
U, V: [edge, K, density_rank, 3]
```

and the model forms

$$
P^{(e)}_{abm} = \sum_r U^{(e)}_{arm}V^{(e)}_{brm}.
$$

Thus `P` has shape `[edge, K, K, 3]`, matching the spline `H` and `J`
tensors. The edge contribution includes the smooth cutoff envelope used by the
radial features:

$$
E_e = C(R_e)\sum_{abm}P^{(e)}_{abm}
\left(H^{(e)}_{abm}+J^{(e)}_{abm}\right).
$$

`C(R)` and its first two derivatives go continuously to zero at the graph
cutoff, avoiding an energy jump when an edge leaves the neighbor graph.

`P` is learned independently for each directed graph edge. It is not constrained
to be proper Hermitian or anything. No SCF or proper DFT solving loop happens.

### Aux energy terms and forces

The complete molecular prediction is

$$
E = E_{\mathrm{reference}} + E_{\mathrm{node}}
  + E_{P(H+J)} + E_{\mathrm{aux}}.
$$

- `E_reference` is a learned element baseline energy initialized by least squares
  from molecular compositions and target energies.
- `E_node` is a scalar neural readout from the final node features.
- `E_P(H+J)` is the spline and projection based compution.
- `E_aux` is a small learnable ZBL short range repulsion + damped
  dispersion heuristic with a smooth cutoff (simple aux energy)

Forces are calculated by automatic differentiation:

$$
\mathbf F_i = -\frac{\partial E}{\partial \mathbf R_i}.
$$


## Setup and use

Make a table like:

```bash
python -m pip install numpy scipy pyscf basis-set-exchange
python contractedgen2.py \
  --elements 1 6 7 8 \
  --basis 6-31g \
  --shell-count 4 \
  --r-min 0.5 \
  --r-max 5.0 \
  --num-points 120 \
  --output pairwise_splines_valence.npy
```

Then run the notebook in colab (or not for extra pain).