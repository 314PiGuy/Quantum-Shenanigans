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
                                                        sum P_H · H + P_J · J
                                                                    │
                 atomic references + node term + auxiliary pair term + edge residual
                                      │
                                      └──► molecular energy ──∂/∂R──► forces
```

## Spline generation

### Fixed-width valence basis

`extract_valence_basis` retrieves the requested basis from Basis Set Exchange,
splits combined shells such as Pople S/P shells into separate contractions, and
keeps the last `n_shells` contractions (not shells (maybe I shouldn't have named it that)).The default is four contractions per element from 6-31G.

Elements with fewer contractions use zero-padded s-shell slots in the output
table. PySCF receives only the active contractions, sorted by angular
momentum. The generator maps their integrals back to the fixed-width slots.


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

### Local neighbor products

The default `CUBIC` preset uses five interaction blocks with 48 scalar,
16 vector, 8 rank-two and 4 rank-three channels. Each block forms two
aggregates from the same cutoff-weighted edge messages. The second uses
an extra radial weight $\exp(-2r/r_c)$. Both sums are scaled by
$1/\sqrt{1+\mathrm{mean}(x^2)}$ over feature components at each node.
For scaled aggregates $A,B$, the update is $(A+Q+C)/\sqrt{3}$ with
$Q=\mathrm{TP}_2(A,B)$ and $C=\mathrm{TP}_3(Q,A)$, plus a learned
linear skip connection. Each product has its own weights shared across
nodes. Angular channels through $\ell=3$ survive each contraction.

Choose `WIDE` for the previous two-block model, `DEEP` for five blocks
without local products, or `QUADRATIC` for one local product per block.
All four presets target about 5 million trainable parameters. The paired
memory probe still runs because deeper force graphs can use more VRAM.

### Learned density proxy P

The final equivariant tensor product emits scalar edge invariants. A nonlinear
projection combines them with endpoint features and the radial basis, then
produces separate row and column factors for the two integrals.

```text
U, V: [edge, K, density_rank, 3, 2]
```

For integral type $k\in\{H,J\}$, the model forms

$$
P^{(e)}_{abmk} = \sum_r U^{(e)}_{armk}V^{(e)}_{brmk}.
$$

The spline contribution on each edge is

$$
E_e = C(R_e)\sum_{abm}\left(P^{(e)}_{abmH}H^{(e)}_{abm}
                         + P^{(e)}_{abmJ}J^{(e)}_{abm}\right).
$$

The cutoff envelope $C(R)$ takes the spline and optional learned edge
energy smoothly to zero at the graph cutoff.

`P` is learned independently for each directed graph edge. It is not constrained
to be proper Hermitian or anything. No SCF or proper DFT solving loop happens.

### Aux energy terms and forces

The complete molecular prediction is

$$
E = E_{\mathrm{reference}} + E_{\mathrm{node}}
  + E_{\mathrm{spline}} + E_{\mathrm{edge}} + E_{\mathrm{aux}}.
$$

- `E_reference` sums fixed, dataset-specific element coefficients fit by least
  squares on training compositions and target energies. Both models train on
  residuals after subtracting that same reference.
- `E_node` is a scalar neural readout from the final node features.
- `E_spline` sums the learned contractions with the fixed spline integrals.
- `E_edge` is an optional learned edge readout from the same projected features.
  Its directed-edge sum is halved. Set `edge_residual=False` in `PROJECT` to omit it.
- `E_aux` is a small learnable ZBL short range repulsion + damped
  dispersion heuristic with a smooth cutoff (simple aux energy)

Forces are calculated by automatic differentiation:

$$
\mathbf F_i = -\frac{\partial E}{\partial \mathbf R_i}.
$$


## Colab comparison

Open `notebook.ipynb` in a Colab GPU runtime and run all cells. The notebook
builds its spline table and samples 96 training and 24 held-out frames per
usable dataset from rMD17, 3BPA, ISO17, MD22, and ANI-1x. It reuses saved
frames from `spline_force_run` or `five_dataset_run` when available.

Edit `PROJECT` in the **DFTMACE** section to change `tp_rank` or other model
settings. The **Stock MACE comparison** section sets the candidate widths and
an 8 GiB paired VRAM budget by default. The first run probes both models and
optimizers at the shared batch size and locks the largest passing candidate
for subsequent DFTMACE configurations in the same comparison group.

Each project configuration saves its checkpoints and metrics in a separate
`tp<rank>-<id>` directory under the comparison group. Run the same settings
again to resume. Change the project settings to start a fresh matched run
using the same frames. Set `reuse_frames_from=None` and choose a new data
`run_dir` to resample and retry skipped sources.

## Generate a spline table separately

Make a table like:

```bash
python -m pip install numpy scipy pyscf basis-set-exchange
python spline_gen.py \
  --elements 1 6 7 8 \
  --basis 6-31g \
  --shell-count 4 \
  --r-min 0.5 \
  --r-max 5.0 \
  --num-points 120 \
  --output splines.npy
```

The notebook generates and caches its own table on first run.