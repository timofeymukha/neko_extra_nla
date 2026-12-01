# extruded: exact pressure solver for extruded meshes

The preconditioner and solver type `extruded` solve the pressure exactly on meshes that are a **2D quad mesh extruded along z**:
- the quads may be curved;
- the layers may have any thicknesses;
- z may be periodic or not;
- the elements may have any orientation.

Typical cases are airfoil and cylinder sections, i.e. spanwise-extruded 2D meshes.

## Method

**Splitting z.** Take the $B_z$-orthonormal 1D eigenbasis $S$ of the z direction ($A_z S = B_z S \Lambda$). Neko's operator then splits into one 2D problem per z mode $k$:

$$\big(h_1 A_{xy} + (h_1 \lambda_k + h_2)\, B_{xy}\big)\, \hat u_k = (S^{\mathsf T} f)_k, \qquad u = S \hat u .$$

**Factorization.** Each distinct mode matrix is factored once at setup with `ext_spchol`, the collection's own sparse supernodal Cholesky. It uses AMD or nested-dissection ordering and the multifrontal method; BLAS/LAPACK is the only dependency.
- Modes with equal $\lambda_k$ (the cos/sin pairs of a periodic z) share a factor.
- Each supernode is stored as $G = [L_{11}^{-1};\ L_{21} L_{11}^{-1}]$, so both triangular solves become matrix-vector products.
- On the GPU, $G$ is kept in fp32 and the arithmetic is fp64.

**Data movement on a GPU.** The free 2D nodes are split into P ranges. A solve takes three exchanges:
1. the element layout goes to z-pencils;
2. after the z transform (a GEMM), the pencils go to mode planes; modes are assigned to ranks round-robin over the groups of equal $\lambda$;
3. the same exchanges run in reverse.

**The CPU path (default on the CPU backend)** is built for many ranks:
- **Teams.** The P ranks form G teams of $P_t$ ranks. The mode groups go round-robin to the teams, and each team factors and sweeps its groups on a 2D plane **distributed over the team** with quasi2d's plane solver `q2d_plane` (subtree-to-subcube mapping, distributed dense fronts). Any number of ranks works, also more than there are mode groups.
- **Team size.** By default $P_t$ minimises $\lceil n_g/G \rceil / P_t \,(1 + 0.15 \log_2 P_t)$ with $G = \min(\lfloor P/P_t \rfloor, n_g)$; ranks beyond $G P_t$ hold no plane. For example, 91 mode groups on 1000 ranks give 91 teams of 10.
- **Setup.** The 2D mesh is built on rank 0 from the bottom layer of elements only; the plane is ordered (nested dissection of the quad graph) and mapped once, on rank 0, and passed to the other teams.
- **Exchanges.** The z-pencils of the plane columns that rank q of a team owns are split into G chunks, one per team. The pencil ↔ mode exchange is then an all-to-all among only the G ranks holding the same plane columns. The element ↔ pencil exchange is point to point, with the few ranks that share data.
- **Factors** are stored in fp32 by default, with fp64 arithmetic in the sweep; one application gives about 1e-7 relative, and the solver type's refinement step or the Krylov method does the rest.

**Setup from Neko's data:**
- the extrusion axis per element, from the GLL coordinates;
- the merged 2D vertices, which give a canonical 2D numbering;
- the z layers, from the element extents;
- periodicity, from the mesh's periodic facets;
- the Dirichlet set, from the masks of the boundary-condition list.

## Compatibility

- **Equation:** the pressure, or any Helmholtz problem with **uniform $h_1$, $h_2$**. Non-uniform coefficients stop with an error, so it is not usable for the velocity with variable viscosity.
- **Solver type:** for the pressure only.
- **Mesh:**
  - every element must have a unique extrusion axis along z;
  - the 2D mesh may have at most $2^{21}$ vertices;
  - **periodic facets are allowed only between the z ends**, so there is no in-plane periodicity.
- **Boundary conditions:**
  - Dirichlet and Neumann only;
  - the Dirichlet set must not depend on z;
  - at least one Dirichlet node is needed. The singular pure-Neumann pressure (e.g. a fully periodic channel) is not supported yet.
- **Ranks:**
  - **CPU:** any number;
  - **GPU:** at most the number of mode groups, which for periodic z is about half the number of z modes, $N_z = \text{layers} \times N$. With more ranks the setup stops.
- **Backends:**
  - **HIP:** tested on MI300A;
  - **CPU:** the teams path, tested from 1 to 384 ranks (one 192-core node, partly oversubscribed); not yet on several nodes, and not with the Fujitsu compiler;
  - **CUDA:** the CUDA branch of `ext_dev.hip`; runs in production on H100 (another project, built as `ext_dev.cu` with makeneko) and was checked on 1 RTX 5060 with Neko develop f4b9c35.
- **Precision:** double- and single-precision Neko. **In single-precision Neko, use it inside `gmres`/`cg`.** The solver type alone converges slowly there, because Neko's fp32 operator differs from the fp64-assembled one by Neko's metric error.

## Build

Use `build.sh` from the collection root:

```sh
../build.sh -o neko_ext extruded
```

Or use makeneko directly:

```sh
Q=../quasi2d
makeneko $Q/q2d_spchol.f90 $Q/q2d_plane.f90 ext_spchol.f90 extruded.f90 ext_dev_stub.f90    # CPU Neko
makeneko $Q/q2d_spchol.f90 $Q/q2d_plane.f90 ext_spchol.f90 extruded.f90 ext_dev.hip         # HIP Neko
```

`extruded.f90` uses quasi2d's plane solver for its CPU path, so `q2d_spchol.f90` and `q2d_plane.f90` are needed on every backend (`build.sh` adds them).

`ext_dev.hip` loads rocBLAS (or cuBLAS) with `dlopen`. On GPUs the exchanges are Fortran MPI calls on device buffers, so a Neko with device-aware MPI is needed.

## Case file

```json
"pressure_solver": {
  "type": "extruded",
  "preconditioner": {"type": "extruded"},
  "projection_space_size": 0,
  "absolute_tolerance": 1e-4,
  "max_iterations": 2
}
```

- **The solver type** applies $x = M f$, then up to `max_iterations - 1` (at most 3) refinement steps $x \leftarrow x + M (f - A x)$ with Neko's operator. It stops as soon as the true residual is below `absolute_tolerance`.
- **As a preconditioner** (`"type": "gmres"` or `"cg"` with `"preconditioner": {"type": "extruded"}`), it converges in 1-2 iterations.
- **Options** inside `"preconditioner"`:

| Key | Default | Meaning |
|---|---|---|
| `verbose` | false | Log the setup in detail. |
| `team_size` | 0 (automatic) | CPU: ranks per team. |
| `ordering` | `quads` | CPU: plane ordering, `quads` (nested dissection of the quad graph), `nd` (of the node graph) or `amd`. |
| `factor_storage` | `fp32` | CPU: `fp64` stores the factors in double precision (twice the memory and sweep time; about 1e-13 after one application). |
| `cpu_path` | `teams` | CPU: `replicated` selects the first host path (at most one rank per mode group, every rank holding the whole 2D matrix). |

The CPU path logs the setup phases, the team layout, the peak memory (VmHWM) and, at the end, the time per solve by phase.

## Example

`examples/cylinder/` is Neko's `cylinder` example: curved quads, 6 periodic layers, N = 7, outflow Dirichlet.
- `cyl_solver.case` uses the solver type;
- `cyl_gmres.case` uses GMRES with the preconditioner.

```sh
cp <neko>/examples/cylinder/cylinder.nmsh .
mpirun -n 4 ./neko_ext cyl_solver.case
```

With 4 ranks the CPU path forms 4 teams of 1 rank (28 mode groups); add `"team_size": 2` or `4` to the preconditioner to exercise distributed planes. All give the same residuals.

## Status

**Results:**
- **Neko's cylinder:** GMRES + `extruded` converges in 1-2 iterations to round-off. The solver type with one refinement reaches 1e-9 to 1e-13 absolute.
  - CPU: identical residuals from 1 to 384 ranks and for every team size, and the same as the replicated path.
- **The user's foil, 1.7e8 points, 4 MI300A:**
  - 0.19 s per step;
  - GMRES + `rs_phmg` took 18-21 s per step there, and GMRES + `phmg` 57 s (not converged).
- **The same foil on one 192-core CPU node** (AMD Genoa, double-precision Neko, solver type):

| Ranks | Setup | Per solve | Neko fluid step |
|---|---|---|---|
| 192 | 18 s | 226 ms (fp64 factors: 345 ms) | 1.77 s |
| 96 | 21 s | 312 ms | 2.35 s |
| 48 | 30 s | 481 ms | 3.34 s |

  - The setup's memory peak is about the size of Neko's own memory (192 ranks: 0.85 → 1.65 GB per rank; rank 0 3.2 GB, for the ordering of the whole plane).
  - The fill is 108 stored entries per node, against 82 with METIS.

**Open:**
- the singular case;
- on the GPU: more ranks than mode groups, and the setup time (224 s on the foil);
- on the CPU: runs on several nodes; OpenMP for hybrid runs; a better plane ordering (multilevel bisection);
- rare stalls of 0.1-4 s in a device solve.
