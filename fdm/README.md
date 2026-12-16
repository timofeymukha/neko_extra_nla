# fdm: exact box solver (fast diagonalization)

On an **axis-aligned box of hexahedral elements** this type applies the exact inverse of Neko's Helmholtz operator $h_1 A + h_2 B$. It covers:
- the pressure ($h_2 = 0$);
- the velocity components and scalars (with $h_2 = \beta_0/\Delta t$ terms).

Around it, CG and GMRES converge in one iteration. The solver type `fdm` skips the Krylov iteration altogether.

## Method

On a tensor-product box the assembled SEM stiffness and mass matrices are Kronecker sums of 1D matrices:

$$A = B_z \otimes B_y \otimes A_x + B_z \otimes A_y \otimes B_x + A_z \otimes B_y \otimes B_x .$$

The $B$-orthonormal 1D eigenbases $S_d$ ($A_d S_d = B_d S_d \Lambda_d$) diagonalize them:

$$(h_1 A + h_2 B)^{-1} = (S_z \otimes S_y \otimes S_x)\, \big[h_1 (\Lambda_x \oplus \Lambda_y \oplus \Lambda_z) + h_2\big]^{-1} (S_z \otimes S_y \otimes S_x)^{\mathsf T} .$$

A solve proceeds in five steps:
1. gather the residual to the free nodes of the global grid;
2. three transforms ($S^{\mathsf T}$ per direction, as GEMMs);
3. a pointwise division;
4. three transforms back;
5. scatter.

Dirichlet nodes are removed from the 1D bases, and periodic directions use periodic 1D operators. For a singular operator (pure Neumann, $h_2 = 0$) the constant mode is set to zero, which gives the pseudo-inverse.

**Parallel layout.** The grid is split into z-slabs, which hold the x and y transforms. One all-to-all transposes the slabs into z-pencils, for the z transform and the scaling, and another transposes them back. The alternative is a 2D pencil decomposition on a $P_y \times P_z$ rank grid. From 4 ranks on, the first setup times the slabs and up to five rank grids on a random right-hand side and keeps the fastest; the other fdm instances of the run reuse the choice. `rank_grid` fixes the layout instead.

**Cheaper bases are used where they apply** (the setup decides):
- **Bloch bases for uniform periodic directions:** a cos/sin transform over the elements, plus small $2N \times 2N$ blocks.
  - **CPU:** the transform over the elements is a dense GEMM or a real FFT (even element counts $E$ with $E/2$ a product of 2, 3 and 5), whichever is faster when timed at the setup.
  - **CUDA:** cuFFT, in the slab layout, for the solver's x and z.
  - **HIP:** not available; the dense bases are used.
- **Even/odd bases for mirror-symmetric directions** (CPU), such as the wall-normal direction of a channel. They need two half-size GEMMs instead of one.

In the slab layout the solver's y cannot use a Bloch basis. The setup therefore assigns a non-periodic or non-uniform mesh direction to it if there is one, so a channel costs about the same with its walls in x, y or z.

## Compatibility

- **Mesh:** an axis-aligned box on a tensor-product grid (elements in i, j, k order, edges per direction). Element sizes may vary per direction. A deformed box is refused at setup.
- **Polynomial order:** $l_x = l_y = l_z \ge 2$.
- **Boundary conditions:**
  - Dirichlet conditions must cover whole box faces;
  - Neumann (natural) and periodic conditions are allowed;
  - mixed and symmetry conditions are refused;
  - a periodic direction with exactly 2 elements is refused.
- **Coefficients:** $h_1$ and $h_2$ must be uniform for the solve to be exact.
  - With variable viscosity, SVV or the full-stress formulation, it still works as a preconditioner. `update()` checks the uniformity and warns once.
  - Use a Krylov solver (`cg`/`gmres`) then, not the `fdm` solver type.
- **Backends:**
  - **CPU (host path):** any number of ranks;
  - **CUDA:** tested (see Status);
  - **HIP:** an earlier version was tested on MI300A (October 2026); the present one has not been built or run there.
- **Precision:** double- and single-precision Neko. The setup and the whole CPU path compute in double in both. On a device the transforms run in Neko's precision unless `transform_precision` says otherwise.

## Build

Use `build.sh` from the collection root (any backend):

```sh
../build.sh -o neko_fdm fdm
```

Or use makeneko directly:

```sh
makeneko box_fdm.F90                    # CPU Neko
makeneko box_fdm.F90 fdm_dev.hip        # HIP Neko
cp fdm_dev.hip fdm_dev.cu && makeneko box_fdm.F90 fdm_dev.cu   # CUDA Neko
```

- On a device, makeneko must come from Neko **2088057** (#2858, 2026-12-10) or later: it passes the `HAVE_CUDA` / `HAVE_HIP` macro that `box_fdm.F90` needs. With an older one the run stops at the first solve with a message. `build.sh` passes the macro itself and has no such limit.
- `fdm_dev.hip` loads hipBLAS/cuBLAS and cuFFT with `dlopen`, so these libraries need not be linked. On systems with glibc older than 2.34, add `-Wl,-ldl` to the device makeneko lines (makeneko of 2088057 or later); `build.sh` adds it itself.
- There is no CPU stub file any more; the stand-ins are inside the module.

## Case file

As a preconditioner, for the pressure, the velocity or a scalar:

```json
"pressure_solver": {
  "type": "gmres",
  "preconditioner": {"type": "fdm"},
  "projection_space_size": 0,
  "absolute_tolerance": 1e-9,
  "max_iterations": 20
}
```

As the solver type: one application, with no Krylov vectors in memory, no extra operator application and no dot products.

```json
"velocity_solver": {
  "type": "fdm",
  "preconditioner": {"type": "fdm"},
  "projection_space_size": 0,
  "absolute_tolerance": 1e-9,
  "monitor": true,
  "max_iterations": 20
}
```

- The `fdm` solver type needs the `fdm` preconditioner and reports one iteration.
- With `"monitor": true` (Neko's key, in the solver block) it measures the true residual at every solve. Without it, it measures at the first ten solves and every tenth after, and at every solve if the coefficients are not uniform. **A solve that is not measured prints 0** for both residuals in Neko's solver table.
- It does one direct solve whatever the tolerance. A measured residual above `absolute_tolerance` is reported once as a warning.

Options (inside `"preconditioner"`):

| Key | Default | Meaning |
|---|---|---|
| `transform_precision` | Neko's precision | `"single"` or `"double"`, device only: the precision of the transforms. The CPU path is always double. |
| `exchange_precision` | `"double"` | `"single"`: the all-to-alls move floats. Pressure accurate to about 1e-5 relative, velocity and scalars to about 1e-7. Ignored with single-precision transforms. |
| `rank_grid` | timed from 4 ranks on, else slabs | `[Py, Pz]` with `Py * Pz` = number of ranks. `[1, ranks]` is the slab layout. |
| `profile` | false | Synchronizing timers of the solve phases, printed every 50 solves. |

**Any other key stops the run.** For case files written for the earlier version:

| Removed key | Now |
|---|---|
| `residual` | `"monitor": true` in the solver block |
| `verbose` | Neko's verbose log, `NEKO_LOG_LEVEL=2` |
| `bloch`, `fold` | delete it; the setup decides |
| `chunks` | delete it; the feature was removed |

**Reproducibility:** the layouts agree to round-off, not bit for bit, and the timing can pick another one in the next run. Set `rank_grid` if runs must use the same layout. The CPU's choice between FFT and dense transform is also timed and cannot be fixed.

## Example

`examples/channel/` is a 6 × 8 × 6-element channel (periodic in x and z, walls in y, N = 5) with the fluid and a Boussinesq scalar.
- `fdm.case`: the fdm preconditioner in CG/GMRES.
- `fdm_ksp.case`: the solver type.
- `ref.case`: Neko's own solvers at tight tolerances, for comparison.

```sh
genmeshbox 0 6.283185307179586 0 2 0 3.141592653589793 6 8 6 .true. .false. .true.   # writes box.nmsh
mpirun -n 2 ./neko_fdm fdm.case
```

## Status

**Results:**
- **Example channel (2026-12-16, Neko 2088057, double precision), on 1-4 ranks, CPU and CUDA (one RTX 2070 SUPER):** every solve converges in 1 iteration. The fields agree with Neko's own solvers at tolerance 1e-12 to 8e-8 relative.
- **The same with single-precision transforms (CUDA):** 1-2 iterations, fields within 6e-7.
- **The same in a single-precision Neko (CPU):** 1-2 iterations, fields within 4e-4 of the double-precision reference; Neko's own solvers in single precision are within 1.1e-3.

Timings, measured with earlier versions:
- **2 × EPYC 9654, 192 ranks, 12.6 M points:** 148.9 ms per step with Neko's solvers, 107.7 ms with fdm for all five solves.
- **The user's 37 M-point case on 4 MI300A:** 150 → 91 ms per step.
- **Channel at Re_tau 550, 669 M points, 8 × B300, single precision:** 14.5 ms per solve with the dense bases, 6.8 ms with the Bloch bases.

**Open:**
- not tested with the present version: several GPUs with device MPI, HIP, a single-precision Neko on a device;
- the Bloch basis on HIP (hipFFT), and on the device for the 2D layouts;
- multi-node runs of the slab and 2D schemes.
