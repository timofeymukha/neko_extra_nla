!> box_fdm: the fast-diagonalization direct solver of box meshes as a Neko
!! preconditioner, injected through Neko's type registry (no change to Neko).
!!
!! Build:  makeneko box_fdm.F90 fdm_dev.hip   (fdm_dev.cu on NVIDIA;
!!         box_fdm.F90 alone with a CPU Neko: the host path, any number of
!!         ranks) and use "preconditioner": {"type": "fdm"} for the
!!         pressure, the velocity or a scalar.
!!
!! On an axis-aligned box of hexahedral elements (any element sizes per
!! direction, periodic, Dirichlet or natural faces) Neko's Helmholtz operator
!! H = h1 A + h2 B with constant h1, h2 is the tensor product of 1D assembled
!! operators, and H^{-1} = S (h1 Lambda + h2)^{-1} S^T with S = Sx x Sy x Sz
!! the B-orthonormal 1D eigenbases. The preconditioner applies that exactly on
!! the free unique nodes, so CG and GMRES converge in one iteration (the
!! pressure's residual to round-off times its condition number); with a
!! non-uniform h1 or h2 (variable viscosity, SVV, the stress formulation) it
!! is still a preconditioner (a warning says so); a deformed box is refused
!! (its points are off the tensor-product grid). Singular operators (the
!! pressure: no Dirichlet node, h2 = 0) get the pseudo-inverse (the constant
!! mode dropped).
!!
!! Everything is derived from the dofmap: the element edges per direction
!! from the elements' extents, the global 1D GLL grids, each point's (ix, iy,
!! iz), the periodic directions from the mesh's periodic zone, the Dirichlet
!! faces from the masks of the bc list's Dirichlet conditions.
!!
!! Several ranks: the free grid is split into z-slabs (the x and y
!! transforms are local), one all-to-all transposes it into z-pencils for the
!! z transform and the scaling, and back; the element layout and the slabs
!! are connected by index lists (every rank sends the nodes it holds).
!! Options (the preconditioner's dictionary; any other key is an error):
!! "rank_grid": [Py, Pz], Py > 1, selects a 2D pencil decomposition (x whole,
!! then y whole, then z whole, transposes inside groups of Py and Pz ranks)
!! for P beyond the number of z planes, [1, P] the slabs; without it the
!! layout is chosen by timing at the setup. "exchange_precision": "single"
!! moves the exchanges as floats (the transforms stay double; the pressure
!! solution is then accurate to ~1e-5 relative, velocity and scalar to
!! ~1e-7). "transform_precision": "single" | "double" (device: the work
!! arrays, bases and GEMMs in fp32 or fp64; default Neko's precision).
!! "profile": true times the phases of the solve (synchronizing). Neko
!! may be built in single or double precision (rp): everything the fdm
!! computes for itself (1D operators, eigenbases, host buffers, timers) is
!! double; only the arrays it shares with Neko are rp. The CPU backend
!! runs the same steps on host buffers (BLAS
!! dgemm, MPI on host memory), with x applied from the right so that
!! uniform periodic directions use Bloch bases and mirror-symmetric ones
!! even/odd bases: fewer flops. Limits: the Dirichlet nodes must form whole
!! box faces, no mixed (symmetry) conditions.
! makeneko passes the HAVE_* macros Neko was configured with (Neko >= 2088057,
! #2858), as for Neko's own sources.
#if defined(HAVE_CUDA) || defined(HAVE_HIP)
#define FDM_HAVE_DEVICE 1
#endif
module box_fdm
  use num_types, only : rp, dp
  use precon, only : pc_t, register_precon, precon_allocate
  use krylov, only : ksp_t, ksp_monitor_t, register_krylov, krylov_allocate
  use ax_product, only : ax_t
  use field, only : field_t
  use gather_scatter, only : gs_t, GS_OP_ADD
  use scalar_bc_projector, only : scalar_bc_projector_t
  use vector_bc_projector, only : vector_bc_projector_t
  use device_math, only : device_glsc3, device_sub2
  use math, only : glsc3, sub2
  use coefs, only : coef_t
  use bc_list, only : bc_list_t
  use bc, only : bc_t, BC_DIRICHLET, BC_NEUMANN
  use json_module, only : json_file, json_core, json_value
  use json_utils, only : json_get_or_default, json_get
  use comm, only : NEKO_COMM, pe_rank, pe_size
  use mpi_f08, only : MPI_Comm, MPI_Comm_split, MPI_Comm_free, MPI_Allreduce, MPI_Allgather, MPI_Allgatherv, &
       MPI_Alltoall, MPI_Alltoallv, MPI_Wtime, MPI_Barrier, &
       MPI_IN_PLACE, MPI_INTEGER, MPI_INTEGER8, MPI_DOUBLE_PRECISION, MPI_REAL4, &
       MPI_SUM, MPI_MAX, MPI_MIN
  use utils, only : neko_error
  use logger, only : neko_log, LOG_SIZE, NEKO_LOG_VERBOSE
  use neko_config, only : NEKO_BCKND_DEVICE, NEKO_DEVICE_MPI
  use device, only : device_get_ptr, glb_cmd_queue, device_map, device_unmap, &
       device_memcpy, device_sync, HOST_TO_DEVICE
  use scratch_registry, only : neko_scratch_registry
  use, intrinsic :: iso_c_binding
  implicit none
  private

  public :: box_fdm_register_types

  !> The real Bloch basis of a periodic direction with equal elements (host
  !! path): S = (C x I_N)^T blockdiag(V_b), C the real orthogonal transform
  !! over the E element indices (rows k = 0, (E/2), then cos/sin pairs), V_b
  !! the B-orthonormal eigenbases of the blocks (N or 2N columns, contiguous
  !! in the transformed index m + N q). Applied from the right to a matrix
  !! whose columns are the direction's nodes: E + 2N MACs per point instead
  !! of the dense basis's E N (prototypes/bloch_real.py).
  type :: bloch_t
     logical :: on = .false.
     integer :: E = 0, N = 0, nb = 0
     real(kind=dp), allocatable :: C(:,:)      !< (E, E)
     real(kind=dp), allocatable :: V(:,:,:)    !< (2N, 2N, nb), block b in V(1:sz, 1:sz, b)
     integer, allocatable :: off(:), sz(:)     !< 0-based first column and size of block b
     !> The transform C by a real FFT over the element index (E even and
     !! E / 2 a product of 2, 3 and 5): a complex FFT of length E / 2
     !! (self-sorting, radices 4, 2, 3, 5) with butterflies on whole columns
     !! instead of E MACs per point. fft_ok: available and checked against C;
     !! fft: in use (the timing at the setup).
     logical :: fft_ok = .false., fft = .false.
     integer :: blk = 0                        !< rows per block of the FFT
     integer, allocatable :: fac(:)            !< the radices of the passes
     real(kind=dp), allocatable :: tc(:), ts(:)   !< (0:E/2) cos, sin of 2 pi k / E
     real(kind=dp), allocatable :: twr(:), twi(:) !< the twiddles of the passes
     !> (blk + 8, 0:E-1) work: two complex vectors of E / 2 (padded rows)
     real(kind=dp), pointer, contiguous :: fre(:,:) => null(), fim(:,:) => null()
  end type bloch_t

  !> The even/odd basis of a mirror-symmetric non-periodic direction (host
  !! path, see setup_fold): ne even modes first, then no odd ones.
  type :: fold_t
     logical :: on = .false.
     integer :: n = 0, ne = 0, no = 0
     real(kind=dp), allocatable :: Ve(:,:), Vo(:,:)
  end type fold_t

  type, public, extends(pc_t) :: fdm_pc_t
     type(coef_t), pointer :: coef => null()
     type(bc_list_t), pointer :: bclst => null()
     logical :: ready = .false.         !< set up (at the first update: the bc masks exist then)
     integer :: lx = 0, n = 0
     integer :: ne(3) = 0               !< elements per direction
     integer :: nfull(3) = 0            !< distinct node coordinates per direction
     integer :: nu(3) = 0               !< unique nodes (nfull - 1 if periodic)
     integer :: nf(3) = 0               !< free nodes (no Dirichlet)
     integer :: lo(3) = 0               !< 1 if the low end is Dirichlet (index offset)
     logical :: periodic(3) = .false.
     logical :: dir_lo(3) = .false., dir_hi(3) = .false.
     integer :: zero_mode(3) = 0        !< 1-based index of the zero eigenvalue, 0 if none
     real(kind=dp), allocatable :: Sx(:,:), Sy(:,:), Sz(:,:)
     real(kind=dp), allocatable :: lamx(:), lamy(:), lamz(:)
     !> The distributed layout: z-slabs of the free grid (zs0, nzl planes of
     !! this rank) for the x and y transforms, z-pencils (ncl columns of the
     !! (x, y) column index from cs_me) for the z transform
     integer :: P = 1, me = 0, nzl = 0, ncl = 0, cs_me = 0, zs0 = 0
     integer(kind=8) :: nheld = 0, nrecv = 0, nslab = 0, npencil = 0
     integer, allocatable :: gsend(:)   !< per held free node: one element-layout copy
     integer, allocatable :: rpos(:)    !< per received value: its slab position
     integer, allocatable :: sidx(:)    !< per element-layout point: held node or 0
     integer, allocatable :: cdest(:), cstride(:)   !< packed position of a slab column
     integer, allocatable :: fs_cnt(:), fs_dsp(:), fr_cnt(:), fr_dsp(:)   !< node exchange
     integer, allocatable :: ts_cnt(:), ts_dsp(:), tr_cnt(:), tr_dsp(:)   !< transpose
     !> host staging of the exchanges (no device MPI), in the exchange type
     real(kind=c_double), pointer, contiguous :: hs(:) => null(), hr(:) => null()
     real(kind=c_float), pointer, contiguous :: hs4(:) => null(), hr4(:) => null()
     !> The 2D (pencil) scheme ("rank_grid": [Py, Pz], Py > 1): layouts A
     !! (x whole), B (y whole), C (z whole); transposes inside the k-group
     !! (comm_k, Py ranks) and the j-group (comm_j, Pz ranks)
     logical :: twod = .false.
     integer :: Py = 1, Pz = 1, jme = 0, kme = 0
     integer :: nyA = 0, nzA = 0, nxB = 0, nyC = 0, x0B = 0, y0C = 0
     integer(kind=8) :: nA = 0, nB = 0, nC = 0
     type(MPI_Comm) :: comm_k, comm_j
     integer, allocatable :: t1s_cnt(:), t1s_dsp(:), t1r_cnt(:), t1r_dsp(:)   !< A <-> B
     integer, allocatable :: t2s_cnt(:), t2s_dsp(:), t2r_cnt(:), t2r_dsp(:)   !< B <-> C
     integer, allocatable :: posA(:), tabB(:), posB(:), tabC(:)              !< 1-based permutations
     !> The host path (CPU backend): the device path's buffers in host
     !! memory. sb (nheld) and rb (nrecv) the node exchange, a and t the slab
     !! and its packed form, pb and pc the pencil; s0 ... s3 the 2D scheme.
     !! On one rank rb aliases sb and pb aliases t (no exchange). The host
     !! slab runs y fastest in a plane (x is applied from the right).
     real(kind=dp), pointer, contiguous :: hsb(:) => null(), hrb(:) => null()
     real(kind=dp), pointer, contiguous :: ha(:) => null(), ht(:) => null()
     real(kind=dp), pointer, contiguous :: hpb(:) => null(), hpc(:) => null()
     real(kind=dp), pointer, contiguous :: hs0(:) => null(), hs1(:) => null()
     real(kind=dp), pointer, contiguous :: hs2(:) => null(), hs3(:) => null()
     real(kind=c_float), allocatable :: x4s(:), x4r(:)   !< single-precision exchanges
     real(kind=dp), allocatable :: lxy(:)                !< lamx + lamy of the pencil columns
     type(c_ptr) :: ctx = C_NULL_PTR
     real(kind=dp) :: h1 = 1.0_dp, h2 = 0.0_dp
     logical :: ifh2 = .false.
     integer :: nsolve = 0
     logical :: profile = .false.       !< time the solve's phases (synchronizing)
     real(kind=dp) :: tprof(15) = 0.0_dp
     integer :: nupdate = 0
     logical :: warned = .false.        !< non-uniform h1 or h2 reported
     logical :: single = .false.        !< the exchanges in single precision (transforms in double)
     logical :: wsingle = .false.       !< device: the transforms in single precision ("transform_precision")
     logical :: xfloat = .false.        !< device: the exchange buffers are floats (single or wsingle)
     integer :: ax(3) = [1, 2, 3]       !< the mesh direction of the solver's x, y, z
     logical :: dev_bloch = .false.     !< device: this setup uses them for x and z
     type(bloch_t) :: bl(3)
     type(fold_t) :: fd(3)
     logical :: grid_forced = .false.   !< the rank grid was given ("rank_grid"): no timing of the layouts
     logical :: quiet = .false.         !< no setup log (the candidates of the tuning)
     real(kind=dp), pointer, contiguous :: hwk(:) => null()   !< host: the Bloch transforms' workspace
   contains
     procedure, pass(this) :: init => fdm_init
     procedure, pass(this) :: solve => fdm_solve
     procedure, pass(this) :: update => fdm_update
     procedure, pass(this) :: free => fdm_free
  end type fdm_pc_t

  !> The direct solve as a Krylov solver type "fdm": x = H^{-1} f once, no
  !! Krylov vectors (GMRES keeps 2 x 30 fields), one iteration reported.
  !! Needs the "fdm" preconditioner (the solve is its). The true residual
  !! (one operator application) is computed at every solve with "monitor":
  !! true in the solver's block (Neko's key), else at the first ten solves
  !! and every tenth after; 0 is reported in between.
  type, public, extends(ksp_t) :: fdm_ksp_t
     real(kind=rp), allocatable :: w(:), w2(:), w3(:)
     type(c_ptr) :: w_d = C_NULL_PTR, w2_d = C_NULL_PTR, w3_d = C_NULL_PTR
     integer :: n = 0
     integer :: ncall = 0                 !< solves so far
     real(kind=rp) :: last_res(3) = -1.0_rp   !< the last true residuals measured
     real(kind=rp) :: last_start(3) = -1.0_rp !< the right-hand side norms at that solve
     logical :: tol_warned = .false.          !< a measured residual above abs_tol was reported
   contains
     procedure, pass(this) :: init => fdm_ksp_init
     procedure, pass(this) :: solve => fdm_ksp_solve
     procedure, pass(this) :: solve_coupled => fdm_ksp_solve_coupled
     procedure, pass(this) :: free => fdm_ksp_free
  end type fdm_ksp_t

#ifdef FDM_HAVE_DEVICE
  ! The device side: fdm_dev.hip (compiles as CUDA when copied to fdm_dev.cu)
  interface
     function fdm_dev_setup(stream, nfx, nfy, nfz, nzl, ncl, cs_me, n, nheld, nrecv, one_rank, single, &
          wsize, fsize, Sx, Sy, Sz, lamx, lamy, lamz, gsend, rpos, sidx, cdest, cstride) &
          bind(c, name = 'fdm_dev_setup') result(ctx)
       import c_ptr, c_int, c_double, c_long_long
       type(c_ptr), value :: stream
       integer(c_int), value :: nfx, nfy, nfz, nzl, ncl, cs_me, n, one_rank, single, wsize, fsize
       integer(c_long_long), value :: nheld, nrecv
       real(c_double) :: Sx(*), Sy(*), Sz(*), lamx(*), lamy(*), lamz(*)
       integer(c_int) :: gsend(*), rpos(*), sidx(*), cdest(*), cstride(*)
       type(c_ptr) :: ctx
     end function fdm_dev_setup
     subroutine fdm_dev_free(ctx) bind(c, name = 'fdm_dev_free')
       import c_ptr
       type(c_ptr), value :: ctx
     end subroutine fdm_dev_free
     function fdm_dev_ptr(ctx, which) bind(c, name = 'fdm_dev_ptr') result(p)
       import c_ptr, c_int
       type(c_ptr), value :: ctx
       integer(c_int), value :: which
       type(c_ptr) :: p
     end function fdm_dev_ptr
     subroutine fdm_dev_copy(ctx, from, to, count) bind(c, name = 'fdm_dev_copy')
       import c_ptr, c_int, c_long_long
       type(c_ptr), value :: ctx
       integer(c_int), value :: from, to
       integer(c_long_long), value :: count
     end subroutine fdm_dev_copy
     subroutine fdm_dev_sync(ctx) bind(c, name = 'fdm_dev_sync')
       import c_ptr
       type(c_ptr), value :: ctx
     end subroutine fdm_dev_sync
     subroutine fdm_dev_d2h(ctx, which, host, count) bind(c, name = 'fdm_dev_d2h')
       import c_ptr, c_int, c_long_long
       type(c_ptr), value :: ctx
       integer(c_int), value :: which
       type(c_ptr), value :: host   ! count elements of the exchange type
       integer(c_long_long), value :: count
     end subroutine fdm_dev_d2h
     subroutine fdm_dev_h2d(ctx, which, host, count) bind(c, name = 'fdm_dev_h2d')
       import c_ptr, c_int, c_long_long
       type(c_ptr), value :: ctx
       integer(c_int), value :: which
       type(c_ptr), value :: host   ! count elements of the exchange type
       integer(c_long_long), value :: count
     end subroutine fdm_dev_h2d
     subroutine fdm_dev2_setup(ctx, nA, nB, nC, nyA, nzA, nxB, nyC, x0B, y0C, posA, tabB, posB, tabC) &
          bind(c, name = 'fdm_dev2_setup')
       import c_ptr, c_int, c_long_long
       type(c_ptr), value :: ctx
       integer(c_long_long), value :: nA, nB, nC
       integer(c_int), value :: nyA, nzA, nxB, nyC, x0B, y0C
       integer(c_int) :: posA(*), tabB(*), posB(*), tabC(*)
     end subroutine fdm_dev2_setup
     subroutine fdm_dev2_step(ctx, which, h1, h2, null_idx) bind(c, name = 'fdm_dev2_step')
       import c_ptr, c_int, c_double, c_long_long
       type(c_ptr), value :: ctx
       integer(c_int), value :: which
       real(c_double), value :: h1, h2
       integer(c_long_long), value :: null_idx
     end subroutine fdm_dev2_step
     function fdm_dev_has_fft() bind(c, name = 'fdm_dev_has_fft') result(r)
       use, intrinsic :: iso_c_binding
       integer(c_int) :: r
     end function fdm_dev_has_fft
     subroutine fdm_dev_bloch(ctx, dir, E, N, nb, sz1, F) bind(c, name = 'fdm_dev_bloch')
       use, intrinsic :: iso_c_binding
       type(c_ptr), value :: ctx
       integer(c_int), value :: dir, E, N, nb, sz1
       real(c_double) :: F(*)
     end subroutine fdm_dev_bloch
     subroutine fdm_dev_gather(ctx, r_d) bind(c, name = 'fdm_dev_gather')
       import c_ptr
       type(c_ptr), value :: ctx, r_d
     end subroutine fdm_dev_gather
     subroutine fdm_dev_slab_in(ctx) bind(c, name = 'fdm_dev_slab_in')
       import c_ptr
       type(c_ptr), value :: ctx
     end subroutine fdm_dev_slab_in
     subroutine fdm_dev_pencil(ctx, h1, h2, null_idx) bind(c, name = 'fdm_dev_pencil')
       import c_ptr, c_double, c_long_long
       type(c_ptr), value :: ctx
       real(c_double), value :: h1, h2
       integer(c_long_long), value :: null_idx
     end subroutine fdm_dev_pencil
     subroutine fdm_dev_slab_out(ctx) bind(c, name = 'fdm_dev_slab_out')
       import c_ptr
       type(c_ptr), value :: ctx
     end subroutine fdm_dev_slab_out
     subroutine fdm_dev_scatter(ctx, z_d) bind(c, name = 'fdm_dev_scatter')
       import c_ptr
       type(c_ptr), value :: ctx, z_d
     end subroutine fdm_dev_scatter
     function fdm_dev_nonuniform(stream, h_d, n, ref, fsize) bind(c, name = 'fdm_dev_nonuniform') result(cnt)
       import c_ptr, c_double, c_long_long, c_int
       type(c_ptr), value :: stream, h_d
       integer(c_long_long), value :: n
       real(c_double), value :: ref
       integer(c_int), value :: fsize
       integer(c_long_long) :: cnt
     end function fdm_dev_nonuniform
     subroutine fdm_dev_download(dst, src_d, bytes, stream) &
          bind(c, name = 'fdm_dev_download')
       import c_ptr, c_size_t
       type(c_ptr), value :: dst, src_d, stream
       integer(c_size_t), value :: bytes
     end subroutine fdm_dev_download
  end interface
#endif

  !> The layout chosen by the tuning (fdm_setup_tuned), kept for the other
  !! instances on the same mesh and rank count.
  integer, save :: tuned_P = 0, tuned_nelv = 0, tuned_Py = 0, tuned_Pz = 0
  !> The transform choice of the timing (fdm_choose_fft) for a mesh, rank
  !! count and layout: per direction 1 = FFT, 0 = dense, -1 = not timed.
  integer, save :: tfft_P = 0, tfft_nelv = 0, tfft_Py = 0, tfft(3) = -1
  !> Element count from which the candidates of the layout tuning use the FFT
  integer, parameter :: FFT_STATIC_MIN = 16

contains

  !> Called by makeneko's driver: adds the "fdm" preconditioner type.
  subroutine box_fdm_register_types()
    procedure(precon_allocate), pointer :: alloc
    procedure(krylov_allocate), pointer :: alloc_ksp
    alloc => fdm_allocate
    call register_precon("fdm", alloc)
    alloc_ksp => fdm_ksp_allocate
    call register_krylov("fdm", alloc_ksp)
  end subroutine box_fdm_register_types

  subroutine fdm_ksp_allocate(obj)
    class(ksp_t), allocatable, intent(inout) :: obj
    allocate(fdm_ksp_t :: obj)
  end subroutine fdm_ksp_allocate

  subroutine fdm_allocate(obj)
    class(pc_t), allocatable, intent(inout) :: obj
    allocate(fdm_pc_t :: obj)
  end subroutine fdm_allocate

  ! ---------------------------------------------------------------------------
  ! setup
  ! ---------------------------------------------------------------------------

  !> Stores the pointers; the setup itself waits for the first update(),
  !! because Neko creates the preconditioner before the boundary conditions
  !! are assigned (their masks are empty here).
  subroutine fdm_init(this, coef, bclst, json)
    class(fdm_pc_t), intent(inout), target :: this
    type(coef_t), intent(in), target :: coef
    type(bc_list_t), intent(inout), target :: bclst
    type(json_file), intent(inout) :: json
    character(len=:), allocatable :: prec, tprec
    integer, allocatable :: grid(:)
    call this%free()
    this%coef => coef
    this%bclst => bclst
    this%nsolve = 0
    this%nupdate = 0
    this%warned = .false.
    this%tprof = 0.0_dp
    call fdm_check_keys(json)
    call json_get_or_default(json, 'profile', this%profile, .false.)
    call json_get_or_default(json, 'exchange_precision', prec, 'double')
    ! the work type of the device transforms: by default Neko's precision
    call json_get_or_default(json, 'transform_precision', tprec, merge('double', 'single', rp .eq. dp))
    this%Py = 1
    this%Pz = pe_size
    if (json%valid_path('rank_grid')) then
       call json_get(json, 'rank_grid', grid)
       if (size(grid) .ne. 2) call neko_error('fdm: rank_grid must be [Py, Pz]')
       if (any(grid .lt. 1)) call neko_error('fdm: rank_grid must be [Py, Pz] with positive Py and Pz')
       this%Py = grid(1)
       this%Pz = grid(2)
       if (this%Py * this%Pz .ne. pe_size) call neko_error('fdm: rank_grid does not match the number of ranks')
    end if
    this%grid_forced = json%valid_path('rank_grid')
    this%twod = this%Py .gt. 1
    this%single = .false.
    if (trim(prec) .eq. 'single') then
       this%single = .true.
    else if (trim(prec) .ne. 'double') then
       call neko_error('fdm: exchange_precision is "double" or "single"')
    end if
    if (trim(tprec) .eq. 'single') then
       this%wsingle = .true.
    else if (trim(tprec) .eq. 'double') then
       this%wsingle = .false.
    else
       call neko_error('fdm: transform_precision is "double" or "single"')
    end if
    if (this%wsingle .and. NEKO_BCKND_DEVICE .ne. 1) then
       call neko_log%message('fdm: transform_precision "single" ignored on the CPU backend (host path in double)')
       this%wsingle = .false.
    end if
    if (this%wsingle) this%single = .false.   ! the exchanges are in single precision anyway
    if (this%single .and. pe_size .eq. 1) then
       call neko_log%message('fdm: exchange_precision "single" ignored on one rank (no exchanges)')
       this%single = .false.
    end if
    this%xfloat = this%single .or. this%wsingle
    this%ready = .false.
  end subroutine fdm_init

  !> Stops at a key of the preconditioner's dictionary that the fdm does not
  !! know: a misspelt one, or one of the options removed on 2026-12-16.
  subroutine fdm_check_keys(json)
    type(json_file), intent(inout) :: json
    type(json_core) :: core
    type(json_value), pointer :: root, child
    character(len=:), allocatable :: key
    integer :: i

    call json%get_core(core)
    call json%get(root)
    do i = 1, core%count(root)
       call core%get_child(root, i, child)
       call core%info(child, name = key)
       select case (key)
       case ('type', 'transform_precision', 'exchange_precision', 'rank_grid', 'profile')
          continue
       case ('residual')
          call neko_error('fdm: the option "residual" was removed: "monitor": true in the solver''s block ' // &
               '(next to "type" and "absolute_tolerance") measures the residual at every solve')
       case ('verbose')
          call neko_error('fdm: the option "verbose" was removed: the setup details are in Neko''s verbose ' // &
               'log (environment variable NEKO_LOG_LEVEL=2)')
       case ('autotune')
          call neko_error('fdm: the option "autotune" was removed: "rank_grid": [Py, Pz] fixes the layout ' // &
               '([1, number of ranks]: slabs), without it the layout is timed')
       case ('bloch', 'fold', 'fft', 'axes', 'chunks')
          call neko_error('fdm: the option "' // key // '" was removed (the setup chooses the transforms)')
       case default
          call neko_error('fdm: unknown option "' // key // '"; known: transform_precision, ' // &
               'exchange_precision, rank_grid, profile')
       end select
    end do
  end subroutine fdm_check_keys

  !> The setup, with the layout chosen by timing: the cost of a solve does
  !! not depend on the right-hand side, so each candidate layout (the slab
  !! scheme and the 2D rank grids Py x Pz) is set up and timed on a random
  !! right-hand side, and the fastest is kept. The choice is made once per
  !! mesh and rank count: the other instances of a run (velocity, scalar)
  !! take it over. A layout given in the case file ("rank_grid") is not
  !! timed. The layouts give the same solution to round-off (not bit for
  !! bit): fix the layout for runs that must be reproducible across restarts.
  subroutine fdm_setup_tuned(this)
    class(fdm_pc_t), intent(inout), target :: this
    integer, parameter :: maxc = 6
    integer :: cPy(maxc), cPz(maxc), nc, c, best, q, P, ierr, rep
    real(kind=dp) :: t(maxc), t0, tt
    type(field_t), pointer :: fr, fz
    integer :: idx(2), n
    character(len=LOG_SIZE) :: log_buf

    P = pe_size
    if (this%grid_forced .or. P .lt. 4) then
       call fdm_setup(this)
       return
    end if
    if (tuned_P .eq. P .and. tuned_nelv .eq. this%coef%msh%glb_nelv) then
       this%Py = tuned_Py
       this%Pz = tuned_Pz
       this%twod = this%Py .gt. 1
       call fdm_setup(this)
       return
    end if

    ! the candidates: the slab scheme, and the rank grids Py x Pz with the
    ! largest Py <= sqrt(P) (at most maxc - 1 of them)
    nc = 1
    cPy(1) = 1
    cPz(1) = P
    do q = int(sqrt(real(P, dp)) + 0.5_dp), 2, -1
       if (mod(P, q) .eq. 0 .and. nc .lt. maxc) then
          nc = nc + 1
          cPy(nc) = q
          cPz(nc) = P / q
       end if
    end do

    n = this%coef%dof%size()
    call neko_scratch_registry%request_field(fr, idx(1), .false.)
    call neko_scratch_registry%request_field(fz, idx(2), .false.)
    call random_number(fr%x)
    if (NEKO_BCKND_DEVICE .eq. 1) call device_memcpy(fr%x, fr%x_d, n, HOST_TO_DEVICE, sync = .true.)

    t = huge(1.0_dp)
    this%quiet = .true.
    do c = 1, nc
       this%Py = cPy(c)
       this%Pz = cPz(c)
       this%twod = this%Py .gt. 1
       call fdm_setup(this)
       this%h1 = 1.0_dp
       this%h2 = 1.0_dp
       call fdm_apply(this, fz%x, fr%x, n)   ! the first solve loads libraries and touches the buffers
       do rep = 1, 2
          if (NEKO_BCKND_DEVICE .eq. 1) call device_sync()
          call MPI_Barrier(NEKO_COMM, ierr)
          t0 = MPI_Wtime()
          call fdm_apply(this, fz%x, fr%x, n)
          call fdm_apply(this, fz%x, fr%x, n)
          call fdm_apply(this, fz%x, fr%x, n)
          if (NEKO_BCKND_DEVICE .eq. 1) call device_sync()
          call MPI_Barrier(NEKO_COMM, ierr)
          tt = (MPI_Wtime() - t0) / 3.0_dp
          call MPI_Allreduce(MPI_IN_PLACE, tt, 1, MPI_DOUBLE_PRECISION, MPI_MAX, NEKO_COMM, ierr)
          t(c) = min(t(c), tt)
       end do
       call fdm_reset(this)
    end do
    this%quiet = .false.
    this%nsolve = 0
    call neko_scratch_registry%relinquish_field(idx)

    best = minloc(t(1:nc), 1)
    this%Py = cPy(best)
    this%Pz = cPz(best)
    this%twod = this%Py .gt. 1
    tuned_P = P
    tuned_nelv = this%coef%msh%glb_nelv
    tuned_Py = this%Py
    tuned_Pz = this%Pz

    call neko_log%section('fdm autotune')
    do c = 1, nc
       if (cPy(c) .eq. 1) then
          write(log_buf, '(A,F10.3,A)') 'slab             : ', 1.0e3_dp * t(c), ' ms per solve'
       else
          write(log_buf, '(A,I4,A,I5,A,F10.3,A)') 'grid ', cPy(c), ' x', cPz(c), ' : ', 1.0e3_dp * t(c), &
               ' ms per solve'
       end if
       call neko_log%message(log_buf)
    end do
    if (this%Py .eq. 1) then
       call neko_log%message('Chose      : slab')
    else
       write(log_buf, '(A,I0,A,I0)') 'Chose      : rank grid ', this%Py, ' x ', this%Pz
       call neko_log%message(log_buf)
    end if
    call neko_log%end_section()

    call fdm_setup(this)
  end subroutine fdm_setup_tuned

  !> Takes the setup down (as fdm_free) but keeps the instance attached to
  !! its coefficients and boundary conditions, for another fdm_setup.
  subroutine fdm_reset(this)
    class(fdm_pc_t), intent(inout) :: this
    type(coef_t), pointer :: coef
    type(bc_list_t), pointer :: bclst
    coef => this%coef
    bclst => this%bclst
    call fdm_free(this)
    this%coef => coef
    this%bclst => bclst
  end subroutine fdm_reset

  subroutine fdm_setup(this)
    class(fdm_pc_t), intent(inout), target :: this
    type(coef_t), pointer :: coef
    type(bc_list_t), pointer :: bclst
    character(len=LOG_SIZE) :: log_buf
    integer :: lx, n, nelv, d, i, e, p, ierr, nf, np, me, q, k, c, m
    integer(kind=8) :: ncol
    integer :: Py, Pz, jme, kme, jo, ko, ix, iy, iz, xl, yl, zl, r, j
    integer(kind=8) :: nfree, maxbuf, u8, izf, i8
    integer, allocatable :: xr(:), yr(:), zr(:), yr2(:), dest(:), slot(:), fill(:), gs2(:)
    integer(kind=8), allocatable :: hu2(:)
    real(kind=dp) :: t0
    integer, allocatable :: zs(:), cs(:), perm(:)
    integer(kind=8), allocatable :: hu(:), hr(:), ukey(:)
    real(kind=dp), allocatable :: edges(:,:)   ! (0:maxE, 3)
    real(kind=dp), allocatable :: grid(:,:)    ! (nfull max, 3)
    integer, allocatable :: idx(:,:)           ! (n, 3): 1-based node index per direction
    logical, allocatable :: flag(:)
    integer :: maxE, maxfull, cnt(2, 3, 2), bad, iu(3)
    real(kind=dp) :: tol(3)
    real(kind=rp) :: rdummy
    logical :: cap(3)

    coef => this%coef
    bclst => this%bclst
    lx = coef%Xh%lx
    if (coef%Xh%ly .ne. lx .or. coef%Xh%lz .ne. lx) call neko_error('fdm: lx = ly = lz required')
    if (lx .lt. 2) call neko_error('fdm: polynomial order >= 1 required')
    n = coef%dof%size()
    nelv = coef%msh%nelv
    this%lx = lx
    this%n = n

    if (.not. this%quiet) call neko_log%section('fdm preconditioner')
    t0 = MPI_Wtime()

    ! 1. element edges per direction (global), the 1D GLL grids
    call element_edges(coef, edges, this%ne, maxE)
    do d = 1, 3
       ! 1e-8 relative in a double Neko; a single-precision Neko's coordinates
       ! are floats (rounding 1e-7 relative)
       tol(d) = max(1.0e-8_dp, 100.0_dp * epsilon(1.0_rp)) * (edges(this%ne(d), d) - edges(0, d))
       this%nfull(d) = this%ne(d) * (lx - 1) + 1
    end do
    maxfull = maxval(this%nfull)
    allocate(grid(maxfull, 3))
    grid = 0.0_dp
    do d = 1, 3
       do e = 0, this%ne(d) - 1
          do i = 1, lx
             grid(e * (lx - 1) + i, d) = edges(e, d) + &
                  0.5_dp * (edges(e + 1, d) - edges(e, d)) * (coef%Xh%zg(i, 1) + 1.0_dp)
          end do
       end do
    end do

    call phase_time(this, t0, 'edges')
    ! 2. each point's node indices
    allocate(idx(n, 3))
    call point_indices(coef%dof%x%x, coef%dof%y%x, coef%dof%z%x, n, grid, maxfull, this%nfull, tol, idx)

    call phase_time(this, t0, 'points')
    ! 3. periodic directions from the mesh's periodic facets
    call periodic_directions(coef, idx, lx, this%nfull, this%periodic)
    ! 3b. which mesh direction is the solver's x, y, z. In the slab scheme
    ! the solver's y is applied from the left with a dense basis, while x and
    ! z take the Bloch basis (FFT) where the direction is periodic with equal
    ! elements. If the mesh's y could use one and another direction cannot,
    ! the two are exchanged, so that the wall-normal direction may be any of
    ! the mesh's. Everything below is in the solver's directions: the element
    ! layout enters through the node indices idx only.
    this%ax = [1, 2, 3]
    do d = 1, 3
       cap(d) = this%periodic(d)
       do e = 1, this%ne(d) - 1
          if (abs((edges(e + 1, d) - edges(e, d)) - (edges(1, d) - edges(0, d))) .gt. &
               1.0e-10_dp * (edges(1, d) - edges(0, d))) cap(d) = .false.
       end do
    end do
    if (cap(2) .and. .not. cap(3)) then
       this%ax = [1, 3, 2]
    else if (cap(2) .and. .not. cap(1)) then
       this%ax = [2, 1, 3]
    end if
    if (any(this%ax .ne. [1, 2, 3])) then
       edges = edges(:, this%ax)
       grid = grid(:, this%ax)
       idx = idx(:, this%ax)
       tol = tol(this%ax)
       this%ne = this%ne(this%ax)
       this%nfull = this%nfull(this%ax)
       this%periodic = this%periodic(this%ax)
       write(log_buf, '(A,A1,A,A1,A,A1)') 'Axes       : the solver''s x, y, z are the mesh''s ', &
            'xyz'(this%ax(1):this%ax(1)), ', ', 'xyz'(this%ax(2):this%ax(2)), ', ', 'xyz'(this%ax(3):this%ax(3))
       if (.not. this%quiet) call neko_log%message(log_buf)
    end if
    do d = 1, 3
       this%nu(d) = this%nfull(d)
       if (this%periodic(d)) this%nu(d) = this%nfull(d) - 1
    end do

    do d = 1, 3
       ! found by the review of 2026-10-13: with two elements in a periodic
       ! direction the solve is not Neko's inverse (residual ratios 0.05-1;
       ! Neko's periodic connectivity is degenerate there; not understood)
       if (this%periodic(d) .and. this%ne(d) .eq. 2) &
            call neko_error('fdm: a periodic direction with 2 elements is not supported')
    end do
    call phase_time(this, t0, 'periodic')
    ! 4. Dirichlet faces from the bc list's Dirichlet masks
    allocate(flag(n))
    flag = .false.
    do i = 1, bclst%size()
       call mark_dirichlet(bclst%get(i), flag, n, this%quiet)
    end do
    ! cnt(1, d, side): points on the face; cnt(2, d, side): flagged among them
    cnt = 0
    do p = 1, n
       do d = 1, 3
          if (this%periodic(d)) cycle
          if (idx(p, d) .eq. 1) then
             cnt(1, d, 1) = cnt(1, d, 1) + 1
             if (flag(p)) cnt(2, d, 1) = cnt(2, d, 1) + 1
          else if (idx(p, d) .eq. this%nfull(d)) then
             cnt(1, d, 2) = cnt(1, d, 2) + 1
             if (flag(p)) cnt(2, d, 2) = cnt(2, d, 2) + 1
          end if
       end do
    end do
    call MPI_Allreduce(MPI_IN_PLACE, cnt, 12, MPI_INTEGER, MPI_SUM, NEKO_COMM, ierr)
    do d = 1, 3
       if (this%periodic(d)) cycle
       if (cnt(2, d, 1) .gt. 0 .and. cnt(2, d, 1) .lt. cnt(1, d, 1)) &
            call neko_error('fdm: a Dirichlet condition covers part of a box face (low end)')
       if (cnt(2, d, 2) .gt. 0 .and. cnt(2, d, 2) .lt. cnt(1, d, 2)) &
            call neko_error('fdm: a Dirichlet condition covers part of a box face (high end)')
       this%dir_lo(d) = cnt(2, d, 1) .gt. 0 .and. cnt(2, d, 1) .eq. cnt(1, d, 1)
       this%dir_hi(d) = cnt(2, d, 2) .gt. 0 .and. cnt(2, d, 2) .eq. cnt(1, d, 2)
    end do
    bad = 0
    do p = 1, n
       if (.not. flag(p)) cycle
       if (.not. on_dirichlet_face(this, idx(p, :))) bad = bad + 1
    end do
    call MPI_Allreduce(MPI_IN_PLACE, bad, 1, MPI_INTEGER, MPI_SUM, NEKO_COMM, ierr)
    if (bad .gt. 0) call neko_error('fdm: Dirichlet nodes that are not on a whole box face')

    call phase_time(this, t0, 'dirichlet')
    ! 5. the 1D operators and eigenbases
    do d = 1, 3
       this%lo(d) = 0
       if (.not. this%periodic(d) .and. this%dir_lo(d)) this%lo(d) = 1
       nf = this%nu(d)
       if (.not. this%periodic(d)) then
          if (this%dir_lo(d)) nf = nf - 1
          if (this%dir_hi(d)) nf = nf - 1
       end if
       if (nf .lt. 1) call neko_error('fdm: a direction has no free node')
       this%nf(d) = nf
    end do
    call setup_direction(this, 1, edges(0:this%ne(1), 1), this%Sx, this%lamx)
    call setup_direction(this, 2, edges(0:this%ne(2), 2), this%Sy, this%lamy)
    call setup_direction(this, 3, edges(0:this%ne(3), 3), this%Sz, this%lamz)
    ! the host path applies x and z from the right: Bloch bases there for
    ! uniform periodic directions. (y: from the right in the 2D scheme only;
    ! the slab scheme applies it from the left, with the dense or the
    ! even/odd basis.)
    ! On a device the slab scheme uses them for x and z as well (a batched
    ! FFT over the element index and the block matrices in a kernel, instead
    ! of the dense GEMMs), where the build has an FFT library; the 2D scheme
    ! keeps the dense bases.
    this%dev_bloch = .false.
    if (NEKO_BCKND_DEVICE .eq. 1 .and. .not. this%twod) this%dev_bloch = fdm_dev_has_fft() .eq. 1
    if (NEKO_BCKND_DEVICE .eq. 0 .or. this%dev_bloch) then
       call setup_bloch(this, 1, edges(0:this%ne(1), 1), this%lamx)
       if (this%twod) call setup_bloch(this, 2, edges(0:this%ne(2), 2), this%lamy)
       call setup_bloch(this, 3, edges(0:this%ne(3), 3), this%lamz)
    end if
    if (NEKO_BCKND_DEVICE .eq. 0) then
       call setup_fold(this, 1, edges(0:this%ne(1), 1), this%Sx, this%lamx)
       call setup_fold(this, 2, edges(0:this%ne(2), 2), this%Sy, this%lamy)
       call setup_fold(this, 3, edges(0:this%ne(3), 3), this%Sz, this%lamz)
    end if

    call phase_time(this, t0, 'operators')
    ! 6. the distributed layout: z-slabs of the free grid for the x and y
    ! transforms, z-pencils (ranges of the (x, y) column index) for z
    nfree = int(this%nf(1), 8) * this%nf(2) * this%nf(3)
    ncol = int(this%nf(1), 8) * this%nf(2)
    if (ncol .ge. int(huge(1), 8)) call neko_error('fdm: more than 2^31 free nodes in a plane')
    np = pe_size
    me = pe_rank
    this%P = np
    this%me = me
    allocate(zs(0:np), cs(0:np))
    do q = 0, np
       zs(q) = int((int(this%nf(3), 8) * q) / np)
       cs(q) = int((ncol * q) / np)
    end do
    this%nzl = zs(me + 1) - zs(me)
    this%ncl = cs(me + 1) - cs(me)
    this%cs_me = cs(me)
    this%zs0 = zs(me)
    this%nslab = ncol * this%nzl
    this%npencil = int(this%ncl, 8) * this%nf(3)
    if (max(this%nslab, this%npencil, int(n, 8)) .ge. int(huge(1), 8)) &
         call neko_error('fdm: a rank holds more than 2^31 values (32-bit local indices)')
    ! the free nodes this rank holds, one representative point each, in
    ! grid order (x fastest, then y, then z: grouped by the slab owner):
    ! the points sorted by their 64-bit global free index, then unique; no
    ! array over the global grid
    allocate(this%sidx(n), ukey(n), perm(n))
    m = 0
    do p = 1, n
       this%sidx(p) = 0
       do d = 1, 3
          iu(d) = mod(idx(p, d) - 1, this%nu(d)) - this%lo(d)   ! 0-based free index
          if (iu(d) .lt. 0 .or. iu(d) .ge. this%nf(d)) iu(d) = -1
       end do
       if (any(iu .lt. 0)) cycle
       m = m + 1
       ukey(m) = 1_8 + iu(1) + int(this%nf(1), 8) * (iu(2) + int(this%nf(2), 8) * iu(3))
       perm(m) = p
    end do
    call radixsort_i8(ukey, perm, m)
    k = 0
    do i = 1, m
       if (i .eq. 1) then
          k = 1
       else if (ukey(i) .ne. ukey(k)) then
          k = k + 1
          ukey(k) = ukey(i)
          perm(k) = perm(i)
       end if
    end do
    this%nheld = k
    allocate(this%gsend(max(this%nheld, 1_8)), hu(max(this%nheld, 1_8)))
    this%gsend(1:k) = perm(1:k)
    hu(1:k) = ukey(1:k)
    deallocate(ukey, perm)
    ! sidx(p): the position of the point's node in the held list
    do p = 1, n
       do d = 1, 3
          iu(d) = mod(idx(p, d) - 1, this%nu(d)) - this%lo(d)
          if (iu(d) .lt. 0 .or. iu(d) .ge. this%nf(d)) iu(d) = -1
       end do
       if (any(iu .lt. 0)) cycle
       u8 = 1_8 + iu(1) + int(this%nf(1), 8) * (iu(2) + int(this%nf(2), 8) * iu(3))
       this%sidx(p) = bsearch_i8(hu, int(this%nheld), u8)
       if (this%sidx(p) .le. 0) call neko_error('fdm: a point is not in the held list')
    end do
    if (this%twod) then
       ! ---- the 2D scheme: rank me = j + Py k; layouts A (x whole, y in Y_j,
       ! z in Z_k), B (x in X_j, y whole, z in Z_k), C (x in X_j, y in Y'_k, z whole)
       Py = this%Py
       Pz = this%Pz
       jme = mod(me, Py)
       kme = me / Py
       this%jme = jme
       this%kme = kme
       allocate(xr(0:Py), yr(0:Py), zr(0:Pz), yr2(0:Pz))
       do q = 0, Py
          xr(q) = int((int(this%nf(1), 8) * q) / Py)
          yr(q) = int((int(this%nf(2), 8) * q) / Py)
       end do
       do q = 0, Pz
          zr(q) = int((int(this%nf(3), 8) * q) / Pz)
          yr2(q) = int((int(this%nf(2), 8) * q) / Pz)
       end do
       this%nyA = yr(jme + 1) - yr(jme)
       this%nzA = zr(kme + 1) - zr(kme)
       this%nxB = xr(jme + 1) - xr(jme)
       this%nyC = yr2(kme + 1) - yr2(kme)
       this%x0B = xr(jme)
       this%y0C = yr2(kme)
       this%nA = int(this%nf(1), 8) * this%nyA * this%nzA
       this%nB = int(this%nxB, 8) * this%nf(2) * this%nzA
       this%nC = int(this%nxB, 8) * this%nyC * this%nf(3)
       if (max(this%nA, this%nB, this%nC) .ge. int(huge(1), 8)) &
            call neko_error('fdm: a rank holds more than 2^31 values (32-bit local indices)')
       ! node exchange: a held node goes to the A-owner of its (y, z); the
       ! held list is regrouped by destination rank
       allocate(this%fs_cnt(np), this%fs_dsp(np), this%fr_cnt(np), this%fr_dsp(np))
       allocate(dest(max(this%nheld, 1_8)), slot(max(this%nheld, 1_8)), fill(np))
       this%fs_cnt = 0
       do k = 1, int(this%nheld)
          u8 = hu(k) - 1
          iy = int(mod(u8 / this%nf(1), int(this%nf(2), 8)))
          iz = int(u8 / (int(this%nf(1), 8) * this%nf(2)))
          jo = range_owner(iy, yr, Py)
          ko = range_owner(iz, zr, Pz)
          dest(k) = jo + Py * ko
          this%fs_cnt(dest(k) + 1) = this%fs_cnt(dest(k) + 1) + 1
       end do
       call MPI_Alltoall(this%fs_cnt, 1, MPI_INTEGER, this%fr_cnt, 1, MPI_INTEGER, NEKO_COMM, ierr)
       this%fs_dsp(1) = 0
       this%fr_dsp(1) = 0
       do q = 2, np
          this%fs_dsp(q) = this%fs_dsp(q - 1) + this%fs_cnt(q - 1)
          this%fr_dsp(q) = this%fr_dsp(q - 1) + this%fr_cnt(q - 1)
       end do
       fill = this%fs_dsp
       do k = 1, int(this%nheld)
          fill(dest(k) + 1) = fill(dest(k) + 1) + 1
          slot(k) = fill(dest(k) + 1)
       end do
       allocate(gs2(max(this%nheld, 1_8)), hu2(max(this%nheld, 1_8)))
       do k = 1, int(this%nheld)
          gs2(slot(k)) = this%gsend(k)
          hu2(slot(k)) = hu(k)
       end do
       this%gsend(1:this%nheld) = gs2(1:this%nheld)
       hu(1:this%nheld) = hu2(1:this%nheld)
       do p = 1, n
          if (this%sidx(p) .gt. 0) this%sidx(p) = slot(this%sidx(p))
       end do
       deallocate(dest, slot, fill, gs2, hu2)
       this%nrecv = sum(this%fr_cnt)
       allocate(hr(max(this%nrecv, 1_8)), this%rpos(max(this%nrecv, 1_8)))
       call MPI_Alltoallv(hu, this%fs_cnt, this%fs_dsp, MPI_INTEGER8, hr, this%fr_cnt, this%fr_dsp, &
            MPI_INTEGER8, NEKO_COMM, ierr)
       do k = 1, int(this%nrecv)
          u8 = hr(k) - 1
          ix = int(mod(u8, int(this%nf(1), 8)))
          iy = int(mod(u8 / this%nf(1), int(this%nf(2), 8)))
          iz = int(u8 / (int(this%nf(1), 8) * this%nf(2)))
          if (NEKO_BCKND_DEVICE .eq. 1) then
             this%rpos(k) = 1 + ix + this%nf(1) * ((iy - yr(jme)) + this%nyA * (iz - zr(kme)))
          else
             ! the host's layout A: y fastest in a z plane (x is applied from the right)
             this%rpos(k) = 1 + (iy - yr(jme)) + this%nyA * (ix + this%nf(1) * (iz - zr(kme)))
          end if
       end do
       ! the groups: comm_k (same k, Py ranks ordered by j), comm_j (same j, Pz ranks by k)
       call MPI_Comm_split(NEKO_COMM, kme, jme, this%comm_k, ierr)
       call MPI_Comm_split(NEKO_COMM, jme, kme, this%comm_j, ierr)
       ! A -> B inside the k-group: rank j' gets x in X_j' of every local (y, z)
       allocate(this%t1s_cnt(Py), this%t1s_dsp(Py), this%t1r_cnt(Py), this%t1r_dsp(Py))
       do q = 0, Py - 1
          this%t1s_cnt(q + 1) = (xr(q + 1) - xr(q)) * this%nyA * this%nzA
          this%t1r_cnt(q + 1) = this%nxB * (yr(q + 1) - yr(q)) * this%nzA
       end do
       this%t1s_dsp(1) = 0
       this%t1r_dsp(1) = 0
       do q = 2, Py
          this%t1s_dsp(q) = this%t1s_dsp(q - 1) + this%t1s_cnt(q - 1)
          this%t1r_dsp(q) = this%t1r_dsp(q - 1) + this%t1r_cnt(q - 1)
       end do
       allocate(this%posA(max(this%nA, 1_8)), this%tabB(max(this%nB, 1_8)))
       do i8 = 0, this%nA - 1
          if (NEKO_BCKND_DEVICE .eq. 1) then
             ix = int(mod(i8, int(this%nf(1), 8)))
             yl = int(mod(i8 / this%nf(1), int(this%nyA, 8)))
          else
             yl = int(mod(i8, int(this%nyA, 8)))
             ix = int(mod(i8 / this%nyA, int(this%nf(1), 8)))
          end if
          zl = int(i8 / (int(this%nf(1), 8) * this%nyA))
          q = range_owner(ix, xr, Py)
          this%posA(i8 + 1) = 1 + this%t1s_dsp(q + 1) + (ix - xr(q)) + (xr(q + 1) - xr(q)) * (yl + this%nyA * zl)
       end do
       r = 0
       do j = 0, Py - 1
          do zl = 0, this%nzA - 1
             do yl = 0, yr(j + 1) - yr(j) - 1
                do xl = 0, this%nxB - 1
                   r = r + 1
                   this%tabB(r) = 1 + xl + this%nxB * ((yr(j) + yl) + this%nf(2) * zl)
                end do
             end do
          end do
       end do
       if (int(r, 8) .ne. this%nB) call neko_error('fdm: tabB size mismatch')
       ! B -> C inside the j-group: rank k' gets y in Y'_k' of every local (x, z)
       allocate(this%t2s_cnt(Pz), this%t2s_dsp(Pz), this%t2r_cnt(Pz), this%t2r_dsp(Pz))
       do q = 0, Pz - 1
          this%t2s_cnt(q + 1) = this%nxB * (yr2(q + 1) - yr2(q)) * this%nzA
          this%t2r_cnt(q + 1) = this%nxB * this%nyC * (zr(q + 1) - zr(q))
       end do
       this%t2s_dsp(1) = 0
       this%t2r_dsp(1) = 0
       do q = 2, Pz
          this%t2s_dsp(q) = this%t2s_dsp(q - 1) + this%t2s_cnt(q - 1)
          this%t2r_dsp(q) = this%t2r_dsp(q - 1) + this%t2r_cnt(q - 1)
       end do
       allocate(this%posB(max(this%nB, 1_8)), this%tabC(max(this%nC, 1_8)))
       do i8 = 0, this%nB - 1
          xl = int(mod(i8, int(this%nxB, 8)))
          iy = int(mod(i8 / this%nxB, int(this%nf(2), 8)))
          zl = int(i8 / (int(this%nxB, 8) * this%nf(2)))
          q = range_owner(iy, yr2, Pz)
          this%posB(i8 + 1) = 1 + this%t2s_dsp(q + 1) + xl + this%nxB * ((iy - yr2(q)) + (yr2(q + 1) - yr2(q)) * zl)
       end do
       r = 0
       do k = 0, Pz - 1
          do zl = 0, zr(k + 1) - zr(k) - 1
             do yl = 0, this%nyC - 1
                do xl = 0, this%nxB - 1
                   r = r + 1
                   this%tabC(r) = 1 + xl + this%nxB * (yl + this%nyC * (zr(k) + zl))
                end do
             end do
          end do
       end do
       if (int(r, 8) .ne. this%nC) call neko_error('fdm: tabC size mismatch')
       ! the slab-scheme tables stay empty
       this%nzl = 0
       this%ncl = 0
       this%nslab = 0
       this%npencil = 0
       allocate(this%cdest(1), this%cstride(1))   ! unused by the 2D scheme
       this%cdest = 0
       this%cstride = 0
       allocate(this%ts_cnt(np), this%ts_dsp(np), this%tr_cnt(np), this%tr_dsp(np))
       this%ts_cnt = 0
       this%ts_dsp = 0
       this%tr_cnt = 0
       this%tr_dsp = 0
    else
       ! node exchange: a held node goes to the owner of its z plane
       allocate(this%fs_cnt(np), this%fs_dsp(np), this%fr_cnt(np), this%fr_dsp(np))
       this%fs_cnt = 0
       q = 0
       do k = 1, int(this%nheld)
          izf = (hu(k) - 1) / ncol
          do while (izf .ge. int(zs(q + 1), 8))
             q = q + 1
          end do
          this%fs_cnt(q + 1) = this%fs_cnt(q + 1) + 1
       end do
       call MPI_Alltoall(this%fs_cnt, 1, MPI_INTEGER, this%fr_cnt, 1, MPI_INTEGER, NEKO_COMM, ierr)
       this%fs_dsp(1) = 0
       this%fr_dsp(1) = 0
       do q = 2, np
          this%fs_dsp(q) = this%fs_dsp(q - 1) + this%fs_cnt(q - 1)
          this%fr_dsp(q) = this%fr_dsp(q - 1) + this%fr_cnt(q - 1)
       end do
       this%nrecv = sum(this%fr_cnt)
       allocate(hr(max(this%nrecv, 1_8)), this%rpos(max(this%nrecv, 1_8)))
       call MPI_Alltoallv(hu, this%fs_cnt, this%fs_dsp, MPI_INTEGER8, hr, this%fr_cnt, this%fr_dsp, &
            MPI_INTEGER8, NEKO_COMM, ierr)
       do k = 1, int(this%nrecv)
          u8 = hr(k) - 1
          if (NEKO_BCKND_DEVICE .eq. 1) then
             this%rpos(k) = int(1 + mod(u8, ncol) + ncol * (u8 / ncol - zs(me)))
          else
             ! the host slab: y fastest in a plane (x is applied from the right)
             ix = int(mod(u8, int(this%nf(1), 8)))
             iy = int(mod(u8 / this%nf(1), int(this%nf(2), 8)))
             this%rpos(k) = int(1 + iy + int(this%nf(2), 8) * ix + ncol * (u8 / ncol - zs(me)))
          end if
       end do
       ! the transpose: rank q gets the columns cs(q) .. cs(q+1)-1 of every
       ! local plane, packed plane by plane, which is the pencil layout
       allocate(this%ts_cnt(np), this%ts_dsp(np), this%tr_cnt(np), this%tr_dsp(np))
       allocate(this%cdest(ncol), this%cstride(ncol))
       do q = 0, np - 1
          this%ts_cnt(q + 1) = (cs(q + 1) - cs(q)) * this%nzl
          this%tr_cnt(q + 1) = this%ncl * (zs(q + 1) - zs(q))
          this%tr_dsp(q + 1) = this%ncl * zs(q)
       end do
       this%ts_dsp(1) = 0
       do q = 2, np
          this%ts_dsp(q) = this%ts_dsp(q - 1) + this%ts_cnt(q - 1)
       end do
       do q = 0, np - 1
          do c = cs(q), cs(q + 1) - 1
             this%cdest(c + 1) = this%ts_dsp(q + 1) + (c - cs(q))
             this%cstride(c + 1) = cs(q + 1) - cs(q)
          end do
       end do
    end if
    call phase_time(this, t0, 'layout')
    if (NEKO_BCKND_DEVICE .eq. 1) then
       ! the work type W (4 or 8 bytes) and Neko's real (the arrays of the solve)
       this%ctx = fdm_dev_setup(glb_cmd_queue, this%nf(1), this%nf(2), this%nf(3), this%nzl, this%ncl, &
            this%cs_me, n, this%nheld, this%nrecv, merge(1, 0, np .eq. 1), merge(1, 0, this%single), &
            merge(4, 8, this%wsingle), int(c_sizeof(rdummy), c_int), &
            this%Sx, this%Sy, this%Sz, this%lamx, this%lamy, this%lamz, this%gsend, this%rpos, this%sidx, &
            this%cdest, this%cstride)
       if (this%twod) call fdm_dev2_setup(this%ctx, this%nA, this%nB, this%nC, this%nyA, this%nzA, this%nxB, &
            this%nyC, this%x0B, this%y0C, this%posA, this%tabB, this%posB, this%tabC)
       if (this%dev_bloch) then
          call dev_bloch_upload(this, 1)
          call dev_bloch_upload(this, 3)
       end if
       ! the index tables live on the device from here on (the APU's host
       ! memory is the GPU's)
       deallocate(this%gsend, this%rpos, this%sidx, this%cdest, this%cstride)
       if (this%twod) deallocate(this%posA, this%tabB, this%posB, this%tabC)
       if (np .gt. 1 .and. .not. NEKO_DEVICE_MPI) then
          ! host staging in the exchange type (float or double)
          maxbuf = max(this%nheld, this%nrecv, this%nslab, this%npencil, this%nA, this%nB, this%nC, 1_8)
          if (this%xfloat) then
             allocate(this%hs4(maxbuf), this%hr4(maxbuf))
          else
             allocate(this%hs(maxbuf), this%hr(maxbuf))
          end if
       end if
    else
       call host_buffers(this)
    end if
    call phase_time(this, t0, 'device')

    write(log_buf, '(A,I0,A,I0,A,I0,A,I0)') 'Elements   : ', this%ne(1), ' x ', this%ne(2), ' x ', &
         this%ne(3), ', lx ', lx
    if (.not. this%quiet) call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,I0,A,I0,A,I0,A)') 'Free nodes : ', this%nf(1), ' x ', this%nf(2), ' x ', &
         this%nf(3), ' (', nfree, ')'
    if (.not. this%quiet) call neko_log%message(log_buf)
    write(log_buf, '(A,I0,A,I0,A,I0)') 'Ranks      : ', np, ', this one holds ', this%nheld, &
         ' nodes, receives ', this%nrecv
    if (.not. this%quiet) call neko_log%message(log_buf)
    if (this%twod) then
       write(log_buf, '(A,I0,A,I0,A,I0,A,I0,A,I0,A,I0)') 'Layout     : rank grid ', this%Py, ' x ', this%Pz, &
            ', A ', this%nyA, ' x ', this%nzA, ' (y, z), B x ', this%nxB, ', C y ', this%nyC
    else
       write(log_buf, '(A,I0,A,I0,A,A)') 'Layout     : slab planes ', this%nzl, ', pencil columns ', this%ncl, &
            ', exchanges in ', merge('single', 'double', this%xfloat)
    end if
    if (.not. this%quiet) call neko_log%message(log_buf)
    write(log_buf, '(A,A,A,A)') 'Precision  : transforms in ', merge('single', 'double', this%wsingle), &
         ', Neko real ', merge('single', 'double', rp .ne. dp)
    if (.not. this%quiet) call neko_log%message(log_buf)
    do d = 1, 3
       write(log_buf, '(A,I0,A,L1,A,L1,A,L1,A,I0)') 'Direction ', d, ': periodic ', this%periodic(d), &
            ', Dirichlet low ', this%dir_lo(d), ' high ', this%dir_hi(d), ', zero mode ', this%zero_mode(d)
       if (.not. this%quiet) call neko_log%message(log_buf)
    end do
    ! host path: the FFT or the dense transform in the Bloch bases, by timing
    call fdm_choose_fft(this)
    if (.not. this%quiet) call neko_log%end_section()
    this%ready = .true.
  end subroutine fdm_setup

  !> Chooses, per direction with a Bloch basis, between the dense transform
  !! over the element index and the FFT, by timing: which one is faster near
  !! 8 ... 24 elements depends on the machine. Both run on a random matrix of
  !! the shape the solve uses on this rank (forward and back, the slowest
  !! rank counts), once per mesh, rank count and layout. They agree to
  !! round-off, not bit for bit. The candidates of the layout tuning (quiet)
  !! use the FFT from FFT_STATIC_MIN elements on.
  subroutine fdm_choose_fft(this)
    class(fdm_pc_t), intent(inout), target :: this
    integer :: d, M(3), rep, ierr, v, pass
    real(kind=dp) :: t(2), t0
    real(kind=dp), allocatable :: x(:), y(:)
    logical :: cached, timed
    character(len=LOG_SIZE) :: log_buf

    if (NEKO_BCKND_DEVICE .ne. 0 .or. .not. any(this%bl%on)) return
    ! the row counts of the transforms' matrices on this rank
    if (this%twod) then
       M = [this%nyA, this%nxB, this%nxB * this%nyC]
       if (this%nA .eq. 0) M(1) = 0
       if (this%nB .eq. 0) M(2) = 0
       if (this%nC .eq. 0) M(3) = 0
    else
       M = [this%nf(2), 0, this%ncl]
       if (this%nslab .eq. 0) M(1) = 0
    end if
    cached = tfft_P .eq. pe_size .and. tfft_nelv .eq. this%coef%msh%glb_nelv .and. tfft_Py .eq. this%Py
    if (.not. cached .and. .not. this%quiet) then
       tfft_P = pe_size
       tfft_nelv = this%coef%msh%glb_nelv
       tfft_Py = this%Py
       tfft = -1
    end if
    do d = 1, 3
       associate (bl => this%bl(d))
         bl%fft = .false.
         if (.not. bl%on .or. .not. bl%fft_ok) cycle
         timed = .false.
         if (this%quiet) then
            bl%fft = bl%E .ge. FFT_STATIC_MIN
         else if (cached .and. tfft(d) .ge. 0) then
            bl%fft = tfft(d) .eq. 1
         else
            ! time both (every rank takes part: the reductions are global)
            allocate(x(max(M(d), 1) * bl%E * bl%N), y(max(M(d), 1) * bl%E * bl%N))
            call random_number(x)
            do v = 1, 2
               bl%fft = v .eq. 2
               t(v) = huge(1.0_dp)
               do pass = 1, 3
                  t0 = MPI_Wtime()
                  do rep = 1, 2
                     call bloch_right(bl, M(d), x, y, this%hwk, .false.)
                     call bloch_right(bl, M(d), y, x, this%hwk, .true.)
                  end do
                  t(v) = min(t(v), (MPI_Wtime() - t0) / 2.0_dp)
               end do
            end do
            deallocate(x, y)
            call MPI_Allreduce(MPI_IN_PLACE, t, 2, MPI_DOUBLE_PRECISION, MPI_MAX, NEKO_COMM, ierr)
            bl%fft = t(2) .lt. t(1)
            tfft(d) = merge(1, 0, bl%fft)
            timed = .true.
         end if
         if (.not. this%quiet) then
            if (timed) then
               write(log_buf, '(A,I0,A,F8.3,A,F8.3,A,A)') 'Direction ', d, ': Bloch transform dense ', &
                    1.0e3_dp * t(1), ' ms, FFT ', 1.0e3_dp * t(2), ' ms -> ', merge('FFT  ', 'dense', bl%fft)
            else
               write(log_buf, '(A,I0,A,A)') 'Direction ', d, ': Bloch transform over the elements: ', &
                    merge('FFT  ', 'dense', bl%fft)
            end if
            call neko_log%message(log_buf)
         end if
       end associate
    end do
  end subroutine fdm_choose_fft

  !> Logs the wall time of a setup phase (Neko's verbose log) and restarts
  !! the clock.
  subroutine phase_time(this, t0, what)
    class(fdm_pc_t), intent(in) :: this
    real(kind=dp), intent(inout) :: t0
    character(len=*), intent(in) :: what
    character(len=LOG_SIZE) :: log_buf
    if (.not. this%quiet) then
       write(log_buf, '(A,A,A,F8.2,A)') 'setup phase ', what, ': ', MPI_Wtime() - t0, ' s'
       call neko_log%message(log_buf, NEKO_LOG_VERBOSE)
    end if
    t0 = MPI_Wtime()
  end subroutine phase_time

  !> The element edges per direction: the union over elements of their
  !! coordinate extents, merged over ranks.
  subroutine element_edges(coef, edges, ne, maxE)
    type(coef_t), intent(in) :: coef
    real(kind=dp), allocatable, intent(out) :: edges(:,:)
    integer, intent(out) :: ne(3), maxE
    real(kind=dp), allocatable :: cand(:), glob(:), per_dir(:,:), tmp(:,:)
    integer, allocatable :: counts(:), displs(:)
    integer :: lx, nelv, e, d, i, j, k, m, nc, ierr, nglob, p
    real(kind=dp) :: lo, hi, v, span, tol
    integer :: nd(3)

    lx = coef%Xh%lx
    nelv = coef%msh%nelv
    allocate(counts(pe_size), displs(pe_size))
    allocate(per_dir(2 * nelv + 2, 3))
    nd = 0
    do d = 1, 3
       allocate(cand(2 * nelv))
       do e = 1, nelv
          ! from the element's vertices: they are double precision in the
          ! mesh whatever Neko's real is (the node coordinates of a
          ! single-precision build carry 1e-7 relative to the domain, 1e-5 of
          ! an element's size, which hid the uniformity of a direction from
          ! the Bloch bases)
          lo = huge(1.0_dp)
          hi = -huge(1.0_dp)
          do k = 1, 8
             v = coef%msh%elements(e)%e%pts(k)%p%x(d)
             lo = min(lo, v)
             hi = max(hi, v)
          end do
          cand(2 * e - 1) = lo
          cand(2 * e) = hi
       end do
       span = maxval(cand) - minval(cand)
       call MPI_Allreduce(MPI_IN_PLACE, span, 1, MPI_DOUBLE_PRECISION, MPI_MAX, NEKO_COMM, ierr)
       tol = max(1.0e-8_dp, 100.0_dp * epsilon(1.0_rp)) * span
       call sort_unique(cand, 2 * nelv, tol, nc)
       call MPI_Allgather(nc, 1, MPI_INTEGER, counts, 1, MPI_INTEGER, NEKO_COMM, ierr)
       displs(1) = 0
       do p = 2, pe_size
          displs(p) = displs(p - 1) + counts(p - 1)
       end do
       nglob = sum(counts)
       allocate(glob(nglob))
       call MPI_Allgatherv(cand, nc, MPI_DOUBLE_PRECISION, glob, counts, displs, &
            MPI_DOUBLE_PRECISION, NEKO_COMM, ierr)
       call sort_unique(glob, nglob, tol, m)
       nd(d) = m
       if (m .gt. size(per_dir, 1)) then   ! keep the directions already stored
          allocate(tmp(m, 3))
          tmp = 0.0_dp
          tmp(1:size(per_dir, 1), :) = per_dir
          call move_alloc(tmp, per_dir)
       end if
       per_dir(1:m, d) = glob(1:m)
       deallocate(cand, glob)
    end do
    ne = nd - 1
    maxE = maxval(ne)
    allocate(edges(0:maxE, 3))
    edges = 0.0_dp
    do d = 1, 3
       edges(0:ne(d), d) = per_dir(1:nd(d), d)
    end do
  end subroutine element_edges

  !> Sorts a(1:n) and keeps one of each group of values within tol: m values.
  subroutine sort_unique(a, n, tol, m)
    real(kind=dp), intent(inout) :: a(:)
    integer, intent(in) :: n
    real(kind=dp), intent(in) :: tol
    integer, intent(out) :: m
    integer :: i
    call heapsort(a, n)
    m = 0
    do i = 1, n
       if (m .eq. 0) then
          m = 1
          a(1) = a(i)
       else if (a(i) - a(m) .gt. tol) then
          m = m + 1
          a(m) = a(i)
       end if
    end do
  end subroutine sort_unique

  subroutine heapsort(a, n)
    real(kind=dp), intent(inout) :: a(:)
    integer, intent(in) :: n
    integer :: i
    real(kind=dp) :: t
    if (n .lt. 2) return
    do i = n / 2, 1, -1
       call sift(a, i, n)
    end do
    do i = n, 2, -1
       t = a(1)
       a(1) = a(i)
       a(i) = t
       call sift(a, 1, i - 1)
    end do
  contains
    subroutine sift(a, start, end)
      real(kind=dp), intent(inout) :: a(:)
      integer, intent(in) :: start, end
      integer :: root, child
      real(kind=dp) :: tmp
      root = start
      do while (2 * root .le. end)
         child = 2 * root
         if (child + 1 .le. end) then
            if (a(child + 1) .gt. a(child)) child = child + 1
         end if
         if (a(root) .lt. a(child)) then
            tmp = a(root)
            a(root) = a(child)
            a(child) = tmp
            root = child
         else
            return
         end if
      end do
    end subroutine sift
  end subroutine heapsort

  !> The range q (0-based) of the partition r(0:P) that contains i.
  pure function range_owner(i, r, P) result(q)
    integer, intent(in) :: i, P
    integer, intent(in) :: r(0:P)
    integer :: q
    q = 0
    do while (q .lt. P - 1 .and. i .ge. r(q + 1))
       q = q + 1
    end do
  end function range_owner

  !> Sorts the 64-bit keys key(1:n) ascending, carrying idx along: an LSD
  !! radix sort with 16-bit digits over the bits the largest key uses (stable,
  !! O(n) per pass; the heapsort below took 9 of the 15 s of setup on 9 M
  !! points).
  subroutine radixsort_i8(key, idx, n)
    integer(kind=8), intent(inout) :: key(:)
    integer, intent(inout) :: idx(:)
    integer, intent(in) :: n
    integer(kind=8), allocatable :: k2(:)
    integer, allocatable :: i2(:)
    integer(kind=8) :: kmax, cnt(0:65535), pos
    integer :: i, pass, npass, d
    if (n .lt. 2) return
    kmax = maxval(key(1:n))
    if (kmax .lt. 0) call neko_error('fdm: negative sort key')
    npass = 1
    do while (ishft(kmax, -16 * npass) .gt. 0)
       npass = npass + 1
    end do
    allocate(k2(n), i2(n))
    do pass = 0, npass - 1
       cnt = 0
       do i = 1, n
          d = int(iand(ishft(key(i), -16 * pass), 65535_8))
          cnt(d) = cnt(d) + 1
       end do
       pos = 0
       do d = 0, 65535
          kmax = cnt(d)
          cnt(d) = pos
          pos = pos + kmax
       end do
       do i = 1, n
          d = int(iand(ishft(key(i), -16 * pass), 65535_8))
          cnt(d) = cnt(d) + 1
          k2(cnt(d)) = key(i)
          i2(cnt(d)) = idx(i)
       end do
       key(1:n) = k2
       idx(1:n) = i2
    end do
    deallocate(k2, i2)
  end subroutine radixsort_i8

  !> Sorts the 64-bit keys key(1:n) ascending, carrying idx along (heapsort;
  !! kept as the reference of the radix sort).
  subroutine heapsort_i8(key, idx, n)
    integer(kind=8), intent(inout) :: key(:)
    integer, intent(inout) :: idx(:)
    integer, intent(in) :: n
    integer :: i
    if (n .lt. 2) return
    do i = n / 2, 1, -1
       call sift8(i, n)
    end do
    do i = n, 2, -1
       call swap8(1, i)
       call sift8(1, i - 1)
    end do
  contains
    subroutine swap8(a, b)
      integer, intent(in) :: a, b
      integer(kind=8) :: tk
      integer :: ti
      tk = key(a); key(a) = key(b); key(b) = tk
      ti = idx(a); idx(a) = idx(b); idx(b) = ti
    end subroutine swap8
    subroutine sift8(start, end)
      integer, intent(in) :: start, end
      integer :: root, child
      root = start
      do while (2 * root .le. end)
         child = 2 * root
         if (child + 1 .le. end) then
            if (key(child + 1) .gt. key(child)) child = child + 1
         end if
         if (key(root) .lt. key(child)) then
            call swap8(root, child)
            root = child
         else
            return
         end if
      end do
    end subroutine sift8
  end subroutine heapsort_i8

  !> Position of v in the sorted keys key(1:n), 0 if absent.
  pure function bsearch_i8(key, n, v) result(pos)
    integer(kind=8), intent(in) :: key(:), v
    integer, intent(in) :: n
    integer :: pos, lo, hi, mid
    pos = 0
    lo = 1
    hi = n
    do while (lo .le. hi)
       mid = (lo + hi) / 2
       if (key(mid) .eq. v) then
          pos = mid
          return
       else if (key(mid) .lt. v) then
          lo = mid + 1
       else
          hi = mid - 1
       end if
    end do
  end function bsearch_i8

  !> The 1D node index of every point per direction (the coordinate arrays
  !! are passed in sequence association as vectors of length n).
  subroutine point_indices(xs, ys, zs, n, grid, maxfull, nfull, tol, idx)
    integer, intent(in) :: n, maxfull, nfull(3)
    real(kind=rp), intent(in) :: xs(n), ys(n), zs(n)   ! Neko's coordinates
    real(kind=dp), intent(in) :: grid(maxfull, 3), tol(3)
    integer, intent(out) :: idx(n, 3)
    integer :: p, d
    real(kind=dp) :: x(3)
    character(len=LOG_SIZE) :: log_buf
    do p = 1, n
       x(1) = xs(p)
       x(2) = ys(p)
       x(3) = zs(p)
       do d = 1, 3
          idx(p, d) = nearest_index(grid(1:nfull(d), d), x(d))
          if (abs(grid(idx(p, d), d) - x(d)) .gt. tol(d)) then
             write(log_buf, '(A,I0,A,I0,A,ES12.4)') 'fdm: point ', p, &
                  ' is off the 1D GLL grid of direction ', d, ' by ', abs(grid(idx(p, d), d) - x(d))
             call neko_error(trim(log_buf))
          end if
       end do
    end do
  end subroutine point_indices

  !> Index of the entry of the sorted grid nearest to x.
  pure function nearest_index(grid, x) result(i)
    real(kind=dp), intent(in) :: grid(:), x
    integer :: i, lo, hi, mid
    lo = 1
    hi = size(grid)
    do while (hi - lo .gt. 1)
       mid = (lo + hi) / 2
       if (grid(mid) .le. x) then
          lo = mid
       else
          hi = mid
       end if
    end do
    if (abs(grid(hi) - x) .lt. abs(grid(lo) - x)) then
       i = hi
    else
       i = lo
    end if
  end function nearest_index

  !> periodic(d) from the mesh's periodic facets: a facet is normal to the
  !! direction whose node index is constant on it, and must lie on the box's
  !! boundary.
  subroutine periodic_directions(coef, idx, lx, nfull, periodic)
    type(coef_t), intent(in) :: coef
    integer, intent(in) :: idx(:,:), lx, nfull(3)
    logical, intent(out) :: periodic(3)
    integer :: m, f, e, i, j, k, d, p, lo(3), hi(3), flags(3), ierr, i0, i1, j0, j1, k0, k1

    flags = 0
    do m = 1, coef%msh%periodic%size
       f = coef%msh%periodic%facet_el(m)%x(1)
       e = coef%msh%periodic%facet_el(m)%x(2)
       i0 = 1; i1 = lx; j0 = 1; j1 = lx; k0 = 1; k1 = lx
       select case (f)
       case (1)
          i1 = 1
       case (2)
          i0 = lx
       case (3)
          j1 = 1
       case (4)
          j0 = lx
       case (5)
          k1 = 1
       case default
          k0 = lx
       end select
       lo = huge(1)
       hi = -huge(1)
       do k = k0, k1
          do j = j0, j1
             do i = i0, i1
                p = i + lx * ((j - 1) + lx * ((k - 1) + lx * (e - 1)))
                do d = 1, 3
                   lo(d) = min(lo(d), idx(p, d))
                   hi(d) = max(hi(d), idx(p, d))
                end do
             end do
          end do
       end do
       d = 0
       do p = 1, 3
          if (lo(p) .eq. hi(p)) d = p
       end do
       if (d .eq. 0) call neko_error('fdm: a periodic facet is not aligned with an axis')
       if (lo(d) .ne. 1 .and. lo(d) .ne. nfull(d)) &
            call neko_error('fdm: a periodic facet is not on the box boundary')
       flags(d) = 1
    end do
    call MPI_Allreduce(MPI_IN_PLACE, flags, 3, MPI_INTEGER, MPI_MAX, NEKO_COMM, ierr)
    periodic = flags .eq. 1
  end subroutine periodic_directions

  !> Flags the nodes of a Dirichlet condition; other types are ignored (mixed
  !! conditions are refused).
  subroutine mark_dirichlet(bc, flag, n, quiet)
    class(bc_t), intent(in) :: bc
    logical, intent(inout) :: flag(:)
    integer, intent(in) :: n
    logical, intent(in) :: quiet
    character(len=LOG_SIZE) :: log_buf
    integer :: m, i, cnt
    cnt = 0
    if (allocated(bc%msk)) cnt = bc%msk(0)
    if (.not. quiet) then
       write(log_buf, '(A,I0,A,I0,A)') 'bc type ', bc%bc_type, ' with ', cnt, ' masked nodes'
       call neko_log%message(log_buf, NEKO_LOG_VERBOSE)
    end if
    if (cnt .eq. 0) return
    if (bc%bc_type .eq. BC_DIRICHLET) then
       do i = 1, cnt
          m = bc%msk(i)
          if (m .ge. 1 .and. m .le. n) flag(m) = .true.
       end do
    else if (bc%bc_type .ne. BC_NEUMANN) then
       write(log_buf, '(A,I0,A)') 'fdm: a condition of type ', bc%bc_type, &
            ' (not Dirichlet or Neumann) is not supported'
       call neko_error(trim(log_buf))
    end if
  end subroutine mark_dirichlet

  pure function on_dirichlet_face(this, ix) result(yes)
    class(fdm_pc_t), intent(in) :: this
    integer, intent(in) :: ix(3)
    logical :: yes
    integer :: d
    yes = .false.
    do d = 1, 3
       if (this%periodic(d)) cycle
       if (this%dir_lo(d) .and. ix(d) .eq. 1) yes = .true.
       if (this%dir_hi(d) .and. ix(d) .eq. this%nfull(d)) yes = .true.
    end do
  end function on_dirichlet_face

  !> The assembled 1D stiffness and mass of direction d on its free nodes and
  !! their B-orthonormal eigenbasis: A S = B S Lambda, S^T B S = I.
  subroutine setup_direction(this, d, edges, S, lam)
    class(fdm_pc_t), intent(inout) :: this
    integer, intent(in) :: d
    real(kind=dp), intent(in) :: edges(0:)
    real(kind=dp), allocatable, intent(out) :: S(:,:), lam(:)
    real(kind=dp), allocatable :: K(:,:), A(:,:), B(:), At(:,:), work(:), Bf(:)
    integer, allocatable :: free(:)
    integer :: lx, N, E, nu, nf, e_, i, j, gi, gj, info, lwork, m
    real(kind=dp) :: h, lmax
    character(len=LOG_SIZE) :: log_buf

    lx = this%lx
    N = lx - 1
    E = this%ne(d)
    nu = this%nu(d)
    nf = this%nf(d)
    call reference_stiffness(real(this%coef%Xh%zg(:, 1), dp), real(this%coef%Xh%wx, dp), lx, K)
    allocate(A(nu, nu), B(nu))
    A = 0.0_dp
    B = 0.0_dp
    do e_ = 0, E - 1
       h = edges(e_ + 1) - edges(e_)
       do j = 1, lx
          gj = mod(e_ * N + j - 1, nu) + 1
          B(gj) = B(gj) + this%coef%Xh%wx(j) * h / 2.0_dp
          do i = 1, lx
             gi = mod(e_ * N + i - 1, nu) + 1
             A(gi, gj) = A(gi, gj) + (2.0_dp / h) * K(i, j)
          end do
       end do
    end do
    allocate(free(nf))
    m = 0
    do i = 1, nu
       if (.not. this%periodic(d)) then
          if (i .eq. 1 .and. this%dir_lo(d)) cycle
          if (i .eq. nu .and. this%dir_hi(d)) cycle
       end if
       m = m + 1
       free(m) = i
    end do
    allocate(At(nf, nf), Bf(nf), lam(nf), S(nf, nf))
    do j = 1, nf
       Bf(j) = B(free(j))
       do i = 1, nf
          At(i, j) = A(free(i), free(j)) / sqrt(B(free(i)) * B(free(j)))
       end do
    end do
    lwork = max(1, 3 * nf - 1) * 4
    allocate(work(lwork))
    call dsyev('V', 'U', nf, At, nf, lam, work, lwork, info)
    if (info .ne. 0) then
       write(log_buf, '(A,I0)') 'fdm: dsyev failed, info ', info
       call neko_error(trim(log_buf))
    end if
    do j = 1, nf
       do i = 1, nf
          S(i, j) = At(i, j) / sqrt(Bf(i))
       end do
    end do
    this%zero_mode(d) = 0
    if (this%periodic(d) .or. .not. (this%dir_lo(d) .or. this%dir_hi(d))) then
       lmax = maxval(abs(lam))
       if (abs(lam(1)) .gt. 1.0e-9_dp * lmax + 1.0e-14_dp) then
          write(log_buf, '(A,I0,A,ES12.4)') 'fdm: direction ', d, &
               ' should have a zero eigenvalue, smallest is ', lam(1)
          call neko_error(trim(log_buf))
       end if
       lam(1) = 0.0_dp
       this%zero_mode(d) = 1
    end if
  end subroutine setup_direction

  !> The Bloch basis of direction d (bloch_t) when it is periodic with equal
  !! elements; lam is replaced by the eigenvalues in the Bloch order (the
  !! zero mode stays first). Checked against the dense eigenvalues.
  subroutine setup_bloch(this, d, edges, lam)
    class(fdm_pc_t), intent(inout), target :: this
    integer, intent(in) :: d
    real(kind=dp), intent(in) :: edges(0:)
    real(kind=dp), intent(inout) :: lam(:)
    real(kind=dp), allocatable :: K(:,:), A(:,:), B(:), T(:,:), W(:,:), At(:,:), Ab(:,:), work(:), lb(:), ls(:)
    integer :: lx, N, E, nf, e_, i, j, gi, gj, q, m, ib, o, sz, info, lwork, row, kk
    real(kind=dp) :: h0, pi, leak, amax, err, lmax
    character(len=LOG_SIZE) :: log_buf
    type(bloch_t), pointer :: bl
    bl => this%bl(d)
    bl%on = .false.
    if (.not. this%periodic(d)) return
    E = this%ne(d)
    lx = this%lx
    N = lx - 1
    nf = E * N
    if (nf .ne. this%nf(d)) return
    h0 = edges(1) - edges(0)
    do e_ = 1, E - 1
       if (abs((edges(e_ + 1) - edges(e_)) - h0) .gt. 1.0e-10_dp * h0) then
          write(log_buf, '(A,I0,A)') 'Direction ', d, ': periodic with unequal elements, dense basis'
          if (.not. this%quiet) call neko_log%message(log_buf)
          return
       end if
    end do
    call reference_stiffness(real(this%coef%Xh%zg(:, 1), dp), real(this%coef%Xh%wx, dp), lx, K)
    allocate(A(nf, nf), B(nf))
    A = 0.0_dp
    B = 0.0_dp
    do e_ = 0, E - 1
       do j = 1, lx
          gj = mod(e_ * N + j - 1, nf) + 1
          B(gj) = B(gj) + this%coef%Xh%wx(j) * h0 / 2.0_dp
          do i = 1, lx
             gi = mod(e_ * N + i - 1, nf) + 1
             A(gi, gj) = A(gi, gj) + (2.0_dp / h0) * K(i, j)
          end do
       end do
    end do
    ! C: rows k = 0, (E/2 for even E), then the (cos k, sin k) pairs
    pi = acos(-1.0_dp)
    allocate(bl%C(E, E))
    bl%C(1, :) = 1.0_dp / sqrt(real(E, dp))
    row = 1
    if (mod(E, 2) .eq. 0) then
       row = 2
       do e_ = 0, E - 1
          bl%C(2, e_ + 1) = real(1 - 2 * mod(e_, 2), dp) / sqrt(real(E, dp))
       end do
    end if
    do kk = 1, (E - 1) / 2
       do e_ = 0, E - 1
          bl%C(row + 1, e_ + 1) = sqrt(2.0_dp / E) * cos(2.0_dp * pi * kk * e_ / E)
          bl%C(row + 2, e_ + 1) = sqrt(2.0_dp / E) * sin(2.0_dp * pi * kk * e_ / E)
       end do
       row = row + 2
    end do
    ! T = C x I_N (node m + N e -> transformed index m + N q); At = T A T^T
    allocate(T(nf, nf), W(nf, nf), At(nf, nf))
    T = 0.0_dp
    do q = 0, E - 1
       do e_ = 0, E - 1
          do m = 0, N - 1
             T(m + N * q + 1, m + N * e_ + 1) = bl%C(q + 1, e_ + 1)
          end do
       end do
    end do
    call dgemm('N', 'N', nf, nf, nf, 1.0_dp, T, nf, A, nf, 0.0_dp, W, nf)
    call dgemm('N', 'T', nf, nf, nf, 1.0_dp, W, nf, T, nf, 0.0_dp, At, nf)
    ! the blocks: k = 0 (with E/2): N or 2N columns, then 2N per pair
    bl%E = E
    bl%N = N
    bl%nb = 1 + (E - 1) / 2
    allocate(bl%off(bl%nb), bl%sz(bl%nb), bl%V(2 * N, 2 * N, bl%nb))
    bl%V = 0.0_dp
    bl%off(1) = 0
    bl%sz(1) = merge(2 * N, N, mod(E, 2) .eq. 0)
    do ib = 2, bl%nb
       bl%off(ib) = bl%off(ib - 1) + bl%sz(ib - 1)
       bl%sz(ib) = 2 * N
    end do
    ! the coupling between blocks must vanish (it is round-off)
    amax = maxval(abs(At))
    leak = 0.0_dp
    do ib = 1, bl%nb
       o = bl%off(ib)
       sz = bl%sz(ib)
       do j = o + 1, o + sz
          do i = 1, nf
             if (i .le. o .or. i .gt. o + sz) leak = max(leak, abs(At(i, j)))
          end do
       end do
    end do
    if (leak .gt. 1.0e-10_dp * amax) then
       write(log_buf, '(A,I0,A,ES10.2,A)') 'fdm: direction ', d, ': Bloch blocks couple (', leak / amax, &
            '), dense basis kept'
       if (.not. this%quiet) call neko_log%message(log_buf)
       deallocate(bl%C, bl%V, bl%off, bl%sz)
       return
    end if
    ! the B-orthonormal eigenbasis of every block (the transformed mass is
    ! B again: B depends on m only)
    lwork = max(1, 6 * N - 1) * 4
    allocate(work(lwork), Ab(2 * N, 2 * N), lb(2 * N), ls(nf))
    do ib = 1, bl%nb
       o = bl%off(ib)
       sz = bl%sz(ib)
       do j = 1, sz
          do i = 1, sz
             Ab(i, j) = At(o + i, o + j) / sqrt(B(mod(o + i - 1, N) + 1) * B(mod(o + j - 1, N) + 1))
          end do
       end do
       call dsyev('V', 'U', sz, Ab, 2 * N, lb, work, lwork, info)
       if (info .ne. 0) call neko_error('fdm: dsyev failed in a Bloch block')
       do j = 1, sz
          do i = 1, sz
             bl%V(i, j, ib) = Ab(i, j) / sqrt(B(mod(o + i - 1, N) + 1))
          end do
       end do
       ls(o + 1:o + sz) = lb(1:sz)
    end do
    ! the same spectrum as the dense basis (lam sorted ascending there)
    lmax = maxval(abs(lam))
    lb = 0.0_dp
    W(:, 1) = ls
    call heapsort(W(:, 1), nf)
    err = maxval(abs(W(:, 1) - lam)) / lmax
    if (err .gt. 1.0e-9_dp) then
       write(log_buf, '(A,I0,A,ES10.2)') 'fdm: direction ', d, ': Bloch eigenvalues differ from the dense ones by ', err
       call neko_error(trim(log_buf))
    end if
    if (abs(ls(1)) .gt. 1.0e-9_dp * lmax + 1.0e-14_dp) call neko_error('fdm: the Bloch zero mode is not first')
    ls(1) = 0.0_dp
    lam = ls
    bl%on = .true.
    write(log_buf, '(A,I0,A,I0,A,I0,A,I0,A)') 'Direction ', d, ': Bloch basis (', E, ' elements, ', &
         bl%nb, ' blocks, ', E + 2 * N, ' MACs per point at most)'
    if (.not. this%quiet) call neko_log%message(log_buf)
    call setup_fft(bl)
  end subroutine setup_bloch

  !> The tables of the FFT form of bl%C (fft_tables), and a check of both
  !! directions against the dense C; fft_ok on success.
  subroutine setup_fft(bl)
    type(bloch_t), intent(inout) :: bl
    integer :: E, M
    real(kind=dp) :: err
    real(kind=dp), allocatable :: x(:,:), y1(:,:), y2(:,:)
    logical :: ok

    bl%fft_ok = .false.
    bl%fft = .false.
    call fft_tables(bl, ok)
    if (.not. ok) return
    E = bl%E
    ! the leading dimension is padded: no power-of-two stride between columns
    allocate(bl%fre(bl%blk + 8, 0:E - 1), bl%fim(bl%blk + 8, 0:E - 1))
    ! the check (more rows than a block, not a multiple of it)
    M = bl%blk + 3
    allocate(x(M, E), y1(M, E), y2(M, E))
    call random_number(x)
    call dgemm('N', 'T', M, E, E, 1.0_dp, x, M, bl%C, E, 0.0_dp, y1, M)
    call fft_right(bl, M, x, y2, .false.)
    err = maxval(abs(y1 - y2))
    call dgemm('N', 'N', M, E, E, 1.0_dp, x, M, bl%C, E, 0.0_dp, y1, M)
    call fft_right(bl, M, x, y2, .true.)
    err = max(err, maxval(abs(y1 - y2)))
    deallocate(x, y1, y2)
    if (err .gt. 1.0e-11_dp) then
       call neko_log%message('fdm: the FFT form of a Bloch basis failed its check, dense transform kept')
       return
    end if
    bl%fft_ok = .true.
  end subroutine setup_fft

  !> The tables of the FFT form of bl%C: E even, at least 4, and E / 2 a
  !! product of 2, 3 and 5 (radices 4, 2, 3, 5); ok = .false. otherwise.
  subroutine fft_tables(bl, ok)
    type(bloch_t), intent(inout) :: bl
    logical, intent(out) :: ok
    integer :: E, L, r, nf, fac(32), n, p, m, j, k, o
    real(kind=dp) :: pi
    ok = .false.
    E = bl%E
    if (mod(E, 2) .ne. 0 .or. E .lt. 4) return
    L = E / 2
    r = L
    nf = 0
    do while (mod(r, 4) .eq. 0)
       nf = nf + 1
       fac(nf) = 4
       r = r / 4
    end do
    if (mod(r, 2) .eq. 0) then
       nf = nf + 1
       fac(nf) = 2
       r = r / 2
    end if
    do while (mod(r, 3) .eq. 0)
       nf = nf + 1
       fac(nf) = 3
       r = r / 3
    end do
    do while (mod(r, 5) .eq. 0)
       nf = nf + 1
       fac(nf) = 5
       r = r / 5
    end do
    if (r .ne. 1) return
    pi = acos(-1.0_dp)
    allocate(bl%fac(nf), bl%tc(0:L), bl%ts(0:L))
    bl%fac = fac(1:nf)
    do k = 0, L
       bl%tc(k) = cos(2.0_dp * pi * k / E)
       bl%ts(k) = sin(2.0_dp * pi * k / E)
    end do
    ! the twiddles of pass s (length n, radix p, m = n / p): exp(-2 pi i j k / n)
    ! at o + (p - 1) j + k - 1, j < m, 0 < k < p
    allocate(bl%twr(nf * L), bl%twi(nf * L))
    n = L
    o = 0
    do j = 1, nf
       p = fac(j)
       m = n / p
       do r = 0, m - 1
          do k = 1, p - 1
             bl%twr(o + (p - 1) * r + k) = cos(2.0_dp * pi * r * k / n)
             bl%twi(o + (p - 1) * r + k) = -sin(2.0_dp * pi * r * k / n)
          end do
       end do
       o = o + (p - 1) * m
       n = m
    end do
    ! rows per block: the work arrays (two complex vectors of E / 2) stay
    ! in the cache
    bl%blk = max(8, 16384 / E)
    ok = .true.
  end subroutine fft_tables

  !> y = x C^T (back = .false.) or y = x C (back) for the transform C of the
  !! Bloch basis bl over the E element indices, x an MN x E matrix (column
  !! major): C's rows are the orthonormal real modes 1, (-1)^e, then sqrt(2/E)
  !! (cos, sin)(2 pi k e / E). A real transform of length E through a complex
  !! FFT of length L = E / 2 (self-sorting mixed radix 4, 2, 3, 5) of
  !! z_j = x_2j + i x_2j+1 and the split of its spectrum; the inverse is
  !! a forward FFT with real and imaginary parts swapped. Rows are processed in
  !! blocks; each butterfly is a loop over the rows.
  subroutine fft_right(bl, MN, x, y, back)
    type(bloch_t), intent(in) :: bl
    integer, intent(in) :: MN
    real(kind=dp), intent(in) :: x(MN, *)
    real(kind=dp), intent(inout) :: y(MN, *)
    logical, intent(in) :: back
    integer :: E, L, r0, nb, i, k, kc, s, n, p, m, o, f, nf, cur, ld
    real(kind=dp) :: sE, c2, h2, wc, ws, ar, ai, br, bi, fr, fi, gr, gi
    real(kind=dp), pointer, contiguous :: re(:,:), im(:,:)

    E = bl%E
    L = E / 2
    nf = size(bl%fac)
    ld = size(bl%fre, 1)
    re => bl%fre
    im => bl%fim
    sE = 1.0_dp / sqrt(real(E, dp))
    c2 = 1.0_dp / sqrt(2.0_dp * E)
    h2 = 0.5_dp * sqrt(2.0_dp / E)
    do r0 = 0, MN - 1, bl%blk
       nb = min(bl%blk, MN - r0)
       if (.not. back) then
          ! ---- the passes; the first reads z_j from the columns of x
          n = L
          s = 1
          o = 0
          cur = 0
          do f = 1, nf
             p = bl%fac(f)
             m = n / p
             if (f .eq. 1) then
                call fft_pass(p, nb, 2 * MN, ld, s, m, x(r0 + 1, 1), x(r0 + 1, 2), &
                     re(:, 0:L - 1), im(:, 0:L - 1), bl%twr(o + 1), bl%twi(o + 1))
             else
                call fft_pass(p, nb, ld, ld, s, m, re(:, cur:cur + L - 1), im(:, cur:cur + L - 1), &
                     re(:, L - cur:E - cur - 1), im(:, L - cur:E - cur - 1), bl%twr(o + 1), bl%twi(o + 1))
                cur = L - cur
             end if
             o = o + (p - 1) * m
             n = m
             s = s * p
          end do
          ! ---- the split: X_k = F_k + W^k G_k, X_L-k = conj(F_k - W^k G_k)
          do i = 1, nb
             y(r0 + i, 1) = sE * (re(i, cur) + im(i, cur))
             y(r0 + i, 2) = sE * (re(i, cur) - im(i, cur))
          end do
          do k = 1, L / 2
             kc = L - k
             wc = bl%tc(k)
             ws = bl%ts(k)
             do i = 1, nb
                fr = re(i, cur + k) + re(i, cur + kc)
                fi = im(i, cur + k) - im(i, cur + kc)
                gr = im(i, cur + k) + im(i, cur + kc)
                gi = re(i, cur + kc) - re(i, cur + k)
                br = wc * gr + ws * gi
                bi = wc * gi - ws * gr
                y(r0 + i, 2 * k + 1) = h2 * (fr + br)
                y(r0 + i, 2 * k + 2) = -h2 * (fi + bi)
                y(r0 + i, 2 * kc + 1) = h2 * (fr - br)
                y(r0 + i, 2 * kc + 2) = h2 * (fi - bi)
             end do
          end do
       else
          ! ---- the Hermitian spectrum X_0 = sE x_1, X_L = sE x_2, X_k =
          ! c2 (x_2k+1 - i x_2k+2) folded to Z_k = A_k + i B_k, A_k = X_k +
          ! conj X_L-k, B_k = (X_k - conj X_L-k) conj W^k; stored swapped
          ! (re <-> im), so that the forward FFT gives the inverse one
          do i = 1, nb
             ar = sE * (x(r0 + i, 1) + x(r0 + i, 2))
             ai = sE * (x(r0 + i, 1) - x(r0 + i, 2))
             im(i, 0) = ar
             re(i, 0) = ai
          end do
          do k = 1, L / 2
             kc = L - k
             wc = bl%tc(k)
             ws = bl%ts(k)
             do i = 1, nb
                ar = c2 * (x(r0 + i, 2 * k + 1) + x(r0 + i, 2 * kc + 1))
                ai = c2 * (x(r0 + i, 2 * kc + 2) - x(r0 + i, 2 * k + 2))
                fr = c2 * (x(r0 + i, 2 * k + 1) - x(r0 + i, 2 * kc + 1))
                fi = -c2 * (x(r0 + i, 2 * k + 2) + x(r0 + i, 2 * kc + 2))
                br = fr * wc - fi * ws
                bi = fr * ws + fi * wc
                im(i, k) = ar - bi
                re(i, k) = ai + br
                im(i, kc) = ar + bi
                re(i, kc) = br - ai
             end do
          end do
          ! ---- the passes; the last writes y_2j (real part) and y_2j+1
          n = L
          s = 1
          o = 0
          cur = 0
          do f = 1, nf
             p = bl%fac(f)
             m = n / p
             if (f .eq. nf) then
                call fft_pass(p, nb, ld, 2 * MN, s, m, re(:, cur:cur + L - 1), im(:, cur:cur + L - 1), &
                     y(r0 + 1, 2), y(r0 + 1, 1), bl%twr(o + 1), bl%twi(o + 1))
             else
                call fft_pass(p, nb, ld, ld, s, m, re(:, cur:cur + L - 1), im(:, cur:cur + L - 1), &
                     re(:, L - cur:E - cur - 1), im(:, L - cur:E - cur - 1), bl%twr(o + 1), bl%twi(o + 1))
                cur = L - cur
             end if
             o = o + (p - 1) * m
             n = m
             s = s * p
          end do
       end if
    end do
  end subroutine fft_right

  !> One pass of the self-sorting (Stockham) FFT, radix p: for j < m, q < s,
  !! the p-point DFT of a(q + s (j + r m)), r < p, times exp(-2 pi i j k / n)
  !! (n = p m) into b(q + s (p j + k)); a and b: nb rows, leading dimensions
  !! lda and ldb, real and imaginary parts apart.
  subroutine fft_pass(p, nb, lda, ldb, s, m, ar, ai, br, bi, wr, wi)
    integer, intent(in) :: p, nb, lda, ldb, s, m
    real(kind=dp), intent(in) :: ar(lda, 0:*), ai(lda, 0:*), wr(*), wi(*)
    real(kind=dp), intent(inout) :: br(ldb, 0:*), bi(ldb, 0:*)
    select case (p)
    case (4)
       call fft_r4(nb, lda, ldb, s, m, ar, ai, br, bi, wr, wi)
    case (2)
       call fft_r2(nb, lda, ldb, s, m, ar, ai, br, bi, wr, wi)
    case (3)
       call fft_r3(nb, lda, ldb, s, m, ar, ai, br, bi, wr, wi)
    case (5)
       call fft_r5(nb, lda, ldb, s, m, ar, ai, br, bi, wr, wi)
    end select
  end subroutine fft_pass

  subroutine fft_r2(nb, lda, ldb, s, m, ar, ai, br, bi, wr, wi)
    integer, intent(in) :: nb, lda, ldb, s, m
    real(kind=dp), intent(in) :: ar(lda, 0:*), ai(lda, 0:*), wr(*), wi(*)
    real(kind=dp), intent(inout) :: br(ldb, 0:*), bi(ldb, 0:*)
    integer :: j, q, i, a0, a1, b0, b1
    real(kind=dp) :: w1r, w1i, dr, di
    do q = 0, s - 1
       a0 = q
       a1 = a0 + s * m
       b0 = q
       b1 = b0 + s
       do i = 1, nb
          br(i, b0) = ar(i, a0) + ar(i, a1)
          bi(i, b0) = ai(i, a0) + ai(i, a1)
          br(i, b1) = ar(i, a0) - ar(i, a1)
          bi(i, b1) = ai(i, a0) - ai(i, a1)
       end do
    end do
    do j = 1, m - 1
       w1r = wr(j + 1)
       w1i = wi(j + 1)
       do q = 0, s - 1
          a0 = q + s * j
          a1 = a0 + s * m
          b0 = q + s * 2 * j
          b1 = b0 + s
          do i = 1, nb
             br(i, b0) = ar(i, a0) + ar(i, a1)
             bi(i, b0) = ai(i, a0) + ai(i, a1)
             dr = ar(i, a0) - ar(i, a1)
             di = ai(i, a0) - ai(i, a1)
             br(i, b1) = w1r * dr - w1i * di
             bi(i, b1) = w1r * di + w1i * dr
          end do
       end do
    end do
  end subroutine fft_r2

  subroutine fft_r4(nb, lda, ldb, s, m, ar, ai, br, bi, wr, wi)
    integer, intent(in) :: nb, lda, ldb, s, m
    real(kind=dp), intent(in) :: ar(lda, 0:*), ai(lda, 0:*), wr(*), wi(*)
    real(kind=dp), intent(inout) :: br(ldb, 0:*), bi(ldb, 0:*)
    integer :: j, q, i, a0, a1, a2, a3, b0, b1, b2, b3, sm
    real(kind=dp) :: w1r, w1i, w2r, w2i, w3r, w3i, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, &
         ur, ui, vr, vi, zr, zi
    sm = s * m
    do q = 0, s - 1
       a0 = q
       a1 = a0 + sm
       a2 = a1 + sm
       a3 = a2 + sm
       b0 = q
       b1 = b0 + s
       b2 = b1 + s
       b3 = b2 + s
       do i = 1, nb
          t0r = ar(i, a0) + ar(i, a2)
          t0i = ai(i, a0) + ai(i, a2)
          t1r = ar(i, a0) - ar(i, a2)
          t1i = ai(i, a0) - ai(i, a2)
          t2r = ar(i, a1) + ar(i, a3)
          t2i = ai(i, a1) + ai(i, a3)
          ! (a1 - a3) (-i)
          t3r = ai(i, a1) - ai(i, a3)
          t3i = ar(i, a3) - ar(i, a1)
          br(i, b0) = t0r + t2r
          bi(i, b0) = t0i + t2i
          br(i, b1) = t1r + t3r
          bi(i, b1) = t1i + t3i
          br(i, b2) = t0r - t2r
          bi(i, b2) = t0i - t2i
          br(i, b3) = t1r - t3r
          bi(i, b3) = t1i - t3i
       end do
    end do
    do j = 1, m - 1
       w1r = wr(3 * j + 1)
       w1i = wi(3 * j + 1)
       w2r = wr(3 * j + 2)
       w2i = wi(3 * j + 2)
       w3r = wr(3 * j + 3)
       w3i = wi(3 * j + 3)
       do q = 0, s - 1
          a0 = q + s * j
          a1 = a0 + sm
          a2 = a1 + sm
          a3 = a2 + sm
          b0 = q + s * 4 * j
          b1 = b0 + s
          b2 = b1 + s
          b3 = b2 + s
          do i = 1, nb
             t0r = ar(i, a0) + ar(i, a2)
             t0i = ai(i, a0) + ai(i, a2)
             t1r = ar(i, a0) - ar(i, a2)
             t1i = ai(i, a0) - ai(i, a2)
             t2r = ar(i, a1) + ar(i, a3)
             t2i = ai(i, a1) + ai(i, a3)
             t3r = ai(i, a1) - ai(i, a3)
             t3i = ar(i, a3) - ar(i, a1)
             br(i, b0) = t0r + t2r
             bi(i, b0) = t0i + t2i
             ur = t1r + t3r
             ui = t1i + t3i
             vr = t0r - t2r
             vi = t0i - t2i
             zr = t1r - t3r
             zi = t1i - t3i
             br(i, b1) = w1r * ur - w1i * ui
             bi(i, b1) = w1r * ui + w1i * ur
             br(i, b2) = w2r * vr - w2i * vi
             bi(i, b2) = w2r * vi + w2i * vr
             br(i, b3) = w3r * zr - w3i * zi
             bi(i, b3) = w3r * zi + w3i * zr
          end do
       end do
    end do
  end subroutine fft_r4

  subroutine fft_r3(nb, lda, ldb, s, m, ar, ai, br, bi, wr, wi)
    integer, intent(in) :: nb, lda, ldb, s, m
    real(kind=dp), intent(in) :: ar(lda, 0:*), ai(lda, 0:*), wr(*), wi(*)
    real(kind=dp), intent(inout) :: br(ldb, 0:*), bi(ldb, 0:*)
    integer :: j, q, i, a0, a1, a2, b0, b1, b2, sm
    real(kind=dp) :: w1r, w1i, w2r, w2i, tr, ti, dr, di, ur, ui, vr, vi, c3
    c3 = 0.5_dp * sqrt(3.0_dp)
    sm = s * m
    do j = 0, m - 1
       w1r = wr(2 * j + 1)
       w1i = wi(2 * j + 1)
       w2r = wr(2 * j + 2)
       w2i = wi(2 * j + 2)
       do q = 0, s - 1
          a0 = q + s * j
          a1 = a0 + sm
          a2 = a1 + sm
          b0 = q + s * 3 * j
          b1 = b0 + s
          b2 = b1 + s
          do i = 1, nb
             tr = ar(i, a1) + ar(i, a2)
             ti = ai(i, a1) + ai(i, a2)
             dr = c3 * (ar(i, a1) - ar(i, a2))
             di = c3 * (ai(i, a1) - ai(i, a2))
             br(i, b0) = ar(i, a0) + tr
             bi(i, b0) = ai(i, a0) + ti
             tr = ar(i, a0) - 0.5_dp * tr
             ti = ai(i, a0) - 0.5_dp * ti
             ! b1 = t - i d, b2 = t + i d
             ur = tr + di
             ui = ti - dr
             vr = tr - di
             vi = ti + dr
             br(i, b1) = w1r * ur - w1i * ui
             bi(i, b1) = w1r * ui + w1i * ur
             br(i, b2) = w2r * vr - w2i * vi
             bi(i, b2) = w2r * vi + w2i * vr
          end do
       end do
    end do
  end subroutine fft_r3

  subroutine fft_r5(nb, lda, ldb, s, m, ar, ai, br, bi, wr, wi)
    integer, intent(in) :: nb, lda, ldb, s, m
    real(kind=dp), intent(in) :: ar(lda, 0:*), ai(lda, 0:*), wr(*), wi(*)
    real(kind=dp), intent(inout) :: br(ldb, 0:*), bi(ldb, 0:*)
    integer :: j, q, i, a0, a1, a2, a3, a4, b0, b1, b2, b3, b4, sm
    real(kind=dp) :: w(4, 2), t1r, t1i, t2r, t2i, d1r, d1i, d2r, d2i, pr, pi_, qr, qi, &
         ur, ui, vr, vi, c1, c2, s1, s2, pi
    pi = acos(-1.0_dp)
    c1 = cos(0.4_dp * pi)
    c2 = cos(0.8_dp * pi)
    s1 = sin(0.4_dp * pi)
    s2 = sin(0.8_dp * pi)
    sm = s * m
    do j = 0, m - 1
       w(:, 1) = wr(4 * j + 1:4 * j + 4)
       w(:, 2) = wi(4 * j + 1:4 * j + 4)
       do q = 0, s - 1
          a0 = q + s * j
          a1 = a0 + sm
          a2 = a1 + sm
          a3 = a2 + sm
          a4 = a3 + sm
          b0 = q + s * 5 * j
          b1 = b0 + s
          b2 = b1 + s
          b3 = b2 + s
          b4 = b3 + s
          do i = 1, nb
             t1r = ar(i, a1) + ar(i, a4)
             t1i = ai(i, a1) + ai(i, a4)
             t2r = ar(i, a2) + ar(i, a3)
             t2i = ai(i, a2) + ai(i, a3)
             d1r = ar(i, a1) - ar(i, a4)
             d1i = ai(i, a1) - ai(i, a4)
             d2r = ar(i, a2) - ar(i, a3)
             d2i = ai(i, a2) - ai(i, a3)
             br(i, b0) = ar(i, a0) + t1r + t2r
             bi(i, b0) = ai(i, a0) + t1i + t2i
             ! b1, b4 = P -+ i Q, P = a0 + c1 t1 + c2 t2, Q = s1 d1 + s2 d2
             pr = ar(i, a0) + c1 * t1r + c2 * t2r
             pi_ = ai(i, a0) + c1 * t1i + c2 * t2i
             qr = s1 * d1r + s2 * d2r
             qi = s1 * d1i + s2 * d2i
             ur = pr + qi
             ui = pi_ - qr
             vr = pr - qi
             vi = pi_ + qr
             br(i, b1) = w(1, 1) * ur - w(1, 2) * ui
             bi(i, b1) = w(1, 1) * ui + w(1, 2) * ur
             br(i, b4) = w(4, 1) * vr - w(4, 2) * vi
             bi(i, b4) = w(4, 1) * vi + w(4, 2) * vr
             ! b2, b3 = P' -+ i Q', P' = a0 + c2 t1 + c1 t2, Q' = s2 d1 - s1 d2
             pr = ar(i, a0) + c2 * t1r + c1 * t2r
             pi_ = ai(i, a0) + c2 * t1i + c1 * t2i
             qr = s2 * d1r - s1 * d2r
             qi = s2 * d1i - s1 * d2i
             ur = pr + qi
             ui = pi_ - qr
             vr = pr - qi
             vi = pi_ + qr
             br(i, b2) = w(2, 1) * ur - w(2, 2) * ui
             bi(i, b2) = w(2, 1) * ui + w(2, 2) * ur
             br(i, b3) = w(3, 1) * vr - w(3, 2) * vi
             bi(i, b3) = w(3, 1) * vi + w(3, 2) * vr
          end do
       end do
    end do
  end subroutine fft_r5

  !> The Bloch basis of direction d for the device (fdm_dev_bloch): the block
  !! matrices with the scaling of the real transform folded in. The device
  !! takes the transform C from an unnormalized real-to-complex FFT over the
  !! element index, X_k = sum_e x_e exp(-2 pi i k e / E): C's rows are
  !! X_0 / sqrt(E), X_(E/2) / sqrt(E) and sqrt(2 / E) (Re X_k, -Im X_k). So
  !! with a block's inputs (Re X_k(m), Im X_k(m)), m = 0 ... N - 1 (the first
  !! block: Re X_0(m), Re X_(E/2)(m)),
  !!   F(i, j, b) = sqrt(2 / E) V(i, j, b)   for the Re rows (i <= N),
  !!              = -sqrt(2 / E) V(i, j, b)  for the Im rows,
  !!   F(i, j, 1) = V(i, j, 1) / sqrt(E),
  !! forward y_j = sum_i in_i F(i, j), back spectrum_i = g sum_j F(i, j) y_j
  !! with g = 1 for the first block and 1/2 for the others (the inverse
  !! complex-to-real FFT counts the conjugate half).
  subroutine dev_bloch_upload(this, d)
    class(fdm_pc_t), intent(inout), target :: this
    integer, intent(in) :: d
    real(kind=c_double), allocatable :: F(:,:,:)
    type(bloch_t), pointer :: bl
    real(kind=dp) :: s, sE
    integer :: b, i, j, N
    character(len=LOG_SIZE) :: log_buf

    bl => this%bl(d)
    if (.not. bl%on) return
    N = bl%N
    allocate(F(2 * N, 2 * N, bl%nb))
    F = 0.0_dp
    s = sqrt(2.0_dp / bl%E)
    sE = 1.0_dp / sqrt(real(bl%E, dp))
    do j = 1, bl%sz(1)
       do i = 1, bl%sz(1)
          F(i, j, 1) = sE * bl%V(i, j, 1)
       end do
    end do
    do b = 2, bl%nb
       do j = 1, 2 * N
          do i = 1, N
             F(i, j, b) = s * bl%V(i, j, b)
             F(N + i, j, b) = -s * bl%V(N + i, j, b)
          end do
       end do
    end do
    call fdm_dev_bloch(this%ctx, d - 1, bl%E, N, bl%nb, bl%sz(1), F)
    deallocate(F)
    write(log_buf, '(A,I0,A)') 'Direction ', d, ': on the device as a batched FFT over the elements and block kernels'
    if (.not. this%quiet) call neko_log%message(log_buf)
  end subroutine dev_bloch_upload

  !> y = x S (back = .false.) or y = x S^T (back) for the Bloch basis bl of
  !! a direction and x an M x (E N) matrix (column-major, the direction's
  !! nodes as columns); w: workspace of M E N.
  subroutine bloch_right(bl, M, x, y, w, back)
    type(bloch_t), intent(in) :: bl
    integer, intent(in) :: M
    real(kind=dp), intent(in) :: x(*)
    real(kind=dp), intent(inout) :: y(*), w(*)
    logical, intent(in) :: back
    integer :: MN, b
    integer(kind=8) :: o
    if (M .eq. 0) return
    MN = M * bl%N
    if (.not. back) then
       if (bl%fft) then
          call fft_right(bl, MN, x, w, .false.)
       else
          call dgemm('N', 'T', MN, bl%E, bl%E, 1.0_dp, x, MN, bl%C, bl%E, 0.0_dp, w, MN)
       end if
       do b = 1, bl%nb
          o = int(M, 8) * bl%off(b)
          call dgemm('N', 'N', M, bl%sz(b), bl%sz(b), 1.0_dp, w(o + 1), M, bl%V(1, 1, b), 2 * bl%N, &
               0.0_dp, y(o + 1), M)
       end do
    else
       do b = 1, bl%nb
          o = int(M, 8) * bl%off(b)
          call dgemm('N', 'T', M, bl%sz(b), bl%sz(b), 1.0_dp, x(o + 1), M, bl%V(1, 1, b), 2 * bl%N, &
               0.0_dp, w(o + 1), M)
       end do
       if (bl%fft) then
          call fft_right(bl, MN, w, y, .true.)
       else
          call dgemm('N', 'N', MN, bl%E, bl%E, 1.0_dp, w, MN, bl%C, bl%E, 0.0_dp, y, MN)
       end if
    end if
  end subroutine bloch_right

  !> The even/odd basis of a non-periodic direction whose element edges and
  !! end conditions are mirror-symmetric (host path): its eigenvectors are
  !! even or odd about the middle, so S = F^T blockdiag(Ve, Vo) with F the
  !! orthogonal fold (a(i) +- a(n-1-i)) / sqrt(2) (the middle node of an odd
  !! n goes to the even part): n/2 + 1 instead of n MACs per point and pass.
  !! Built from the dense basis (each column classified by its parity); lam
  !! is reordered (even modes first: the zero mode stays first).
  subroutine setup_fold(this, d, edges, S, lam)
    class(fdm_pc_t), intent(inout), target :: this
    integer, intent(in) :: d
    real(kind=dp), intent(in) :: edges(0:)
    real(kind=dp), intent(in) :: S(:,:)
    real(kind=dp), intent(inout) :: lam(:)
    type(fold_t), pointer :: fd
    real(kind=dp), allocatable :: ls(:)
    real(kind=dp) :: span, se, so, r2
    integer :: E, n, h, i, j, ke, ko
    character(len=LOG_SIZE) :: log_buf
    fd => this%fd(d)
    fd%on = .false.
    if (this%periodic(d) .or. (this%dir_lo(d) .neqv. this%dir_hi(d))) return
    E = this%ne(d)
    span = edges(E) - edges(0)
    do i = 0, E
       if (abs((edges(i) - edges(0)) - (edges(E) - edges(E - i))) .gt. 1.0e-10_dp * span) return
    end do
    n = this%nf(d)
    if (n .lt. 4) return
    h = n / 2
    fd%n = n
    fd%ne = n - h
    fd%no = h
    allocate(fd%Ve(fd%ne, fd%ne), fd%Vo(max(fd%no, 1), max(fd%no, 1)), ls(n))
    r2 = sqrt(2.0_dp)
    ke = 0
    ko = 0
    do j = 1, n
       se = 0.0_dp
       so = 0.0_dp
       do i = 1, n
          se = se + (S(i, j) - S(n + 1 - i, j))**2   ! zero for an even column
          so = so + (S(i, j) + S(n + 1 - i, j))**2   ! zero for an odd one
       end do
       if (se .le. 1.0e-20_dp * so) then
          ke = ke + 1
          if (ke .gt. fd%ne) exit
          do i = 1, h
             fd%Ve(i, ke) = r2 * S(i, j)
          end do
          if (fd%ne .gt. h) fd%Ve(fd%ne, ke) = S(h + 1, j)
          ls(ke) = lam(j)
       else if (so .le. 1.0e-20_dp * se) then
          ko = ko + 1
          if (ko .gt. fd%no) exit
          do i = 1, h
             fd%Vo(i, ko) = r2 * S(i, j)
          end do
          ls(fd%ne + ko) = lam(j)
       else
          exit
       end if
    end do
    if (ke .ne. fd%ne .or. ko .ne. fd%no) then
       write(log_buf, '(A,I0,A)') 'fdm: direction ', d, ': no clean even/odd split, dense basis kept'
       if (.not. this%quiet) call neko_log%message(log_buf)
       deallocate(fd%Ve, fd%Vo)
       return
    end if
    lam = ls
    fd%on = .true.
    write(log_buf, '(A,I0,A,I0,A,I0,A)') 'Direction ', d, ': even/odd basis (', fd%ne, ' + ', fd%no, ' modes)'
    if (.not. this%quiet) call neko_log%message(log_buf)
  end subroutine setup_fold

  !> y = S^T x (back = .false.) or y = S x (back) for the even/odd basis fd
  !! and x an n x R matrix (the direction fastest); w: workspace of n R.
  subroutine fold_left(fd, R, x, y, w, back)
    type(fold_t), intent(in) :: fd
    integer, intent(in) :: R
    real(kind=dp), intent(in) :: x(fd%n, *)
    real(kind=dp), intent(inout) :: y(fd%n, *), w(fd%n, *)
    logical, intent(in) :: back
    integer :: i, j, n, h, ne
    real(kind=dp) :: c
    if (R .eq. 0) return
    n = fd%n
    h = fd%no
    ne = fd%ne
    c = 1.0_dp / sqrt(2.0_dp)
    if (.not. back) then
       do j = 1, R
          do i = 1, h
             w(i, j) = c * (x(i, j) + x(n + 1 - i, j))
             w(ne + i, j) = c * (x(i, j) - x(n + 1 - i, j))
          end do
          if (ne .gt. h) w(ne, j) = x(h + 1, j)
       end do
       call dgemm('T', 'N', ne, R, ne, 1.0_dp, fd%Ve, ne, w, n, 0.0_dp, y, n)
       call dgemm('T', 'N', h, R, h, 1.0_dp, fd%Vo, h, w(ne + 1, 1), n, 0.0_dp, y(ne + 1, 1), n)
    else
       call dgemm('N', 'N', ne, R, ne, 1.0_dp, fd%Ve, ne, x, n, 0.0_dp, w, n)
       call dgemm('N', 'N', h, R, h, 1.0_dp, fd%Vo, h, x(ne + 1, 1), n, 0.0_dp, w(ne + 1, 1), n)
       do j = 1, R
          do i = 1, h
             y(i, j) = c * (w(i, j) + w(ne + i, j))
             y(n + 1 - i, j) = c * (w(i, j) - w(ne + i, j))
          end do
          if (ne .gt. h) y(h + 1, j) = w(ne, j)
       end do
    end if
  end subroutine fold_left

  !> y = x S (back = .false.) or y = x S^T (back) for the even/odd basis fd
  !! and x an M x n matrix (the direction's nodes as columns); w: M n.
  subroutine fold_right(fd, M, x, y, w, back)
    type(fold_t), intent(in) :: fd
    integer, intent(in) :: M
    real(kind=dp), intent(in) :: x(M, *)
    real(kind=dp), intent(inout) :: y(M, *), w(M, *)
    logical, intent(in) :: back
    integer :: i, k, n, h, ne
    real(kind=dp) :: c
    if (M .eq. 0) return
    n = fd%n
    h = fd%no
    ne = fd%ne
    c = 1.0_dp / sqrt(2.0_dp)
    if (.not. back) then
       do k = 1, h
          do i = 1, M
             w(i, k) = c * (x(i, k) + x(i, n + 1 - k))
             w(i, ne + k) = c * (x(i, k) - x(i, n + 1 - k))
          end do
       end do
       if (ne .gt. h) w(1:M, ne) = x(1:M, h + 1)
       call dgemm('N', 'N', M, ne, ne, 1.0_dp, w, M, fd%Ve, ne, 0.0_dp, y, M)
       call dgemm('N', 'N', M, h, h, 1.0_dp, w(1, ne + 1), M, fd%Vo, h, 0.0_dp, y(1, ne + 1), M)
    else
       call dgemm('N', 'T', M, ne, ne, 1.0_dp, x, M, fd%Ve, ne, 0.0_dp, w, M)
       call dgemm('N', 'T', M, h, h, 1.0_dp, x(1, ne + 1), M, fd%Vo, h, 0.0_dp, w(1, ne + 1), M)
       do k = 1, h
          do i = 1, M
             y(i, k) = c * (w(i, k) + w(i, ne + k))
             y(i, n + 1 - k) = c * (w(i, k) - w(i, ne + k))
          end do
       end do
       if (ne .gt. h) y(1:M, h + 1) = w(1:M, ne)
    end if
  end subroutine fold_right

  !> y = x S_d (back = .false.) or x S_d^T (back) for x an M x nf(d) matrix
  !! (direction d's nodes as columns): Bloch, even/odd or dense basis.
  subroutine dir_right(this, d, M, x, y, back)
    class(fdm_pc_t), intent(inout) :: this
    integer, intent(in) :: d, M
    real(kind=dp), intent(in) :: x(*)
    real(kind=dp), intent(inout) :: y(*)
    logical, intent(in) :: back
    integer :: n
    if (M .eq. 0) return
    n = this%nf(d)
    if (this%bl(d)%on) then
       call bloch_right(this%bl(d), M, x, y, this%hwk, back)
    else if (this%fd(d)%on) then
       call fold_right(this%fd(d), M, x, y, this%hwk, back)
    else
       select case (d)
       case (1)
          call dgemm('N', merge('T', 'N', back), M, n, n, 1.0_dp, x, M, this%Sx, n, 0.0_dp, y, M)
       case (2)
          call dgemm('N', merge('T', 'N', back), M, n, n, 1.0_dp, x, M, this%Sy, n, 0.0_dp, y, M)
       case default
          call dgemm('N', merge('T', 'N', back), M, n, n, 1.0_dp, x, M, this%Sz, n, 0.0_dp, y, M)
       end select
    end if
  end subroutine dir_right

  !> y = S_y^T x (back = .false.) or S_y x (back) for x an nf(2) x R matrix
  !! (y fastest): even/odd or dense basis.
  subroutine y_left(this, R, x, y, back)
    class(fdm_pc_t), intent(inout) :: this
    integer, intent(in) :: R
    real(kind=dp), intent(in) :: x(*)
    real(kind=dp), intent(inout) :: y(*)
    logical, intent(in) :: back
    integer :: n
    if (R .eq. 0) return
    n = this%nf(2)
    if (this%fd(2)%on) then
       call fold_left(this%fd(2), R, x, y, this%hwk, back)
    else
       call dgemm(merge('N', 'T', back), 'N', n, R, n, 1.0_dp, this%Sy, n, x, n, 0.0_dp, y, n)
    end if
  end subroutine y_left

  !> K = D^T W D on the GLL reference element: D(i, j) = l_j'(z_i).
  subroutine reference_stiffness(z, w, lx, K)
    real(kind=dp), intent(in) :: z(:), w(:)
    integer, intent(in) :: lx
    real(kind=dp), allocatable, intent(out) :: K(:,:)
    real(kind=dp), allocatable :: D(:,:), PN(:)
    integer :: i, j, q, N
    real(kind=dp) :: p0, p1, p2
    N = lx - 1
    allocate(D(lx, lx), PN(lx), K(lx, lx))
    do i = 1, lx
       p0 = 1.0_dp
       p1 = z(i)
       if (N .eq. 0) then
          PN(i) = p0
       else
          do q = 2, N
             p2 = ((2 * q - 1) * z(i) * p1 - (q - 1) * p0) / q
             p0 = p1
             p1 = p2
          end do
          PN(i) = p1
       end if
    end do
    D = 0.0_dp
    do i = 1, lx
       do j = 1, lx
          if (i .ne. j) D(i, j) = PN(i) / (PN(j) * (z(i) - z(j)))
       end do
    end do
    D(1, 1) = -real(N * (N + 1), dp) / 4.0_dp
    D(lx, lx) = real(N * (N + 1), dp) / 4.0_dp
    do j = 1, lx
       do i = 1, lx
          K(i, j) = 0.0_dp
          do q = 1, lx
             K(i, j) = K(i, j) + w(q) * D(q, i) * D(q, j)
          end do
       end do
    end do
  end subroutine reference_stiffness

  ! ---------------------------------------------------------------------------
  ! solve
  ! ---------------------------------------------------------------------------

  !> h1, h2 of the operator about to be solved (the residual routines set
  !! them on the device; the host copies are stale there).
  subroutine fdm_update(this)
    class(fdm_pc_t), intent(inout) :: this
    real(kind=dp) :: v2(2)
    real(kind=rp), target :: v(1)
    integer(kind=8) :: nbad
    integer :: ierr
    ! Neko develop before 77243ce (#2845, 2026-10-08) allocates an injected
    ! preconditioner but never calls its init: coef stays null
    if (.not. associated(this%coef)) call neko_error('fdm: the preconditioner was never initialized; ' // &
         'this Neko is too old for injected preconditioners (needs develop 77243ce, #2845, 2026-10-08)')
#ifndef FDM_HAVE_DEVICE
    if (NEKO_BCKND_DEVICE .eq. 1) call neko_error('fdm: compiled without HAVE_CUDA / HAVE_HIP ' // &
         '(needs the makeneko of Neko >= 2088057, #2858)')
#endif
    if (.not. this%ready) call fdm_setup_tuned(this)
    this%ifh2 = this%coef%ifh2
    this%nupdate = this%nupdate + 1
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call fdm_dev_download(c_loc(v), this%coef%h1_d, c_sizeof(v(1)), glb_cmd_queue)
       this%h1 = real(v(1), dp)
       if (this%ifh2) then
          call fdm_dev_download(c_loc(v), this%coef%h2_d, c_sizeof(v(1)), glb_cmd_queue)
          this%h2 = real(v(1), dp)
       end if
       ! the inverse is exact for uniform coefficients only (variable
       ! viscosity, SVV, the stress formulation make it a preconditioner):
       ! checked on the first updates and then now and then
       if (.not. this%warned .and. (this%nupdate .le. 3 .or. mod(this%nupdate, 100) .eq. 0)) then
          nbad = fdm_dev_nonuniform(glb_cmd_queue, this%coef%h1_d, int(this%n, 8), this%h1, &
               int(c_sizeof(v(1)), c_int))
          if (this%ifh2) nbad = nbad + fdm_dev_nonuniform(glb_cmd_queue, this%coef%h2_d, int(this%n, 8), &
               this%h2, int(c_sizeof(v(1)), c_int))
          call MPI_Allreduce(MPI_IN_PLACE, nbad, 1, MPI_INTEGER8, MPI_SUM, NEKO_COMM, ierr)
          if (nbad .gt. 0) then
             call neko_log%warning('fdm: h1 or h2 is not uniform: the direct solve is only a preconditioner')
             this%warned = .true.
          end if
       end if
    else
       ! a rank without elements takes the values of the others
       v2 = -huge(1.0_dp)
       if (this%n .gt. 0) then
          v2(1) = this%coef%h1(1, 1, 1, 1)
          if (this%ifh2) v2(2) = this%coef%h2(1, 1, 1, 1)
       end if
       call MPI_Allreduce(MPI_IN_PLACE, v2, 2, MPI_DOUBLE_PRECISION, MPI_MAX, NEKO_COMM, ierr)
       this%h1 = v2(1)
       if (this%ifh2) this%h2 = v2(2)
       if (.not. this%warned .and. (this%nupdate .le. 3 .or. mod(this%nupdate, 100) .eq. 0)) then
          nbad = count(abs(this%coef%h1 - this%h1) .gt. 1.0e-12_dp * (abs(this%h1) + 1.0e-300_dp), kind=8)
          if (this%ifh2) nbad = nbad + &
               count(abs(this%coef%h2 - this%h2) .gt. 1.0e-12_dp * (abs(this%h2) + 1.0e-300_dp), kind=8)
          call MPI_Allreduce(MPI_IN_PLACE, nbad, 1, MPI_INTEGER8, MPI_SUM, NEKO_COMM, ierr)
          if (nbad .gt. 0) then
             call neko_log%warning('fdm: h1 or h2 is not uniform: the direct solve is only a preconditioner')
             this%warned = .true.
          end if
       end if
    end if
    if (.not. this%ifh2) this%h2 = 0.0_dp
  end subroutine fdm_update

  subroutine fdm_solve(this, z, r, n)
    integer, intent(in) :: n
    class(fdm_pc_t), intent(inout) :: this
    real(kind=rp), dimension(n), intent(inout) :: z
    real(kind=rp), dimension(n), intent(inout) :: r
    call fdm_apply(this, z, r, n)
  end subroutine fdm_solve

  !> z = H^{-1} r (the solve of the preconditioner and of the solver type).
  subroutine fdm_apply(this, z, r, n)
    integer, intent(in) :: n
    class(fdm_pc_t), intent(inout) :: this
    real(kind=rp), dimension(n), intent(inout) :: z
    real(kind=rp), dimension(n), intent(in) :: r
    type(c_ptr) :: z_d, r_d
    integer :: zi(3), c0
    integer(kind=8) :: null_idx
    logical :: null

    if (.not. this%ready) call neko_error('fdm: solve before update')
    if (n .ne. this%n) call neko_error('fdm: solve called with another size')
    this%nsolve = this%nsolve + 1
    null = (this%h2 .eq. 0.0_dp) .and. all(this%zero_mode .gt. 0)
    zi = -1
    null_idx = -1
    if (null) then
       zi = this%zero_mode - 1
       c0 = zi(1) + this%nf(1) * zi(2)
       if (c0 .ge. this%cs_me .and. c0 .lt. this%cs_me + this%ncl) &
            null_idx = int(c0 - this%cs_me, 8) + int(this%ncl, 8) * zi(3)
    end if
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call tick(this, 1)
       z_d = device_get_ptr(z)
       r_d = device_get_ptr(r)
       call tick(this, 2)
       call fdm_dev_gather(this%ctx, r_d)
       call tick(this, 3)
       call exchange(this, 1, 2, this%fs_cnt, this%fs_dsp, this%fr_cnt, this%fr_dsp, this%nheld, this%nrecv)
       call tick(this, 4)
       if (this%twod) then
          if (null) then
             null_idx = -1
             if (zi(1) .ge. this%x0B .and. zi(1) .lt. this%x0B + this%nxB .and. &
                 zi(2) .ge. this%y0C .and. zi(2) .lt. this%y0C + this%nyC) &
                  null_idx = int(zi(1) - this%x0B, 8) + int(this%nxB, 8) * (int(zi(2) - this%y0C, 8) + &
                  int(this%nyC, 8) * zi(3))
          end if
          call fdm_dev2_step(this%ctx, 1, this%h1, this%h2, null_idx)    ! A: x transform, pack
          call tick(this, 5)
          call exchange2(this, this%Py, this%t1s_cnt, this%t1s_dsp, this%t1r_cnt, this%t1r_dsp, this%nA, this%nB, &
               this%comm_k)
          call tick(this, 6)
          call fdm_dev2_step(this%ctx, 2, this%h1, this%h2, null_idx)    ! B: y transform, pack
          call tick(this, 7)
          call exchange2(this, this%Pz, this%t2s_cnt, this%t2s_dsp, this%t2r_cnt, this%t2r_dsp, this%nB, this%nC, &
               this%comm_j)
          call tick(this, 8)
          call fdm_dev2_step(this%ctx, 3, this%h1, this%h2, null_idx)    ! C: z transform, scaling, back, pack
          call tick(this, 9)
          call exchange2(this, this%Pz, this%t2r_cnt, this%t2r_dsp, this%t2s_cnt, this%t2s_dsp, this%nC, this%nB, &
               this%comm_j)
          call tick(this, 10)
          call fdm_dev2_step(this%ctx, 4, this%h1, this%h2, null_idx)    ! B: y back, pack
          call tick(this, 11)
          call exchange2(this, this%Py, this%t1r_cnt, this%t1r_dsp, this%t1s_cnt, this%t1s_dsp, this%nB, this%nA, &
               this%comm_k)
          call tick(this, 12)
          call fdm_dev2_step(this%ctx, 5, this%h1, this%h2, null_idx)    ! A: x back, the received values
          call tick(this, 13)
          call exchange(this, 2, 1, this%fr_cnt, this%fr_dsp, this%fs_cnt, this%fs_dsp, this%nrecv, this%nheld)
          call tick(this, 14)
          call fdm_dev_scatter(this%ctx, z_d)
          call tick(this, 15)
          if (this%profile .and. this%nsolve .eq. 1) this%tprof = 0.0_dp
          if (this%profile .and. mod(this%nsolve, 50) .eq. 0) call profile_report(this)
          return
       end if
       call fdm_dev_slab_in(this%ctx)
       call tick(this, 5)
       call exchange(this, 3, 4, this%ts_cnt, this%ts_dsp, this%tr_cnt, this%tr_dsp, this%nslab, this%npencil)
       call tick(this, 6)
       call fdm_dev_pencil(this%ctx, this%h1, this%h2, null_idx)
       call tick(this, 7)
       call exchange(this, 4, 3, this%tr_cnt, this%tr_dsp, this%ts_cnt, this%ts_dsp, this%npencil, this%nslab)
       call tick(this, 8)
       call fdm_dev_slab_out(this%ctx)
       call exchange(this, 2, 1, this%fr_cnt, this%fr_dsp, this%fs_cnt, this%fs_dsp, this%nrecv, this%nheld)
       call tick(this, 9)
       call fdm_dev_scatter(this%ctx, z_d)
       call tick(this, 10)
       if (this%profile .and. this%nsolve .eq. 1) this%tprof = 0.0_dp   ! the first solve loads rocBLAS's kernels
       if (this%profile .and. mod(this%nsolve, 50) .eq. 0) call profile_report(this)
       return
    end if

    call host_apply(this, z, r, n, null, zi, null_idx)
  end subroutine fdm_apply

  ! ---------------------------------------------------------------------------
  ! the host path (CPU backend): the steps of the device path on host buffers
  ! ---------------------------------------------------------------------------

  !> The host buffers of the solve (after the layout): the index tables stay
  !! on the host; on one rank rb aliases sb and pb aliases t.
  subroutine host_buffers(this)
    class(fdm_pc_t), intent(inout) :: this
    integer(kind=8) :: m, maxbuf
    integer :: cl, c
    allocate(this%hsb(max(this%nheld, 1_8)))
    if (this%P .eq. 1) then
       this%hrb => this%hsb
    else
       allocate(this%hrb(max(this%nrecv, 1_8)))
    end if
    if (this%twod) then
       m = max(this%nA, this%nB, this%nC, 1_8)
       allocate(this%hs0(m), this%hs1(m), this%hs2(m), this%hs3(m))
    else
       allocate(this%ha(max(this%nslab, 1_8)), this%ht(max(this%nslab, 1_8)))
       if (this%P .eq. 1) then
          this%hpb => this%ht   ! one rank: the packed slab is the pencil
       else
          allocate(this%hpb(max(this%npencil, 1_8)))
       end if
       allocate(this%hpc(max(this%npencil, 1_8)), this%lxy(max(this%ncl, 1)))
       do cl = 1, this%ncl
          c = this%cs_me + cl - 1
          this%lxy(cl) = this%lamx(mod(c, this%nf(1)) + 1) + this%lamy(c / this%nf(1) + 1)
       end do
    end if
    if (any(this%bl%on) .or. any(this%fd%on)) then
       m = max(int(this%nf(1), 8) * this%nf(2), this%npencil, this%nC, 1_8)
       if (this%fd(2)%on) m = max(m, this%nslab)   ! y from the left over the whole slab
       allocate(this%hwk(m))
    end if
    if (this%single .and. this%P .gt. 1) then
       maxbuf = max(this%nheld, this%nrecv, this%nslab, this%npencil, this%nA, this%nB, this%nC, 1_8)
       allocate(this%x4s(maxbuf), this%x4r(maxbuf))
    end if
  end subroutine host_buffers

  !> z = H^{-1} r on the host: gather the held nodes, exchange them to the
  !! slab (or layout A) owners, the transforms and the scaling between the
  !! transposes, back, scatter.
  subroutine host_apply(this, z, r, n, null, zi, null_idx_slab)
    class(fdm_pc_t), intent(inout) :: this
    integer, intent(in) :: n
    real(kind=rp), intent(inout) :: z(n)
    real(kind=rp), intent(in) :: r(n)
    logical, intent(in) :: null
    integer, intent(in) :: zi(3)
    integer(kind=8), intent(in) :: null_idx_slab
    integer(kind=8) :: k, null_idx
    integer :: p, u

    call tick(this, 1)
    call tick(this, 2)
    do k = 1, this%nheld
       this%hsb(k) = r(this%gsend(k))
    end do
    call tick(this, 3)
    call host_exchange(this, this%hsb, this%hrb, this%fs_cnt, this%fs_dsp, this%fr_cnt, this%fr_dsp, &
         this%nheld, this%nrecv, NEKO_COMM)
    call tick(this, 4)
    if (this%twod) then
       null_idx = -1
       if (null) then
          if (zi(1) .ge. this%x0B .and. zi(1) .lt. this%x0B + this%nxB .and. &
              zi(2) .ge. this%y0C .and. zi(2) .lt. this%y0C + this%nyC) &
               null_idx = int(zi(1) - this%x0B, 8) + int(this%nxB, 8) * (int(zi(2) - this%y0C, 8) + &
               int(this%nyC, 8) * zi(3))
       end if
       call host2_step(this, 1, null_idx)
       call tick(this, 5)
       call host_exchange2(this, this%Py, this%t1s_cnt, this%t1s_dsp, this%t1r_cnt, this%t1r_dsp, &
            this%nA, this%nB, this%comm_k)
       call tick(this, 6)
       call host2_step(this, 2, null_idx)
       call tick(this, 7)
       call host_exchange2(this, this%Pz, this%t2s_cnt, this%t2s_dsp, this%t2r_cnt, this%t2r_dsp, &
            this%nB, this%nC, this%comm_j)
       call tick(this, 8)
       call host2_step(this, 3, null_idx)
       call tick(this, 9)
       call host_exchange2(this, this%Pz, this%t2r_cnt, this%t2r_dsp, this%t2s_cnt, this%t2s_dsp, &
            this%nC, this%nB, this%comm_j)
       call tick(this, 10)
       call host2_step(this, 4, null_idx)
       call tick(this, 11)
       call host_exchange2(this, this%Py, this%t1r_cnt, this%t1r_dsp, this%t1s_cnt, this%t1s_dsp, &
            this%nB, this%nA, this%comm_k)
       call tick(this, 12)
       call host2_step(this, 5, null_idx)
       call tick(this, 13)
    else
       call host_slab_in(this)
       call tick(this, 5)
       call host_exchange(this, this%ht, this%hpb, this%ts_cnt, this%ts_dsp, this%tr_cnt, this%tr_dsp, &
            this%nslab, this%npencil, NEKO_COMM)
       call tick(this, 6)
       call host_pencil(this, null_idx_slab)
       call tick(this, 7)
       call host_exchange(this, this%hpb, this%ht, this%tr_cnt, this%tr_dsp, this%ts_cnt, this%ts_dsp, &
            this%npencil, this%nslab, NEKO_COMM)
       call tick(this, 8)
       call host_slab_out(this)
    end if
    call host_exchange(this, this%hrb, this%hsb, this%fr_cnt, this%fr_dsp, this%fs_cnt, this%fs_dsp, &
         this%nrecv, this%nheld, NEKO_COMM)
    call tick(this, merge(14, 9, this%twod))
    do p = 1, n
       u = this%sidx(p)
       if (u .gt. 0) then
          z(p) = real(this%hsb(u), rp)
       else
          z(p) = 0.0_rp
       end if
    end do
    call tick(this, merge(15, 10, this%twod))
    if (this%profile .and. this%nsolve .eq. 1) this%tprof = 0.0_dp
    if (this%profile .and. mod(this%nsolve, 50) .eq. 0) call profile_report(this)
  end subroutine host_apply

  !> The slab from rb (y fastest in a plane), the y transform (one GEMM)
  !! and the x transform (from the right, plane by plane; Bloch if set up),
  !! the pack for the transpose into t (on one rank t is the pencil).
  subroutine host_slab_in(this)
    class(fdm_pc_t), intent(inout) :: this
    integer(kind=8) :: k, ncol, izl, base
    integer :: nfx, nfy, nzl, c, ix, iy
    if (this%nslab .eq. 0) return
    nfx = this%nf(1)
    nfy = this%nf(2)
    nzl = this%nzl
    ncol = int(nfx, 8) * nfy
    associate(a => this%ha, t => this%ht, rb => this%hrb, rpos => this%rpos)
      do k = 1, this%nrecv
         a(rpos(k)) = rb(k)
      end do
      call y_left(this, nfx * nzl, a, t, .false.)
      do izl = 0, nzl - 1
         base = izl * ncol
         call dir_right(this, 1, nfy, t(base + 1), a(base + 1), .false.)
      end do
      do izl = 0, nzl - 1
         base = izl * ncol
         do ix = 0, nfx - 1
            do iy = 0, nfy - 1
               c = ix + nfx * iy + 1
               t(this%cdest(c) + izl * this%cstride(c) + 1) = a(base + iy + int(nfy, 8) * ix + 1)
            end do
         end do
      end do
    end associate
  end subroutine host_slab_in

  !> The z transform of the pencil pb, the scaling, back into pb.
  subroutine host_pencil(this, null_idx)
    class(fdm_pc_t), intent(inout) :: this
    integer(kind=8), intent(in) :: null_idx
    integer :: ncl, nfz, iz, cl
    integer(kind=8) :: base
    real(kind=dp) :: h1, h2, lz, den
    if (this%npencil .eq. 0) return
    ncl = this%ncl
    nfz = this%nf(3)
    h1 = this%h1
    h2 = this%h2
    associate(pb => this%hpb, pc => this%hpc)
      call dir_right(this, 3, ncl, pb, pc, .false.)
      do iz = 0, nfz - 1
         lz = this%lamz(iz + 1)
         base = int(iz, 8) * ncl
         do cl = 1, ncl
            den = h1 * (this%lxy(cl) + lz) + h2
            if (den .eq. 0.0_dp) den = 1.0_dp   ! the null mode, zeroed below
            pc(base + cl) = pc(base + cl) / den
         end do
      end do
      if (null_idx .ge. 0) pc(null_idx + 1) = 0.0_dp
      call dir_right(this, 3, ncl, pc, pb, .true.)
    end associate
  end subroutine host_pencil

  !> The unpack of t, the x and y transforms back, the received values into rb.
  subroutine host_slab_out(this)
    class(fdm_pc_t), intent(inout) :: this
    integer(kind=8) :: k, ncol, izl, base
    integer :: nfx, nfy, nzl, c, ix, iy
    if (this%nslab .eq. 0) return
    nfx = this%nf(1)
    nfy = this%nf(2)
    nzl = this%nzl
    ncol = int(nfx, 8) * nfy
    associate(a => this%ha, t => this%ht, rb => this%hrb, rpos => this%rpos)
      do izl = 0, nzl - 1
         base = izl * ncol
         do ix = 0, nfx - 1
            do iy = 0, nfy - 1
               c = ix + nfx * iy + 1
               a(base + iy + int(nfy, 8) * ix + 1) = t(this%cdest(c) + izl * this%cstride(c) + 1)
            end do
         end do
      end do
      do izl = 0, nzl - 1
         base = izl * ncol
         call dir_right(this, 1, nfy, a(base + 1), t(base + 1), .true.)
      end do
      call y_left(this, nfx * nzl, t, a, .true.)
      do k = 1, this%nrecv
         rb(k) = a(rpos(k))
      end do
    end associate
  end subroutine host_slab_out

  !> The steps of the 2D scheme on the host (as dev2_step; s2 is sent, s3
  !! received; layout A runs y fastest in a z plane, x applied from the
  !! right): 1 A: the slab from rb, x transform, pack; 2 B: unpack, y
  !! transform, pack; 3 C: unpack, z transform, scaling, z back, pack; 4 B:
  !! unpack, y back, pack; 5 A: unpack, x back, the received values into rb.
  subroutine host2_step(this, which, null_idx)
    class(fdm_pc_t), intent(inout) :: this
    integer, intent(in) :: which
    integer(kind=8), intent(in) :: null_idx
    integer(kind=8) :: i, k, pl, base
    integer :: nfx, nfy, nfz, nxB, nyC, zl, xl, yl, iz
    real(kind=dp) :: den, lz
    nfx = this%nf(1)
    nfy = this%nf(2)
    nfz = this%nf(3)
    nxB = this%nxB
    nyC = this%nyC
    associate(s0 => this%hs0, s1 => this%hs1, s2 => this%hs2, s3 => this%hs3, rb => this%hrb)
      select case (which)
      case (1)
         if (this%nA .eq. 0) return
         do k = 1, this%nrecv
            s0(this%rpos(k)) = rb(k)
         end do
         pl = int(this%nyA, 8) * nfx   ! layout A on the host: (y, x) planes
         do zl = 0, this%nzA - 1
            call dir_right(this, 1, this%nyA, s0(zl * pl + 1), s1(zl * pl + 1), .false.)
         end do
         do i = 1, this%nA
            s2(this%posA(i)) = s1(i)
         end do
      case (2)
         if (this%nB .eq. 0) return
         do i = 1, this%nB
            s0(this%tabB(i)) = s3(i)
         end do
         pl = int(nxB, 8) * nfy
         do zl = 0, this%nzA - 1
            call dir_right(this, 2, nxB, s0(zl * pl + 1), s1(zl * pl + 1), .false.)
         end do
         do i = 1, this%nB
            s2(this%posB(i)) = s1(i)
         end do
      case (3)
         if (this%nC .eq. 0) return
         do i = 1, this%nC
            s0(this%tabC(i)) = s3(i)
         end do
         pl = int(nxB, 8) * nyC
         call dir_right(this, 3, nxB * nyC, s0, s1, .false.)
         do iz = 0, nfz - 1
            lz = this%lamz(iz + 1)
            do yl = 0, nyC - 1
               base = iz * pl + int(yl, 8) * nxB
               do xl = 0, nxB - 1
                  den = this%h1 * (this%lamx(this%x0B + xl + 1) + this%lamy(this%y0C + yl + 1) + lz) + this%h2
                  if (den .eq. 0.0_dp) den = 1.0_dp   ! the null mode, zeroed below
                  s1(base + xl + 1) = s1(base + xl + 1) / den
               end do
            end do
         end do
         if (null_idx .ge. 0) s1(null_idx + 1) = 0.0_dp
         call dir_right(this, 3, nxB * nyC, s1, s0, .true.)
         do i = 1, this%nC
            s2(i) = s0(this%tabC(i))
         end do
      case (4)
         if (this%nB .eq. 0) return
         do i = 1, this%nB
            s0(i) = s3(this%posB(i))
         end do
         pl = int(nxB, 8) * nfy
         do zl = 0, this%nzA - 1
            call dir_right(this, 2, nxB, s0(zl * pl + 1), s1(zl * pl + 1), .true.)
         end do
         do i = 1, this%nB
            s2(i) = s1(this%tabB(i))
         end do
      case default
         if (this%nA .eq. 0) return
         do i = 1, this%nA
            s0(i) = s3(this%posA(i))
         end do
         pl = int(this%nyA, 8) * nfx
         do zl = 0, this%nzA - 1
            call dir_right(this, 1, this%nyA, s0(zl * pl + 1), s1(zl * pl + 1), .true.)
         end do
         do k = 1, this%nrecv
            rb(k) = s1(this%rpos(k))
         end do
      end select
    end associate
  end subroutine host2_step

  !> A transpose of the 2D scheme from s2 to s3 inside a group (a copy when
  !! the group is one rank).
  subroutine host_exchange2(this, pg, scnt, sdsp, rcnt, rdsp, ns, nr, comm)
    class(fdm_pc_t), intent(inout) :: this
    integer, intent(in) :: pg
    integer, intent(in) :: scnt(:), sdsp(:), rcnt(:), rdsp(:)
    integer(kind=8), intent(in) :: ns, nr
    type(MPI_Comm), intent(in) :: comm
    if (pg .eq. 1) then
       this%hs3(1:ns) = this%hs2(1:ns)
    else
       call host_exchange(this, this%hs2, this%hs3, scnt, sdsp, rcnt, rdsp, ns, nr, comm)
    end if
  end subroutine host_exchange2

  !> One all-to-all of the host path (nothing on one rank: the buffers
  !! alias); in floats with "exchange_precision": "single".
  subroutine host_exchange(this, sb, rb, scnt, sdsp, rcnt, rdsp, ns, nr, comm)
    class(fdm_pc_t), intent(inout) :: this
    real(kind=dp), intent(in) :: sb(:)
    real(kind=dp), intent(inout) :: rb(:)
    integer, intent(in) :: scnt(:), sdsp(:), rcnt(:), rdsp(:)
    integer(kind=8), intent(in) :: ns, nr
    type(MPI_Comm), intent(in) :: comm
    integer(kind=8) :: i
    integer :: ierr
    if (this%P .eq. 1) return
    if (this%single) then
       do i = 1, ns
          this%x4s(i) = real(sb(i), c_float)
       end do
       call MPI_Alltoallv(this%x4s, scnt, sdsp, MPI_REAL4, this%x4r, rcnt, rdsp, MPI_REAL4, comm, ierr)
       do i = 1, nr
          rb(i) = real(this%x4r(i), dp)
       end do
    else
       call MPI_Alltoallv(sb, scnt, sdsp, MPI_DOUBLE_PRECISION, rb, rcnt, rdsp, MPI_DOUBLE_PRECISION, &
            comm, ierr)
    end if
  end subroutine host_exchange


  ! ---------------------------------------------------------------------------
  ! the solver type
  ! ---------------------------------------------------------------------------

  subroutine fdm_ksp_init(this, n, max_iter, M, rel_tol, abs_tol, monitor)
    class(fdm_ksp_t), target, intent(inout) :: this
    integer, intent(in) :: max_iter
    class(pc_t), optional, intent(in), target :: M
    integer, intent(in) :: n
    real(kind=rp), optional, intent(in) :: rel_tol
    real(kind=rp), optional, intent(in) :: abs_tol
    logical, optional, intent(in) :: monitor
    call this%free()
    this%n = n
    if (present(M)) this%M => M
    call this%ksp_init(max_iter, rel_tol = rel_tol, abs_tol = abs_tol, monitor = monitor)
  end subroutine fdm_ksp_init

  subroutine fdm_ksp_free(this)
    class(fdm_ksp_t), intent(inout) :: this
    call this%ksp_free()
    if (allocated(this%w)) then
       if (c_associated(this%w_d)) call device_unmap(this%w, this%w_d)
       deallocate(this%w)
    end if
    if (allocated(this%w2)) then
       if (c_associated(this%w2_d)) call device_unmap(this%w2, this%w2_d)
       deallocate(this%w2)
    end if
    if (allocated(this%w3)) then
       if (c_associated(this%w3_d)) call device_unmap(this%w3, this%w3_d)
       deallocate(this%w3)
    end if
  end subroutine fdm_ksp_free

  !> The fdm preconditioner behind this solver (an error otherwise).
  function fdm_ksp_pc(this) result(pc)
    class(fdm_ksp_t), intent(in) :: this
    type(fdm_pc_t), pointer :: pc
    pc => null()
    if (associated(this%M)) then
       select type (M => this%M)
       type is (fdm_pc_t)
          pc => M
       end select
    end if
    if (.not. associated(pc)) &
         call neko_error('the "fdm" solver needs the "fdm" preconditioner (its solve is the solver)')
  end function fdm_ksp_pc

  !> Work array w (and w2, w3 for the coupled residual), mapped to the device.
  subroutine fdm_ksp_work(this, n, three)
    class(fdm_ksp_t), intent(inout) :: this
    integer, intent(in) :: n
    logical, intent(in) :: three
    if (.not. allocated(this%w)) then
       allocate(this%w(n))
       this%w = 0.0_rp
       if (NEKO_BCKND_DEVICE .eq. 1) call device_map(this%w, this%w_d, n)
    end if
    if (three .and. .not. allocated(this%w2)) then
       allocate(this%w2(n), this%w3(n))
       this%w2 = 0.0_rp
       this%w3 = 0.0_rp
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_map(this%w2, this%w2_d, n)
          call device_map(this%w3, this%w3_d, n)
       end if
    end if
  end subroutine fdm_ksp_work

  !> ||f||_mult / sqrt(volume), as Neko's Krylov solvers report residuals.
  function fdm_ksp_norm(f, coef, n) result(nrm)
    integer, intent(in) :: n
    real(kind=rp), intent(in) :: f(n)
    type(coef_t), intent(in) :: coef
    real(kind=rp) :: nrm
    type(c_ptr) :: f_d
    if (NEKO_BCKND_DEVICE .eq. 1) then
       f_d = device_get_ptr(f)
       nrm = sqrt(device_glsc3(f_d, f_d, coef%mult_d, n) / coef%volume)
    else
       nrm = sqrt(glsc3(f, f, coef%mult, n) / coef%volume)
    end if
  end function fdm_ksp_norm

  !> Whether this solve measures the right-hand-side norm and the true
  !! residual: the first ten solves, every tenth after, every solve with
  !! "monitor": true or after the non-uniform-coefficient warning.
  function fdm_ksp_measure(this, pc) result(measure)
    class(fdm_ksp_t), intent(in) :: this
    type(fdm_pc_t), intent(in) :: pc
    logical :: measure
    measure = this%monitor .or. pc%warned .or. this%ncall .le. 10 .or. &
         mod(this%ncall, 10) .eq. 0
  end function fdm_ksp_measure

  !> The solver type does one direct solve whatever the tolerance: a
  !! measured residual above the absolute tolerance is reported once.
  subroutine fdm_ksp_check_tol(this, res)
    class(fdm_ksp_t), intent(inout) :: this
    real(kind=rp), intent(in) :: res
    character(len=LOG_SIZE) :: log_buf

    if (this%tol_warned .or. .not. (res .gt. this%abs_tol)) return
    this%tol_warned = .true.
    write(log_buf, '(A,ES10.3,A,ES10.3)') 'fdm solver: residual ', res, &
         ' above abs. tolerance ', this%abs_tol
    call neko_log%warning(log_buf)
    call neko_log%message('fdm solver: one direct solve, the tolerance ' // &
         'is not enforced')
  end subroutine fdm_ksp_check_tol

  function fdm_ksp_solve(this, Ax, x, f, n, coef, bc_projector, gs_h, niter) result(ksp_results)
    class(fdm_ksp_t), intent(inout) :: this
    class(ax_t), intent(in) :: Ax
    type(field_t), intent(inout) :: x
    integer, intent(in) :: n
    real(kind=rp), dimension(n), intent(in) :: f
    type(coef_t), intent(inout) :: coef
    class(scalar_bc_projector_t), intent(inout) :: bc_projector
    type(gs_t), intent(inout) :: gs_h
    integer, optional, intent(in) :: niter
    type(ksp_monitor_t) :: ksp_results
    type(fdm_pc_t), pointer :: pc
    type(c_ptr) :: f_d

    logical :: measure

    pc => fdm_ksp_pc(this)
    this%ncall = this%ncall + 1
    ! The true residual costs one operator application, and the norm of the
    ! right-hand side a global reduction (1.2 ms on 84 M points of a B300,
    ! against 9 ms for the solve): both are measured on the first ten solves
    ! and every tenth after (every solve with "monitor": true, and once
    ! the coefficients were found non-uniform: the solve is then inexact).
    ! An unmeasured solve reports 0 for both, which no measurement gives;
    ! a solution that is not finite is noticed at the next measured solve.
    measure = fdm_ksp_measure(this, pc)
    this%last_start(1) = 0.0_rp
    this%last_res(1) = 0.0_rp
    if (measure) this%last_start(1) = fdm_ksp_norm(f, coef, n)
    ksp_results%res_start = this%last_start(1)
    call this%monitor_start('fdm')
    call fdm_apply(pc, x%x, f, n)
    ksp_results%iter = 1
    if (measure) then
       call fdm_ksp_work(this, n, .false.)
       call Ax%compute(this%w, x%x, coef, x%msh, x%Xh)
       call gs_h%op(this%w, n, GS_OP_ADD)
       call bc_projector%apply(this%w, n)
       if (NEKO_BCKND_DEVICE .eq. 1) then
          f_d = device_get_ptr(f)
          call device_sub2(this%w_d, f_d, n)
       else
          call sub2(this%w, f, n)
       end if
       this%last_res(1) = fdm_ksp_norm(this%w, coef, n)
       call fdm_ksp_check_tol(this, this%last_res(1))
    end if
    ksp_results%res_final = this%last_res(1)
    call this%monitor_iter(1, ksp_results%res_final)
    call this%monitor_stop()
    ksp_results%converged = .true.
  end function fdm_ksp_solve

  function fdm_ksp_solve_coupled(this, Ax, x, y, z, fx, fy, fz, n, coef, bc_projector, gs_h, niter) &
       result(ksp_results)
    class(fdm_ksp_t), intent(inout) :: this
    class(ax_t), intent(in) :: Ax
    type(field_t), intent(inout) :: x
    type(field_t), intent(inout) :: y
    type(field_t), intent(inout) :: z
    integer, intent(in) :: n
    real(kind=rp), dimension(n), intent(in) :: fx
    real(kind=rp), dimension(n), intent(in) :: fy
    real(kind=rp), dimension(n), intent(in) :: fz
    type(coef_t), intent(inout) :: coef
    class(vector_bc_projector_t), intent(inout) :: bc_projector
    type(gs_t), intent(inout) :: gs_h
    integer, optional, intent(in) :: niter
    type(ksp_monitor_t), dimension(3) :: ksp_results
    type(fdm_pc_t), pointer :: pc
    type(c_ptr) :: fx_d, fy_d, fz_d

    logical :: measure

    pc => fdm_ksp_pc(this)
    this%ncall = this%ncall + 1
    measure = fdm_ksp_measure(this, pc)
    this%last_start = 0.0_rp
    this%last_res = 0.0_rp
    if (measure) then
       this%last_start(1) = fdm_ksp_norm(fx, coef, n)
       this%last_start(2) = fdm_ksp_norm(fy, coef, n)
       this%last_start(3) = fdm_ksp_norm(fz, coef, n)
    end if
    ksp_results%res_start = this%last_start
    call this%monitor_start('fdm (coupled)')
    call fdm_apply(pc, x%x, fx, n)
    call fdm_apply(pc, y%x, fy, n)
    call fdm_apply(pc, z%x, fz, n)
    ksp_results%iter = 1
    if (measure) then
       call fdm_ksp_work(this, n, .true.)
       call Ax%compute_vector(this%w, this%w2, this%w3, x%x, y%x, z%x, coef, x%msh, x%Xh)
       call gs_h%op(this%w, this%w2, this%w3, n, GS_OP_ADD)
       call bc_projector%apply(this%w, this%w2, this%w3, n)
       if (NEKO_BCKND_DEVICE .eq. 1) then
          fx_d = device_get_ptr(fx)
          fy_d = device_get_ptr(fy)
          fz_d = device_get_ptr(fz)
          call device_sub2(this%w_d, fx_d, n)
          call device_sub2(this%w2_d, fy_d, n)
          call device_sub2(this%w3_d, fz_d, n)
       else
          call sub2(this%w, fx, n)
          call sub2(this%w2, fy, n)
          call sub2(this%w3, fz, n)
       end if
       this%last_res(1) = fdm_ksp_norm(this%w, coef, n)
       this%last_res(2) = fdm_ksp_norm(this%w2, coef, n)
       this%last_res(3) = fdm_ksp_norm(this%w3, coef, n)
       call fdm_ksp_check_tol(this, maxval(this%last_res))
    end if
    ksp_results%res_final = this%last_res
    call this%monitor_iter(1, maxval(ksp_results%res_final))
    call this%monitor_stop()
    ksp_results%converged = .true.
  end function fdm_ksp_solve_coupled

  !> Profiling of the solve (option "profile"): synchronizes the stream and
  !! accumulates the wall time since the previous tick into slot k - 1.
  subroutine tick(this, k)
    class(fdm_pc_t), intent(inout) :: this
    integer, intent(in) :: k
    integer :: ierr
    real(kind=dp), save :: tlast = 0.0_dp
    real(kind=dp) :: t
    if (.not. this%profile) return
    if (NEKO_BCKND_DEVICE .eq. 1) then
       call fdm_dev_sync(this%ctx)
    else
       ! host: a phase ends when every rank has finished it (the time of the
       ! slowest rank; the exchanges then time the communication alone)
       call MPI_Barrier(NEKO_COMM, ierr)
    end if
    t = MPI_Wtime()
    if (k .gt. 1) this%tprof(k - 1) = this%tprof(k - 1) + (t - tlast)
    tlast = t
  end subroutine tick

  subroutine profile_report(this)
    class(fdm_pc_t), intent(inout) :: this
    character(len=LOG_SIZE) :: log_buf
    character(len=12), parameter :: names(9) = [character(len=12) :: 'get_ptr', 'gather', &
         'xchg nodes', 'slab in', 'xchg to pen', 'pencil', 'xchg back', 'slab out+x', 'scatter']
    character(len=12), parameter :: names2(14) = [character(len=12) :: 'get_ptr', 'gather', &
         'xchg nodes', 'A: x, pack', 'xchg A->B', 'B: y, pack', 'xchg B->C', 'C: z, scale', &
         'xchg C->B', 'B: y back', 'xchg B->A', 'A: x back', 'xchg nodes', 'scatter']
    integer :: k, nk
    nk = merge(14, 9, this%twod)
    write(log_buf, '(A,I0,A,I0,A,I0,A,I0,A)') 'fdm phases (', this%nf(1), 'x', this%nf(2), 'x', this%nf(3), &
         '), mean of ', this%nsolve - 1, ' solves [ms]:'
    call neko_log%message(log_buf)
    do k = 1, nk
       if (this%twod) then
          write(log_buf, '(A,A,F9.3)') '  ', names2(k), this%tprof(k) / (this%nsolve - 1) * 1.0e3_dp
       else
          write(log_buf, '(A,A,F9.3)') '  ', names(k), this%tprof(k) / (this%nsolve - 1) * 1.0e3_dp
       end if
       call neko_log%message(log_buf)
    end do
  end subroutine profile_report

  !> A transpose of the 2D scheme between the send slot (5) and the receive
  !! slot (6) inside a group; a device copy when the group is one rank.
  subroutine exchange2(this, pg, scnt, sdsp, rcnt, rdsp, ns, nr, comm)
    class(fdm_pc_t), intent(inout) :: this
    integer, intent(in) :: pg
    integer, intent(in) :: scnt(:), sdsp(:), rcnt(:), rdsp(:)
    integer(kind=8), intent(in) :: ns, nr
    type(MPI_Comm), intent(in) :: comm
    if (pg .eq. 1) then
       call fdm_dev_copy(this%ctx, 5, 6, ns)
    else
       call exchange(this, 5, 6, scnt, sdsp, rcnt, rdsp, ns, nr, comm)
    end if
  end subroutine exchange2

  !> One all-to-all of the solve between the device buffers `from` and `to`
  !! (1 sbuf, 2 rbuf, 3 packed slab, 4 pencil): a copy on one rank, MPI on
  !! the device buffers with device MPI, through the host otherwise.
  subroutine exchange(this, from, to, scnt, sdsp, rcnt, rdsp, ns, nr, comm)
    class(fdm_pc_t), intent(inout) :: this
    integer, intent(in) :: from, to
    integer, intent(in) :: scnt(:), sdsp(:), rcnt(:), rdsp(:)
    integer(kind=8), intent(in) :: ns, nr
    type(MPI_Comm), intent(in), optional :: comm
    type(MPI_Comm) :: cm
    real(kind=c_double), pointer :: sb(:), rb(:)
    real(kind=c_float), pointer :: sb4(:), rb4(:)
    integer :: ierr
    if (this%P .eq. 1) return   ! rbuf is sbuf and the pencil buffer is the packed slab
    cm = NEKO_COMM
    if (present(comm)) cm = comm
    if (NEKO_DEVICE_MPI) then
       call fdm_dev_sync(this%ctx)
       if (this%xfloat) then
          call c_f_pointer(fdm_dev_ptr(this%ctx, from), sb4, [max(ns, 1_8)])
          call c_f_pointer(fdm_dev_ptr(this%ctx, to), rb4, [max(nr, 1_8)])
          call MPI_Alltoallv(sb4, scnt, sdsp, MPI_REAL4, rb4, rcnt, rdsp, MPI_REAL4, cm, ierr)
       else
          call c_f_pointer(fdm_dev_ptr(this%ctx, from), sb, [max(ns, 1_8)])
          call c_f_pointer(fdm_dev_ptr(this%ctx, to), rb, [max(nr, 1_8)])
          call MPI_Alltoallv(sb, scnt, sdsp, MPI_DOUBLE_PRECISION, rb, rcnt, rdsp, &
               MPI_DOUBLE_PRECISION, cm, ierr)
       end if
    else if (this%xfloat) then
       ! host staging in floats (single-precision exchanges or transforms)
       call fdm_dev_d2h(this%ctx, from, c_loc(this%hs4), ns)
       call MPI_Alltoallv(this%hs4, scnt, sdsp, MPI_REAL4, this%hr4, rcnt, rdsp, MPI_REAL4, cm, ierr)
       call fdm_dev_h2d(this%ctx, to, c_loc(this%hr4), nr)
    else
       call fdm_dev_d2h(this%ctx, from, c_loc(this%hs), ns)
       call MPI_Alltoallv(this%hs, scnt, sdsp, MPI_DOUBLE_PRECISION, this%hr, rcnt, rdsp, &
            MPI_DOUBLE_PRECISION, cm, ierr)
       call fdm_dev_h2d(this%ctx, to, c_loc(this%hr), nr)
    end if
  end subroutine exchange

  !> The host buffers (the aliases of one rank are not deallocated twice).
  subroutine host_free(this)
    class(fdm_pc_t), intent(inout) :: this
    integer :: d
    if (associated(this%hrb, this%hsb)) nullify(this%hrb)
    if (associated(this%hpb, this%ht)) nullify(this%hpb)
    if (associated(this%hsb)) deallocate(this%hsb)
    if (associated(this%hrb)) deallocate(this%hrb)
    if (associated(this%ha)) deallocate(this%ha)
    if (associated(this%ht)) deallocate(this%ht)
    if (associated(this%hpb)) deallocate(this%hpb)
    if (associated(this%hpc)) deallocate(this%hpc)
    if (associated(this%hs0)) deallocate(this%hs0)
    if (associated(this%hs1)) deallocate(this%hs1)
    if (associated(this%hs2)) deallocate(this%hs2)
    if (associated(this%hs3)) deallocate(this%hs3)
    if (associated(this%hwk)) deallocate(this%hwk)
    nullify(this%hsb, this%hrb, this%ha, this%ht, this%hpb, this%hpc, this%hs0, this%hs1, this%hs2, this%hs3, &
         this%hwk)
    if (allocated(this%x4s)) deallocate(this%x4s, this%x4r)
    if (allocated(this%lxy)) deallocate(this%lxy)
    do d = 1, 3
       if (allocated(this%bl(d)%C)) deallocate(this%bl(d)%C, this%bl(d)%V, this%bl(d)%off, this%bl(d)%sz)
       if (allocated(this%bl(d)%fac)) deallocate(this%bl(d)%fac, this%bl(d)%tc, this%bl(d)%ts, &
            this%bl(d)%twr, this%bl(d)%twi)
       if (associated(this%bl(d)%fre)) deallocate(this%bl(d)%fre, this%bl(d)%fim)
       nullify(this%bl(d)%fre, this%bl(d)%fim)
       this%bl(d)%on = .false.
       this%bl(d)%fft_ok = .false.
       this%bl(d)%fft = .false.
       if (allocated(this%fd(d)%Ve)) deallocate(this%fd(d)%Ve, this%fd(d)%Vo)
       this%fd(d)%on = .false.
    end do
  end subroutine host_free

  subroutine fdm_free(this)
    class(fdm_pc_t), intent(inout) :: this
    integer :: ierr
    if (c_associated(this%ctx)) then
       call fdm_dev_free(this%ctx)
       this%ctx = C_NULL_PTR
    end if
    if (allocated(this%Sx)) deallocate(this%Sx)
    if (allocated(this%Sy)) deallocate(this%Sy)
    if (allocated(this%Sz)) deallocate(this%Sz)
    if (allocated(this%lamx)) deallocate(this%lamx)
    if (allocated(this%lamy)) deallocate(this%lamy)
    if (allocated(this%lamz)) deallocate(this%lamz)
    if (allocated(this%gsend)) deallocate(this%gsend)
    if (allocated(this%rpos)) deallocate(this%rpos)
    if (allocated(this%sidx)) deallocate(this%sidx)
    if (allocated(this%cdest)) deallocate(this%cdest)
    if (allocated(this%cstride)) deallocate(this%cstride)
    if (allocated(this%fs_cnt)) deallocate(this%fs_cnt, this%fs_dsp, this%fr_cnt, this%fr_dsp)
    if (allocated(this%ts_cnt)) deallocate(this%ts_cnt, this%ts_dsp, this%tr_cnt, this%tr_dsp)
    if (associated(this%hs)) deallocate(this%hs, this%hr)
    if (associated(this%hs4)) deallocate(this%hs4, this%hr4)
    nullify(this%hs, this%hr, this%hs4, this%hr4)
    if (allocated(this%posA)) deallocate(this%posA, this%tabB, this%posB, this%tabC)
    if (allocated(this%t1s_cnt)) deallocate(this%t1s_cnt, this%t1s_dsp, this%t1r_cnt, this%t1r_dsp)
    if (allocated(this%t2s_cnt)) deallocate(this%t2s_cnt, this%t2s_dsp, this%t2r_cnt, this%t2r_dsp)
    if (this%twod .and. this%ready) then
       call MPI_Comm_free(this%comm_k, ierr)
       call MPI_Comm_free(this%comm_j, ierr)
    end if
    this%twod = .false.
    call host_free(this)
    nullify(this%coef)
    nullify(this%bclst)
    this%ready = .false.
  end subroutine fdm_free

#ifndef FDM_HAVE_DEVICE
  ! ---- stand-ins for the device entry points in a build without a device
  ! backend (never called: every call is in a branch NEKO_BCKND_DEVICE = 1)

  function fdm_dev_has_fft() result(r)
    integer(c_int) :: r
    r = 0
  end function fdm_dev_has_fft

  subroutine fdm_dev_bloch(ctx, dir, E, N, nb, sz1, F)
    type(c_ptr), value :: ctx
    integer(c_int), value :: dir, E, N, nb, sz1
    real(c_double) :: F(*)
    call neko_error('fdm: fdm_dev_bloch called without a device backend')
  end subroutine fdm_dev_bloch

  function fdm_dev_setup(stream, nfx, nfy, nfz, nzl, ncl, cs_me, n, nheld, nrecv, one_rank, single, &
       wsize, fsize, Sx, Sy, Sz, lamx, lamy, lamz, gsend, rpos, sidx, cdest, cstride) result(ctx)
    type(c_ptr), value :: stream
    integer(c_int), value :: nfx, nfy, nfz, nzl, ncl, cs_me, n, one_rank, single, wsize, fsize
    integer(c_long_long), value :: nheld, nrecv
    real(c_double) :: Sx(*), Sy(*), Sz(*), lamx(*), lamy(*), lamz(*)
    integer(c_int) :: gsend(*), rpos(*), sidx(*), cdest(*), cstride(*)
    type(c_ptr) :: ctx
    call neko_error('fdm: fdm_dev_setup called without a device backend')
    ctx = c_null_ptr
  end function fdm_dev_setup

  subroutine fdm_dev_free(ctx)
    type(c_ptr), value :: ctx
    call neko_error('fdm: fdm_dev_free called without a device backend')
  end subroutine fdm_dev_free

  function fdm_dev_ptr(ctx, which) result(p)
    type(c_ptr), value :: ctx
    integer(c_int), value :: which
    type(c_ptr) :: p
    call neko_error('fdm: fdm_dev_ptr called without a device backend')
    p = c_null_ptr
  end function fdm_dev_ptr

  subroutine fdm_dev_copy(ctx, from, to, count)
    type(c_ptr), value :: ctx
    integer(c_int), value :: from, to
    integer(c_long_long), value :: count
    call neko_error('fdm: fdm_dev_copy called without a device backend')
  end subroutine fdm_dev_copy

  subroutine fdm_dev_sync(ctx)
    type(c_ptr), value :: ctx
    call neko_error('fdm: fdm_dev_sync called without a device backend')
  end subroutine fdm_dev_sync

  subroutine fdm_dev_d2h(ctx, which, host, count)
    type(c_ptr), value :: ctx
    integer(c_int), value :: which
    type(c_ptr), value :: host   ! count elements of the exchange type
    integer(c_long_long), value :: count
    call neko_error('fdm: fdm_dev_d2h called without a device backend')
  end subroutine fdm_dev_d2h

  subroutine fdm_dev_h2d(ctx, which, host, count)
    type(c_ptr), value :: ctx
    integer(c_int), value :: which
    type(c_ptr), value :: host   ! count elements of the exchange type
    integer(c_long_long), value :: count
    call neko_error('fdm: fdm_dev_h2d called without a device backend')
  end subroutine fdm_dev_h2d

  subroutine fdm_dev2_setup(ctx, nA, nB, nC, nyA, nzA, nxB, nyC, x0B, y0C, posA, tabB, posB, tabC)
    type(c_ptr), value :: ctx
    integer(c_long_long), value :: nA, nB, nC
    integer(c_int), value :: nyA, nzA, nxB, nyC, x0B, y0C
    integer(c_int) :: posA(*), tabB(*), posB(*), tabC(*)
    call neko_error('fdm: fdm_dev2_setup called without a device backend')
  end subroutine fdm_dev2_setup

  subroutine fdm_dev2_step(ctx, which, h1, h2, null_idx)
    type(c_ptr), value :: ctx
    integer(c_int), value :: which
    real(c_double), value :: h1, h2
    integer(c_long_long), value :: null_idx
    call neko_error('fdm: fdm_dev2_step called without a device backend')
  end subroutine fdm_dev2_step

  subroutine fdm_dev_gather(ctx, r_d)
    type(c_ptr), value :: ctx, r_d
    call neko_error('fdm: fdm_dev_gather called without a device backend')
  end subroutine fdm_dev_gather

  subroutine fdm_dev_slab_in(ctx)
    type(c_ptr), value :: ctx
    call neko_error('fdm: fdm_dev_slab_in called without a device backend')
  end subroutine fdm_dev_slab_in

  subroutine fdm_dev_pencil(ctx, h1, h2, null_idx)
    type(c_ptr), value :: ctx
    real(c_double), value :: h1, h2
    integer(c_long_long), value :: null_idx
    call neko_error('fdm: fdm_dev_pencil called without a device backend')
  end subroutine fdm_dev_pencil

  subroutine fdm_dev_slab_out(ctx)
    type(c_ptr), value :: ctx
    call neko_error('fdm: fdm_dev_slab_out called without a device backend')
  end subroutine fdm_dev_slab_out

  subroutine fdm_dev_scatter(ctx, z_d)
    type(c_ptr), value :: ctx, z_d
    call neko_error('fdm: fdm_dev_scatter called without a device backend')
  end subroutine fdm_dev_scatter

  function fdm_dev_nonuniform(stream, h_d, n, ref, fsize) result(cnt)
    type(c_ptr), value :: stream, h_d
    integer(c_long_long), value :: n
    real(c_double), value :: ref
    integer(c_int), value :: fsize
    integer(c_long_long) :: cnt
    call neko_error('fdm: fdm_dev_nonuniform called without a device backend')
    cnt = 0
  end function fdm_dev_nonuniform

  subroutine fdm_dev_download(dst, src_d, bytes, stream)
    type(c_ptr), value :: dst, src_d, stream
    integer(c_size_t), value :: bytes
    call neko_error('fdm: fdm_dev_download called without a device backend')
  end subroutine fdm_dev_download

#endif
end module box_fdm
