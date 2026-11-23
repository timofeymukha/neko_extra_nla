!> extruded: a direct solver for Neko's pressure (Helmholtz) equation on
!! extruded meshes, injected through Neko's type registry (no change to Neko).
!!
!! Build:  makeneko extruded.f90 ext_spchol.f90 ...   and use
!!         "preconditioner": {"type": "extruded"} (inside CG / GMRES), or the
!!         solver type "extruded" (the direct solve plus "refine" steps).
!!
!! The mesh is a 2D quad mesh (curved elements allowed) extruded along z in
!! layers of any thickness, periodic in z or not. Every element must be one
!! layer, with x, y independent of its extrusion coordinate; the element
!! orientation is arbitrary (the extrusion axis is found per element). Then
!! H = h1 (B_z (x) A_xy + K_z (x) B_xy) + h2 B_z (x) B_xy exactly, and with the
!! B_z-orthonormal eigenbasis S of the 1D problem (K_z S = B_z S Lambda) the
!! solve splits into one 2D problem per z mode,
!!    (h1 A_xy + (h1 lambda_k + h2) B_xy) u_k = (S^T f)_k,   u = S u_k.
!! Each distinct mode is factored once (sparse supernodal Cholesky, own code,
!! ext_spchol) and stored per supernode as G_s = [L11^{-1}; L21 L11^{-1}], so
!! that both triangular solves are matrix-vector products.
!!
!! Layout: the free (x, y) nodes are split into P ranges; an exchange brings
!! the element layout to z-pencils (all z of a range of 2D nodes), the z
!! transform is a GEMM there, a second exchange brings whole mode planes to
!! the rank that owns the mode's factor (modes with equal lambda, the cos/sin
!! pairs of a periodic z, share one factor); and back.
!!
!! Everything is derived from Neko's data: the GLL coordinates (2D numbering
!! from the element corners, merged within a tolerance), the z layers, the
!! periodic facets, the Dirichlet masks of the bc list. Requirements checked
!! at setup: one extrusion axis per element, the Dirichlet set independent of
!! z, uniform h1 and h2; a singular problem (no Dirichlet node, h2 = 0) is
!! refused for now.
module extruded
  use num_types, only : rp, dp, i8
  use precon, only : pc_t, register_precon, precon_allocate
  use krylov, only : ksp_t, ksp_monitor_t, register_krylov, krylov_allocate
  use ax_product, only : ax_t
  use field, only : field_t
  use gather_scatter, only : gs_t, GS_OP_ADD
  use scalar_bc_projector, only : scalar_bc_projector_t
  use vector_bc_projector, only : vector_bc_projector_t
  use device_math, only : device_glsc3, device_sub2, device_add2, device_copy
  use math, only : glsc3, sub2, add2
  use coefs, only : coef_t
  use bc_list, only : bc_list_t
  use bc, only : bc_t, BC_DIRICHLET, BC_NEUMANN
  use json_module, only : json_file
  use json_utils, only : json_get_or_default
  use comm, only : NEKO_COMM, pe_rank, pe_size
  use mpi_f08, only : MPI_Allreduce, MPI_Allgather, MPI_Allgatherv, MPI_Alltoall, MPI_Alltoallv, &
       MPI_IN_PLACE, MPI_INTEGER, MPI_INTEGER8, MPI_DOUBLE_PRECISION, MPI_SUM, MPI_MAX, MPI_MIN, &
       MPI_LOR, MPI_LOGICAL, MPI_Wtime, MPI_Comm, MPI_Comm_split, MPI_UNDEFINED, MPI_Gather, MPI_Gatherv, &
       MPI_Scatterv, MPI_Bcast, MPI_Barrier, MPI_Request, MPI_Isend, MPI_Irecv, MPI_Waitall, &
       MPI_STATUSES_IGNORE, MPI_Comm_free
  use utils, only : neko_error
  use logger, only : neko_log, LOG_SIZE
  use neko_config, only : NEKO_BCKND_DEVICE, NEKO_DEVICE_MPI
  use device, only : device_get_ptr, device_memcpy, device_map, device_unmap, device_sync, &
       HOST_TO_DEVICE, DEVICE_TO_HOST
  use ext_spchol, only : spchol_t
  use q2d_plane, only : plane_t
  use, intrinsic :: iso_c_binding
  implicit none
  private

  public :: extruded_register_types

  !> One factor (a group of modes with equal lambda): G blocks in the
  !! supernodal layout of the shared symbolic factorization, the Jacobi
  !! scaling, and the (one or two) local mode indices it serves.
  type :: slot_t
     real(kind=dp), allocatable :: g(:)
     real(kind=dp), allocatable :: d(:)
     integer :: nm = 0
     integer :: m(2) = 0       !< local mode index (1-based, in this rank's mode list)
     real(kind=dp) :: lam = 0.0_dp
  end type slot_t

  !> The scalable CPU path (ext_setup_cpu): teams of ranks, each solving its
  !! mode groups on a plane distributed over the team (q2d_plane)
  type :: cpu_t
     logical :: on = .false.
     integer :: team_size = 0          !< JSON "team_size" (0: automatic)
     integer :: ordering = 3           !< JSON "ordering": "quads" (3, default), "nd" (1), "amd" (2)
     logical :: g32 = .true.           !< JSON "factor_storage": "fp32" (G in fp32, default) or "fp64"
     integer :: Pt = 1, G = 1, team = -1, tme = 0
     type(MPI_Comm) :: tcomm, ccomm
     type(plane_t) :: pl
     integer :: nslot = 0, nm = 0
     real(kind=dp), allocatable :: slam(:)
     integer, allocatable :: smode(:,:)   !< (2, nslot): team-local mode index of each rhs (0: none)
     integer, allocatable :: nmt(:)       !< modes per team
     integer, allocatable :: own(:), ncolq(:)
     integer :: nchunk = 0, cb0 = 0, q0 = 0, nqb = 0, nc = 0
     real(kind=dp), allocatable :: xyb(:,:,:,:)
     integer, allocatable :: qn(:,:)
     integer :: nheld = 0, nrecv = 0
     integer, allocatable :: gsend(:), sidx(:), rpos(:), hs_cnt(:), hs_dsp(:), hr_cnt(:), hr_dsp(:)
     !> the ranks this rank sends to / receives from in the element <-> pencil
     !! exchange (point to point, only nonzero counts)
     integer, allocatable :: hs_nb(:), hr_nb(:)
     type(MPI_Request), allocatable :: req(:)
     integer, allocatable :: ms_cnt(:), ms_dsp(:), mr_cnt(:), mr_dsp(:)
     real(kind=dp), allocatable :: Sp(:,:), X(:,:), Y(:,:), mp(:), Ysw(:,:,:), sb(:), rb(:)
  end type cpu_t

  type, public, extends(pc_t) :: ext_pc_t
     type(coef_t), pointer :: coef => null()
     type(bc_list_t), pointer :: bclst => null()
     logical :: ready = .false.
     logical :: verbose = .false.
     integer :: lx = 0, n = 0, P = 1, me = 0
     !> the 2D problem: free nodes, CSR of the full matrices (1-based)
     integer :: nfree = 0, nz = 0
     integer, allocatable :: ia(:), ja(:)
     real(kind=dp), allocatable :: av(:), bv(:)
     !> z: S (nz, nz) B_z-orthonormal eigenvectors, lam (nz)
     real(kind=dp), allocatable :: S(:,:), lam(:)
     !> pencils: free-node ranges f0(r) .. f0(r+1)-1 (1-based), this rank's nr
     integer, allocatable :: f0(:)
     integer :: nr = 0
     !> element layout <-> pencils
     integer :: nheld = 0, nrecv = 0
     integer, allocatable :: gsend(:)     !< per held key: one local point
     integer, allocatable :: sidx(:)      !< per local point: held key (0: Dirichlet)
     integer, allocatable :: rpos(:)      !< per received key: position in the pencil (nr, nz)
     integer, allocatable :: hs_cnt(:), hs_dsp(:), hr_cnt(:), hr_dsp(:)
     !> pencils <-> mode planes: modes of every rank, S's columns in send order
     integer, allocatable :: nmr(:)       !< modes per rank
     integer, allocatable :: mglob(:)     !< this rank's modes (global index, 1-based)
     real(kind=dp), allocatable :: Sp(:,:)   !< S(:, send order)
     integer, allocatable :: ms_cnt(:), ms_dsp(:), mr_cnt(:), mr_dsp(:)
     !> factors
     type(spchol_t) :: chol
     type(slot_t), allocatable :: slot(:)
     integer, allocatable :: lev(:), lorder(:)
     !> work
     real(kind=dp), allocatable :: sb(:), rb(:), X(:,:), Y(:,:), mp(:), wv(:,:), wy(:,:)
     real(kind=rp), allocatable :: hr(:), hz(:)
     real(kind=dp) :: h1 = 1.0_dp, h2 = 0.0_dp
     !> device path (HIP / CUDA backends): the kernels in ext_dev.hip
     logical :: dev = .false.
     type(c_ptr) :: ctx = C_NULL_PTR
     real(kind=dp), allocatable :: hstage(:,:)   !< host staging without device MPI
     logical :: stage = .false.     !< exchanges through the host (no device MPI, or EXTRUDED_HOST_EXCHANGE set)
     integer :: nsolve = 0
     real(kind=dp) :: t_setup = 0.0_dp
     real(kind=dp) :: t_solve = 0.0_dp, t_phase(5) = 0.0_dp   !< accumulated (logged every 50 solves)
     real(kind=dp) :: t_max = 0.0_dp
     integer :: ntimed = 0
     type(cpu_t) :: cpu
   contains
     procedure, pass(this) :: init => ext_init
     procedure, pass(this) :: solve => ext_solve
     procedure, pass(this) :: update => ext_update
     procedure, pass(this) :: free => ext_free
  end type ext_pc_t

  !> The direct solve as a Krylov solver type "extruded": x = M f, then
  !! "refine" steps x += M (f - A x) with Neko's operator.
  type, public, extends(ksp_t) :: ext_ksp_t
     real(kind=rp), allocatable :: w(:), w2(:)
     type(c_ptr) :: w_d = C_NULL_PTR, w2_d = C_NULL_PTR
     integer :: n = 0, refine = 1
   contains
     procedure, pass(this) :: init => ext_ksp_init
     procedure, pass(this) :: solve => ext_ksp_solve
     procedure, pass(this) :: solve_coupled => ext_ksp_solve_coupled
     procedure, pass(this) :: free => ext_ksp_free
  end type ext_ksp_t

  interface
     function ext_dev_setup(me, P, n, nheld, nrecv, nr, nz, nfree, nslot, nm, gsend, sidx, rpos, &
          hs_cnt, hs_dsp, hr_cnt, hr_dsp, ms_cnt, ms_dsp, mr_cnt, mr_dsp, f0, Sp, vmode, d, perm, &
          nsuper, sfc, srp, srow, nsrow, slp) bind(c, name = 'ext_dev_setup') result(ctx)
       import c_ptr, c_int, c_double, c_long
       integer(c_int), value :: me, P, n, nheld, nrecv, nr, nz, nfree, nslot, nm, nsuper
       integer(c_long), value :: nsrow
       integer(c_int) :: gsend(*), sidx(*), rpos(*), hs_cnt(*), hs_dsp(*), hr_cnt(*), hr_dsp(*), &
            ms_cnt(*), ms_dsp(*), mr_cnt(*), mr_dsp(*), f0(*), vmode(*), perm(*), sfc(*), srp(*), srow(*)
       real(c_double) :: Sp(*), d(*)
       integer(c_long) :: slp(*)
       type(c_ptr) :: ctx
     end function ext_dev_setup
     subroutine ext_dev_factor(ctx, k, g) bind(c, name = 'ext_dev_factor')
       import c_ptr, c_int, c_double
       type(c_ptr), value :: ctx
       integer(c_int), value :: k
       real(c_double) :: g(*)
     end subroutine ext_dev_factor
     function ext_dev_ptr(ctx, which) bind(c, name = 'ext_dev_ptr') result(p)
       import c_ptr, c_int
       type(c_ptr), value :: ctx
       integer(c_int), value :: which
       type(c_ptr) :: p
     end function ext_dev_ptr
     subroutine ext_dev_gather(ctx, r, rpb) bind(c, name = 'ext_dev_gather')
       import c_ptr, c_int
       type(c_ptr), value :: ctx, r
       integer(c_int), value :: rpb
     end subroutine ext_dev_gather
     subroutine ext_dev_scatter(ctx, z, rpb) bind(c, name = 'ext_dev_scatter')
       import c_ptr, c_int
       type(c_ptr), value :: ctx, z
       integer(c_int), value :: rpb
     end subroutine ext_dev_scatter
     subroutine ext_dev_forward(ctx) bind(c, name = 'ext_dev_forward')
       import c_ptr
       type(c_ptr), value :: ctx
     end subroutine ext_dev_forward
     subroutine ext_dev_solve(ctx) bind(c, name = 'ext_dev_solve')
       import c_ptr
       type(c_ptr), value :: ctx
     end subroutine ext_dev_solve
     subroutine ext_dev_backward(ctx) bind(c, name = 'ext_dev_backward')
       import c_ptr
       type(c_ptr), value :: ctx
     end subroutine ext_dev_backward
  end interface

contains

  subroutine extruded_register_types()
    procedure(precon_allocate), pointer :: alloc
    procedure(krylov_allocate), pointer :: alloc_ksp
    alloc => ext_allocate
    call register_precon("extruded", alloc)
    alloc_ksp => ext_ksp_allocate
    call register_krylov("extruded", alloc_ksp)
  end subroutine extruded_register_types

  subroutine ext_allocate(obj)
    class(pc_t), allocatable, intent(inout) :: obj
    allocate(ext_pc_t :: obj)
  end subroutine ext_allocate

  subroutine ext_ksp_allocate(obj)
    class(ksp_t), allocatable, intent(inout) :: obj
    allocate(ext_ksp_t :: obj)
  end subroutine ext_ksp_allocate

  subroutine ext_init(this, coef, bclst, json)
    class(ext_pc_t), intent(inout), target :: this
    type(coef_t), intent(in), target :: coef
    type(bc_list_t), intent(inout), target :: bclst
    type(json_file), intent(inout) :: json
    character(len=:), allocatable :: cpath, cord
    call this%free()
    this%coef => coef
    this%bclst => bclst
    call json_get_or_default(json, 'verbose', this%verbose, .false.)
    ! CPU backend: "teams" (scalable, default) or "replicated" (the first host path)
    call json_get_or_default(json, 'cpu_path', cpath, 'teams')
    call json_get_or_default(json, 'team_size', this%cpu%team_size, 0)
    call json_get_or_default(json, 'ordering', cord, 'quads')
    select case (trim(cord))
    case ('nd')
       this%cpu%ordering = 1
    case ('amd')
       this%cpu%ordering = 2
    case default
       this%cpu%ordering = 3
    end select
    ! CPU path: the factors' storage, "fp64" or "fp32" (the sweep's arithmetic
    ! stays fp64; the device path always stores fp32)
    call json_get_or_default(json, 'factor_storage', cord, 'fp32')
    this%cpu%g32 = trim(cord) .ne. 'fp64'
    this%cpu%on = NEKO_BCKND_DEVICE .eq. 0 .and. trim(cpath) .eq. 'teams'
    this%ready = .false.
  end subroutine ext_init

  subroutine ext_update(this)
    class(ext_pc_t), intent(inout) :: this
    if (.not. associated(this%coef)) call neko_error('extruded: preconditioner never initialized ' // &
         '(Neko develop >= 77243ce needed)')
    if (.not. this%ready) then
       if (this%cpu%on) then
          call ext_setup_cpu(this)
       else
          call ext_setup(this)
       end if
    end if
  end subroutine ext_update

  ! ---------------------------------------------------------------------------
  ! setup
  ! ---------------------------------------------------------------------------

  subroutine ext_setup(this)
    class(ext_pc_t), intent(inout), target :: this
    type(coef_t), pointer :: coef
    character(len=320) :: log_buf
    integer :: lx, N, nelv, gnel, e, i, j, k, a, b, c, p, q, ierr, r, s, m, nv, ned, nq, nn, nzl, ez
    integer :: off, cnt, ii, jj, t, l(4), ss, dir, iu(2), iv(2), pt(2, 4), ip, jp, nlev, g, ng
    real(kind=dp), allocatable :: xc(:,:,:), xa(:,:,:), zr(:,:), allz(:), zlev(:)
    real(kind=dp), allocatable :: xyg(:,:,:,:), D(:,:), w(:), Kz(:,:), wz(:), vtmp(:,:)
    real(kind=dp) :: span, tol, dxy, dz, best, zmin, zmax, t0, h, zz, tolz
    integer, allocatable :: eax(:), cnts(:), dsps(:), vid(:), e2q(:), qrep(:), qc(:,:), eid(:,:)
    integer, allocatable :: node(:), zix(:), fid(:), keyo(:), cnts8(:)
    integer(kind=i8), allocatable :: key(:), ukey(:), rkey(:)
    integer, allocatable :: sperm(:), owner(:), gr(:,:), qown(:)
    logical, allocatable :: dflag(:), d2(:), dnode(:)
    logical :: periodic, ok
    integer :: nbad
    real(kind=dp), allocatable :: xf(:), yf(:), zf(:)

    t0 = MPI_Wtime()
    coef => this%coef
    lx = coef%Xh%lx; N = lx - 1
    nelv = coef%msh%nelv
    gnel = coef%msh%glb_nelv
    this%lx = lx
    this%n = lx**3 * nelv
    this%P = pe_size; this%me = pe_rank
    allocate(xf(this%n), yf(this%n), zf(this%n))
    xf = real(reshape(coef%dof%x%x, [this%n]), dp)
    yf = real(reshape(coef%dof%y%x, [this%n]), dp)
    zf = real(reshape(coef%dof%z%x, [this%n]), dp)
    allocate(D(lx, lx), w(lx))
    D = real(coef%Xh%dx, dp)
    w = real(coef%Xh%wx, dp)

    ! h1, h2 (uniform: checked)
    call ext_coefficients(this)

    ! --- 1. the extrusion axis of every element and its 2D face ------------
    allocate(eax(nelv), xc(2, 4, nelv), zr(2, nelv))
    span = 0.0_dp
    if (nelv .gt. 0) span = max(maxval(xf) - minval(xf), maxval(yf) - minval(yf))
    call MPI_Allreduce(MPI_IN_PLACE, span, 1, MPI_DOUBLE_PRECISION, MPI_MAX, NEKO_COMM, ierr)
    tol = max(1.0e-7_dp * span, 4.0_dp * real(epsilon(1.0_rp), dp) * span)
    nbad = 0
    do e = 1, nelv
       eax(e) = 0
       best = huge(1.0_dp)
       do a = 1, 3
          ! variation of (x, y) along local axis a, and of z
          dxy = 0.0_dp; dz = 0.0_dp
          do k = 1, lx
             do j = 1, lx
                do i = 1, lx - 1
                   call along(a, i, j, k, p, q)
                   dxy = max(dxy, abs(xof(p) - xof(q)) + abs(yof(p) - yof(q)))
                   dz = max(dz, abs(zof(p) - zof(q)))
                end do
             end do
          end do
          if (dxy .lt. tol .and. dz .gt. tol) then
             if (eax(e) .ne. 0) nbad = nbad + 1
             eax(e) = a
          end if
       end do
       if (eax(e) .eq. 0) then
          nbad = nbad + 1
          cycle
       end if
       ! corners of the face at extrusion index 1, in the face's (u, v) order
       pt(:, 1) = [1, 1]; pt(:, 2) = [lx, 1]; pt(:, 3) = [lx, lx]; pt(:, 4) = [1, lx]
       do c = 1, 4
          p = face_point(eax(e), pt(1, c), pt(2, c), 1, e)
          xc(1, c, e) = xof(p); xc(2, c, e) = yof(p)
       end do
       zr(1, e) = zof(face_point(eax(e), 1, 1, 1, e))
       zr(2, e) = zof(face_point(eax(e), 1, 1, lx, e))
    end do
    call MPI_Allreduce(MPI_IN_PLACE, nbad, 1, MPI_INTEGER, MPI_SUM, NEKO_COMM, ierr)
    if (nbad .gt. 0) then
       write(log_buf, '(A,I0,A)') 'extruded: ', nbad, ' elements without a unique extrusion axis along z'
       call neko_error(trim(log_buf))
    end if

    ! --- 2. global corners, vertices, 2D elements --------------------------
    allocate(cnts(0:pe_size - 1), dsps(0:pe_size - 1))
    call MPI_Allgather(nelv, 1, MPI_INTEGER, cnts, 1, MPI_INTEGER, NEKO_COMM, ierr)
    dsps(0) = 0
    do r = 1, pe_size - 1
       dsps(r) = dsps(r - 1) + cnts(r - 1)
    end do
    allocate(xa(2, 4, gnel), allz(2 * gnel))
    call MPI_Allgatherv(xc, 8 * nelv, MPI_DOUBLE_PRECISION, xa, 8 * cnts, 8 * dsps, &
         MPI_DOUBLE_PRECISION, NEKO_COMM, ierr)
    call MPI_Allgatherv(zr, 2 * nelv, MPI_DOUBLE_PRECISION, allz, 2 * cnts, 2 * dsps, &
         MPI_DOUBLE_PRECISION, NEKO_COMM, ierr)
    ! vertices: merge the 4 gnel corner points within tol
    call merge_points(reshape(xa, [2, 4 * gnel]), 4 * gnel, tol, vid, nv)
    ! 2D elements: the sets of 4 vertex ids
    allocate(key(gnel), sperm(gnel), e2q(gnel))
    do e = 1, gnel
       l = vid(4 * (e - 1) + 1:4 * e)
       call isort4(l)
       ! the 3 smallest vertex ids identify the quad (packed: nv < 2^21)
       key(e) = int(l(1), i8) * 4398046511104_i8 + int(l(2), i8) * 2097152_i8 + int(l(3), i8)
    end do
    if (nv .ge. 2097152) call neko_error('extruded: more than 2^21 vertices in the 2D mesh')
    do e = 1, gnel
       sperm(e) = e
    end do
    call sort_key_index(key, sperm, gnel)
    nq = 0
    allocate(qrep(gnel))
    do i = 1, gnel
       if (i .eq. 1) then
          nq = 1
       else if (key(sperm(i)) .ne. key(sperm(i - 1))) then
          nq = nq + 1
       end if
       e2q(sperm(i)) = nq
       if (i .eq. 1) then
          qrep(nq) = sperm(i)
       else if (key(sperm(i)) .ne. key(sperm(i - 1))) then
          qrep(nq) = sperm(i)
       end if
       qrep(nq) = min(qrep(nq), sperm(i))
    end do
    ! corner ids of each 2D element in the cyclic order of its representative
    allocate(qc(4, nq))
    do q = 1, nq
       qc(:, q) = vid(4 * (qrep(q) - 1) + 1:4 * qrep(q))
    end do
    ! edges
    call quad_edges(qc, nq, eid, ned)
    nn = nv + ned * (N - 1) + nq * (N - 1)**2
    ! z layers
    allocate(zlev(2 * gnel))
    zlev = allz
    ! z tolerance: relative to the span, and above the rounding of Neko's real
    ! (single precision builds store the coordinates in fp32)
    tolz = max(1.0e-7_dp * (maxval(allz) - minval(allz)), &
         64.0_dp * real(epsilon(1.0_rp), dp) * max(abs(maxval(allz)), abs(minval(allz))))
    call sort_unique_tol(zlev, 2 * gnel, tolz, nzl)
    ez = nzl - 1
    zmin = zlev(1); zmax = zlev(nzl)
    periodic = z_periodic(coef, zmin, zmax, tolz)
    this%nz = ez * N
    if (.not. periodic) this%nz = this%nz + 1
    if (this%verbose .or. .true.) then
       write(log_buf, '(A,I0,A,I0,A,I0,A,I0,A,L1,A,I0)') 'extruded: 2D mesh ', nq, ' quads, ', nv, &
            ' vertices, ', nn, ' nodes at N = ', N, '; z periodic ', periodic, ', layers ', ez
       call neko_log%message(log_buf)
    end if

    ! --- 3. per local point: 2D node and z index ---------------------------
    allocate(node(this%n), zix(this%n))
    do e = 1, nelv
       l = vid(4 * (coef%msh%offset_el + e - 1) + 1:4 * (coef%msh%offset_el + e))
       q = e2q(coef%msh%offset_el + e)
       ! layer of the element and the direction of z along the extrusion axis
       s = locate(zlev, nzl, min(zr(1, e), zr(2, e)))
       do k = 1, lx
          do jj = 1, lx
             do ii = 1, lx
                p = face_point(eax(e), ii, jj, k, e)
                node(p) = node2d(ii, jj, l, q)
                if (zr(1, e) .le. zr(2, e)) then
                   zix(p) = (s - 1) * N + (k - 1)
                else
                   zix(p) = (s - 1) * N + (lx - k)
                end if
                if (periodic .and. zix(p) .eq. ez * N) zix(p) = 0
             end do
          end do
       end do
    end do

    ! --- 4. Dirichlet nodes (must not depend on z), free numbering ---------
    allocate(dflag(this%n))
    dflag = .false.
    do i = 1, this%bclst%size()
       call mark_dirichlet(this%bclst%get(i), dflag, this%n)
    end do
    allocate(d2(nn))
    d2 = .false.
    do p = 1, this%n
       if (dflag(p)) d2(node(p)) = .true.
    end do
    call MPI_Allreduce(MPI_IN_PLACE, d2, nn, MPI_LOGICAL, MPI_LOR, NEKO_COMM, ierr)
    nbad = 0
    do p = 1, this%n
       if (d2(node(p)) .neqv. dflag(p)) nbad = nbad + 1
    end do
    call MPI_Allreduce(MPI_IN_PLACE, nbad, 1, MPI_INTEGER, MPI_SUM, NEKO_COMM, ierr)
    if (nbad .gt. 0) then
       write(log_buf, '(A,I0,A)') 'extruded: the Dirichlet set depends on z (', nbad, ' points)'
       call neko_error(trim(log_buf))
    end if
    allocate(fid(nn))
    this%nfree = 0
    do i = 1, nn
       if (d2(i)) then
          fid(i) = 0
       else
          this%nfree = this%nfree + 1
          fid(i) = this%nfree
       end if
    end do
    if (this%nfree .eq. nn .and. this%h2 .eq. 0.0_dp) &
         call neko_error('extruded: no Dirichlet node and h2 = 0 (singular): not supported yet')

    ! --- 5. the 2D operators -----------------------------------------------
    ! canonical GLL coordinates of every 2D element, from the rank owning its representative
    allocate(qown(nq))
    do q = 1, nq
       qown(q) = 0
       do r = pe_size - 1, 0, -1
          if (qrep(q) .gt. dsps(r)) then
             qown(q) = r
             exit
          end if
       end do
    end do
    allocate(xyg(2, lx, lx, nq))
    xyg = 0.0_dp
    do q = 1, nq
       if (qown(q) .ne. pe_rank) cycle
       e = qrep(q) - coef%msh%offset_el
       l = vid(4 * (qrep(q) - 1) + 1:4 * qrep(q))
       call canonical(l, ss, dir)
       do jj = 1, lx
          do ii = 1, lx
             call to_canonical(ii, jj, l, ss, dir, ip, jp)
             p = face_point(eax(e), ii, jj, 1, e)
             xyg(1, ip, jp, q) = xof(p); xyg(2, ip, jp, q) = yof(p)
          end do
       end do
    end do
    call MPI_Allreduce(MPI_IN_PLACE, xyg, 2 * lx * lx * nq, MPI_DOUBLE_PRECISION, MPI_SUM, NEKO_COMM, ierr)
    call assemble_2d(this, xyg, qc, eid, nq, nv, ned, nn, fid, D, w)
    deallocate(xyg)

    ! --- 6. z: 1D operators and their eigenbasis ----------------------------
    allocate(Kz(this%nz, this%nz), wz(this%nz))
    Kz = 0.0_dp; wz = 0.0_dp
    do s = 1, ez
       h = zlev(s + 1) - zlev(s)
       do b = 1, lx
          q = mod((s - 1) * N + b - 1, this%nz) + 1
          wz(q) = wz(q) + 0.5_dp * h * w(b)
          do a = 1, lx
             p = mod((s - 1) * N + a - 1, this%nz) + 1
             zz = 0.0_dp
             do c = 1, lx
                zz = zz + D(c, a) * w(c) * D(c, b)
             end do
             Kz(p, q) = Kz(p, q) + 2.0_dp / h * zz
          end do
       end do
    end do
    allocate(this%S(this%nz, this%nz), this%lam(this%nz))
    call gen_eig(Kz, wz, this%nz, this%S, this%lam)

    ! --- 7. pencils and the element-layout exchange -------------------------
    allocate(this%f0(0:pe_size))
    do r = 0, pe_size
       this%f0(r) = 1 + int((int(this%nfree, i8) * r) / pe_size)
    end do
    this%nr = this%f0(pe_rank + 1) - this%f0(pe_rank)
    call layout_exchange(this, node, zix, fid)

    ! --- 8. modes: groups of equal lambda, owners, factors ------------------
    call setup_modes(this)
    call setup_factors(this)

    this%t_setup = MPI_Wtime() - t0
    write(log_buf, '(A,I0,A,I0,A,I0,A,F8.1,A)') 'extruded: ', this%nfree, ' free 2D nodes, ', this%nz, &
         ' z modes, ', size(this%slot), ' factors on rank 0; setup ', this%t_setup, ' s'
    call neko_log%message(log_buf)
    allocate(this%hr(this%n), this%hz(this%n))
    this%ready = .true.

  contains

    real(kind=dp) function xof(p)
      integer, intent(in) :: p
      xof = xf(p)
    end function xof
    real(kind=dp) function yof(p)
      integer, intent(in) :: p
      yof = yf(p)
    end function yof
    real(kind=dp) function zof(p)
      integer, intent(in) :: p
      zof = zf(p)
    end function zof

    !> linear indices of two neighbours along local axis a (i -> i + 1 on a)
    subroutine along(ax, i1, j1, k1, p1, p2)
      integer, intent(in) :: ax, i1, j1, k1
      integer, intent(out) :: p1, p2
      p1 = face_point(ax, j1, k1, i1, e)
      p2 = face_point(ax, j1, k1, i1 + 1, e)
    end subroutine along

    !> the local point with face coordinates (u, v) and extrusion index t
    integer function face_point(ax, u, v, tt, el)
      integer, intent(in) :: ax, u, v, tt, el
      integer :: idx(3)
      select case (ax)
      case (1)
         idx = [tt, u, v]
      case (2)
         idx = [u, tt, v]
      case default
         idx = [u, v, tt]
      end select
      face_point = idx(1) + lx * ((idx(2) - 1) + lx * ((idx(3) - 1) + lx * (el - 1)))
    end function face_point

    !> global 2D node of face point (u, v) of an element with corners l (cyclic)
    integer function node2d(u, v, lc, qq)
      integer, intent(in) :: u, v, lc(4), qq
      integer :: ec, tpos, ssc, dd, uc, vc, va, vb
      if ((u .eq. 1 .or. u .eq. lx) .and. (v .eq. 1 .or. v .eq. lx)) then
         if (u .eq. 1 .and. v .eq. 1) node2d = lc(1)
         if (u .eq. lx .and. v .eq. 1) node2d = lc(2)
         if (u .eq. lx .and. v .eq. lx) node2d = lc(3)
         if (u .eq. 1 .and. v .eq. lx) node2d = lc(4)
         return
      end if
      if (v .eq. 1 .or. v .eq. lx .or. u .eq. 1 .or. u .eq. lx) then
         if (v .eq. 1) then
            va = lc(1); vb = lc(2); tpos = u - 1
         else if (u .eq. lx) then
            va = lc(2); vb = lc(3); tpos = v - 1
         else if (v .eq. lx) then
            va = lc(4); vb = lc(3); tpos = u - 1
         else
            va = lc(1); vb = lc(4); tpos = v - 1
         end if
         ec = edge_id(min(va, vb), max(va, vb))
         if (va .gt. vb) tpos = N - tpos
         node2d = nv + (ec - 1) * (N - 1) + tpos
         return
      end if
      call canonical(lc, ssc, dd)
      call to_canonical(u, v, lc, ssc, dd, uc, vc)
      node2d = nv + ned * (N - 1) + (qq - 1) * (N - 1)**2 + (uc - 1) + (vc - 2) * (N - 1)
    end function node2d

    integer function edge_id(va, vb)
      integer, intent(in) :: va, vb
      integer :: lo, hi, mid
      ! eid(1:2, :) sorted by (va, vb)
      lo = 1; hi = ned
      edge_id = 0
      do while (lo .le. hi)
         mid = (lo + hi) / 2
         if (eid(1, mid) .lt. va .or. (eid(1, mid) .eq. va .and. eid(2, mid) .lt. vb)) then
            lo = mid + 1
         else if (eid(1, mid) .eq. va .and. eid(2, mid) .eq. vb) then
            edge_id = mid
            return
         else
            hi = mid - 1
         end if
      end do
      call neko_error('extruded: edge not found')
    end function edge_id

    !> canonical frame of a quad with corners lc: start at the smallest id,
    !! towards its smaller neighbour
    subroutine canonical(lc, ssc, dd)
      integer, intent(in) :: lc(4)
      integer, intent(out) :: ssc, dd
      ssc = minloc(lc, 1)
      if (lc(mod(ssc, 4) + 1) .lt. lc(mod(ssc + 2, 4) + 1)) then
         dd = 1
      else
         dd = -1
      end if
    end subroutine canonical

    subroutine to_canonical(u, v, lc, ssc, dd, uc, vc)
      integer, intent(in) :: u, v, lc(4), ssc, dd
      integer, intent(out) :: uc, vc
      integer :: c0(2), c1(2), c2(2), du(2), dv(2), cc(2, 4)
      cc(:, 1) = [1, 1]; cc(:, 2) = [lx, 1]; cc(:, 3) = [lx, lx]; cc(:, 4) = [1, lx]
      c0 = cc(:, ssc)
      c1 = cc(:, modulo(ssc - 1 + dd, 4) + 1)
      c2 = cc(:, modulo(ssc - 1 - dd, 4) + 1)
      du = (c1 - c0) / N
      dv = (c2 - c0) / N
      uc = 1 + (u - c0(1)) * du(1) + (v - c0(2)) * du(2)
      vc = 1 + (u - c0(1)) * dv(1) + (v - c0(2)) * dv(2)
    end subroutine to_canonical

  end subroutine ext_setup

  !> h1 and h2 (uniform; a non-uniform field is refused)
  subroutine ext_coefficients(this)
    class(ext_pc_t), intent(inout) :: this
    real(kind=rp), allocatable :: h(:)
    real(kind=dp) :: v(2), vmin(2)
    integer :: ierr
    type(c_ptr) :: h_d
    allocate(h(this%n))
    v = -huge(1.0_dp); vmin = huge(1.0_dp)
    if (this%n .gt. 0) then
       if (NEKO_BCKND_DEVICE .eq. 1) then
          h_d = this%coef%h1_d
          call device_memcpy(h, h_d, this%n, DEVICE_TO_HOST, sync = .true.)
       else
          h = reshape(this%coef%h1, [this%n])
       end if
       v(1) = maxval(h); vmin(1) = minval(h)
       v(2) = 0.0_dp; vmin(2) = 0.0_dp
       if (this%coef%ifh2) then
          if (NEKO_BCKND_DEVICE .eq. 1) then
             h_d = this%coef%h2_d
             call device_memcpy(h, h_d, this%n, DEVICE_TO_HOST, sync = .true.)
          else
             h = reshape(this%coef%h2, [this%n])
          end if
          v(2) = maxval(h); vmin(2) = minval(h)
       end if
    end if
    call MPI_Allreduce(MPI_IN_PLACE, v, 2, MPI_DOUBLE_PRECISION, MPI_MAX, NEKO_COMM, ierr)
    call MPI_Allreduce(MPI_IN_PLACE, vmin, 2, MPI_DOUBLE_PRECISION, MPI_MIN, NEKO_COMM, ierr)
    if (any(v - vmin .gt. 1.0e-6_dp * abs(v))) &
         call neko_error('extruded: h1 or h2 not uniform (only the pressure / constant coefficients)')
    this%h1 = v(1)
    this%h2 = v(2)
  end subroutine ext_coefficients

  subroutine mark_dirichlet(b, flag, n)
    class(bc_t), intent(in) :: b
    logical, intent(inout) :: flag(:)
    integer, intent(in) :: n
    integer :: i, m, cnt
    cnt = 0
    if (allocated(b%msk)) cnt = b%msk(0)
    if (cnt .eq. 0) return
    if (b%bc_type .eq. BC_DIRICHLET) then
       do i = 1, cnt
          m = b%msk(i)
          if (m .ge. 1 .and. m .le. n) flag(m) = .true.
       end do
    else if (b%bc_type .ne. BC_NEUMANN) then
       call neko_error('extruded: only Dirichlet and Neumann conditions are supported')
    end if
  end subroutine mark_dirichlet

  !> z periodic: a periodic facet of the mesh lies at zmin or zmax
  function z_periodic(coef, zmin, zmax, tz) result(per)
    type(coef_t), intent(in) :: coef
    real(kind=dp), intent(in) :: zmin, zmax, tz
    logical :: per
    integer :: m, f, e, lx, i, j, k, i0, i1, j0, j1, k0, k1, flag, ierr, other
    real(kind=dp) :: lo, hi, zv
    lx = coef%Xh%lx
    flag = 0
    other = 0
    do m = 1, coef%msh%periodic%size
       f = coef%msh%periodic%facet_el(m)%x(1)
       e = coef%msh%periodic%facet_el(m)%x(2)
       i0 = 1; i1 = lx; j0 = 1; j1 = lx; k0 = 1; k1 = lx
       select case (f)
       case (1); i1 = 1
       case (2); i0 = lx
       case (3); j1 = 1
       case (4); j0 = lx
       case (5); k1 = 1
       case default; k0 = lx
       end select
       lo = huge(1.0_dp); hi = -huge(1.0_dp)
       do k = k0, k1
          do j = j0, j1
             do i = i0, i1
                zv = real(coef%dof%z%x(i, j, k, e), dp)
                lo = min(lo, zv); hi = max(hi, zv)
             end do
          end do
       end do
       if (hi - lo .lt. tz .and. (abs(lo - zmin) .lt. tz .or. abs(lo - zmax) .lt. tz)) then
          flag = 1
       else
          other = 1
       end if
    end do
    call MPI_Allreduce(MPI_IN_PLACE, flag, 1, MPI_INTEGER, MPI_MAX, NEKO_COMM, ierr)
    call MPI_Allreduce(MPI_IN_PLACE, other, 1, MPI_INTEGER, MPI_MAX, NEKO_COMM, ierr)
    if (other .eq. 1) call neko_error('extruded: periodic facets other than the z ends are not supported')
    per = flag .eq. 1
  end function z_periodic

  ! ---------------------------------------------------------------------------
  ! 2D assembly
  ! ---------------------------------------------------------------------------

  !> A_xy (stiffness) and B_xy (lumped mass) on the free nodes, CSR of the full
  !! matrix (1-based), from the canonical GLL coordinates of every quad.
  subroutine assemble_2d(this, xyg, qc, eid, nq, nv, ned, nn, fid, D, w)
    class(ext_pc_t), intent(inout) :: this
    integer, intent(in) :: nq, nv, ned, nn
    real(kind=dp), intent(in) :: xyg(:, :, :, :), D(:,:), w(:)
    integer, intent(in) :: qc(:,:), eid(:,:), fid(:)
    integer :: lx, N, q, i, j, a, b, p, k, nl, nf, row, col, pos, cnt, i2, j2
    integer, allocatable :: gl(:,:), nep(:), ne(:), mark(:), rowlen(:)
    real(kind=dp), allocatable :: Ke(:,:), xr(:,:), xs(:,:), yr(:,:), ys(:,:), g11(:,:), g12(:,:), g22(:,:)
    real(kind=dp), allocatable :: ur(:,:), us(:,:), fr(:,:), fs(:,:), bm(:)
    real(kind=dp) :: jac
    lx = this%lx; N = lx - 1; nl = lx * lx; nf = this%nfree
    ! local node lists (canonical frame) of every quad
    allocate(gl(nl, nq))
    do q = 1, nq
       call canonical_nodes(q, gl(:, q))
    end do
    ! pattern: node -> quads, then rows as unions
    allocate(nep(nn + 1), ne(nl * nq))
    nep = 0
    do q = 1, nq
       do a = 1, nl
          nep(gl(a, q) + 1) = nep(gl(a, q) + 1) + 1
       end do
    end do
    nep(1) = 1
    do i = 1, nn
       nep(i + 1) = nep(i + 1) + nep(i)
    end do
    allocate(rowlen(nn))
    rowlen = 0
    do q = 1, nq
       do a = 1, nl
          i = gl(a, q)
          ne(nep(i) + rowlen(i)) = q
          rowlen(i) = rowlen(i) + 1
       end do
    end do
    allocate(this%ia(nf + 1), mark(nf))
    mark = 0
    this%ia(1) = 1
    do i = 1, nn
       if (fid(i) .eq. 0) cycle
       cnt = 0
       do k = nep(i), nep(i + 1) - 1
          q = ne(k)
          do b = 1, nl
             col = fid(gl(b, q))
             if (col .eq. 0) cycle
             if (mark(col) .ne. fid(i)) then
                mark(col) = fid(i)
                cnt = cnt + 1
             end if
          end do
       end do
       this%ia(fid(i) + 1) = this%ia(fid(i)) + cnt
    end do
    allocate(this%ja(this%ia(nf + 1) - 1), this%av(this%ia(nf + 1) - 1), this%bv(nf))
    mark = 0
    do i = 1, nn
       if (fid(i) .eq. 0) cycle
       row = fid(i)
       pos = this%ia(row)
       do k = nep(i), nep(i + 1) - 1
          q = ne(k)
          do b = 1, nl
             col = fid(gl(b, q))
             if (col .eq. 0) cycle
             if (mark(col) .ne. row) then
                mark(col) = row
                this%ja(pos) = col
                pos = pos + 1
             end if
          end do
       end do
       call isort(this%ja(this%ia(row):this%ia(row + 1) - 1))
    end do
    this%av = 0.0_dp
    this%bv = 0.0_dp
    ! element matrices
    allocate(Ke(nl, nl), xr(lx, lx), xs(lx, lx), yr(lx, lx), ys(lx, lx), g11(lx, lx), g12(lx, lx), &
         g22(lx, lx), ur(lx, lx), us(lx, lx), fr(lx, lx), fs(lx, lx), bm(nl))
    do q = 1, nq
       ! derivatives: r along the first index, s along the second
       do j = 1, lx
          do i = 1, lx
             xr(i, j) = dot_product(D(i, :), xyg(1, :, j, q))
             yr(i, j) = dot_product(D(i, :), xyg(2, :, j, q))
             xs(i, j) = dot_product(D(j, :), xyg(1, i, :, q))
             ys(i, j) = dot_product(D(j, :), xyg(2, i, :, q))
             jac = abs(xr(i, j) * ys(i, j) - xs(i, j) * yr(i, j))
             g11(i, j) = w(i) * w(j) * (xs(i, j)**2 + ys(i, j)**2) / jac
             g12(i, j) = -w(i) * w(j) * (xr(i, j) * xs(i, j) + yr(i, j) * ys(i, j)) / jac
             g22(i, j) = w(i) * w(j) * (xr(i, j)**2 + yr(i, j)**2) / jac
             bm(i + lx * (j - 1)) = w(i) * w(j) * jac
          end do
       end do
       do b = 1, nl
          ! u = e_b: ur = D u, us = u D^T
          ur = 0.0_dp; us = 0.0_dp
          i = mod(b - 1, lx) + 1; j = (b - 1) / lx + 1
          ur(:, j) = D(:, i)
          us(i, :) = D(:, j)
          fr = g11 * ur + g12 * us
          fs = g12 * ur + g22 * us
          ! K(:, b) = Dr^T fr + Ds^T fs
          do j2 = 1, lx
             do i2 = 1, lx
                Ke(i2 + lx * (j2 - 1), b) = dot_product(D(:, i2), fr(:, j2)) + dot_product(D(:, j2), fs(i2, :))
             end do
          end do
       end do
       ! add into the CSR
       do a = 1, nl
          row = fid(gl(a, q))
          if (row .eq. 0) cycle
          this%bv(row) = this%bv(row) + bm(a)
          do b = 1, nl
             col = fid(gl(b, q))
             if (col .eq. 0) cycle
             pos = find_col(this%ja, this%ia(row), this%ia(row + 1) - 1, col)
             this%av(pos) = this%av(pos) + Ke(a, b)
          end do
       end do
    end do

  contains

    !> the 2D nodes of quad q at its canonical (i, j), i fastest
    subroutine canonical_nodes(qq, lst)
      integer, intent(in) :: qq
      integer, intent(out) :: lst(:)
      integer :: lc(4), c, ii, jj, va, vb, tpos, ec, ssc, dd
      ! canonical corner order
      call canon(qc(:, qq), ssc, dd)
      do c = 1, 4
         lc(c) = qc(modulo(ssc - 1 + dd * (c - 1), 4) + 1, qq)
      end do
      do jj = 1, lx
         do ii = 1, lx
            if ((ii .eq. 1 .or. ii .eq. lx) .and. (jj .eq. 1 .or. jj .eq. lx)) then
               if (ii .eq. 1 .and. jj .eq. 1) lst(1) = lc(1)
               if (ii .eq. lx .and. jj .eq. 1) lst(lx) = lc(2)
               if (ii .eq. lx .and. jj .eq. lx) lst(nl) = lc(3)
               if (ii .eq. 1 .and. jj .eq. lx) lst(1 + lx * N) = lc(4)
               cycle
            end if
            if (jj .eq. 1 .or. jj .eq. lx .or. ii .eq. 1 .or. ii .eq. lx) then
               if (jj .eq. 1) then
                  va = lc(1); vb = lc(2); tpos = ii - 1
               else if (ii .eq. lx) then
                  va = lc(2); vb = lc(3); tpos = jj - 1
               else if (jj .eq. lx) then
                  va = lc(4); vb = lc(3); tpos = ii - 1
               else
                  va = lc(1); vb = lc(4); tpos = jj - 1
               end if
               ec = find_edge(min(va, vb), max(va, vb))
               if (va .gt. vb) tpos = N - tpos
               lst(ii + lx * (jj - 1)) = nv + (ec - 1) * (N - 1) + tpos
               cycle
            end if
            lst(ii + lx * (jj - 1)) = nv + ned * (N - 1) + (qq - 1) * (N - 1)**2 + (ii - 1) + (jj - 2) * (N - 1)
         end do
      end do
    end subroutine canonical_nodes

    subroutine canon(lc, ssc, dd)
      integer, intent(in) :: lc(4)
      integer, intent(out) :: ssc, dd
      ssc = minloc(lc, 1)
      if (lc(mod(ssc, 4) + 1) .lt. lc(mod(ssc + 2, 4) + 1)) then
         dd = 1
      else
         dd = -1
      end if
    end subroutine canon

    integer function find_edge(va, vb)
      integer, intent(in) :: va, vb
      integer :: lo, hi, mid
      lo = 1; hi = ned
      find_edge = 0
      do while (lo .le. hi)
         mid = (lo + hi) / 2
         if (eid(1, mid) .lt. va .or. (eid(1, mid) .eq. va .and. eid(2, mid) .lt. vb)) then
            lo = mid + 1
         else if (eid(1, mid) .eq. va .and. eid(2, mid) .eq. vb) then
            find_edge = mid
            return
         else
            hi = mid - 1
         end if
      end do
      call neko_error('extruded: edge not found (assembly)')
    end function find_edge

  end subroutine assemble_2d

  integer function find_col(ja, lo0, hi0, col)
    integer, intent(in) :: ja(:), lo0, hi0, col
    integer :: lo, hi, mid
    lo = lo0; hi = hi0
    do while (lo .le. hi)
       mid = (lo + hi) / 2
       if (ja(mid) .lt. col) then
          lo = mid + 1
       else if (ja(mid) .gt. col) then
          hi = mid - 1
       else
          find_col = mid
          return
       end if
    end do
    find_col = -1
    call neko_error('extruded: column not in the pattern')
  end function find_col

  ! ---------------------------------------------------------------------------
  ! z eigenbasis
  ! ---------------------------------------------------------------------------

  !> K S = diag(wz) S Lambda, S^T diag(wz) S = I, lambda ascending, the
  !! smallest set to 0 when it is at round-off
  subroutine gen_eig(K, wz, nz, S, lam)
    integer, intent(in) :: nz
    real(kind=dp), intent(in) :: K(nz, nz), wz(nz)
    real(kind=dp), intent(out) :: S(nz, nz), lam(nz)
    real(kind=dp), allocatable :: A(:,:), work(:)
    integer :: i, j, info, lwork
    allocate(A(nz, nz))
    do j = 1, nz
       do i = 1, nz
          A(i, j) = K(i, j) / sqrt(wz(i) * wz(j))
       end do
    end do
    lwork = max(1, 3 * nz * nz)
    allocate(work(lwork))
    call dsyev('V', 'U', nz, A, nz, lam, work, lwork, info)
    if (info .ne. 0) call neko_error('extruded: dsyev failed')
    do j = 1, nz
       do i = 1, nz
          S(i, j) = A(i, j) / sqrt(wz(i))
       end do
    end do
    if (abs(lam(1)) .lt. 1.0e-10_dp * abs(lam(nz))) lam(1) = 0.0_dp
  end subroutine gen_eig

  ! ---------------------------------------------------------------------------
  ! layouts
  ! ---------------------------------------------------------------------------

  !> The element layout <-> z-pencil exchange: every rank sends each (free
  !! node, z) it holds once to the owner of the node's range.
  subroutine layout_exchange(this, node, zix, fid)
    class(ext_pc_t), intent(inout) :: this
    integer, intent(in) :: node(:), zix(:), fid(:)
    integer(kind=i8), allocatable :: key(:), ukey(:), rkey(:)
    integer, allocatable :: idx(:), owner(:), sc(:), sd(:), rc(:), rd(:), fill(:)
    integer :: p, n, nu, i, r, ierr, f, np
    integer(kind=i8) :: nf8
    n = this%n; np = pe_size
    nf8 = int(this%nfree, i8)
    allocate(key(n), idx(n))
    nu = 0
    do p = 1, n
       f = fid(node(p))
       if (f .eq. 0) then
          key(p) = huge(1_i8)
       else
          key(p) = int(zix(p), i8) * nf8 + (f - 1)
       end if
       idx(p) = p
    end do
    call sort_key_index(key, idx, n)
    ! unique held keys, gsend (one local point each), sidx (per point)
    allocate(this%sidx(n), ukey(n), this%gsend(n))
    this%sidx = 0
    do i = 1, n
       p = idx(i)
       if (key(p) .eq. huge(1_i8)) cycle
       if (nu .eq. 0) then
          nu = 1
          ukey(1) = key(p); this%gsend(1) = p
       else if (key(p) .ne. ukey(nu)) then
          nu = nu + 1
          ukey(nu) = key(p); this%gsend(nu) = p
       end if
       this%sidx(p) = nu
    end do
    this%nheld = nu
    ! owners by the free-node ranges; the keys are sorted by (z, node), not by
    ! owner: reorder the held keys by owner
    allocate(owner(nu), sc(0:np - 1), sd(0:np - 1), rc(0:np - 1), rd(0:np - 1), fill(0:np - 1))
    sc = 0
    do i = 1, nu
       f = int(mod(ukey(i), nf8)) + 1
       owner(i) = owner_of(f)
       sc(owner(i)) = sc(owner(i)) + 1
    end do
    sd(0) = 0
    do r = 1, np - 1
       sd(r) = sd(r - 1) + sc(r - 1)
    end do
    block
      integer, allocatable :: neworder(:), gs2(:), map(:)
      integer(kind=i8), allocatable :: uk2(:)
      allocate(neworder(nu), gs2(nu), uk2(nu), map(nu))
      fill = 0
      do i = 1, nu
         neworder(i) = sd(owner(i)) + fill(owner(i)) + 1
         fill(owner(i)) = fill(owner(i)) + 1
      end do
      do i = 1, nu
         uk2(neworder(i)) = ukey(i)
         gs2(neworder(i)) = this%gsend(i)
         map(i) = neworder(i)
      end do
      ukey(1:nu) = uk2
      this%gsend(1:nu) = gs2
      do p = 1, n
         if (this%sidx(p) .gt. 0) this%sidx(p) = map(this%sidx(p))
      end do
    end block
    call MPI_Alltoall(sc, 1, MPI_INTEGER, rc, 1, MPI_INTEGER, NEKO_COMM, ierr)
    rd(0) = 0
    do r = 1, np - 1
       rd(r) = rd(r - 1) + rc(r - 1)
    end do
    this%nrecv = rd(np - 1) + rc(np - 1)
    allocate(rkey(max(this%nrecv, 1)))
    call MPI_Alltoallv(ukey, sc, sd, MPI_INTEGER8, rkey, rc, rd, MPI_INTEGER8, NEKO_COMM, ierr)
    allocate(this%rpos(max(this%nrecv, 1)))
    do i = 1, this%nrecv
       f = int(mod(rkey(i), nf8)) + 1
       this%rpos(i) = (f - this%f0(this%me)) + 1 + this%nr * int(rkey(i) / nf8)
    end do
    call move_alloc(sc, this%hs_cnt); call move_alloc(sd, this%hs_dsp)
    call move_alloc(rc, this%hr_cnt); call move_alloc(rd, this%hr_dsp)
    allocate(this%sb(max(this%nheld, 1)), this%rb(max(this%nrecv, 1)))
  contains
    integer function owner_of(ff)
      integer, intent(in) :: ff
      integer :: lo, hi, mid
      lo = 0; hi = np - 1
      do while (lo .lt. hi)
         mid = (lo + hi + 1) / 2
         if (this%f0(mid) .le. ff) then
            lo = mid
         else
            hi = mid - 1
         end if
      end do
      owner_of = lo
    end function owner_of
  end subroutine layout_exchange

  !> Mode groups (equal lambda, at most 2), group g on rank mod(g - 1, P); the
  !! pencil -> mode-plane exchange counts; S's columns in send order.
  subroutine setup_modes(this)
    class(ext_pc_t), intent(inout) :: this
    integer :: nz, k, g, ng, r, P, i, ierr, c, mi
    integer, allocatable :: gofm(:), gsz(:), gm(:,:), mown(:), order(:)
    real(kind=dp) :: tolam
    nz = this%nz; P = pe_size
    allocate(gofm(nz), gsz(nz), gm(2, nz), mown(nz))
    tolam = 1.0e-9_dp * max(1.0_dp, abs(this%lam(nz)))
    ng = 0
    k = 1
    do while (k .le. nz)
       ng = ng + 1
       gsz(ng) = 1; gm(1, ng) = k
       if (k .lt. nz) then
          ! equal within round-off of Neko's real (fp32 coordinates split the pairs slightly)
          if (abs(this%lam(k + 1) - this%lam(k)) .le. max(1.0e-9_dp, 100.0_dp * real(epsilon(1.0_rp), dp)) * &
               max(1.0_dp, abs(this%lam(k)))) then
             gsz(ng) = 2; gm(2, ng) = k + 1
          end if
       end if
       k = k + gsz(ng)
    end do
    allocate(this%nmr(0:P - 1))
    this%nmr = 0
    do g = 1, ng
       r = mod(g - 1, P)
       do i = 1, gsz(g)
          mown(gm(i, g)) = r
       end do
       this%nmr(r) = this%nmr(r) + gsz(g)
    end do
    ! this rank's modes and slots
    allocate(this%mglob(max(this%nmr(this%me), 1)), this%slot((ng - this%me + P - 1) / P))
    mi = 0
    c = 0
    do g = this%me + 1, ng, P
       c = c + 1
       this%slot(c)%nm = gsz(g)
       this%slot(c)%lam = this%lam(gm(1, g))
       do i = 1, gsz(g)
          mi = mi + 1
          this%mglob(mi) = gm(i, g)
          this%slot(c)%m(i) = mi
       end do
    end do
    ! send order: modes of rank 0, 1, ... each in its local order
    allocate(this%Sp(nz, nz))
    c = 0
    do r = 0, P - 1
       do g = r + 1, ng, P
          do i = 1, gsz(g)
             c = c + 1
             this%Sp(:, c) = this%S(:, gm(i, g))
          end do
       end do
    end do
    ! counts: B forward sends to rank d its nmr(d) columns of my nr nodes
    allocate(this%ms_cnt(0:P - 1), this%ms_dsp(0:P - 1), this%mr_cnt(0:P - 1), this%mr_dsp(0:P - 1))
    c = 0
    do r = 0, P - 1
       this%ms_cnt(r) = this%nmr(r) * this%nr
       this%ms_dsp(r) = c
       c = c + this%ms_cnt(r)
    end do
    c = 0
    do r = 0, P - 1
       this%mr_cnt(r) = this%nmr(this%me) * (this%f0(r + 1) - this%f0(r))
       this%mr_dsp(r) = c
       c = c + this%mr_cnt(r)
    end do
    allocate(this%X(max(this%nr, 1), nz), this%Y(max(this%nr, 1), nz), this%mp(max(c, 1)))
  end subroutine setup_modes

  !> One symbolic factorization, then the numeric factor of every slot,
  !! stored as G blocks; levels of the supernodal tree (for the device).
  subroutine setup_factors(this)
    class(ext_pc_t), intent(inout) :: this
    integer :: c, nf, info, s, k, m, nb, i, j, ns, q
    real(kind=dp), allocatable :: a(:), dall(:,:)
    integer, allocatable :: vmode(:), f0(:)
    integer(kind=i8) :: o
    character(len=320) :: log_buf
    nf = this%nfree
    ns = size(this%slot)
    if (ns .eq. 0) call neko_error('extruded: more ranks than mode groups (not supported yet)')
    this%dev = NEKO_BCKND_DEVICE .eq. 1
    block
      integer :: ln
      call get_environment_variable('EXTRUDED_HOST_EXCHANGE', length = ln)
      this%stage = (.not. NEKO_DEVICE_MPI) .or. ln .gt. 0
    end block
    allocate(a(size(this%av)))
    do c = 1, ns
       allocate(this%slot(c)%d(nf))
       call shifted(this, this%slot(c)%lam, a, this%slot(c)%d)
    end do
    do c = 1, ns
       associate(sl => this%slot(c))
         call shifted(this, sl%lam, a, sl%d)
         if (c .eq. 1) then
            call this%chol%init(nf, this%ia, this%ja, a, info)
            write(log_buf, '(A,F7.1,A,ES10.3,A,F6.1,F6.1,F6.1,A)') 'extruded: factor stored nnz/node ', &
                 real(this%chol%nnz_l, dp) / nf, ', flops ', this%chol%flops, ', order/symbolic/numeric ', &
                 this%chol%t_order, this%chol%t_symbolic, this%chol%t_numeric, ' s (rank 0)'
            if (pe_rank .eq. 0) call neko_log%message(log_buf)
            if (info .ne. 0) call neko_error('extruded: factorization failed (not positive definite)')
            if (this%dev) then
               allocate(dall(nf, ns), vmode(2 * ns), f0(pe_size + 1))
               do q = 1, ns
                  dall(:, q) = this%slot(q)%d
                  vmode(2 * q - 1) = this%slot(q)%m(1) - 1
                  vmode(2 * q) = -1
                  if (this%slot(q)%nm .eq. 2) vmode(2 * q) = this%slot(q)%m(2) - 1
               end do
               f0 = this%f0(0:pe_size)
               this%ctx = ext_dev_setup(this%me, pe_size, this%n, this%nheld, this%nrecv, this%nr, this%nz, nf, &
                    ns, this%nmr(this%me), this%gsend, this%sidx, this%rpos, this%hs_cnt, this%hs_dsp, &
                    this%hr_cnt, this%hr_dsp, this%ms_cnt, this%ms_dsp, this%mr_cnt, this%mr_dsp, f0, &
                    this%Sp, vmode, dall, this%chol%perm, this%chol%nsuper, this%chol%sfc, this%chol%srp, &
                    this%chol%srow, int(size(this%chol%srow), c_long), this%chol%slp)
               deallocate(dall)
            end if
         else
            call this%chol%factor(this%ia, this%ja, a, info)
            if (info .ne. 0) call neko_error('extruded: factorization failed (not positive definite)')
         end if
         ! G = [L11^{-1}; L21 L11^{-1}] per supernode
         allocate(sl%g(size(this%chol%lx)))
         sl%g = this%chol%lx
         do s = 1, this%chol%nsuper
            k = this%chol%sfc(s + 1) - this%chol%sfc(s)
            m = this%chol%srp(s + 1) - this%chol%srp(s)
            o = this%chol%slp(s)
            call dtrtri('L', 'N', k, sl%g(o + 1), m, info)
            if (info .ne. 0) call neko_error('extruded: dtrtri failed')
            do j = 2, k
               do i = 1, j - 1
                  sl%g(o + i + int(j - 1, i8) * m) = 0.0_dp
               end do
            end do
            nb = m - k
            if (nb .gt. 0) call dtrmm('R', 'L', 'N', 'N', nb, k, 1.0_dp, sl%g(o + 1), m, sl%g(o + k + 1), m)
         end do
         if (this%dev) then
            call ext_dev_factor(this%ctx, c - 1, sl%g)
            deallocate(sl%g)
         end if
       end associate
    end do
    allocate(this%wv(nf, 2), this%wy(nf, 2))
  end subroutine setup_factors

  !> a = D (h1 (A + lam B) + h2 B) D with D the inverse square root of the diagonal
  subroutine shifted(this, lam, a, d)
    class(ext_pc_t), intent(in) :: this
    real(kind=dp), intent(in) :: lam
    real(kind=dp), intent(out) :: a(:), d(:)
    integer :: i, k
    do i = 1, this%nfree
       do k = this%ia(i), this%ia(i + 1) - 1
          a(k) = this%h1 * this%av(k)
          if (this%ja(k) .eq. i) then
             a(k) = a(k) + (this%h1 * lam + this%h2) * this%bv(i)
             d(i) = 1.0_dp / sqrt(a(k))
          end if
       end do
    end do
    do i = 1, this%nfree
       do k = this%ia(i), this%ia(i + 1) - 1
          a(k) = a(k) * d(i) * d(this%ja(k))
       end do
    end do
  end subroutine shifted

  ! ---------------------------------------------------------------------------
  ! solve (host path)
  ! ---------------------------------------------------------------------------

  subroutine ext_solve(this, z, r, n)
    integer, intent(in) :: n
    class(ext_pc_t), intent(inout) :: this
    real(kind=rp), dimension(n), intent(inout) :: z
    real(kind=rp), dimension(n), intent(inout) :: r
    type(c_ptr) :: r_d, z_d
    integer(c_int) :: rpb
    real(kind=dp) :: t0, t1, t2
    character(len=320) :: log_buf
    rpb = int(storage_size(1.0_rp) / 8, c_int)
    if (.not. this%ready) call neko_error('extruded: solve before update')
    if (n .ne. this%n) call neko_error('extruded: solve with another size')
    this%nsolve = this%nsolve + 1
    t0 = MPI_Wtime()
    if (this%cpu%on) then
       this%hr = r
       call cpu_apply(this, this%hz, this%hr)
       z = this%hz
    else if (this%dev) then
       call device_sync()
       r_d = device_get_ptr(r)
       z_d = device_get_ptr(z)
       call ext_dev_gather(this%ctx, r_d, rpb)
       t1 = MPI_Wtime(); this%t_phase(1) = this%t_phase(1) + t1 - t0
       call dev_exchange(this, 1, 2, this%hs_cnt, this%hs_dsp, this%hr_cnt, this%hr_dsp, int(this%nheld, i8), int(this%nrecv, i8))
       t2 = MPI_Wtime(); this%t_phase(2) = this%t_phase(2) + t2 - t1
       call ext_dev_forward(this%ctx)
       call dev_exchange(this, 3, 4, this%ms_cnt, this%ms_dsp, this%mr_cnt, this%mr_dsp, &
            int(this%nr, i8) * this%nz, sum(int(this%mr_cnt, i8)))
       t1 = MPI_Wtime(); this%t_phase(3) = this%t_phase(3) + t1 - t2
       call ext_dev_solve(this%ctx)
       t2 = MPI_Wtime(); this%t_phase(4) = this%t_phase(4) + t2 - t1
       call dev_exchange(this, 4, 3, this%mr_cnt, this%mr_dsp, this%ms_cnt, this%ms_dsp, &
            sum(int(this%mr_cnt, i8)), int(this%nr, i8) * this%nz)
       call ext_dev_backward(this%ctx)
       call dev_exchange(this, 2, 1, this%hr_cnt, this%hr_dsp, this%hs_cnt, this%hs_dsp, int(this%nrecv, i8), int(this%nheld, i8))
       call ext_dev_scatter(this%ctx, z_d, rpb)
       t1 = MPI_Wtime(); this%t_phase(5) = this%t_phase(5) + t1 - t2
    else if (NEKO_BCKND_DEVICE .eq. 1) then
       r_d = device_get_ptr(r)
       z_d = device_get_ptr(z)
       call device_memcpy(this%hr, r_d, n, DEVICE_TO_HOST, sync = .true.)
       call host_apply(this, this%hz, this%hr)
       call device_memcpy(this%hz, z_d, n, HOST_TO_DEVICE, sync = .true.)
    else
       this%hr = r
       call host_apply(this, this%hz, this%hr)
       z = this%hz
    end if
    ! timers: the first 4 solves (code loading, rocBLAS) are not counted
    if (this%nsolve .le. 4) then
       this%t_phase = 0.0_dp
    else
       this%ntimed = this%ntimed + 1
       this%t_solve = this%t_solve + MPI_Wtime() - t0
       this%t_max = max(this%t_max, MPI_Wtime() - t0)
    end if
    if ((mod(this%nsolve, 50) .eq. 0 .or. this%nsolve .eq. 10 .or. this%nsolve .eq. 20) .and. this%ntimed .gt. 0) then
       if (this%cpu%on) then
          write(log_buf, '(A,I0,A,F8.2,A,F8.2,A,4F8.2,A)') 'extruded (cpu): ', this%nsolve, ' solves, ', &
               1.0e3_dp * this%t_solve / this%ntimed, ' ms per solve (max ', 1.0e3_dp * this%t_max, &
               '; to pencils, z + to planes, sweep, back: ', 1.0e3_dp * this%t_phase([1, 2, 4, 5]) / this%ntimed, &
               ', rank 0)'
          call neko_log%message(log_buf)
          write(log_buf, '(A,4F8.2,A)') 'extruded (cpu): sweep local fwd, dist fwd, dist bwd, local bwd ', &
               1.0e3_dp * this%cpu%pl%tsw / this%nsolve, ' ms per solve (rank 0, incl. warm-up)'
       else
          write(log_buf, '(A,I0,A,F8.2,A,F8.2,A,5F7.2,A)') 'extruded: ', this%nsolve, ' solves, ', &
               1.0e3_dp * this%t_solve / this%ntimed, ' ms per solve (max ', 1.0e3_dp * this%t_max, &
               '; gather, exchange, z+exchange, sweep, back: ', 1.0e3_dp * this%t_phase / this%ntimed, ', rank 0)'
       end if
       call neko_log%message(log_buf)
    end if
  end subroutine ext_solve

  !> all-to-all-v between two device buffers of the context (device MPI, or
  !! staged through the host)
  subroutine dev_exchange(this, from, to, scnt, sdsp, rcnt, rdsp, ns, nr)
    class(ext_pc_t), intent(inout), target :: this
    integer, intent(in) :: from, to, scnt(:), sdsp(:), rcnt(:), rdsp(:)
    integer(kind=i8), intent(in) :: ns, nr
    real(kind=dp), pointer :: sb(:), rb(:)
    integer :: ierr
    type(c_ptr) :: ps, pr, hs, hr
    integer(kind=i8) :: m
    if (.not. this%stage) then
       call c_f_pointer(ext_dev_ptr(this%ctx, from), sb, [max(ns, 1_i8)])
       call c_f_pointer(ext_dev_ptr(this%ctx, to), rb, [max(nr, 1_i8)])
       call MPI_Alltoallv(sb, scnt, sdsp, MPI_DOUBLE_PRECISION, rb, rcnt, rdsp, MPI_DOUBLE_PRECISION, NEKO_COMM, ierr)
    else
       ! no device-aware MPI: through host buffers
       m = max(ns, nr, 1_i8)
       if (allocated(this%hstage)) then
          if (size(this%hstage, 1, kind=i8) .lt. m) deallocate(this%hstage)
       end if
       if (.not. allocated(this%hstage)) allocate(this%hstage(m, 2))
       ps = ext_dev_ptr(this%ctx, from)
       pr = ext_dev_ptr(this%ctx, to)
       hs = c_loc(this%hstage(1, 1))
       hr = c_loc(this%hstage(1, 2))
       if (ns .gt. 0) call device_memcpy(hs, ps, int(8 * ns, c_size_t), DEVICE_TO_HOST, sync = .true.)
       call MPI_Alltoallv(this%hstage(:, 1), scnt, sdsp, MPI_DOUBLE_PRECISION, this%hstage(:, 2), rcnt, rdsp, &
            MPI_DOUBLE_PRECISION, NEKO_COMM, ierr)
       if (nr .gt. 0) call device_memcpy(hr, pr, int(8 * nr, c_size_t), HOST_TO_DEVICE, sync = .true.)  ! (host, device)
    end if
  end subroutine dev_exchange

  subroutine host_apply(this, z, r)
    class(ext_pc_t), intent(inout) :: this
    real(kind=rp), intent(out) :: z(:)
    real(kind=rp), intent(in) :: r(:)
    integer :: i, ierr, nz, c, q, m, s, nf, src, ns, p
    integer(kind=i8) :: off
    nz = this%nz; nf = this%nfree
    ! element layout -> pencils
    do i = 1, this%nheld
       this%sb(i) = real(r(this%gsend(i)), dp)
    end do
    call MPI_Alltoallv(this%sb, this%hs_cnt, this%hs_dsp, MPI_DOUBLE_PRECISION, this%rb, this%hr_cnt, &
         this%hr_dsp, MPI_DOUBLE_PRECISION, NEKO_COMM, ierr)
    this%X = 0.0_dp
    do i = 1, this%nrecv
       this%X(mod(this%rpos(i) - 1, max(this%nr, 1)) + 1, (this%rpos(i) - 1) / max(this%nr, 1) + 1) = this%rb(i)
    end do
    ! z transform: Y = X Sp
    if (this%nr .gt. 0) call dgemm('N', 'N', this%nr, nz, nz, 1.0_dp, this%X, max(this%nr, 1), this%Sp, nz, &
         0.0_dp, this%Y, max(this%nr, 1))
    ! pencils -> mode planes: mp = [src][local mode][n_src]
    call MPI_Alltoallv(this%Y, this%ms_cnt, this%ms_dsp, MPI_DOUBLE_PRECISION, this%mp, this%mr_cnt, &
         this%mr_dsp, MPI_DOUBLE_PRECISION, NEKO_COMM, ierr)
    do c = 1, size(this%slot)
       associate(sl => this%slot(c))
         do q = 1, sl%nm
            m = sl%m(q)
            do i = 1, nf
               p = this%chol%perm(i)
               this%wv(i, q) = sl%d(p) * this%mp(mpos(p, m))
            end do
         end do
         call host_sweep(this, sl%g, sl%nm)
         do q = 1, sl%nm
            m = sl%m(q)
            do i = 1, nf
               p = this%chol%perm(i)
               this%mp(mpos(p, m)) = sl%d(p) * this%wv(i, q)
            end do
         end do
       end associate
    end do
    call MPI_Alltoallv(this%mp, this%mr_cnt, this%mr_dsp, MPI_DOUBLE_PRECISION, this%Y, this%ms_cnt, &
         this%ms_dsp, MPI_DOUBLE_PRECISION, NEKO_COMM, ierr)
    if (this%nr .gt. 0) call dgemm('N', 'T', this%nr, nz, nz, 1.0_dp, this%Y, max(this%nr, 1), this%Sp, nz, &
         0.0_dp, this%X, max(this%nr, 1))
    do i = 1, this%nrecv
       this%rb(i) = this%X(mod(this%rpos(i) - 1, max(this%nr, 1)) + 1, (this%rpos(i) - 1) / max(this%nr, 1) + 1)
    end do
    call MPI_Alltoallv(this%rb, this%hr_cnt, this%hr_dsp, MPI_DOUBLE_PRECISION, this%sb, this%hs_cnt, &
         this%hs_dsp, MPI_DOUBLE_PRECISION, NEKO_COMM, ierr)
    do p = 1, this%n
       if (this%sidx(p) .gt. 0) then
          z(p) = real(this%sb(this%sidx(p)), rp)
       else
          z(p) = 0.0_rp
       end if
    end do
  contains
    !> position of free node p (1-based) of local mode m in mp
    integer function mpos(pp, mm)
      integer, intent(in) :: pp, mm
      integer :: sr, lo, hi, mid
      lo = 0; hi = pe_size - 1
      do while (lo .lt. hi)
         mid = (lo + hi + 1) / 2
         if (this%f0(mid) .le. pp) then
            lo = mid
         else
            hi = mid - 1
         end if
      end do
      sr = lo
      mpos = this%mr_dsp(sr) + (mm - 1) * (this%f0(sr + 1) - this%f0(sr)) + (pp - this%f0(sr)) + 1
    end function mpos
  end subroutine host_apply

  !> forward and backward sweep with the G blocks on wv(:, 1:nv) (permuted)
  subroutine host_sweep(this, g, nv)
    class(ext_pc_t), intent(inout) :: this
    real(kind=dp), intent(in) :: g(:)
    integer, intent(in) :: nv
    integer :: s, f, k, m, r0, i, q
    integer(kind=i8) :: o
    real(kind=dp), allocatable :: t(:), v(:)
    allocate(t(this%chol%maxm), v(this%chol%maxm))
    associate(ch => this%chol)
      do q = 1, nv
         ! forward: t = G b(f:f+k-1); y = t(1:k); b(rows) -= t(k+1:)
         do s = 1, ch%nsuper
            f = ch%sfc(s); k = ch%sfc(s + 1) - f
            r0 = ch%srp(s); m = ch%srp(s + 1) - r0
            o = ch%slp(s)
            call dgemv('N', m, k, 1.0_dp, g(o + 1), m, this%wv(f, q), 1, 0.0_dp, t, 1)
            this%wy(f:f + k - 1, q) = t(1:k)
            do i = k + 1, m
               this%wv(ch%srow(r0 + i - 1), q) = this%wv(ch%srow(r0 + i - 1), q) - t(i)
            end do
         end do
         ! backward: x(f:) = G^T [y(f:); -x(rows)]
         do s = ch%nsuper, 1, -1
            f = ch%sfc(s); k = ch%sfc(s + 1) - f
            r0 = ch%srp(s); m = ch%srp(s + 1) - r0
            o = ch%slp(s)
            v(1:k) = this%wy(f:f + k - 1, q)
            do i = k + 1, m
               v(i) = -this%wv(ch%srow(r0 + i - 1), q)
            end do
            call dgemv('T', m, k, 1.0_dp, g(o + 1), m, v, 1, 0.0_dp, t, 1)
            this%wv(f:f + k - 1, q) = t(1:k)
         end do
      end do
    end associate
  end subroutine host_sweep

  ! ---------------------------------------------------------------------------
  ! utilities
  ! ---------------------------------------------------------------------------

  !> merge points within tol: ids 1..nu in the order of their first occurrence
  subroutine merge_points(xy, np, tol, id, nu)
    integer, intent(in) :: np
    real(kind=dp), intent(in) :: xy(2, np), tol
    integer, allocatable, intent(out) :: id(:)
    integer, intent(out) :: nu
    integer(kind=i8), allocatable :: ck(:)
    integer, allocatable :: ord(:), par(:), root_id(:)
    integer(kind=i8) :: cx, cy, kk
    integer :: i, j, a, b, lo, hi, dx, dy, p
    real(kind=dp) :: h, x0, y0
    h = 4.0_dp * tol
    x0 = minval(xy(1, :)); y0 = minval(xy(2, :))
    allocate(ck(np), ord(np), par(np))
    do i = 1, np
       cx = int((xy(1, i) - x0) / h, i8); cy = int((xy(2, i) - y0) / h, i8)
       ck(i) = cx * 2147483648_i8 + cy
       ord(i) = i
       par(i) = i
    end do
    call sort_key_index(ck, ord, np)
    do i = 1, np
       a = ord(i)
       cx = ck(a) / 2147483648_i8; cy = mod(ck(a), 2147483648_i8)
       do dx = -1, 1
          do dy = -1, 1
             kk = (cx + dx) * 2147483648_i8 + (cy + dy)
             ! binary search for the first point of cell kk
             lo = 1; hi = np
             do while (lo .lt. hi)
                j = (lo + hi) / 2
                if (ck(ord(j)) .lt. kk) then
                   lo = j + 1
                else
                   hi = j
                end if
             end do
             j = lo
             do while (j .le. np)
                b = ord(j)
                if (ck(b) .ne. kk) exit
                if (b .ne. a) then
                   if (abs(xy(1, a) - xy(1, b)) .le. tol .and. abs(xy(2, a) - xy(2, b)) .le. tol) &
                        call unite(a, b)
                end if
                j = j + 1
             end do
          end do
       end do
    end do
    allocate(id(np), root_id(np))
    root_id = 0
    nu = 0
    do i = 1, np
       p = find(i)
       if (root_id(p) .eq. 0) then
          nu = nu + 1
          root_id(p) = nu
       end if
       id(i) = root_id(p)
    end do
  contains
    recursive integer function find(x) result(rt)
      integer, intent(in) :: x
      if (par(x) .eq. x) then
         rt = x
      else
         rt = find(par(x))
         par(x) = rt
      end if
    end function find
    subroutine unite(x, y)
      integer, intent(in) :: x, y
      integer :: rx, ry
      rx = find(x); ry = find(y)
      if (rx .ne. ry) par(max(rx, ry)) = min(rx, ry)
    end subroutine unite
  end subroutine merge_points

  !> unique edges of the quads (sorted (va, vb), va < vb)
  subroutine quad_edges(qc, nq, eid, ned)
    integer, intent(in) :: qc(:,:), nq
    integer, allocatable, intent(out) :: eid(:,:)
    integer, intent(out) :: ned
    integer(kind=i8), allocatable :: k(:)
    integer, allocatable :: ord(:)
    integer :: q, c, a, b, i
    allocate(k(4 * nq), ord(4 * nq))
    do q = 1, nq
       do c = 1, 4
          a = qc(c, q); b = qc(mod(c, 4) + 1, q)
          k(4 * (q - 1) + c) = int(min(a, b), i8) * 2147483648_i8 + max(a, b)
          ord(4 * (q - 1) + c) = 4 * (q - 1) + c
       end do
    end do
    call sort_key_index(k, ord, 4 * nq)
    allocate(eid(2, 4 * nq))
    ned = 0
    do i = 1, 4 * nq
       if (i .gt. 1) then
          if (k(ord(i)) .eq. k(ord(i - 1))) cycle
       end if
       ned = ned + 1
       eid(1, ned) = int(k(ord(i)) / 2147483648_i8)
       eid(2, ned) = int(mod(k(ord(i)), 2147483648_i8))
    end do
  end subroutine quad_edges

  !> sorted unique values with a tolerance (in place, count nu)
  subroutine sort_unique_tol(a, n, tol, nu)
    real(kind=dp), intent(inout) :: a(:)
    integer, intent(in) :: n
    real(kind=dp), intent(in) :: tol
    integer, intent(out) :: nu
    integer :: i
    call dsort(a(1:n))
    nu = 1
    do i = 2, n
       if (a(i) - a(nu) .gt. tol) then
          nu = nu + 1
          a(nu) = a(i)
       end if
    end do
  end subroutine sort_unique_tol

  integer function locate(zl, nzl, zv)
    real(kind=dp), intent(in) :: zl(:), zv
    integer, intent(in) :: nzl
    integer :: i
    locate = 1
    do i = 1, nzl - 1
       if (abs(zl(i) - zv) .lt. abs(zl(locate) - zv)) locate = i
    end do
  end function locate

  subroutine isort4(a)
    integer, intent(inout) :: a(4)
    integer :: i, j, t
    do i = 2, 4
       t = a(i); j = i - 1
       do while (j .ge. 1)
          if (a(j) .le. t) exit
          a(j + 1) = a(j); j = j - 1
       end do
       a(j + 1) = t
    end do
  end subroutine isort4

  subroutine isort(a)
    integer, intent(inout) :: a(:)
    integer :: i, j, t
    do i = 2, size(a)
       t = a(i); j = i - 1
       do while (j .ge. 1)
          if (a(j) .le. t) exit
          a(j + 1) = a(j); j = j - 1
       end do
       a(j + 1) = t
    end do
  end subroutine isort

  !> heapsort of a(:) (real)
  subroutine dsort(a)
    real(kind=dp), intent(inout) :: a(:)
    integer :: n, i, j, k
    real(kind=dp) :: t
    n = size(a)
    do i = n / 2, 1, -1
       call sift(i, n)
    end do
    do i = n, 2, -1
       t = a(1); a(1) = a(i); a(i) = t
       call sift(1, i - 1)
    end do
  contains
    subroutine sift(lo, hi)
      integer, intent(in) :: lo, hi
      integer :: r, c
      real(kind=dp) :: v
      r = lo; v = a(r)
      do
         c = 2 * r
         if (c .gt. hi) exit
         if (c .lt. hi) then
            if (a(c + 1) .gt. a(c)) c = c + 1
         end if
         if (a(c) .le. v) exit
         a(r) = a(c); r = c
      end do
      a(r) = v
    end subroutine sift
  end subroutine dsort

  !> sort idx(1:n) so that key(idx) ascends (heapsort, stable enough for ties
  !! broken by idx)
  subroutine sort_key_index(key, idx, n)
    integer(kind=i8), intent(in) :: key(:)
    integer, intent(inout) :: idx(:)
    integer, intent(in) :: n
    integer :: i, t
    do i = n / 2, 1, -1
       call sift(i, n)
    end do
    do i = n, 2, -1
       t = idx(1); idx(1) = idx(i); idx(i) = t
       call sift(1, i - 1)
    end do
  contains
    logical function gt(a, b)
      integer, intent(in) :: a, b
      gt = key(a) .gt. key(b) .or. (key(a) .eq. key(b) .and. a .gt. b)
    end function gt
    subroutine sift(lo, hi)
      integer, intent(in) :: lo, hi
      integer :: r, c, v
      r = lo; v = idx(r)
      do
         c = 2 * r
         if (c .gt. hi) exit
         if (c .lt. hi) then
            if (gt(idx(c + 1), idx(c))) c = c + 1
         end if
         if (.not. gt(idx(c), v)) exit
         idx(r) = idx(c); r = c
      end do
      idx(r) = v
    end subroutine sift
  end subroutine sort_key_index

  ! ---------------------------------------------------------------------------
  ! the solver type
  ! ---------------------------------------------------------------------------

  subroutine ext_ksp_init(this, n, max_iter, M, rel_tol, abs_tol, monitor)
    class(ext_ksp_t), target, intent(inout) :: this
    integer, intent(in) :: max_iter
    class(pc_t), optional, intent(in), target :: M
    integer, intent(in) :: n
    real(kind=rp), optional, intent(in) :: rel_tol
    real(kind=rp), optional, intent(in) :: abs_tol
    logical, optional, intent(in) :: monitor
    call this%free()
    this%n = n
    if (present(M)) this%M => M
    ! refinement steps: max_iterations - 1 (at least one solve)
    this%refine = max(0, min(max_iter - 1, 3))
    call this%ksp_init(max_iter, rel_tol = rel_tol, abs_tol = abs_tol, monitor = monitor)
  end subroutine ext_ksp_init

  subroutine ext_ksp_free(this)
    class(ext_ksp_t), intent(inout) :: this
    call this%ksp_free()
    if (allocated(this%w)) then
       if (c_associated(this%w_d)) call device_unmap(this%w, this%w_d)
       deallocate(this%w)
    end if
    if (allocated(this%w2)) then
       if (c_associated(this%w2_d)) call device_unmap(this%w2, this%w2_d)
       deallocate(this%w2)
    end if
  end subroutine ext_ksp_free

  function ext_ksp_norm(f, coef, n) result(nrm)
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
  end function ext_ksp_norm

  !> x = M f, then "refine" times: w = f - A x, x += M w; the true residual
  !! after the last step is reported
  function ext_ksp_solve(this, Ax, x, f, n, coef, bc_projector, gs_h, niter) result(ksp_results)
    class(ext_ksp_t), intent(inout) :: this
    class(ax_t), intent(in) :: Ax
    type(field_t), intent(inout) :: x
    integer, intent(in) :: n
    real(kind=rp), dimension(n), intent(in) :: f
    type(coef_t), intent(inout) :: coef
    class(scalar_bc_projector_t), intent(inout) :: bc_projector
    type(gs_t), intent(inout) :: gs_h
    integer, optional, intent(in) :: niter
    type(ksp_monitor_t) :: ksp_results
    type(c_ptr) :: f_d, x_d
    real(kind=rp), allocatable, target :: fc(:)
    integer :: it

    if (.not. associated(this%M)) call neko_error('the "extruded" solver needs the "extruded" preconditioner')
    if (.not. allocated(this%w)) then
       allocate(this%w(n), this%w2(n))
       this%w = 0.0_rp; this%w2 = 0.0_rp
       if (NEKO_BCKND_DEVICE .eq. 1) then
          call device_map(this%w, this%w_d, n)
          call device_map(this%w2, this%w2_d, n)
       end if
    end if
    ksp_results%res_start = ext_ksp_norm(f, coef, n)
    call this%monitor_start('extruded')
    ! the preconditioner's solve takes intent(inout) arguments: a copy of f
    if (NEKO_BCKND_DEVICE .eq. 1) then
       f_d = device_get_ptr(f)
       call device_copy(this%w2_d, f_d, n)
    else
       this%w2 = f
    end if
    call this%M%solve(x%x, this%w2, n)
    do it = 1, this%refine + 1
       ! w = f - A x
       call Ax%compute(this%w, x%x, coef, x%msh, x%Xh)
       call gs_h%op(this%w, n, GS_OP_ADD)
       call bc_projector%apply(this%w, n)
       if (NEKO_BCKND_DEVICE .eq. 1) then
          f_d = device_get_ptr(f)
          call device_sub2(this%w_d, f_d, n)      ! w = A x - f
       else
          call sub2(this%w, f, n)
       end if
       ksp_results%res_final = ext_ksp_norm(this%w, coef, n)
       call this%monitor_iter(it, ksp_results%res_final)
       ksp_results%iter = it
       ! done at the last step, or as soon as the tolerance is met
       if (it .eq. this%refine + 1 .or. ksp_results%res_final .lt. this%abs_tol) exit
       ! x -= M (A x - f)
       call this%M%solve(this%w2, this%w, n)
       if (NEKO_BCKND_DEVICE .eq. 1) then
          x_d = x%x_d
          call device_sub2(x_d, this%w2_d, n)
       else
          call sub2(x%x, this%w2, n)
       end if
    end do
    call this%monitor_stop()
    ksp_results%converged = .true.
  end function ext_ksp_solve

  function ext_ksp_solve_coupled(this, Ax, x, y, z, fx, fy, fz, n, coef, bc_projector, gs_h, niter) &
       result(ksp_results)
    class(ext_ksp_t), intent(inout) :: this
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
    call neko_error('extruded: the solver type is for the pressure only')
  end function ext_ksp_solve_coupled

  subroutine ext_free(this)
    class(ext_pc_t), intent(inout) :: this
    this%ready = .false.
    if (allocated(this%slot)) deallocate(this%slot)
    call this%chol%free()
    call cpu_free(this%cpu)
  end subroutine ext_free

  !> release the CPU path's plane, communicators and arrays (the settings
  !! from the JSON stay)
  subroutine cpu_free(cp)
    type(cpu_t), intent(inout) :: cp
    type(cpu_t) :: fresh
    integer :: ierr
    if (cp%team .ge. 0) then
       call cp%pl%free()
       call MPI_Comm_free(cp%tcomm, ierr)
       call MPI_Comm_free(cp%ccomm, ierr)
    end if
    fresh%on = cp%on; fresh%team_size = cp%team_size
    fresh%ordering = cp%ordering; fresh%g32 = cp%g32
    cp = fresh
  end subroutine cpu_free

  ! ===========================================================================
  ! The scalable CPU path (CPU backend; logbook 2026-11-17): the ranks form G
  ! teams of Pt ranks; team t factors and sweeps the mode groups t, t + G, ...
  ! on a 2D plane distributed over the team (quasi2d's q2d_plane: subtree-to-
  ! subcube, distributed fronts). The plane's dof ownership is the same in
  ! every team; the z-pencils of owner q's columns are split into G chunks,
  ! chunk t on rank (t, q), so the pencil <-> mode exchange runs inside the
  ! column communicator of the ranks (., q). The 2D mesh is built on rank 0
  ! from the bottom layer only; nothing of the size of the plane's matrix is
  ! replicated.
  ! ===========================================================================

  subroutine ext_setup_cpu(this)
    class(ext_pc_t), intent(inout), target :: this
    type(coef_t), pointer :: coef
    character(len=320) :: log_buf
    integer :: lx, N, nelv, gnel, e, i, j, k, a, b, c, p, q, ierr, r, s, nv, ned, nq, nn, nzl, ez
    integer :: ii, jj, l(4), cpt(2, 4), nbot, ng, nb, t, nloc, ncl, nrk, me, tsz, nteam, f, ib
    real(kind=dp), allocatable :: xc(:,:,:), zr(:,:), zlev(:), zloc(:), fb(:,:,:,:), fball(:,:,:,:)
    real(kind=dp), allocatable :: xyg(:,:,:,:), xyb(:,:,:,:), D(:,:), w(:), Kz(:,:), wz(:), vxy(:,:)
    real(kind=dp), allocatable :: xf(:), yf(:), zf(:)
    real(kind=dp) :: span, tol, dxy, dz, zmin, zmax, t0, h, zz, tolz, zr2(2), tf0
    integer(kind=i8) :: hwm0, hck(6)
    integer, allocatable :: eax(:), cnts(:), dsps(:), vid(:), qc(:,:), eid(:,:), node(:), zix(:), fid(:)
    integer, allocatable :: isbot(:), gsz(:), gm(:,:), ia(:), ja(:), gl(:,:), lidx(:), qcnt(:), qdsp(:)
    integer(kind=i8), allocatable :: qkey(:), vkey(:)
    integer, allocatable :: qord(:), vord(:)
    logical, allocatable :: dflag(:), d2(:)
    logical :: periodic
    integer :: nbad, ss, dd, uc, vc, ln
    type(MPI_Comm) :: ncomm

    t0 = MPI_Wtime(); hwm0 = peak_rss_kb(); hck = 0
    coef => this%coef
    associate(cp => this%cpu)
    lx = coef%Xh%lx; N = lx - 1
    nelv = coef%msh%nelv
    gnel = coef%msh%glb_nelv
    this%lx = lx
    this%n = lx**3 * nelv
    nrk = pe_size; me = pe_rank
    this%P = nrk; this%me = me
    allocate(xf(this%n), yf(this%n), zf(this%n))
    xf = real(reshape(coef%dof%x%x, [this%n]), dp)
    yf = real(reshape(coef%dof%y%x, [this%n]), dp)
    zf = real(reshape(coef%dof%z%x, [this%n]), dp)
    allocate(D(lx, lx), w(lx))
    D = real(coef%Xh%dx, dp)
    w = real(coef%Xh%wx, dp)
    call ext_coefficients(this)

    ! --- 1. extrusion axis, corners and z range of every element -----------
    allocate(eax(nelv), xc(2, 4, nelv), zr(2, nelv))
    span = 0.0_dp
    if (nelv .gt. 0) span = max(maxval(xf) - minval(xf), maxval(yf) - minval(yf))
    call MPI_Allreduce(MPI_IN_PLACE, span, 1, MPI_DOUBLE_PRECISION, MPI_MAX, NEKO_COMM, ierr)
    tol = max(1.0e-7_dp * span, 4.0_dp * real(epsilon(1.0_rp), dp) * span)
    cpt(:, 1) = [1, 1]; cpt(:, 2) = [lx, 1]; cpt(:, 3) = [lx, lx]; cpt(:, 4) = [1, lx]
    nbad = 0
    do e = 1, nelv
       eax(e) = 0
       do a = 1, 3
          dxy = 0.0_dp; dz = 0.0_dp
          do k = 1, lx
             do j = 1, lx
                do i = 1, lx - 1
                   p = fpt(a, j, k, i, e); q = fpt(a, j, k, i + 1, e)
                   dxy = max(dxy, abs(xf(p) - xf(q)) + abs(yf(p) - yf(q)))
                   dz = max(dz, abs(zf(p) - zf(q)))
                end do
             end do
          end do
          if (dxy .lt. tol .and. dz .gt. tol) then
             if (eax(e) .ne. 0) nbad = nbad + 1
             eax(e) = a
          end if
       end do
       if (eax(e) .eq. 0) then
          nbad = nbad + 1
          cycle
       end if
       do c = 1, 4
          p = fpt(eax(e), cpt(1, c), cpt(2, c), 1, e)
          xc(1, c, e) = xf(p); xc(2, c, e) = yf(p)
       end do
       zr(1, e) = zf(fpt(eax(e), 1, 1, 1, e))
       zr(2, e) = zf(fpt(eax(e), 1, 1, lx, e))
    end do
    call MPI_Allreduce(MPI_IN_PLACE, nbad, 1, MPI_INTEGER, MPI_SUM, NEKO_COMM, ierr)
    if (nbad .gt. 0) then
       write(log_buf, '(A,I0,A)') 'extruded: ', nbad, ' elements without a unique extrusion axis along z'
       call neko_error(trim(log_buf))
    end if

    ! --- 2. z levels: every rank's distinct levels, all-gathered -----------
    zr2(1) = huge(1.0_dp); zr2(2) = huge(1.0_dp)
    if (nelv .gt. 0) then
       zr2(1) = minval(zr); zr2(2) = -maxval(zr)
    end if
    call MPI_Allreduce(MPI_IN_PLACE, zr2, 2, MPI_DOUBLE_PRECISION, MPI_MIN, NEKO_COMM, ierr)
    zmin = zr2(1); zmax = -zr2(2)
    tolz = max(1.0e-7_dp * (zmax - zmin), 64.0_dp * real(epsilon(1.0_rp), dp) * max(abs(zmin), abs(zmax)))
    allocate(zloc(max(2 * nelv, 1)))
    nloc = 0
    if (nelv .gt. 0) then
       zloc(1:2 * nelv) = reshape(zr, [2 * nelv])
       call sort_unique_tol(zloc, 2 * nelv, tolz, nloc)
    end if
    allocate(cnts(0:nrk - 1), dsps(0:nrk - 1))
    call MPI_Allgather(nloc, 1, MPI_INTEGER, cnts, 1, MPI_INTEGER, NEKO_COMM, ierr)
    dsps(0) = 0
    do r = 1, nrk - 1
       dsps(r) = dsps(r - 1) + cnts(r - 1)
    end do
    allocate(zlev(max(sum(cnts), 1)))
    call MPI_Allgatherv(zloc, nloc, MPI_DOUBLE_PRECISION, zlev, cnts, dsps, MPI_DOUBLE_PRECISION, &
         NEKO_COMM, ierr)
    call sort_unique_tol(zlev, sum(cnts), tolz, nzl)
    ez = nzl - 1
    periodic = z_periodic(coef, zmin, zmax, tolz)
    this%nz = ez * N
    if (.not. periodic) this%nz = this%nz + 1

    ! --- 3. the bottom layer to rank 0: the 2D mesh -------------------------
    allocate(isbot(nelv))
    nbot = 0
    do e = 1, nelv
       isbot(e) = 0
       if (locate(zlev, nzl, min(zr(1, e), zr(2, e))) .eq. 1) then
          nbot = nbot + 1
          isbot(e) = nbot
       end if
    end do
    allocate(fb(2, lx, lx, max(nbot, 1)))
    do e = 1, nelv
       if (isbot(e) .eq. 0) cycle
       do jj = 1, lx
          do ii = 1, lx
             p = fpt(eax(e), ii, jj, 1, e)
             fb(1, ii, jj, isbot(e)) = xf(p); fb(2, ii, jj, isbot(e)) = yf(p)
          end do
       end do
    end do
    call MPI_Gather(nbot, 1, MPI_INTEGER, cnts, 1, MPI_INTEGER, 0, NEKO_COMM, ierr)
    nq = 0
    if (me .eq. 0) then
       dsps(0) = 0
       do r = 1, nrk - 1
          dsps(r) = dsps(r - 1) + cnts(r - 1)
       end do
       nq = sum(cnts)
    end if
    call MPI_Bcast(nq, 1, MPI_INTEGER, 0, NEKO_COMM, ierr)
    if (int(nq, i8) * ez .ne. int(gnel, i8)) then
       write(log_buf, '(A,I0,A,I0,A,I0,A)') 'extruded: ', nq, ' bottom-layer elements x ', ez, &
            ' layers differ from ', gnel, ' elements (not a full extrusion)'
       call neko_error(trim(log_buf))
    end if
    allocate(fball(2, lx, lx, merge(nq, 1, me .eq. 0)))
    call MPI_Gatherv(fb, 2 * lx * lx * nbot, MPI_DOUBLE_PRECISION, fball, 2 * lx * lx * cnts, &
         2 * lx * lx * dsps, MPI_DOUBLE_PRECISION, 0, NEKO_COMM, ierr)
    deallocate(fb)
    if (me .eq. 0) then
       block
         real(kind=dp), allocatable :: xa(:,:)
         integer :: lc(4)
         allocate(xa(2, 4 * nq))
         do q = 1, nq
            do c = 1, 4
               xa(:, 4 * (q - 1) + c) = fball(:, cpt(1, c), cpt(2, c), q)
            end do
         end do
         call merge_points(xa, 4 * nq, tol, vid, nv)
         allocate(vxy(2, nv), qc(4, nq))
         do i = 1, 4 * nq
            vxy(:, vid(i)) = xa(:, i)
         end do
         do q = 1, nq
            qc(:, q) = vid(4 * (q - 1) + 1:4 * q)
         end do
         call quad_edges(qc, nq, eid, ned)
         ! canonical GLL coordinates of every quad
         allocate(xyg(2, lx, lx, nq))
         do q = 1, nq
            lc = qc(:, q)
            call canon_frame(lc, ss, dd)
            do jj = 1, lx
               do ii = 1, lx
                  call to_canon(ii, jj, lc, ss, dd, lx, uc, vc)
                  xyg(:, uc, vc, q) = fball(:, ii, jj, q)
               end do
            end do
         end do
       end block
    end if
    deallocate(fball)
    call MPI_Bcast(nv, 1, MPI_INTEGER, 0, NEKO_COMM, ierr)
    call MPI_Bcast(ned, 1, MPI_INTEGER, 0, NEKO_COMM, ierr)
    if (me .ne. 0) allocate(vxy(2, nv), qc(4, nq), eid(2, ned))
    call MPI_Bcast(vxy, 2 * nv, MPI_DOUBLE_PRECISION, 0, NEKO_COMM, ierr)
    call MPI_Bcast(qc, 4 * nq, MPI_INTEGER, 0, NEKO_COMM, ierr)
    call MPI_Bcast(eid, 2 * ned, MPI_INTEGER, 0, NEKO_COMM, ierr)
    nn = nv + ned * (N - 1) + nq * (N - 1)**2
    if (nv .ge. 2097152) call neko_error('extruded: more than 2^21 vertices in the 2D mesh')
    write(log_buf, '(A,I0,A,I0,A,I0,A,I0,A,L1,A,I0)') 'extruded (cpu): 2D mesh ', nq, ' quads, ', nv, &
         ' vertices, ', nn, ' nodes at N = ', N, '; z periodic ', periodic, ', layers ', ez
    call neko_log%message(log_buf)

    ! --- 4. every local element: its quad and corner vertices ---------------
    ! vertex lookup by cells of size 4 tol; quad lookup by the 3 smallest ids
    allocate(vkey(nv), vord(nv), qkey(nq), qord(nq))
    do i = 1, nv
       vkey(i) = cellkey(vxy(1, i), vxy(2, i))
       vord(i) = i
    end do
    call sort_key_index(vkey, vord, nv)
    do q = 1, nq
       l = qc(:, q)
       call isort4(l)
       qkey(q) = int(l(1), i8) * 4398046511104_i8 + int(l(2), i8) * 2097152_i8 + int(l(3), i8)
       qord(q) = q
    end do
    call sort_key_index(qkey, qord, nq)
    allocate(node(this%n), zix(this%n))
    nbad = 0
    do e = 1, nelv
       do c = 1, 4
          l(c) = find_vertex(xc(1, c, e), xc(2, c, e))
       end do
       if (any(l .eq. 0)) then
          nbad = nbad + 1
          cycle
       end if
       q = find_quad(l)
       if (q .eq. 0) then
          nbad = nbad + 1
          cycle
       end if
       s = locate(zlev, nzl, min(zr(1, e), zr(2, e)))
       do k = 1, lx
          do jj = 1, lx
             do ii = 1, lx
                p = fpt(eax(e), ii, jj, k, e)
                node(p) = node_of(ii, jj, l, q, lx, nv, ned, eid)
                if (zr(1, e) .le. zr(2, e)) then
                   zix(p) = (s - 1) * N + (k - 1)
                else
                   zix(p) = (s - 1) * N + (lx - k)
                end if
                if (periodic .and. zix(p) .eq. ez * N) zix(p) = 0
             end do
          end do
       end do
    end do
    call MPI_Allreduce(MPI_IN_PLACE, nbad, 1, MPI_INTEGER, MPI_SUM, NEKO_COMM, ierr)
    if (nbad .gt. 0) then
       write(log_buf, '(A,I0,A)') 'extruded: ', nbad, ' elements do not match a bottom-layer quad'
       call neko_error(trim(log_buf))
    end if
    deallocate(vkey, vord, qkey, qord, xc)

    ! --- 5. Dirichlet nodes (independent of z), free numbering --------------
    allocate(dflag(this%n), d2(nn))
    dflag = .false.
    do i = 1, this%bclst%size()
       call mark_dirichlet(this%bclst%get(i), dflag, this%n)
    end do
    d2 = .false.
    do p = 1, this%n
       if (dflag(p)) d2(node(p)) = .true.
    end do
    call MPI_Allreduce(MPI_IN_PLACE, d2, nn, MPI_LOGICAL, MPI_LOR, NEKO_COMM, ierr)
    nbad = 0
    do p = 1, this%n
       if (d2(node(p)) .neqv. dflag(p)) nbad = nbad + 1
    end do
    call MPI_Allreduce(MPI_IN_PLACE, nbad, 1, MPI_INTEGER, MPI_SUM, NEKO_COMM, ierr)
    if (nbad .gt. 0) call neko_error('extruded: the Dirichlet set depends on z')
    allocate(fid(nn))
    this%nfree = 0
    do i = 1, nn
       fid(i) = 0
       if (.not. d2(i)) then
          this%nfree = this%nfree + 1
          fid(i) = this%nfree
       end if
    end do
    deallocate(dflag, d2)
    if (this%nfree .eq. nn .and. this%h2 .eq. 0.0_dp) &
         call neko_error('extruded: no Dirichlet node and h2 = 0 (singular): not supported yet')

    ! --- 6. z eigenbasis and the mode groups ---------------------------------
    allocate(Kz(this%nz, this%nz), wz(this%nz))
    Kz = 0.0_dp; wz = 0.0_dp
    do s = 1, ez
       h = zlev(s + 1) - zlev(s)
       do b = 1, lx
          q = mod((s - 1) * N + b - 1, this%nz) + 1
          wz(q) = wz(q) + 0.5_dp * h * w(b)
          do a = 1, lx
             p = mod((s - 1) * N + a - 1, this%nz) + 1
             zz = 0.0_dp
             do c = 1, lx
                zz = zz + D(c, a) * w(c) * D(c, b)
             end do
             Kz(p, q) = Kz(p, q) + 2.0_dp / h * zz
          end do
       end do
    end do
    allocate(this%S(this%nz, this%nz), this%lam(this%nz))
    call gen_eig(Kz, wz, this%nz, this%S, this%lam)
    allocate(gsz(this%nz), gm(2, this%nz))
    ng = 0
    k = 1
    do while (k .le. this%nz)
       ng = ng + 1
       gsz(ng) = 1; gm(:, ng) = [k, 0]
       if (k .lt. this%nz) then
          if (abs(this%lam(k + 1) - this%lam(k)) .le. max(1.0e-9_dp, 100.0_dp * real(epsilon(1.0_rp), dp)) * &
               max(1.0_dp, abs(this%lam(k)))) then
             gsz(ng) = 2; gm(2, ng) = k + 1
          end if
       end if
       k = k + gsz(ng)
    end do

    ! --- 7. teams --------------------------------------------------------------
    call choose_teams(nrk, ng, cp%team_size, tsz, nteam)
    cp%Pt = tsz; cp%G = nteam
    cp%team = -1; cp%tme = mod(me, tsz)
    if (me .lt. nteam * tsz) cp%team = me / tsz
    call MPI_Comm_split(NEKO_COMM, merge(cp%team, MPI_UNDEFINED, cp%team .ge. 0), me, cp%tcomm, ierr)
    call MPI_Comm_split(NEKO_COMM, merge(cp%tme, MPI_UNDEFINED, cp%team .ge. 0), cp%team, cp%ccomm, ierr)
    ! modes per team (groups round-robin), this team's slots
    allocate(cp%nmt(0:nteam - 1))
    cp%nmt = 0
    do i = 1, ng
       cp%nmt(mod(i - 1, nteam)) = cp%nmt(mod(i - 1, nteam)) + gsz(i)
    end do
    cp%nslot = 0; cp%nm = 0
    if (cp%team .ge. 0) then
       cp%nslot = (ng - cp%team + nteam - 1) / nteam
       allocate(cp%slam(cp%nslot), cp%smode(2, cp%nslot))
       cp%smode = 0
       c = 0
       do i = cp%team + 1, ng, nteam
          c = c + 1
          cp%slam(c) = this%lam(gm(1, i))
          do j = 1, gsz(i)
             cp%nm = cp%nm + 1
             cp%smode(j, c) = cp%nm
          end do
       end do
    end if
    ! S's columns in the order of the teams' modes
    allocate(cp%Sp(this%nz, this%nz))
    c = 0
    do t = 0, nteam - 1
       do i = t + 1, ng, nteam
          do j = 1, gsz(i)
             c = c + 1
             cp%Sp(:, c) = this%S(:, gm(j, i))
          end do
       end do
    end do
    write(log_buf, '(A,I0,A,I0,A,I0,A,I0,A,I0,A)') 'extruded (cpu): ', ng, ' mode groups, ', nteam, ' teams of ', &
         tsz, ' ranks (', nrk - nteam * tsz, ' idle), ', this%nfree, ' free 2D nodes'
    call neko_log%message(log_buf)

    ! --- 8. the plane: pattern on rank 0, ordering and mapping in team 0 -----
    hck(1) = peak_rss_kb()
    if (me .eq. 0) then
       call plane_pattern(qc, eid, nq, nv, ned, nn, lx, fid, this%nfree, ia, ja)
       if (cp%ordering .eq. 3) then
          block
            integer, allocatable :: glq(:,:), uperm(:)
            real(kind=dp), allocatable :: cen(:,:)
            allocate(glq(lx * lx, nq), cen(2, nq))
            do q = 1, nq
               call quad_canon_nodes(qc(:, q), q, lx, nv, ned, eid, glq(:, q))
               do a = 1, lx * lx
                  glq(a, q) = fid(glq(a, q))
               end do
               cen(1, q) = sum(xyg(1, :, :, q)) / (lx * lx)
               cen(2, q) = sum(xyg(2, :, :, q)) / (lx * lx)
            end do
            call quad_nd(nq, lx * lx, glq, cen, this%nfree, uperm)
            call move_alloc(uperm, cp%pl%uperm)
          end block
       end if
    else
       allocate(ia(1), ja(1))
    end if
    tf0 = MPI_Wtime()
    cp%pl%ordering = cp%ordering
    cp%pl%g32 = cp%g32
    if (cp%team .ge. 0) then
       call cp%pl%setup(this%nfree, max(cp%nslot, 1), ia, ja, comm = cp%tcomm, ccomm = cp%ccomm, &
            lead = cp%team .eq. 0)
    end if
    deallocate(ia, ja)
    hck(2) = peak_rss_kb()
    write(log_buf, '(A,F8.1,A,ES10.3,A)') 'extruded (cpu): plane ordering and mapping ', MPI_Wtime() - tf0, &
         ' s, nnz(L) ', real(cp%pl%nnz_l, dp), ' (rank 0)'
    call neko_log%message(log_buf)
    ! ownership and local index of every free node, to every rank
    allocate(cp%own(this%nfree), lidx(this%nfree))
    if (me .eq. 0) then
       cp%own = cp%pl%own_old
       ! the local column numbering of every team rank: its columns in order
       block
         integer, allocatable :: rc(:), rd(:), allc(:)
         allocate(rc(0:tsz - 1), rd(0:tsz - 1))
         call MPI_Gather(cp%pl%ncol, 1, MPI_INTEGER, rc, 1, MPI_INTEGER, 0, cp%tcomm, ierr)
         rd(0) = 0
         do q = 1, tsz - 1
            rd(q) = rd(q - 1) + rc(q - 1)
         end do
         allocate(allc(this%nfree))
         call MPI_Gatherv(cp%pl%cold, cp%pl%ncol, MPI_INTEGER, allc, rc, rd, MPI_INTEGER, 0, cp%tcomm, ierr)
         do q = 0, tsz - 1
            do i = 1, rc(q)
               lidx(allc(rd(q) + i)) = i
            end do
         end do
       end block
    else if (cp%team .eq. 0) then
       block
         integer :: dummy(1)
         integer, allocatable :: rc(:), rd(:), allc(:)
         allocate(rc(1), rd(1), allc(1))
         call MPI_Gather(cp%pl%ncol, 1, MPI_INTEGER, rc, 1, MPI_INTEGER, 0, cp%tcomm, ierr)
         call MPI_Gatherv(cp%pl%cold, cp%pl%ncol, MPI_INTEGER, allc, rc, rd, MPI_INTEGER, 0, cp%tcomm, ierr)
       end block
    end if
    call MPI_Bcast(cp%own, this%nfree, MPI_INTEGER, 0, NEKO_COMM, ierr)
    call MPI_Bcast(lidx, this%nfree, MPI_INTEGER, 0, NEKO_COMM, ierr)
    allocate(cp%ncolq(0:tsz - 1))
    cp%ncolq = 0
    do f = 1, this%nfree
       cp%ncolq(cp%own(f)) = cp%ncolq(cp%own(f)) + 1
    end do
    ! this rank's pencil chunk: rows cb(team)+1 .. cb(team+1) of owner tme's columns
    cp%nchunk = 0; cp%cb0 = 0
    if (cp%team .ge. 0) then
       cp%cb0 = chunk_bound(cp%ncolq(cp%tme), cp%team, nteam)
       cp%nchunk = chunk_bound(cp%ncolq(cp%tme), cp%team + 1, nteam) - cp%cb0
    end if

    ! --- 9. contributions: quad blocks to team 0, then down the columns -----
    tf0 = MPI_Wtime()
    if (cp%team .ge. 0) then
       allocate(qcnt(0:tsz - 1), qdsp(0:tsz - 1))
       do q = 0, tsz - 1
          qdsp(q) = int((int(nq, i8) * q) / tsz)
          qcnt(q) = int((int(nq, i8) * (q + 1)) / tsz) - qdsp(q)
       end do
       cp%q0 = qdsp(cp%tme); cp%nqb = qcnt(cp%tme)
       allocate(cp%xyb(2, lx, lx, max(cp%nqb, 1)))
       if (cp%team .eq. 0) then
          if (me .ne. 0) allocate(xyg(1, 1, 1, 1))
          call MPI_Scatterv(xyg, 2 * lx * lx * qcnt, 2 * lx * lx * qdsp, MPI_DOUBLE_PRECISION, cp%xyb, &
               2 * lx * lx * cp%nqb, MPI_DOUBLE_PRECISION, 0, cp%tcomm, ierr)
       end if
       call MPI_Bcast(cp%xyb, 2 * lx * lx * max(cp%nqb, 1), MPI_DOUBLE_PRECISION, 0, cp%ccomm, ierr)
       ! the free node of every point of the block's quads, the contribution
       ! pattern (only the entries in the lower triangle of the eliminated matrix)
       allocate(cp%qn(lx * lx, max(cp%nqb, 1)))
       cp%nc = 0
       do ib = 1, cp%nqb
          call quad_canon_nodes(qc(:, cp%q0 + ib), cp%q0 + ib, lx, nv, ned, eid, cp%qn(:, ib))
          do a = 1, lx * lx
             cp%qn(a, ib) = fid(cp%qn(a, ib))
          end do
          do b = 1, lx * lx
             if (cp%qn(b, ib) .eq. 0) cycle
             do a = 1, lx * lx
                if (cp%qn(a, ib) .eq. 0) cycle
                if (cp%pl%lower(cp%qn(a, ib), cp%qn(b, ib))) cp%nc = cp%nc + 1
             end do
          end do
       end do
       block
         integer, allocatable :: crow(:), ccol(:)
         allocate(crow(max(cp%nc, 1)), ccol(max(cp%nc, 1)))
         c = 0
         do ib = 1, cp%nqb
            do b = 1, lx * lx
               if (cp%qn(b, ib) .eq. 0) cycle
               do a = 1, lx * lx
                  if (cp%qn(a, ib) .eq. 0) cycle
                  if (.not. cp%pl%lower(cp%qn(a, ib), cp%qn(b, ib))) cycle
                  c = c + 1
                  crow(c) = cp%qn(a, ib); ccol(c) = cp%qn(b, ib)
               end do
            end do
         end do
         call cp%pl%contrib_setup(cp%nc, crow, ccol, 0)
       end block
       hck(3) = peak_rss_kb()
       ! numeric factorization of every slot
       block
         real(kind=dp), allocatable :: cval(:), Ke(:,:), Bd(:)
         allocate(cval(max(cp%nc, 1)), Ke(lx * lx, lx * lx), Bd(lx * lx))
         do s = 1, cp%nslot
            c = 0
            do ib = 1, cp%nqb
               call quad_matrices(cp%xyb(:, :, :, ib), D, w, lx, Ke, Bd)
               do b = 1, lx * lx
                  if (cp%qn(b, ib) .eq. 0) cycle
                  do a = 1, lx * lx
                     if (cp%qn(a, ib) .eq. 0) cycle
                     if (.not. cp%pl%lower(cp%qn(a, ib), cp%qn(b, ib))) cycle
                     c = c + 1
                     cval(c) = this%h1 * Ke(a, b)
                     if (a .eq. b) cval(c) = cval(c) + (this%h1 * cp%slam(s) + this%h2) * Bd(a)
                  end do
               end do
            end do
            call cp%pl%factor(s, cp%nc, cval, .false.)
            if (s .eq. 1) hck(4) = peak_rss_kb()
         end do
       end block
    end if
    call MPI_Barrier(NEKO_COMM, ierr)
    if (me .eq. 0) then
       block
         integer(kind=i8) :: gd, gl8
         integer :: md, kd, nd8, ii8
         gd = 0; gl8 = 0; md = 0; kd = 0; nd8 = 0
         do ii8 = 1, cp%pl%nsup
            if (cp%pl%sgs(ii8) .gt. 1) then
               gd = gd + int(cp%pl%nown(ii8), i8) * cp%pl%sk(ii8)
               md = max(md, cp%pl%sm(ii8)); kd = max(kd, cp%pl%sk(ii8)); nd8 = nd8 + 1
            else
               gl8 = gl8 + int(cp%pl%sm(ii8), i8) * cp%pl%sk(ii8)
            end if
         end do
         write(log_buf, '(A,ES10.3,A,ES10.3,A,I0,A,I0,A,I0)') 'extruded (cpu): rank 0 G entries local ', &
              real(gl8, dp), ', distributed ', real(gd, dp), ' in ', nd8, ' fronts; largest front m ', md, ' k ', kd
         call neko_log%message(log_buf)
       end block
    end if
    write(log_buf, '(A,F8.1,A,I0,A,ES10.3,A,ES10.3,A)') 'extruded (cpu): factors ', MPI_Wtime() - tf0, &
         ' s; G entries per rank (team 0) max ', cp%pl%ld_max, ' mean ', real(cp%pl%ld_mean, dp), &
         ', max ', real(cp%pl%nd_max, dp), ' distributed fronts'
    call neko_log%message(log_buf)
    if (cp%g32) call neko_log%message('extruded (cpu): factors stored in fp32')

    hck(5) = peak_rss_kb()
    ! --- 10. exchanges -----------------------------------------------------------
    call layout_exchange_cpu(this, node, zix, fid, lidx)
    deallocate(lidx)
    block
      integer :: nbx(2), nbs(2)
      nbx = [size(cp%hs_nb), size(cp%hr_nb)]; nbs = nbx
      call MPI_Allreduce(MPI_IN_PLACE, nbx, 2, MPI_INTEGER, MPI_MAX, NEKO_COMM, ierr)
      call MPI_Allreduce(MPI_IN_PLACE, nbs, 2, MPI_INTEGER, MPI_SUM, NEKO_COMM, ierr)
      write(log_buf, '(A,I0,A,I0,A,F7.1,A)') 'extruded (cpu): element <-> pencil exchange partners per rank: max ', &
           nbx(1), ' send, ', nbx(2), ' receive; mean ', real(nbs(1), dp) / nrk, ' (point to point)'
      call neko_log%message(log_buf)
    end block
    allocate(cp%ms_cnt(0:nteam - 1), cp%ms_dsp(0:nteam - 1), cp%mr_cnt(0:nteam - 1), cp%mr_dsp(0:nteam - 1))
    cp%ms_cnt = 0; cp%ms_dsp = 0; cp%mr_cnt = 0; cp%mr_dsp = 0
    if (cp%team .ge. 0) then
       c = 0
       do t = 0, nteam - 1
          cp%ms_cnt(t) = cp%nmt(t) * cp%nchunk
          cp%ms_dsp(t) = c
          c = c + cp%ms_cnt(t)
       end do
       c = 0
       do t = 0, nteam - 1
          cp%mr_cnt(t) = cp%nm * (chunk_bound(cp%ncolq(cp%tme), t + 1, nteam) - chunk_bound(cp%ncolq(cp%tme), t, nteam))
          cp%mr_dsp(t) = c
          c = c + cp%mr_cnt(t)
       end do
       allocate(cp%mp(max(c, 1)))
       allocate(cp%Ysw(max(cp%pl%ncol + cp%pl%next, 1), 2, max(cp%nslot, 1)))
    end if
    allocate(cp%X(max(cp%nchunk, 1), this%nz), cp%Y(max(cp%nchunk, 1), this%nz))
    allocate(this%hr(this%n), this%hz(this%n))
    this%t_setup = MPI_Wtime() - t0
    write(log_buf, '(A,F8.1,A)') 'extruded (cpu): setup ', this%t_setup, ' s'
    call neko_log%message(log_buf)
    block
      integer(kind=i8) :: hwm(4), hck0(6)
      ! rank 0; the other ranks: max, sum, sum before this setup
      hwm(1) = peak_rss_kb(); hwm(2) = hwm(1); hwm(3) = hwm(1); hwm(4) = hwm0
      if (me .eq. 0) hwm(2:4) = 0
      call MPI_Allreduce(MPI_IN_PLACE, hwm(2), 1, MPI_INTEGER8, MPI_MAX, NEKO_COMM, ierr)
      call MPI_Allreduce(MPI_IN_PLACE, hwm(3:4), 2, MPI_INTEGER8, MPI_SUM, NEKO_COMM, ierr)
      do i = 2, 5
         if (hck(i) .eq. 0) hck(i) = hck(i - 1)
      end do
      hck(6) = hwm(1)
      hck0 = hck
      if (me .eq. 0) hck = 0
      call MPI_Allreduce(MPI_IN_PLACE, hck, 6, MPI_INTEGER8, MPI_SUM, NEKO_COMM, ierr)
      ! (the log only where rank 0 could read its /proc; the collectives above
      ! are on every rank regardless)
      if (hwm(1) .gt. 0) then
         write(log_buf, '(A,F7.2,A,F7.2,A,F7.2,A,F7.2,A,F7.2,A)') 'extruded (cpu): peak memory (VmHWM) rank 0 ', &
              real(hwm0, dp) / 1048576.0_dp, ' -> ', real(hwm(1), dp) / 1048576.0_dp, &
              ' GB; other ranks mean ', real(hwm(4), dp) / 1048576.0_dp / max(nrk - 1, 1), ' -> ', &
              real(hwm(3), dp) / 1048576.0_dp / max(nrk - 1, 1), ', max ', real(hwm(2), dp) / 1048576.0_dp, &
              ' GB (before -> after this setup)'
         call neko_log%message(log_buf)
         write(log_buf, '(A,6F7.2,A)') 'extruded (cpu): peak memory of rank 0 after: teams, plane setup, '// &
              'contributions, factor 1, factors, exchanges ', real(hck0, dp) / 1048576.0_dp, ' GB'
         call neko_log%message(log_buf)
         write(log_buf, '(A,6F7.2,A)') 'extruded (cpu): peak memory, mean of the other ranks:                    ', &
              real(hck, dp) / 1048576.0_dp / max(nrk - 1, 1), ' GB'
         call neko_log%message(log_buf)
      end if
    end block
    this%ready = .true.
    end associate

  contains

    !> local point of face (u, v) and extrusion index tt of element el
    integer function fpt(ax, u, v, tt, el)
      integer, intent(in) :: ax, u, v, tt, el
      integer :: idx(3)
      select case (ax)
      case (1)
         idx = [tt, u, v]
      case (2)
         idx = [u, tt, v]
      case default
         idx = [u, v, tt]
      end select
      fpt = idx(1) + lx * ((idx(2) - 1) + lx * ((idx(3) - 1) + lx * (el - 1)))
    end function fpt

    integer(kind=i8) function cellkey(xx, yy)
      real(kind=dp), intent(in) :: xx, yy
      cellkey = int(floor(xx / (4.0_dp * tol)), i8) * 4294967296_i8 + int(floor(yy / (4.0_dp * tol)), i8)
    end function cellkey

    !> the vertex within tol of (xx, yy) (0: none)
    integer function find_vertex(xx, yy)
      real(kind=dp), intent(in) :: xx, yy
      integer :: dxc, dyc, lo, hi, mid, v
      integer(kind=i8) :: kk, cx, cy
      find_vertex = 0
      cx = int(floor(xx / (4.0_dp * tol)), i8); cy = int(floor(yy / (4.0_dp * tol)), i8)
      do dxc = -1, 1
         do dyc = -1, 1
            kk = (cx + dxc) * 4294967296_i8 + (cy + dyc)
            lo = 1; hi = nv
            do while (lo .lt. hi)
               mid = (lo + hi) / 2
               if (vkey(vord(mid)) .lt. kk) then
                  lo = mid + 1
               else
                  hi = mid
               end if
            end do
            mid = lo
            do while (mid .le. nv)
               v = vord(mid)
               if (vkey(v) .ne. kk) exit
               if (abs(vxy(1, v) - xx) .le. tol .and. abs(vxy(2, v) - yy) .le. tol) then
                  find_vertex = v
                  return
               end if
               mid = mid + 1
            end do
         end do
      end do
    end function find_vertex

    integer function find_quad(lv)
      integer, intent(in) :: lv(4)
      integer :: ls(4), lo, hi, mid
      integer(kind=i8) :: kk
      ls = lv
      call isort4(ls)
      kk = int(ls(1), i8) * 4398046511104_i8 + int(ls(2), i8) * 2097152_i8 + int(ls(3), i8)
      find_quad = 0
      lo = 1; hi = nq
      do while (lo .le. hi)
         mid = (lo + hi) / 2
         if (qkey(qord(mid)) .lt. kk) then
            lo = mid + 1
         else if (qkey(qord(mid)) .gt. kk) then
            hi = mid - 1
         else
            find_quad = qord(mid)
            return
         end if
      end do
    end function find_quad

  end subroutine ext_setup_cpu

  !> team size Pt and number of teams G for P ranks and ng mode groups: the
  !! smallest ceil(ng / G) / Pt (1 + 0.15 log2 Pt), or the size asked for
  subroutine choose_teams(P, ng, want, Pt, G)
    integer, intent(in) :: P, ng, want
    integer, intent(out) :: Pt, G
    integer :: t, gg
    real(kind=dp) :: c, best
    if (want .gt. 0) then
       Pt = min(want, P)
       G = max(1, min(P / Pt, ng))
       return
    end if
    best = huge(1.0_dp)
    Pt = 1; G = min(P, ng)
    do t = 1, P
       gg = min(P / t, ng)
       if (gg .lt. 1) exit
       c = real((ng + gg - 1) / gg, dp) / t * (1.0_dp + 0.15_dp * log(real(t, dp)) / log(2.0_dp))
       if (c .lt. best * (1.0_dp - 1.0e-12_dp)) then
          best = c; Pt = t; G = gg
       end if
    end do
  end subroutine choose_teams

  !> first column (0-based) of chunk t of nc columns split into G chunks
  pure integer function chunk_bound(nc, t, G)
    integer, intent(in) :: nc, t, G
    chunk_bound = int((int(nc, i8) * t) / G)
  end function chunk_bound

  !> chunk containing local column l (1-based) of nc columns in G chunks
  pure integer function chunk_of(l, nc, G)
    integer, intent(in) :: l, nc, G
    integer :: t
    t = int((int(l - 1, i8) * G) / max(nc, 1))
    do while (t .lt. G - 1 .and. l .gt. chunk_bound(nc, t + 1, G))
       t = t + 1
    end do
    do while (t .gt. 0 .and. l .le. chunk_bound(nc, t, G))
       t = t - 1
    end do
    chunk_of = t
  end function chunk_of

  !> element layout <-> pencils (CPU path): every rank sends each (free node,
  !! z) it holds once to the rank holding its pencil chunk
  subroutine layout_exchange_cpu(this, node, zix, fid, lidx)
    class(ext_pc_t), intent(inout), target :: this
    integer, intent(in) :: node(:), zix(:), fid(:), lidx(:)
    integer(kind=i8), allocatable :: key(:), ukey(:), rkey(:)
    integer, allocatable :: idx(:), owner(:), sc(:), sd(:), rc(:), rd(:), fill(:), neworder(:), gs2(:)
    integer(kind=i8), allocatable :: uk2(:)
    integer :: p, n, nu, i, r, ierr, f, np, q, t, l
    integer(kind=i8) :: nf8
    associate(cp => this%cpu)
    n = this%n; np = pe_size
    nf8 = int(this%nfree, i8)
    allocate(key(max(n, 1)), idx(max(n, 1)))
    do p = 1, n
       f = fid(node(p))
       if (f .eq. 0) then
          key(p) = huge(1_i8)
       else
          key(p) = int(zix(p), i8) * nf8 + (f - 1)
       end if
       idx(p) = p
    end do
    call sort_key_index(key, idx, n)
    allocate(cp%sidx(max(n, 1)), ukey(max(n, 1)), cp%gsend(max(n, 1)))
    cp%sidx = 0
    nu = 0
    do i = 1, n
       p = idx(i)
       if (key(p) .eq. huge(1_i8)) cycle
       if (nu .eq. 0) then
          nu = 1; ukey(1) = key(p); cp%gsend(1) = p
       else if (key(p) .ne. ukey(nu)) then
          nu = nu + 1; ukey(nu) = key(p); cp%gsend(nu) = p
       end if
       cp%sidx(p) = nu
    end do
    cp%nheld = nu
    allocate(owner(max(nu, 1)), sc(0:np - 1), sd(0:np - 1), rc(0:np - 1), rd(0:np - 1), fill(0:np - 1))
    sc = 0
    do i = 1, nu
       f = int(mod(ukey(i), nf8)) + 1
       q = cp%own(f); l = lidx(f)
       t = chunk_of(l, cp%ncolq(q), cp%G)
       owner(i) = t * cp%Pt + q
       ! the key sent: position in the destination's pencil chunk (row, z)
       ukey(i) = int(l - chunk_bound(cp%ncolq(q), t, cp%G), i8) + &
            int(chunk_bound(cp%ncolq(q), t + 1, cp%G) - chunk_bound(cp%ncolq(q), t, cp%G), i8) * (ukey(i) / nf8)
       sc(owner(i)) = sc(owner(i)) + 1
    end do
    sd(0) = 0
    do r = 1, np - 1
       sd(r) = sd(r - 1) + sc(r - 1)
    end do
    allocate(neworder(max(nu, 1)), gs2(max(nu, 1)), uk2(max(nu, 1)))
    fill = 0
    do i = 1, nu
       neworder(i) = sd(owner(i)) + fill(owner(i)) + 1
       fill(owner(i)) = fill(owner(i)) + 1
    end do
    do i = 1, nu
       uk2(neworder(i)) = ukey(i)
       gs2(neworder(i)) = cp%gsend(i)
    end do
    ukey(1:nu) = uk2(1:nu)
    cp%gsend(1:nu) = gs2(1:nu)
    do p = 1, n
       if (cp%sidx(p) .gt. 0) cp%sidx(p) = neworder(cp%sidx(p))
    end do
    call MPI_Alltoall(sc, 1, MPI_INTEGER, rc, 1, MPI_INTEGER, NEKO_COMM, ierr)
    rd(0) = 0
    do r = 1, np - 1
       rd(r) = rd(r - 1) + rc(r - 1)
    end do
    cp%nrecv = rd(np - 1) + rc(np - 1)
    allocate(rkey(max(cp%nrecv, 1)))
    call MPI_Alltoallv(ukey, sc, sd, MPI_INTEGER8, rkey, rc, rd, MPI_INTEGER8, NEKO_COMM, ierr)
    allocate(cp%rpos(max(cp%nrecv, 1)))
    do i = 1, cp%nrecv
       cp%rpos(i) = int(rkey(i))
    end do
    cp%hs_nb = pack([(r, r = 0, np - 1)], sc .gt. 0)
    cp%hr_nb = pack([(r, r = 0, np - 1)], rc .gt. 0)
    allocate(cp%req(max(size(cp%hs_nb) + size(cp%hr_nb), 1)))
    call move_alloc(sc, cp%hs_cnt); call move_alloc(sd, cp%hs_dsp)
    call move_alloc(rc, cp%hr_cnt); call move_alloc(rd, cp%hr_dsp)
    allocate(cp%sb(max(cp%nheld, 1)), cp%rb(max(cp%nrecv, 1)))
    end associate
  end subroutine layout_exchange_cpu

  !> peak resident memory of this process in kB (Linux /proc; 0 if unknown)
  function peak_rss_kb() result(kb)
    integer(kind=i8) :: kb
    character(len=256) :: line
    integer :: u, ios
    kb = 0
    open(newunit = u, file = '/proc/self/status', action = 'read', status = 'old', iostat = ios)
    if (ios .ne. 0) return
    do
       read(u, '(A)', iostat = ios) line
       if (ios .ne. 0) exit
       if (line(1:6) .eq. 'VmHWM:') then
          read(line(7:), *, iostat = ios) kb
          exit
       end if
    end do
    close(u)
  end function peak_rss_kb

  !> the element <-> pencil exchange: point to point with the ranks of
  !! nonzero counts only (an all-to-all over all ranks costs O(P) per rank)
  subroutine p2p_exchange(req, sbuf, scnt, sdsp, snb, rbuf, rcnt, rdsp, rnb)
    type(MPI_Request), intent(inout) :: req(:)
    real(kind=dp), intent(in), asynchronous :: sbuf(*)
    real(kind=dp), intent(inout), asynchronous :: rbuf(*)
    integer, intent(in) :: scnt(0:), sdsp(0:), snb(:), rcnt(0:), rdsp(0:), rnb(:)
    integer :: i, r, nq, ierr
    nq = 0
    do i = 1, size(rnb)
       r = rnb(i); nq = nq + 1
       call MPI_Irecv(rbuf(rdsp(r) + 1), rcnt(r), MPI_DOUBLE_PRECISION, r, 4711, NEKO_COMM, req(nq), ierr)
    end do
    do i = 1, size(snb)
       r = snb(i); nq = nq + 1
       call MPI_Isend(sbuf(sdsp(r) + 1), scnt(r), MPI_DOUBLE_PRECISION, r, 4711, NEKO_COMM, req(nq), ierr)
    end do
    call MPI_Waitall(nq, req, MPI_STATUSES_IGNORE, ierr)
  end subroutine p2p_exchange

  !> z = H^{-1} r on the CPU path
  subroutine cpu_apply(this, z, r)
    class(ext_pc_t), intent(inout), target :: this
    real(kind=rp), intent(out) :: z(:)
    real(kind=rp), intent(in) :: r(:)
    integer :: i, ierr, nz, s, c, m, t, j, ld, nck, cb
    integer, allocatable :: modes(:)
    real(kind=dp) :: t0, t1
    associate(cp => this%cpu)
    nz = this%nz
    t0 = MPI_Wtime()
    do i = 1, cp%nheld
       cp%sb(i) = real(r(cp%gsend(i)), dp)
    end do
    call p2p_exchange(cp%req, cp%sb, cp%hs_cnt, cp%hs_dsp, cp%hs_nb, cp%rb, cp%hr_cnt, cp%hr_dsp, cp%hr_nb)
    cp%X = 0.0_dp
    do i = 1, cp%nrecv
       cp%X(mod(cp%rpos(i) - 1, max(cp%nchunk, 1)) + 1, (cp%rpos(i) - 1) / max(cp%nchunk, 1) + 1) = cp%rb(i)
    end do
    t1 = MPI_Wtime(); this%t_phase(1) = this%t_phase(1) + t1 - t0; t0 = t1
    if (cp%team .ge. 0) then
       if (cp%nchunk .gt. 0) call dgemm('N', 'N', cp%nchunk, nz, nz, 1.0_dp, cp%X, cp%nchunk, cp%Sp, nz, &
            0.0_dp, cp%Y, cp%nchunk)
       call MPI_Alltoallv(cp%Y, cp%ms_cnt, cp%ms_dsp, MPI_DOUBLE_PRECISION, cp%mp, cp%mr_cnt, cp%mr_dsp, &
            MPI_DOUBLE_PRECISION, cp%ccomm, ierr)
       t1 = MPI_Wtime(); this%t_phase(2) = this%t_phase(2) + t1 - t0; t0 = t1
       ld = size(cp%Ysw, 1)
       cp%Ysw = 0.0_dp
       do t = 0, cp%G - 1
          cb = chunk_bound(cp%ncolq(cp%tme), t, cp%G)
          nck = chunk_bound(cp%ncolq(cp%tme), t + 1, cp%G) - cb
          do s = 1, cp%nslot
             do c = 1, 2
                m = cp%smode(c, s)
                if (m .eq. 0) cycle
                do j = 1, nck
                   cp%Ysw(cb + j, c, s) = cp%mp(cp%mr_dsp(t) + (m - 1) * nck + j)
                end do
             end do
          end do
       end do
       allocate(modes(max(cp%nslot, 1)))
       do s = 1, cp%nslot
          modes(s) = s
       end do
       call cp%pl%sweep(cp%nslot, modes, 2, ld, cp%Ysw)
       t1 = MPI_Wtime(); this%t_phase(4) = this%t_phase(4) + t1 - t0; t0 = t1
       do t = 0, cp%G - 1
          cb = chunk_bound(cp%ncolq(cp%tme), t, cp%G)
          nck = chunk_bound(cp%ncolq(cp%tme), t + 1, cp%G) - cb
          do s = 1, cp%nslot
             do c = 1, 2
                m = cp%smode(c, s)
                if (m .eq. 0) cycle
                do j = 1, nck
                   cp%mp(cp%mr_dsp(t) + (m - 1) * nck + j) = cp%Ysw(cb + j, c, s)
                end do
             end do
          end do
       end do
       call MPI_Alltoallv(cp%mp, cp%mr_cnt, cp%mr_dsp, MPI_DOUBLE_PRECISION, cp%Y, cp%ms_cnt, cp%ms_dsp, &
            MPI_DOUBLE_PRECISION, cp%ccomm, ierr)
       if (cp%nchunk .gt. 0) call dgemm('N', 'T', cp%nchunk, nz, nz, 1.0_dp, cp%Y, cp%nchunk, cp%Sp, nz, &
            0.0_dp, cp%X, cp%nchunk)
    end if
    do i = 1, cp%nrecv
       cp%rb(i) = cp%X(mod(cp%rpos(i) - 1, max(cp%nchunk, 1)) + 1, (cp%rpos(i) - 1) / max(cp%nchunk, 1) + 1)
    end do
    call p2p_exchange(cp%req, cp%rb, cp%hr_cnt, cp%hr_dsp, cp%hr_nb, cp%sb, cp%hs_cnt, cp%hs_dsp, cp%hs_nb)
    do i = 1, size(z)
       if (cp%sidx(i) .gt. 0) then
          z(i) = real(cp%sb(cp%sidx(i)), rp)
       else
          z(i) = 0.0_rp
       end if
    end do
    t1 = MPI_Wtime(); this%t_phase(5) = this%t_phase(5) + t1 - t0
    end associate
  end subroutine cpu_apply

  ! --- module-level helpers of the 2D numbering (shared with the CPU path) ---

  !> canonical frame of a quad with corners lc: start at the smallest id,
  !! towards its smaller neighbour
  subroutine canon_frame(lc, ssc, dd)
    integer, intent(in) :: lc(4)
    integer, intent(out) :: ssc, dd
    ssc = minloc(lc, 1)
    if (lc(mod(ssc, 4) + 1) .lt. lc(mod(ssc + 2, 4) + 1)) then
       dd = 1
    else
       dd = -1
    end if
  end subroutine canon_frame

  subroutine to_canon(u, v, lc, ssc, dd, lx, uc, vc)
    integer, intent(in) :: u, v, lc(4), ssc, dd, lx
    integer, intent(out) :: uc, vc
    integer :: c0(2), c1(2), c2(2), du(2), dv(2), cc(2, 4)
    cc(:, 1) = [1, 1]; cc(:, 2) = [lx, 1]; cc(:, 3) = [lx, lx]; cc(:, 4) = [1, lx]
    c0 = cc(:, ssc)
    c1 = cc(:, modulo(ssc - 1 + dd, 4) + 1)
    c2 = cc(:, modulo(ssc - 1 - dd, 4) + 1)
    du = (c1 - c0) / (lx - 1)
    dv = (c2 - c0) / (lx - 1)
    uc = 1 + (u - c0(1)) * du(1) + (v - c0(2)) * du(2)
    vc = 1 + (u - c0(1)) * dv(1) + (v - c0(2)) * dv(2)
  end subroutine to_canon

  integer function edge_find(eid, ned, va, vb)
    integer, intent(in) :: eid(:,:), ned, va, vb
    integer :: lo, hi, mid
    lo = 1; hi = ned
    edge_find = 0
    do while (lo .le. hi)
       mid = (lo + hi) / 2
       if (eid(1, mid) .lt. va .or. (eid(1, mid) .eq. va .and. eid(2, mid) .lt. vb)) then
          lo = mid + 1
       else if (eid(1, mid) .eq. va .and. eid(2, mid) .eq. vb) then
          edge_find = mid
          return
       else
          hi = mid - 1
       end if
    end do
    call neko_error('extruded: edge not found')
  end function edge_find

  !> 2D node of face point (u, v) of an element with corner vertices lc (in
  !! its face order) belonging to quad qq
  integer function node_of(u, v, lc, qq, lx, nv, ned, eid)
    integer, intent(in) :: u, v, lc(4), qq, lx, nv, ned, eid(:,:)
    integer :: N, ec, tpos, ssc, dd, uc, vc, va, vb
    N = lx - 1
    if ((u .eq. 1 .or. u .eq. lx) .and. (v .eq. 1 .or. v .eq. lx)) then
       if (u .eq. 1 .and. v .eq. 1) node_of = lc(1)
       if (u .eq. lx .and. v .eq. 1) node_of = lc(2)
       if (u .eq. lx .and. v .eq. lx) node_of = lc(3)
       if (u .eq. 1 .and. v .eq. lx) node_of = lc(4)
       return
    end if
    if (v .eq. 1 .or. v .eq. lx .or. u .eq. 1 .or. u .eq. lx) then
       if (v .eq. 1) then
          va = lc(1); vb = lc(2); tpos = u - 1
       else if (u .eq. lx) then
          va = lc(2); vb = lc(3); tpos = v - 1
       else if (v .eq. lx) then
          va = lc(4); vb = lc(3); tpos = u - 1
       else
          va = lc(1); vb = lc(4); tpos = v - 1
       end if
       ec = edge_find(eid, ned, min(va, vb), max(va, vb))
       if (va .gt. vb) tpos = N - tpos
       node_of = nv + (ec - 1) * (N - 1) + tpos
       return
    end if
    call canon_frame(lc, ssc, dd)
    call to_canon(u, v, lc, ssc, dd, lx, uc, vc)
    node_of = nv + ned * (N - 1) + (qq - 1) * (N - 1)**2 + (uc - 1) + (vc - 2) * (N - 1)
  end function node_of

  !> the 2D nodes of quad qq at its canonical (i, j), i fastest
  subroutine quad_canon_nodes(qcq, qq, lx, nv, ned, eid, lst)
    integer, intent(in) :: qcq(4), qq, lx, nv, ned, eid(:,:)
    integer, intent(out) :: lst(:)
    integer :: lc(4), c, ii, jj, ssc, dd
    call canon_frame(qcq, ssc, dd)
    do c = 1, 4
       lc(c) = qcq(modulo(ssc - 1 + dd * (c - 1), 4) + 1)
    end do
    ! in the canonical frame the corner order is lc itself
    do jj = 1, lx
       do ii = 1, lx
          lst(ii + lx * (jj - 1)) = node_of(ii, jj, lc, qq, lx, nv, ned, eid)
       end do
    end do
  end subroutine quad_canon_nodes

  !> 2D stiffness (full) and lumped mass of a quad from its canonical GLL coordinates
  subroutine quad_matrices(xy, D, w, lx, Ke, Bd)
    integer, intent(in) :: lx
    real(kind=dp), intent(in) :: xy(2, lx, lx), D(lx, lx), w(lx)
    real(kind=dp), intent(out) :: Ke(lx * lx, lx * lx), Bd(lx * lx)
    real(kind=dp) :: xr, xs, yr, ys, jac, g11(lx, lx), g12(lx, lx), g22(lx, lx)
    real(kind=dp) :: ur(lx, lx), us(lx, lx), fr(lx, lx), fs(lx, lx)
    integer :: i, j, b, i2, j2
    do j = 1, lx
       do i = 1, lx
          xr = dot_product(D(i, :), xy(1, :, j))
          yr = dot_product(D(i, :), xy(2, :, j))
          xs = dot_product(D(j, :), xy(1, i, :))
          ys = dot_product(D(j, :), xy(2, i, :))
          jac = abs(xr * ys - xs * yr)
          g11(i, j) = w(i) * w(j) * (xs**2 + ys**2) / jac
          g12(i, j) = -w(i) * w(j) * (xr * xs + yr * ys) / jac
          g22(i, j) = w(i) * w(j) * (xr**2 + yr**2) / jac
          Bd(i + lx * (j - 1)) = w(i) * w(j) * jac
       end do
    end do
    do b = 1, lx * lx
       ur = 0.0_dp; us = 0.0_dp
       i = mod(b - 1, lx) + 1; j = (b - 1) / lx + 1
       ur(:, j) = D(:, i)
       us(i, :) = D(:, j)
       fr = g11 * ur + g12 * us
       fs = g12 * ur + g22 * us
       do j2 = 1, lx
          do i2 = 1, lx
             Ke(i2 + lx * (j2 - 1), b) = dot_product(D(:, i2), fr(:, j2)) + dot_product(D(:, j2), fs(i2, :))
          end do
       end do
    end do
  end subroutine quad_matrices


  !> Nested dissection of the plane by its quads (rank 0): recursive
  !! bisection of the quad graph (quads sharing a free node) by breadth-first
  !! level sets from a pseudo-peripheral quad and from the far end of its
  !! search, cut at the level boundary with the smallest separator relative
  !! to the balance (window_cut); the separator of a split is the set of free nodes shared by
  !! quads of both halves (one node thick, unlike level sets of the node
  !! graph, which are an element thick), numbered after both halves; a single
  !! quad numbers its remaining nodes. perm(new) = free node. (cen: unused,
  !! kept for a geometric variant)
  subroutine quad_nd(nq, nl, gl, cen, nf, perm)
    integer, intent(in) :: nq, nl, nf
    integer, intent(in) :: gl(nl, nq)
    real(kind=dp), intent(in) :: cen(2, nq)
    integer, allocatable, intent(out) :: perm(:)
    integer, allocatable :: qlist(:), lab(:), np(:), nql(:), cntf(:), lvl(:), vis(:), qmark(:)
    integer, allocatable :: nst(:), lmn(:), lmx(:)
    logical, allocatable :: done(:)
    integer :: nout, nlab, q, a, f, i, stamp, nstamp
    !> the balance window of a split: 30-70 % (foil n5: nnz(L) 3.60e8; 3.67e8
    !! with 40-60 %, 3.94e8 for the plain cut at half)
    real(kind=dp), parameter :: wfrac = 0.3_dp
    allocate(perm(nf), qlist(nq), lab(nq), np(nf + 1), done(nf), cntf(nf), lvl(nq), vis(nq), qmark(nq))
    allocate(nst(nf), lmn(nf), lmx(nf))
    nst = 0; nstamp = 0
    np = 0
    do q = 1, nq
       do a = 1, nl
          f = gl(a, q)
          if (f .gt. 0) np(f + 1) = np(f + 1) + 1
       end do
    end do
    np(1) = 1
    do f = 1, nf
       np(f + 1) = np(f + 1) + np(f)
    end do
    allocate(nql(np(nf + 1) - 1))
    cntf = 0
    do q = 1, nq
       do a = 1, nl
          f = gl(a, q)
          if (f .le. 0) cycle
          nql(np(f) + cntf(f)) = q
          cntf(f) = cntf(f) + 1
       end do
    end do
    do q = 1, nq
       qlist(q) = q
    end do
    lab = 0; done = .false.; nout = 0; nlab = 0; qmark = 0; stamp = 0
    call rec(1, nq, 0)
    if (nout .ne. nf) call neko_error('extruded: quad nested dissection lost nodes')
  contains
    !> breadth-first search from quad q0 over the quads with label lb;
    !! visit order in vis(1:nv), levels in lvl
    subroutine bfs(q0, lb, nvis)
      integer, intent(in) :: q0, lb
      integer, intent(out) :: nvis
      integer :: head, qq, aa, ff, j, q2
      stamp = stamp + 1
      nvis = 1; vis(1) = q0; lvl(q0) = 0; qmark(q0) = stamp
      head = 1
      do while (head .le. nvis)
         qq = vis(head); head = head + 1
         do aa = 1, nl
            ff = gl(aa, qq)
            if (ff .le. 0) cycle
            if (done(ff)) cycle
            do j = np(ff), np(ff + 1) - 1
               q2 = nql(j)
               if (lab(q2) .ne. lb .or. qmark(q2) .eq. stamp) cycle
               qmark(q2) = stamp
               lvl(q2) = lvl(qq) + 1
               nvis = nvis + 1; vis(nvis) = q2
            end do
         end do
      end do
    end subroutine bfs

    recursive subroutine rec(lo, hi, lb)
      integer, intent(in) :: lo, hi, lb
      integer :: mid, l1, l2, ii, aa, ff, j, ns, nvis, cut, half, k
      integer :: s1, s2, c1, c2, ns1, ns2, wcut
      logical :: h1, h2
      integer, allocatable :: sep(:), tmp(:)
      if (hi .eq. lo) then
         do aa = 1, nl
            ff = gl(aa, qlist(lo))
            if (ff .le. 0) cycle
            if (done(ff)) cycle
            done(ff) = .true.
            nout = nout + 1
            perm(nout) = ff
         end do
         return
      end if
      ! pseudo-peripheral start: the last quad of a search from the first one;
      ! the level sets from it and from the far end of its search, each cut at
      ! the level boundary with the smallest separator in a balance window;
      ! the better of the two
      call bfs(qlist(lo), lb, nvis)
      s1 = vis(nvis)
      call bfs(s1, lb, nvis)
      wcut = 0
      if (nvis .eq. hi - lo + 1 .and. nvis .ge. 8) then
         s2 = vis(nvis)
         call window_cut(nvis, c1, ns1)
         call bfs(s2, lb, nvis)
         call window_cut(nvis, c2, ns2)
         if (c1 .gt. 0 .and. (c2 .eq. 0 .or. ns1 .le. ns2)) then
            call bfs(s1, lb, nvis)
            wcut = c1
         else
            wcut = c2
         end if
      end if
      ! the visited quads in level order first (BFS order), the rest after
      allocate(tmp(hi - lo + 1))
      tmp(1:nvis) = vis(1:nvis)
      k = nvis
      do ii = lo, hi
         if (qmark(qlist(ii)) .ne. stamp) then
            k = k + 1; tmp(k) = qlist(ii)
         end if
      end do
      qlist(lo:hi) = tmp
      ! cut at the end of the level that reaches half of the subset
      half = (hi - lo + 1) / 2
      if (nvis .gt. half) then
         cut = half
         do while (cut .lt. nvis - 1)
            if (lvl(vis(cut + 1)) .ne. lvl(vis(cut))) exit
            cut = cut + 1
         end do
         ! a level containing everything after half: cut before it instead
         if (cut .ge. nvis - 1 .and. lvl(vis(half)) .eq. lvl(vis(nvis))) then
            cut = half
            do while (cut .gt. 1)
               if (lvl(vis(cut)) .ne. lvl(vis(cut + 1))) exit
               cut = cut - 1
            end do
         end if
      else
         cut = nvis   ! a disconnected subset: the component first
      end if
      if (wcut .gt. 0) cut = wcut
      cut = max(1, min(cut, hi - lo))
      mid = lo + cut - 1
      nlab = nlab + 1; l1 = nlab
      nlab = nlab + 1; l2 = nlab
      lab(qlist(lo:mid)) = l1
      lab(qlist(mid + 1:hi)) = l2
      ! the separator: free nodes of the first half touching the second
      allocate(sep(64))
      ns = 0
      do ii = lo, mid
         do aa = 1, nl
            ff = gl(aa, qlist(ii))
            if (ff .le. 0) cycle
            if (done(ff)) cycle
            h2 = .false.
            do j = np(ff), np(ff + 1) - 1
               if (lab(nql(j)) .eq. l2) h2 = .true.
            end do
            if (h2) then
               done(ff) = .true.
               ns = ns + 1
               if (ns .gt. size(sep)) call grow(sep)
               sep(ns) = ff
            end if
         end do
      end do
      call rec(lo, mid, l1)
      call rec(mid + 1, hi, l2)
      do j = 1, ns
         nout = nout + 1
         perm(nout) = sep(j)
      end do
    end subroutine rec

    !> for the level sets in vis(1:nvis)/lvl: the cut after the level whose
    !! separator (free nodes in quads on both sides), relative to the balance,
    !! is smallest among the cuts with wfrac .. 1 - wfrac of the quads on each
    !! side; cut: quads before it (0: none); nsep: the score
    subroutine window_cut(nvis, cut, nsep)
      integer, intent(in) :: nvis
      integer, intent(out) :: cut, nsep
      integer, allocatable :: dif(:), nlev(:)
      integer :: ii, qq, aa, ff, maxl, l, sp, na, lo4, hi6
      real(kind=dp) :: sc, sbest
      maxl = lvl(vis(nvis))
      allocate(dif(0:maxl + 1), nlev(0:maxl))
      dif = 0; nlev = 0
      nstamp = nstamp + 2
      do ii = 1, nvis
         qq = vis(ii)
         nlev(lvl(qq)) = nlev(lvl(qq)) + 1
         do aa = 1, nl
            ff = gl(aa, qq)
            if (ff .le. 0) cycle
            if (done(ff)) cycle
            if (nst(ff) .ne. nstamp) then
               nst(ff) = nstamp; lmn(ff) = lvl(qq); lmx(ff) = lvl(qq)
            else
               lmn(ff) = min(lmn(ff), lvl(qq)); lmx(ff) = max(lmx(ff), lvl(qq))
            end if
         end do
      end do
      do ii = 1, nvis
         qq = vis(ii)
         do aa = 1, nl
            ff = gl(aa, qq)
            if (ff .le. 0) cycle
            if (nst(ff) .ne. nstamp) cycle
            nst(ff) = nstamp + 1
            if (lmx(ff) .gt. lmn(ff)) then
               dif(lmn(ff)) = dif(lmn(ff)) + 1
               dif(lmx(ff)) = dif(lmx(ff)) - 1
            end if
         end do
      end do
      lo4 = int(wfrac * nvis); hi6 = nvis - lo4
      cut = 0; nsep = huge(1); sbest = huge(1.0_dp)
      sp = 0; na = 0
      do l = 0, maxl - 1
         sp = sp + dif(l); na = na + nlev(l)
         if (na .lt. max(lo4, 1) .or. na .gt. hi6) cycle
         ! the separator relative to the balance (1 for equal halves)
         sc = real(sp, dp) * nvis / (2.0_dp * min(na, nvis - na))
         if (sc .lt. sbest) then
            cut = na; nsep = sp; sbest = sc
         end if
      end do
      nsep = int(min(sbest, real(huge(1) / 2, dp)))
    end subroutine window_cut

    subroutine grow(v)
      integer, allocatable, intent(inout) :: v(:)
      integer, allocatable :: t(:)
      allocate(t(2 * size(v)))
      t(1:size(v)) = v
      call move_alloc(t, v)
    end subroutine grow
  end subroutine quad_nd

  !> sort a ascending, carrying b (heapsort)
  subroutine sort_real_pair(a, b, n)
    integer, intent(in) :: n
    real(kind=dp), intent(inout) :: a(:)
    integer, intent(inout) :: b(:)
    integer :: i, tb
    real(kind=dp) :: ta
    do i = n / 2, 1, -1
       call sift(i, n)
    end do
    do i = n, 2, -1
       ta = a(1); a(1) = a(i); a(i) = ta
       tb = b(1); b(1) = b(i); b(i) = tb
       call sift(1, i - 1)
    end do
  contains
    subroutine sift(lo, hi)
      integer, intent(in) :: lo, hi
      integer :: root, child, tt
      real(kind=dp) :: tr
      root = lo
      do while (2 * root .le. hi)
         child = 2 * root
         if (child .lt. hi) then
            if (a(child) .lt. a(child + 1)) child = child + 1
         end if
         if (a(root) .lt. a(child)) then
            tr = a(root); a(root) = a(child); a(child) = tr
            tt = b(root); b(root) = b(child); b(child) = tt
            root = child
         else
            return
         end if
      end do
    end subroutine sift
  end subroutine sort_real_pair

  !> rank 0: the CSR pattern (both triangles, 1-based) of the 2D matrix on the free nodes
  subroutine plane_pattern(qc, eid, nq, nv, ned, nn, lx, fid, nf, ia, ja)
    integer, intent(in) :: qc(:,:), eid(:,:), nq, nv, ned, nn, lx, fid(:), nf
    integer, allocatable, intent(out) :: ia(:), ja(:)
    integer, allocatable :: gl(:,:), nep(:), ne(:), mark(:), rowlen(:)
    integer :: q, a, b, i, k, nl, col, cnt, pos, row
    nl = lx * lx
    allocate(gl(nl, nq))
    do q = 1, nq
       call quad_canon_nodes(qc(:, q), q, lx, nv, ned, eid, gl(:, q))
    end do
    allocate(nep(nn + 1), ne(nl * nq), rowlen(nn))
    nep = 0
    do q = 1, nq
       do a = 1, nl
          nep(gl(a, q) + 1) = nep(gl(a, q) + 1) + 1
       end do
    end do
    nep(1) = 1
    do i = 1, nn
       nep(i + 1) = nep(i + 1) + nep(i)
    end do
    rowlen = 0
    do q = 1, nq
       do a = 1, nl
          i = gl(a, q)
          ne(nep(i) + rowlen(i)) = q
          rowlen(i) = rowlen(i) + 1
       end do
    end do
    allocate(ia(nf + 1), mark(nf))
    mark = 0
    ia(1) = 1
    do i = 1, nn
       if (fid(i) .eq. 0) cycle
       cnt = 0
       do k = nep(i), nep(i + 1) - 1
          q = ne(k)
          do b = 1, nl
             col = fid(gl(b, q))
             if (col .eq. 0) cycle
             if (mark(col) .ne. fid(i)) then
                mark(col) = fid(i); cnt = cnt + 1
             end if
          end do
       end do
       ia(fid(i) + 1) = ia(fid(i)) + cnt
    end do
    allocate(ja(ia(nf + 1) - 1))
    mark = 0
    do i = 1, nn
       if (fid(i) .eq. 0) cycle
       row = fid(i)
       pos = ia(row)
       do k = nep(i), nep(i + 1) - 1
          q = ne(k)
          do b = 1, nl
             col = fid(gl(b, q))
             if (col .eq. 0) cycle
             if (mark(col) .ne. row) then
                mark(col) = row; ja(pos) = col; pos = pos + 1
             end if
          end do
       end do
       call isort(ja(ia(row):ia(row + 1) - 1))
    end do
  end subroutine plane_pattern

end module extruded
