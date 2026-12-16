// Device side of the fdm preconditioner (see box_fdm.f90): the gather and
// scatter between Neko's element layout and the free unique-node grid, the
// packing of the slab <-> pencil transpose, the spectral scaling, and the
// transforms as hipBLAS/cuBLAS (batched) GEMMs. The MPI exchanges between
// the steps are done by the Fortran side on the buffers exposed here.
// Templated on the work type (float or double: "transform_precision") and
// on Neko's real type at the arrays of the solve (see "Three element types").
// hipBLAS is loaded with dlopen because makeneko's link line is fixed.
// Vendor-neutral: compiles as .cu with the macros below (no C++ runtime:
// makeneko links with the Fortran compiler).
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#define devStream_t hipStream_t
#define devMalloc hipMalloc
#define devFree hipFree
#define devMemcpy hipMemcpy
#define devMemcpyAsync hipMemcpyAsync
#define devMemcpyHostToDevice hipMemcpyHostToDevice
#define devMemcpyDeviceToHost hipMemcpyDeviceToHost
#define devMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define devStreamSynchronize hipStreamSynchronize
#define devGetErrorString hipGetErrorString
#define devError_t hipError_t
#define devSuccess hipSuccess
#define devGetLastError hipGetLastError
#define BLAS_LIB "libhipblas.so"
#define BLAS_LIB_ALT {"libhipblas.so", "libhipblas.so.3", "libhipblas.so.2", "libhipblas.so.1"}
#define BLAS_OP_N HIPBLAS_OP_N
#define BLAS_OP_T HIPBLAS_OP_T
typedef hipblasHandle_t blasHandle_t;
typedef hipblasStatus_t blasStatus_t;
typedef hipblasOperation_t blasOperation_t;
#define BLAS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define BLAS_PREFIX "hipblas"
#define BLAS_V2 ""
#define KLAUNCH(kernel, nblocks, stream, ...) \
  hipLaunchKernelGGL(kernel, dim3(nblocks), dim3(256), 0, stream, __VA_ARGS__)
#else
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define devStream_t cudaStream_t
#define devMalloc cudaMalloc
#define devFree cudaFree
#define devMemcpy cudaMemcpy
#define devMemcpyAsync cudaMemcpyAsync
#define devMemcpyHostToDevice cudaMemcpyHostToDevice
#define devMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define devMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define devStreamSynchronize cudaStreamSynchronize
#define devGetErrorString cudaGetErrorString
#define devError_t cudaError_t
#define devSuccess cudaSuccess
#define devGetLastError cudaGetLastError
#define BLAS_LIB "libcublas.so"
#define BLAS_LIB_ALT {"libcublas.so", "libcublas.so.13", "libcublas.so.12", "libcublas.so.11"}
#define BLAS_OP_N CUBLAS_OP_N
#define BLAS_OP_T CUBLAS_OP_T
typedef cublasHandle_t blasHandle_t;
typedef cublasStatus_t blasStatus_t;
typedef cublasOperation_t blasOperation_t;
#define BLAS_SUCCESS CUBLAS_STATUS_SUCCESS
#define BLAS_PREFIX "cublas"
#define BLAS_V2 "_v2"
#define KLAUNCH(kernel, nblocks, stream, ...) kernel<<<nblocks, 256, 0, stream>>>(__VA_ARGS__)
#endif

#define DEV_CHECK(call)                                                        \
  do {                                                                         \
    devError_t e_ = (call);                                                    \
    if (e_ != devSuccess) {                                                    \
      fprintf(stderr, "fdm_dev: %s at %s:%d (last device error: %s)\n", devGetErrorString(e_), __FILE__, \
              __LINE__, devGetErrorString(devGetLastError()));                  \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define BLAS_CHECK(call)                                                       \
  do {                                                                         \
    blasStatus_t s_ = (call);                                                  \
    if (s_ != BLAS_SUCCESS) {                                                  \
      fprintf(stderr, "fdm_dev: " BLAS_PREFIX " error %d at %s:%d (last device error: %s)\n", (int)s_, \
              __FILE__, __LINE__, devGetErrorString(devGetLastError()));        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

typedef blasStatus_t (*fn_create_t)(blasHandle_t*);
typedef blasStatus_t (*fn_destroy_t)(blasHandle_t);
typedef blasStatus_t (*fn_setstream_t)(blasHandle_t, devStream_t);
typedef blasStatus_t (*fn_dgemm_t)(blasHandle_t, blasOperation_t, blasOperation_t, int, int, int,
                                   const double*, const double*, int, const double*, int,
                                   const double*, double*, int);
typedef blasStatus_t (*fn_dgemmsb_t)(blasHandle_t, blasOperation_t, blasOperation_t, int, int, int,
                                     const double*, const double*, int, long long, const double*,
                                     int, long long, const double*, double*, int, long long, int);
typedef blasStatus_t (*fn_sgemm_t)(blasHandle_t, blasOperation_t, blasOperation_t, int, int, int,
                                   const float*, const float*, int, const float*, int,
                                   const float*, float*, int);
typedef blasStatus_t (*fn_sgemmsb_t)(blasHandle_t, blasOperation_t, blasOperation_t, int, int, int,
                                     const float*, const float*, int, long long, const float*,
                                     int, long long, const float*, float*, int, long long, int);

// The FFT library (cuFFT; loaded with dlopen like the BLAS) for the Bloch
// bases of uniform periodic directions: a batched real-to-complex transform
// over the element index. Not wired for hipFFT yet: fdm_dev_has_fft() is 0
// in a HIP build and the dense bases stay in use.
#if !(defined(__HIP__) || defined(__HIP_PLATFORM_AMD__))
#define FDM_HAVE_FFT 1
#define FFT_LIB_ALT {"libcufft.so", "libcufft.so.12", "libcufft.so.11", "libcufft.so.10"}
enum { FFT_R2C = 0x2a, FFT_C2R = 0x2c, FFT_D2Z = 0x6a, FFT_Z2D = 0x6c };
#endif
typedef int fftHandle_t;
typedef int (*fn_fft_planmany_t)(fftHandle_t*, int, int*, int*, int, int, int*, int, int, int, int);
typedef int (*fn_fft_exec_t)(fftHandle_t, void*, void*);
typedef int (*fn_fft_setstream_t)(fftHandle_t, devStream_t);
typedef int (*fn_fft_destroy_t)(fftHandle_t);

#define FFT_CHECK(call)                                                        \
  do {                                                                         \
    int s_ = (call);                                                           \
    if (s_ != 0) {                                                             \
      fprintf(stderr, "fdm_dev: FFT library error %d at %s:%d (last device error: %s)\n", s_, __FILE__, \
              __LINE__, devGetErrorString(devGetLastError()));                  \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// The Bloch basis of a uniform periodic direction on the device: E elements
// of N nodes, nb blocks (the first of sz1 = N or 2N entries, the others 2N),
// F the block matrices (2N x 2N x nb, column major, scaling of the
// transform included; see dev_bloch_upload in box_fdm.F90), the two plans.
#define FDM_MAXB 24
struct bloch_dev {
  int on, E, N, nb, sz1;
  void* F;  // W
  fftHandle_t plan_f, plan_b;
  int* rposx;  // x: the slab positions of the received values in the FFT layout
};

// Three element types (2026-12-10):
//   W, the work type ("transform_precision"): the slab and pencil arrays, the
//      bases and eigenvalues on the device, the GEMMs (float or double);
//   X, the exchange type: the buffers moved by MPI (sbuf, rbuf, t, pb, s2,
//      s3): X = W, except W = double with "exchange_precision": "single"
//      (c->single), where X = float in separate buffers (fpool);
//   F, Neko's real type (rp): r and z of the solve, h1 and h2.
// Buffer ids for fdm_dev_ptr / fdm_dev_copy (the Fortran side uses the same);
// 5 and 6: the packed send and receive buffers of the 2D scheme
enum { BUF_SBUF = 1, BUF_RBUF = 2, BUF_T = 3, BUF_PB = 4, BUF_S2 = 5, BUF_S3 = 6 };

// The work buffers are one pool shared by every preconditioner instance
// (the solves never overlap; the three instances of a case differ by a few
// per cent in size): slot sizes (in bytes: the instances may differ in W)
// grow to the largest request. On one rank rbuf aliases sbuf and pb aliases
// t (no exchange, no copy).
enum { POOL_SBUF = 0, POOL_RBUF, POOL_A, POOL_T, POOL_PB, POOL_PC, POOL_S0, POOL_S1, POOL_S2, POOL_S3, POOL_O, POOL_N };
static void* g_pool[POOL_N];
static size_t g_pool_b[POOL_N];
// the exchange buffers of W = double with single-precision exchanges
// ("exchange_precision": "single"): sbuf, rbuf, t, pb, s2, s3 as floats
enum { FPOOL_SBUF = 0, FPOOL_RBUF, FPOOL_T, FPOOL_PB, FPOOL_S2, FPOOL_S3, FPOOL_N };
static void* g_fpool[FPOOL_N];
static size_t g_fpool_b[FPOOL_N];

struct fdm_ctx {
  devStream_t stream;
  blasHandle_t handle;
  void* lib;
  fn_destroy_t destroy;
  fn_dgemm_t dgemm;
  fn_dgemmsb_t dgemmsb;
  fn_sgemm_t sgemm;
  fn_sgemmsb_t sgemmsb;
  int nfx, nfy, nfz, nzl, ncl, n, one_rank, single;
  int wsize, xsize, fsize;  // bytes of W, X, F (4 or 8)
  size_t ncol, nheld, nrecv, nslab, npencil;
  void *Sx, *Sy, *Sz, *lx, *ly, *lz;  // W
  int *gsend, *rpos, *sidx, *cdest, *cstride;
  int cs_me;  // first global column of this rank's pencils
  // the 2D scheme: layouts A (nfx x nyA x nzA), B (nxB x nfy x nzA), C (nxB x nyC x nfz),
  // the 1-based permutations of the two transposes (see box_fdm.f90)
  int twod, nyA, nzA, nxB, nyC, x0B, y0C;
  size_t nA, nB, nC;
  int *posA, *tabB, *posB, *tabC;
  // Bloch bases of x (0) and z (2) in the slab scheme, and the FFT library
  bloch_dev bl[3];
  void* fftlib;
  fn_fft_exec_t fft_r2c, fft_c2r;
  fn_fft_destroy_t fft_destroy;
};

namespace {

template <class T>
T* upload(const T* h, size_t count) {
  T* d = nullptr;
  if (count == 0) return d;
  DEV_CHECK(devMalloc((void**)&d, count * sizeof(T)));
  DEV_CHECK(devMemcpy(d, h, count * sizeof(T), devMemcpyHostToDevice));
  return d;
}

// the bases and eigenvalues (double on the host) as W on the device
void* upload_w(const fdm_ctx* c, const double* h, size_t count) {
  if (count == 0) return nullptr;
  if (c->wsize == 8) return upload(h, count);
  float* tmp = (float*)malloc(count * sizeof(float));
  if (!tmp) {
    fprintf(stderr, "fdm_dev: out of host memory\n");
    exit(1);
  }
  for (size_t i = 0; i < count; ++i) tmp[i] = (float)h[i];
  float* d = upload(tmp, count);
  free(tmp);
  return d;
}

void reserve(void** pool, size_t* have, int slot, size_t bytes) {
  if (bytes == 0) bytes = 8;
  if (bytes <= have[slot] && pool[slot]) return;
  if (pool[slot]) (void)devFree(pool[slot]);
  DEV_CHECK(devMalloc(&pool[slot], bytes));
  have[slot] = bytes;
}

void pool_reserve(int slot, size_t bytes) { reserve(g_pool, g_pool_b, slot, bytes); }
void fpool_reserve(int slot, size_t count) { reserve(g_fpool, g_fpool_b, slot, count * sizeof(float)); }

// the work buffers of a solve; on one rank rbuf is sbuf and pb is t
void* bufv(const fdm_ctx* c, int slot) {
  if (c->one_rank && slot == POOL_RBUF) slot = POOL_SBUF;
  if (c->one_rank && slot == POOL_PB) slot = POOL_T;
  return g_pool[slot];
}

template <class W>
W* buf(const fdm_ctx* c, int slot) {
  return (W*)bufv(c, slot);
}

float* fbuf(const fdm_ctx* c, int slot) {
  if (c->one_rank && slot == FPOOL_RBUF) slot = FPOOL_SBUF;
  if (c->one_rank && slot == FPOOL_PB) slot = FPOOL_T;
  return (float*)g_fpool[slot];
}

// the exchange buffer `which` (BUF_*), of type X
void* xptr(const fdm_ctx* c, int which) {
  if (c->single) {
    switch (which) {
      case BUF_SBUF: return fbuf(c, FPOOL_SBUF);
      case BUF_RBUF: return fbuf(c, FPOOL_RBUF);
      case BUF_T: return fbuf(c, FPOOL_T);
      case BUF_S2: return fbuf(c, FPOOL_S2);
      case BUF_S3: return fbuf(c, FPOOL_S3);
      default: return fbuf(c, FPOOL_PB);
    }
  }
  switch (which) {
    case BUF_SBUF: return bufv(c, POOL_SBUF);
    case BUF_RBUF: return bufv(c, POOL_RBUF);
    case BUF_T: return bufv(c, POOL_T);
    case BUF_S2: return bufv(c, POOL_S2);
    case BUF_S3: return bufv(c, POOL_S3);
    default: return bufv(c, POOL_PB);
  }
}

// counts the entries of h that differ from ref (relative 1e-12): a check
// that the Helmholtz coefficient is uniform
template <class F>
__global__ void nonuniform_k(const F* __restrict__ h, size_t n, double ref, int* count) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    if (fabs((double)h[i] - ref) > 1e-12 * (fabs(ref) + 1e-300)) atomicAdd(count, 1);
}

// w[i] = r[idx[i] - 1]  (D, S: destination and source types)
template <class D, class S>
__global__ void gather_k(D* __restrict__ w, const S* __restrict__ r, const int* __restrict__ idx, size_t m) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < m; i += (size_t)gridDim.x * blockDim.x)
    w[i] = (D)r[idx[i] - 1];
}

// w[idx[i] - 1] = r[i]  (duplicates write the same value)
template <class D, class S>
__global__ void scatter_k(D* __restrict__ w, const S* __restrict__ r, const int* __restrict__ idx, size_t m) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < m; i += (size_t)gridDim.x * blockDim.x)
    w[idx[i] - 1] = (D)r[i];
}

// z[p] = w[sidx[p] - 1], or 0 where sidx[p] == 0 (Dirichlet nodes)
template <class D, class S>
__global__ void scatter_masked_k(D* __restrict__ z, const S* __restrict__ w, const int* __restrict__ sidx,
                                 size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const int u = sidx[i];
    z[i] = u > 0 ? (D)w[u - 1] : (D)0;
  }
}

// slab a(c, izl) (c fastest, ncol x nzl) <-> packed t: t[cdest[c] + izl cstride[c]],
// for the slab indices [i0, i1)
template <class T, class W>
__global__ void pack_k(T* __restrict__ t, const W* __restrict__ a, const int* __restrict__ cdest,
                       const int* __restrict__ cstride, size_t ncol, size_t i0, size_t i1) {
  for (size_t i = i0 + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < i1; i += (size_t)gridDim.x * blockDim.x) {
    const size_t c = i % ncol, izl = i / ncol;
    t[(size_t)cdest[c] + izl * (size_t)cstride[c]] = (T)a[i];
  }
}

template <class W, class T>
__global__ void unpack_k(W* __restrict__ a, const T* __restrict__ t, const int* __restrict__ cdest,
                         const int* __restrict__ cstride, size_t ncol, size_t i0, size_t i1) {
  for (size_t i = i0 + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < i1; i += (size_t)gridDim.x * blockDim.x) {
    const size_t c = i % ncol, izl = i / ncol;
    a[i] = (W)t[(size_t)cdest[c] + izl * (size_t)cstride[c]];
  }
}

template <class D, class S>
__global__ void convert_k(D* __restrict__ d, const S* __restrict__ s, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    d[i] = (D)s[i];
}

// layout C of the 2D scheme (xl fastest, nxB x nyC x nfz), global x0B + xl, y0C + yl
template <class W>
__global__ void scale2_k(W* __restrict__ w, const W* __restrict__ lx, const W* __restrict__ ly,
                         const W* __restrict__ lz, int nxB, int nyC, int x0B, int y0C, size_t total, W h1, W h2,
                         long long null_idx) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int xl = (int)(i % nxB);
    const size_t t = i / nxB;
    const int yl = (int)(t % nyC);
    const int iz = (int)(t / nyC);
    const W den = h1 * (lx[x0B + xl] + ly[y0C + yl] + lz[iz]) + h2;
    w[i] = ((long long)i == null_idx) ? (W)0 : w[i] / den;
  }
}

// pencil b(cl, iz) (cl fastest, ncl x nfz), global column cs_me + cl:
// b /= h1 (lx + ly + lz) + h2; the null mode (index null_idx or -1) is set
// to zero: the pseudo-inverse of a singular operator for a compatible
// right-hand side
template <class W>
__global__ void scale_k(W* __restrict__ w, const W* __restrict__ lx, const W* __restrict__ ly,
                        const W* __restrict__ lz, int nfx, int ncl, int cs_me, size_t total, W h1, W h2,
                        long long null_idx) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int cl = (int)(i % ncl);
    const int iz = (int)(i / ncl);
    const int c = cs_me + cl;
    const int ix = c % nfx, iy = c / nfx;
    const W den = h1 * (lx[ix] + ly[iy] + lz[iz]) + h2;
    w[i] = ((long long)i == null_idx) ? (W)0 : w[i] / den;
  }
}

unsigned blocks_for(size_t n) {
  size_t b = (n + 255) / 256;
  return (unsigned)(b > 65535 ? 65535 : (b == 0 ? 1 : b));
}

void* must_sym(void* lib, const char* name) {
  void* p = dlsym(lib, name);
  if (!p) {
    fprintf(stderr, "fdm_dev: %s not found in " BLAS_LIB "\n", name);
    exit(1);
  }
  return p;
}

// Launchers (the kernel through a typed pointer: no comma of a template
// argument list inside KLAUNCH)
template <class D, class S>
void launch_gather(devStream_t s, D* w, const S* r, const int* idx, size_t m) {
  if (m == 0) return;
  void (*k)(D*, const S*, const int*, size_t) = gather_k<D, S>;
  KLAUNCH(k, blocks_for(m), s, w, r, idx, m);
}

template <class D, class S>
void launch_scatter(devStream_t s, D* w, const S* r, const int* idx, size_t m) {
  if (m == 0) return;
  void (*k)(D*, const S*, const int*, size_t) = scatter_k<D, S>;
  KLAUNCH(k, blocks_for(m), s, w, r, idx, m);
}

template <class D, class S>
void launch_scatter_masked(devStream_t s, D* z, const S* w, const int* sidx, size_t n) {
  if (n == 0) return;
  void (*k)(D*, const S*, const int*, size_t) = scatter_masked_k<D, S>;
  KLAUNCH(k, blocks_for(n), s, z, w, sidx, n);
}

template <class D, class S>
void launch_convert(devStream_t s, D* d, const S* src, size_t n) {
  if (n == 0) return;
  void (*k)(D*, const S*, size_t) = convert_k<D, S>;
  KLAUNCH(k, blocks_for(n), s, d, src, n);
}

// GEMMs in W (alpha = 1, beta = 0)
void gemm(const fdm_ctx* c, blasOperation_t ta, blasOperation_t tb, int m, int n, int k, const double* A, int lda,
          const double* B, int ldb, double* C, int ldc) {
  const double one = 1.0, zero = 0.0;
  BLAS_CHECK(c->dgemm(c->handle, ta, tb, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc));
}

void gemm(const fdm_ctx* c, blasOperation_t ta, blasOperation_t tb, int m, int n, int k, const float* A, int lda,
          const float* B, int ldb, float* C, int ldc) {
  const float one = 1.0f, zero = 0.0f;
  BLAS_CHECK(c->sgemm(c->handle, ta, tb, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc));
}

void gemmsb(const fdm_ctx* c, blasOperation_t ta, blasOperation_t tb, int m, int n, int k, const double* A, int lda,
            long long sA, const double* B, int ldb, long long sB, double* C, int ldc, long long sC, int batch) {
  const double one = 1.0, zero = 0.0;
  BLAS_CHECK(c->dgemmsb(c->handle, ta, tb, m, n, k, &one, A, lda, sA, B, ldb, sB, &zero, C, ldc, sC, batch));
}

void gemmsb(const fdm_ctx* c, blasOperation_t ta, blasOperation_t tb, int m, int n, int k, const float* A, int lda,
            long long sA, const float* B, int ldb, long long sB, float* C, int ldc, long long sC, int batch) {
  const float one = 1.0f, zero = 0.0f;
  BLAS_CHECK(c->sgemmsb(c->handle, ta, tb, m, n, k, &one, A, lda, sA, B, ldb, sB, &zero, C, ldc, sC, batch));
}

// The slab a (W) from / into an exchange buffer (X) through an index list.
template <class W>
void scatter_from_x(const fdm_ctx* c, W* a, int which, const int* idx, size_t m) {
  if (c->xsize == 4)
    launch_scatter(c->stream, a, (const float*)xptr(c, which), idx, m);
  else
    launch_scatter(c->stream, a, (const double*)xptr(c, which), idx, m);
}

template <class W>
void gather_to_x(const fdm_ctx* c, int which, const W* a, const int* idx, size_t m) {
  if (c->xsize == 4)
    launch_gather(c->stream, (float*)xptr(c, which), a, idx, m);
  else
    launch_gather(c->stream, (double*)xptr(c, which), a, idx, m);
}

// the pack / unpack of the slab indices [i0, i1) into / from the packed slab t (X)
template <class W>
void pack_to_x(const fdm_ctx* c, const W* a, size_t i0, size_t i1) {
  if (i1 <= i0) return;
  if (c->xsize == 4) {
    void (*k)(float*, const W*, const int*, const int*, size_t, size_t, size_t) = pack_k<float, W>;
    KLAUNCH(k, blocks_for(i1 - i0), c->stream, (float*)xptr(c, BUF_T), a, c->cdest, c->cstride, c->ncol, i0, i1);
  } else {
    void (*k)(double*, const W*, const int*, const int*, size_t, size_t, size_t) = pack_k<double, W>;
    KLAUNCH(k, blocks_for(i1 - i0), c->stream, (double*)xptr(c, BUF_T), a, c->cdest, c->cstride, c->ncol, i0, i1);
  }
}

template <class W>
void unpack_from_x(const fdm_ctx* c, W* a, size_t i0, size_t i1) {
  if (i1 <= i0) return;
  if (c->xsize == 4) {
    void (*k)(W*, const float*, const int*, const int*, size_t, size_t, size_t) = unpack_k<W, float>;
    KLAUNCH(k, blocks_for(i1 - i0), c->stream, a, (const float*)xptr(c, BUF_T), c->cdest, c->cstride, c->ncol, i0,
            i1);
  } else {
    void (*k)(W*, const double*, const int*, const int*, size_t, size_t, size_t) = unpack_k<W, double>;
    KLAUNCH(k, blocks_for(i1 - i0), c->stream, a, (const double*)xptr(c, BUF_T), c->cdest, c->cstride, c->ncol, i0,
            i1);
  }
}

// ---- the Bloch bases --------------------------------------------------------
// The real array holds (column c, direction index i) at c cs + i is; the
// complex spectrum O holds (c, node m, wavenumber k) at the complex index
// c ocs + m oms + k oks. One thread per (column, block): the block's 2N
// inputs in registers, 2N outputs. order 0: the columns outermost (x in the
// slab: a column's blocks are adjacent in memory), 1: the blocks outermost
// (z in the pencil: a block's columns are adjacent).
template <class W>
__global__ void bloch_fwd_k(W* __restrict__ out, const W* __restrict__ O, const W* __restrict__ F, int N, int nb,
                            int sz1, int kh, long long ncol, long long cs, long long is, long long ocs,
                            long long oms, long long oks, int order) {
  const long long total = ncol * nb;
  for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < total;
       t += (long long)gridDim.x * blockDim.x) {
    long long c;
    int b;
    if (order == 0) {
      c = t / nb;
      b = (int)(t % nb);
    } else {
      b = (int)(t / ncol);
      c = t % ncol;
    }
    const int sz = b == 0 ? sz1 : 2 * N;
    const long long o = b == 0 ? 0 : sz1 + (long long)(b - 1) * 2 * N;
    W in[FDM_MAXB];
    if (b == 0) {
      for (int m = 0; m < N; ++m) in[m] = O[2 * (c * ocs + m * oms)];
      if (sz1 == 2 * N)
        for (int m = 0; m < N; ++m) in[N + m] = O[2 * (c * ocs + m * oms + kh * oks)];
    } else {
      for (int m = 0; m < N; ++m) {
        const long long ci = 2 * (c * ocs + m * oms + b * oks);
        in[m] = O[ci];
        in[N + m] = O[ci + 1];
      }
    }
    const W* Fb = F + (size_t)b * 4 * N * N;
    for (int j = 0; j < sz; ++j) {
      W acc = 0;
      for (int i = 0; i < sz; ++i) acc += in[i] * Fb[j * 2 * N + i];
      out[c * cs + (o + j) * is] = acc;
    }
  }
}

template <class W>
__global__ void bloch_bwd_k(W* __restrict__ O, const W* __restrict__ in, const W* __restrict__ F, int N, int nb,
                            int sz1, int kh, long long ncol, long long cs, long long is, long long ocs,
                            long long oms, long long oks, int order) {
  const long long total = ncol * nb;
  for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < total;
       t += (long long)gridDim.x * blockDim.x) {
    long long c;
    int b;
    if (order == 0) {
      c = t / nb;
      b = (int)(t % nb);
    } else {
      b = (int)(t / ncol);
      c = t % ncol;
    }
    const int sz = b == 0 ? sz1 : 2 * N;
    const long long o = b == 0 ? 0 : sz1 + (long long)(b - 1) * 2 * N;
    W y[FDM_MAXB];
    for (int j = 0; j < sz; ++j) y[j] = in[c * cs + (o + j) * is];
    const W* Fb = F + (size_t)b * 4 * N * N;
    const W g = b == 0 ? (W)1 : (W)0.5;
    for (int i = 0; i < sz; ++i) {
      W acc = 0;
      for (int j = 0; j < sz; ++j) acc += Fb[j * 2 * N + i] * y[j];
      acc *= g;
      if (b == 0) {
        const long long ci = 2 * (c * ocs + (i < N ? i : i - N) * oms + (i < N ? 0 : kh) * oks);
        O[ci] = acc;
        O[ci + 1] = 0;
      } else if (i < N) {
        O[2 * (c * ocs + i * oms + b * oks)] = acc;
      } else {
        O[2 * (c * ocs + (i - N) * oms + b * oks) + 1] = acc;
      }
    }
  }
}

// The same with the nodes per element N as a template parameter (the loops
// over the 2N block entries unroll) and the blocks outermost: neighbouring
// threads share a block matrix and, for x and for z, read the spectrum
// contiguously. 32-bit thread index (ncol nb < 2^32 is checked by the
// launcher); the generic kernels above remain for other N.
template <class W, int N>
__global__ void bloch_fwd_n_k(W* __restrict__ out, const W* __restrict__ O, const W* __restrict__ F, unsigned nb,
                              int sz1, int kh, unsigned ncol, long long cs, long long is, long long ocs,
                              long long oms, long long oks) {
  const unsigned total = ncol * nb;
  for (unsigned t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += gridDim.x * blockDim.x) {
    const unsigned b = t / ncol, c = t - b * ncol;
    const W* Fb = F + (size_t)b * 4 * N * N;
    W in[2 * N];
    const W* Oc = O + 2 * ((long long)c * ocs + (long long)b * oks);
    if (b == 0) {
      const W* Oh = O + 2 * ((long long)c * ocs + (long long)kh * oks);
      for (int m = 0; m < N; ++m) {
        in[m] = Oc[2 * m * oms];
        in[N + m] = sz1 == 2 * N ? Oh[2 * m * oms] : (W)0;
      }
    } else {
      for (int m = 0; m < N; ++m) {
        in[m] = Oc[2 * m * oms];
        in[N + m] = Oc[2 * m * oms + 1];
      }
    }
    const int sz = b == 0 ? sz1 : 2 * N;
    W* o = out + (long long)c * cs + (b == 0 ? 0 : (long long)sz1 + (long long)(b - 1) * 2 * N) * is;
    for (int j = 0; j < sz; ++j) {
      W acc = 0;
      for (int i = 0; i < 2 * N; ++i) acc += in[i] * Fb[j * 2 * N + i];
      o[j * is] = acc;
    }
  }
}

template <class W, int N>
__global__ void bloch_bwd_n_k(W* __restrict__ O, const W* __restrict__ in, const W* __restrict__ F, unsigned nb,
                              int sz1, int kh, unsigned ncol, long long cs, long long is, long long ocs,
                              long long oms, long long oks) {
  const unsigned total = ncol * nb;
  for (unsigned t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += gridDim.x * blockDim.x) {
    const unsigned b = t / ncol, c = t - b * ncol;
    const W* Fb = F + (size_t)b * 4 * N * N;
    const int sz = b == 0 ? sz1 : 2 * N;
    const W* yi = in + (long long)c * cs + (b == 0 ? 0 : (long long)sz1 + (long long)(b - 1) * 2 * N) * is;
    W y[2 * N], w[2 * N];
    for (int j = 0; j < 2 * N; ++j) y[j] = j < sz ? yi[j * is] : (W)0;
    const W g = b == 0 ? (W)1 : (W)0.5;
    for (int i = 0; i < 2 * N; ++i) {
      W acc = 0;
      for (int j = 0; j < 2 * N; ++j) acc += Fb[j * 2 * N + i] * y[j];
      w[i] = g * acc;
    }
    W* Oc = O + 2 * ((long long)c * ocs + (long long)b * oks);
    if (b == 0) {
      for (int m = 0; m < N; ++m) {
        Oc[2 * m * oms] = w[m];
        Oc[2 * m * oms + 1] = 0;
      }
      if (sz1 == 2 * N) {
        W* Oh = O + 2 * ((long long)c * ocs + (long long)kh * oks);
        for (int m = 0; m < N; ++m) {
          Oh[2 * m * oms] = w[N + m];
          Oh[2 * m * oms + 1] = 0;
        }
      }
    } else {
      for (int m = 0; m < N; ++m) {
        Oc[2 * m * oms] = w[m];
        Oc[2 * m * oms + 1] = w[N + m];
      }
    }
  }
}

template <class W, int N>
void launch_bloch_n(const fdm_ctx* c, const bloch_dev* bd, bool back, W* real, W* O, long long ncol, long long cs,
                    long long is, long long ocs, long long oms, long long oks) {
  const size_t total = (size_t)ncol * bd->nb;
  void (*k)(W*, const W*, const W*, unsigned, int, int, unsigned, long long, long long, long long, long long,
            long long) = back ? bloch_bwd_n_k<W, N> : bloch_fwd_n_k<W, N>;
  if (!back)
    KLAUNCH(k, blocks_for(total), c->stream, real, (const W*)O, (const W*)bd->F, (unsigned)bd->nb, bd->sz1,
            bd->E / 2, (unsigned)ncol, cs, is, ocs, oms, oks);
  else
    KLAUNCH(k, blocks_for(total), c->stream, O, (const W*)real, (const W*)bd->F, (unsigned)bd->nb, bd->sz1,
            bd->E / 2, (unsigned)ncol, cs, is, ocs, oms, oks);
}

template <class W>
void launch_bloch(const fdm_ctx* c, const bloch_dev* bd, bool back, W* real, W* O, long long ncol, long long cs,
                  long long is, long long ocs, long long oms, long long oks, int order) {
  const size_t total = (size_t)ncol * bd->nb;
  if (total == 0) return;
  if (total < 0xffffffffull) {
    switch (bd->N) {
#define FDM_BLOCH_CASE(NN)                                                    \
  case NN:                                                                    \
    launch_bloch_n<W, NN>(c, bd, back, real, O, ncol, cs, is, ocs, oms, oks); \
    return;
      FDM_BLOCH_CASE(3)
      FDM_BLOCH_CASE(4)
      FDM_BLOCH_CASE(5)
      FDM_BLOCH_CASE(6)
      FDM_BLOCH_CASE(7)
      FDM_BLOCH_CASE(8)
      FDM_BLOCH_CASE(9)
#undef FDM_BLOCH_CASE
      default:
        break;
    }
  }
  if (!back) {
    void (*k)(W*, const W*, const W*, int, int, int, int, long long, long long, long long, long long, long long,
              long long, int) = bloch_fwd_k<W>;
    KLAUNCH(k, blocks_for(total), c->stream, real, (const W*)O, (const W*)bd->F, bd->N, bd->nb, bd->sz1, bd->E / 2,
            ncol, cs, is, ocs, oms, oks, order);
  } else {
    void (*k)(W*, const W*, const W*, int, int, int, int, long long, long long, long long, long long, long long,
              long long, int) = bloch_bwd_k<W>;
    KLAUNCH(k, blocks_for(total), c->stream, O, (const W*)real, (const W*)bd->F, bd->N, bd->nb, bd->sz1, bd->E / 2,
            ncol, cs, is, ocs, oms, oks, order);
  }
}

// x in the slab. The FFT library needs its batches at aligned addresses, so
// the element index must be the slowest one (as z in the pencil): with the
// Bloch basis the slab holds x before the transform in the layout
//   (node m, column col, element e) at m + N col + (N ncol) e
// (the received values are scattered there by the table rposx), and the
// block kernel writes the transformed x in the usual x-fastest layout for
// the y GEMMs. Forward: a (FFT layout) -> y; back: y -> a (FFT layout).
__global__ void rposx_k(int* __restrict__ out, const int* __restrict__ rpos, size_t m, int nfx, int N,
                        long long ncol) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < m; i += (size_t)gridDim.x * blockDim.x) {
    const long long p = rpos[i] - 1;
    const long long x = p % nfx, col = p / nfx;
    out[i] = (int)(x % N + N * col + (long long)N * ncol * (x / N)) + 1;
  }
}

template <class W>
void bloch_x(const fdm_ctx* c, bool back, W* a, W* y, long long ncol) {
  const bloch_dev* bd = &c->bl[0];
  const long long N = bd->N, nbat = N * ncol;
  W* O = buf<W>(c, POOL_O);
  if (ncol == 0) return;
  if (!back) {
    FFT_CHECK(c->fft_r2c(bd->plan_f, a, O));
    launch_bloch(c, bd, false, y, O, ncol, (long long)c->nfx, 1, N, 1, nbat, 0);
  } else {
    launch_bloch(c, bd, true, y, O, ncol, (long long)c->nfx, 1, N, 1, nbat, 0);
    FFT_CHECK(c->fft_c2r(bd->plan_b, O, a));
  }
}

// z in the pencil (ncl columns, z last: applied from the right): one
// batched FFT over the element index for the ncl N (column, node) pairs.
template <class W>
void bloch_z(const fdm_ctx* c, bool back, W* p, W* y) {
  const bloch_dev* bd = &c->bl[2];
  const long long ncl = c->ncl, N = bd->N;
  W* O = buf<W>(c, POOL_O);
  if (ncl == 0) return;
  if (!back) {
    FFT_CHECK(c->fft_r2c(bd->plan_f, p, O));
    launch_bloch(c, bd, false, y, O, ncl, 1, ncl, 1, ncl, ncl * N, 1);
  } else {
    launch_bloch(c, bd, true, y, O, ncl, 1, ncl, 1, ncl, ncl * N, 1);
    FFT_CHECK(c->fft_c2r(bd->plan_b, O, p));
  }
}

// ---- the steps in W -------------------------------------------------------

template <class W>
void slab_in_t(fdm_ctx* c) {
  const int nfx = c->nfx, nfy = c->nfy, nzl = c->nzl;
  W *a = buf<W>(c, POOL_A), *t = buf<W>(c, POOL_T);
  if (c->nslab == 0) return;
  if (c->nrecv > 0) scatter_from_x(c, a, BUF_RBUF, c->bl[0].on ? c->bl[0].rposx : c->rpos, c->nrecv);
  if (c->bl[0].on)
    bloch_x(c, false, a, t, (long long)nfy * nzl);
  else
    gemm(c, BLAS_OP_T, BLAS_OP_N, nfx, nfy * nzl, nfx, (const W*)c->Sx, nfx, a, nfx, t, nfx);
  gemmsb(c, BLAS_OP_N, BLAS_OP_N, nfx, nfy, nfy, t, nfx, (long long)nfx * nfy, (const W*)c->Sy, nfy, 0, a, nfx,
         (long long)nfx * nfy, nzl);
  pack_to_x(c, a, 0, c->nslab);
  DEV_CHECK(devGetLastError());
}

template <class W>
void pencil_t(fdm_ctx* c, double h1, double h2, long long null_idx) {
  const int ncl = c->ncl, nfz = c->nfz;
  W *pb = buf<W>(c, POOL_PB), *pc = buf<W>(c, POOL_PC);
  if (c->npencil == 0) return;
  if (c->single) launch_convert(c->stream, pb, fbuf(c, FPOOL_PB), c->npencil);
  if (c->bl[2].on)
    bloch_z(c, false, pb, pc);
  else
    gemm(c, BLAS_OP_N, BLAS_OP_N, ncl, nfz, nfz, pb, ncl, (const W*)c->Sz, nfz, pc, ncl);
  void (*k)(W*, const W*, const W*, const W*, int, int, int, size_t, W, W, long long) = scale_k<W>;
  KLAUNCH(k, blocks_for(c->npencil), c->stream, pc, (const W*)c->lx, (const W*)c->ly, (const W*)c->lz, c->nfx, ncl,
          c->cs_me, c->npencil, (W)h1, (W)h2, null_idx);
  if (c->bl[2].on)
    bloch_z(c, true, pb, pc);
  else
    gemm(c, BLAS_OP_N, BLAS_OP_T, ncl, nfz, nfz, pc, ncl, (const W*)c->Sz, nfz, pb, ncl);
  if (c->single) launch_convert(c->stream, fbuf(c, FPOOL_PB), pb, c->npencil);
  DEV_CHECK(devGetLastError());
}

template <class W>
void slab_out_t(fdm_ctx* c) {
  const int nfx = c->nfx, nfy = c->nfy, nzl = c->nzl;
  W *a = buf<W>(c, POOL_A), *t = buf<W>(c, POOL_T);
  if (c->nslab == 0) return;
  unpack_from_x(c, a, 0, c->nslab);
  gemmsb(c, BLAS_OP_N, BLAS_OP_T, nfx, nfy, nfy, a, nfx, (long long)nfx * nfy, (const W*)c->Sy, nfy, 0, t, nfx,
         (long long)nfx * nfy, nzl);
  if (c->bl[0].on)
    bloch_x(c, true, a, t, (long long)nfy * nzl);
  else
    gemm(c, BLAS_OP_N, BLAS_OP_N, nfx, nfy * nzl, nfx, (const W*)c->Sx, nfx, t, nfx, a, nfx);
  if (c->nrecv > 0) gather_to_x(c, BUF_RBUF, a, c->bl[0].on ? c->bl[0].rposx : c->rpos, c->nrecv);
  DEV_CHECK(devGetLastError());
}

// the 2D steps for the work type W and the exchange type T
template <class W, class T>
void dev2_step(fdm_ctx* c, int which, double h1, double h2, long long null_idx, T* s2, T* s3, T* rbuf) {
  W *s0 = buf<W>(c, POOL_S0), *s1 = buf<W>(c, POOL_S1);
  const W *Sx = (const W*)c->Sx, *Sy = (const W*)c->Sy, *Sz = (const W*)c->Sz;
  const int nfx = c->nfx, nfy = c->nfy, nfz = c->nfz, nyA = c->nyA, nzA = c->nzA, nxB = c->nxB, nyC = c->nyC;
  switch (which) {
    case 1:
      if (c->nA == 0) return;
      launch_scatter(c->stream, s0, rbuf, c->rpos, c->nrecv);
      gemm(c, BLAS_OP_T, BLAS_OP_N, nfx, nyA * nzA, nfx, Sx, nfx, s0, nfx, s1, nfx);
      launch_scatter(c->stream, s2, s1, c->posA, c->nA);
      break;
    case 2:
      if (c->nB == 0) return;
      launch_scatter(c->stream, s0, s3, c->tabB, c->nB);
      gemmsb(c, BLAS_OP_N, BLAS_OP_N, nxB, nfy, nfy, s0, nxB, (long long)nxB * nfy, Sy, nfy, 0, s1, nxB,
             (long long)nxB * nfy, nzA);
      launch_scatter(c->stream, s2, s1, c->posB, c->nB);
      break;
    case 3: {
      if (c->nC == 0) return;
      launch_scatter(c->stream, s0, s3, c->tabC, c->nC);
      gemm(c, BLAS_OP_N, BLAS_OP_N, nxB * nyC, nfz, nfz, s0, nxB * nyC, Sz, nfz, s1, nxB * nyC);
      void (*k)(W*, const W*, const W*, const W*, int, int, int, int, size_t, W, W, long long) = scale2_k<W>;
      KLAUNCH(k, blocks_for(c->nC), c->stream, s1, (const W*)c->lx, (const W*)c->ly, (const W*)c->lz, nxB, nyC,
              c->x0B, c->y0C, c->nC, (W)h1, (W)h2, null_idx);
      gemm(c, BLAS_OP_N, BLAS_OP_T, nxB * nyC, nfz, nfz, s1, nxB * nyC, Sz, nfz, s0, nxB * nyC);
      launch_gather(c->stream, s2, s0, c->tabC, c->nC);
      break;
    }
    case 4:
      if (c->nB == 0) return;
      launch_gather(c->stream, s0, s3, c->posB, c->nB);
      gemmsb(c, BLAS_OP_N, BLAS_OP_T, nxB, nfy, nfy, s0, nxB, (long long)nxB * nfy, Sy, nfy, 0, s1, nxB,
             (long long)nxB * nfy, nzA);
      launch_gather(c->stream, s2, s1, c->tabB, c->nB);
      break;
    default:
      if (c->nA == 0) return;
      launch_gather(c->stream, s0, s3, c->posA, c->nA);
      gemm(c, BLAS_OP_N, BLAS_OP_N, nfx, nyA * nzA, nfx, Sx, nfx, s0, nfx, s1, nfx);
      launch_gather(c->stream, rbuf, s1, c->rpos, c->nrecv);
      break;
  }
  DEV_CHECK(devGetLastError());
}

// z (F) from sbuf (X), zero at Dirichlet nodes
template <class F>
void scatter_t(fdm_ctx* c, F* z) {
  if (c->xsize == 4)
    launch_scatter_masked(c->stream, z, (const float*)xptr(c, BUF_SBUF), c->sidx, (size_t)c->n);
  else
    launch_scatter_masked(c->stream, z, (const double*)xptr(c, BUF_SBUF), c->sidx, (size_t)c->n);
}

// sbuf (X) from r (F)
template <class F>
void gather_t(fdm_ctx* c, const F* r) {
  if (c->xsize == 4)
    launch_gather(c->stream, (float*)xptr(c, BUF_SBUF), r, c->gsend, c->nheld);
  else
    launch_gather(c->stream, (double*)xptr(c, BUF_SBUF), r, c->gsend, c->nheld);
}

}  // namespace

#define DISPATCH_W(fn, ...)    \
  do {                         \
    if (c->wsize == 4)         \
      fn<float>(__VA_ARGS__);  \
    else                       \
      fn<double>(__VA_ARGS__); \
  } while (0)

// The steps of the 2D scheme between the exchanges (S2 is sent, S3 received):
// 1 A: the slab from rbuf, x transform, pack for A -> B;
// 2 B: unpack, y transform, pack for B -> C;
// 3 C: unpack, z transform, scaling, z back, pack for C -> B;
// 4 B: unpack, y back, pack for B -> A;
// 5 A: unpack, x back, the received values into rbuf.

extern "C" {

// Sizes: the free grid nfx x nfy x nfz, this rank's slab of nzl planes and
// pencil of ncl columns (first global column cs_me), n element-layout
// points, nheld held nodes (sent to the slab owners), nrecv received slab
// values. Arrays (1-based indices): gsend[nheld] element-layout index of a
// held node, rpos[nrecv] slab position of a received value, sidx[n] held
// node of a point or 0, cdest[ncol] / cstride[ncol] packed position of a
// slab column (pos = cdest + izl cstride, 0-based), S* and lam* the
// eigenbases (by columns) and eigenvalues (double; converted to W here).
// wsize: bytes of the work type W (4: float, 8: double); fsize: bytes of
// Neko's real (the arrays of the solve, h1, h2). single: float exchanges
// with W = double (ignored for W = float, whose exchanges are float anyway).
void* fdm_dev_setup(void* stream, int nfx, int nfy, int nfz, int nzl, int ncl, int cs_me, int n,
                    long long nheld, long long nrecv, int one_rank, int single, int wsize, int fsize,
                    const double* Sx, const double* Sy, const double* Sz, const double* lamx, const double* lamy,
                    const double* lamz, const int* gsend, const int* rpos, const int* sidx, const int* cdest,
                    const int* cstride) {
  // a device error left by earlier work (Neko's own kernels or MPI) would be
  // blamed on the first call below that checks errors: report it as such
  {
    devError_t e = devGetLastError();
    if (e != devSuccess) {
      fprintf(stderr, "fdm_dev: a device error is pending before the fdm setup, not caused by it: %s\n",
              devGetErrorString(e));
      exit(1);
    }
  }
  fdm_ctx* c = (fdm_ctx*)calloc(1, sizeof(fdm_ctx));
  c->stream = (devStream_t)stream;
  c->one_rank = one_rank;
  c->wsize = wsize == 4 ? 4 : 8;
  c->fsize = fsize == 4 ? 4 : 8;
  c->single = (c->wsize == 8) ? single : 0;
  c->xsize = (c->single || c->wsize == 4) ? 4 : 8;
  c->nfx = nfx;
  c->nfy = nfy;
  c->nfz = nfz;
  c->nzl = nzl;
  c->ncl = ncl;
  c->cs_me = cs_me;
  c->n = n;
  c->ncol = (size_t)nfx * nfy;
  c->nheld = (size_t)nheld;
  c->nrecv = (size_t)nrecv;
  c->nslab = c->ncol * (size_t)nzl;
  c->npencil = (size_t)ncl * (size_t)nfz;
  // the BLAS library by its unversioned name, else by the common sonames
  // (a cluster's runtime often ships only libcublas.so.12 or so); it is
  // searched on LD_LIBRARY_PATH as usual
  const char* names[] = BLAS_LIB_ALT;
  for (size_t k = 0; k < sizeof(names) / sizeof(names[0]) && !c->lib; ++k)
    c->lib = dlopen(names[k], RTLD_NOW | RTLD_GLOBAL);
  if (!c->lib) {
    fprintf(stderr, "fdm_dev: cannot dlopen " BLAS_LIB " (nor its sonames): %s\n", dlerror());
    exit(1);
  }
  fn_create_t create = (fn_create_t)must_sym(c->lib, BLAS_PREFIX "Create" BLAS_V2);
  fn_setstream_t setstream = (fn_setstream_t)must_sym(c->lib, BLAS_PREFIX "SetStream" BLAS_V2);
  c->destroy = (fn_destroy_t)must_sym(c->lib, BLAS_PREFIX "Destroy" BLAS_V2);
  c->dgemm = (fn_dgemm_t)must_sym(c->lib, BLAS_PREFIX "Dgemm" BLAS_V2);
  c->dgemmsb = (fn_dgemmsb_t)must_sym(c->lib, BLAS_PREFIX "DgemmStridedBatched");
  c->sgemm = (fn_sgemm_t)must_sym(c->lib, BLAS_PREFIX "Sgemm" BLAS_V2);
  c->sgemmsb = (fn_sgemmsb_t)must_sym(c->lib, BLAS_PREFIX "SgemmStridedBatched");
  BLAS_CHECK(create(&c->handle));
  BLAS_CHECK(setstream(c->handle, c->stream));
  c->Sx = upload_w(c, Sx, (size_t)nfx * nfx);
  c->Sy = upload_w(c, Sy, (size_t)nfy * nfy);
  c->Sz = upload_w(c, Sz, (size_t)nfz * nfz);
  c->lx = upload_w(c, lamx, (size_t)nfx);
  c->ly = upload_w(c, lamy, (size_t)nfy);
  c->lz = upload_w(c, lamz, (size_t)nfz);
  c->gsend = upload(gsend, c->nheld);
  c->rpos = upload(rpos, c->nrecv);
  c->sidx = upload(sidx, (size_t)n);
  // the slab scheme's column tables (the 2D scheme passes nzl = 0)
  c->cdest = upload(cdest, nzl > 0 ? c->ncol : 1);
  c->cstride = upload(cstride, nzl > 0 ? c->ncol : 1);
  const size_t ws = (size_t)c->wsize;
  const size_t nsp = c->nslab > c->npencil ? c->nslab : c->npencil;
  const size_t nhr = c->nheld > c->nrecv ? c->nheld : c->nrecv;
  pool_reserve(POOL_A, c->nslab * ws);
  pool_reserve(POOL_T, (one_rank ? nsp : c->nslab) * ws);
  pool_reserve(POOL_PC, c->npencil * ws);
  if (c->single) {
    // the exchanges in floats; the double pencil buffer is the GEMM workspace
    pool_reserve(POOL_PB, c->npencil * ws);
    fpool_reserve(FPOOL_SBUF, one_rank ? nhr : c->nheld);
    if (!one_rank) fpool_reserve(FPOOL_RBUF, c->nrecv);
    fpool_reserve(FPOOL_T, one_rank ? nsp : c->nslab);
    if (!one_rank) fpool_reserve(FPOOL_PB, c->npencil);
  } else {
    // the exchange buffers are work buffers (X = W)
    pool_reserve(POOL_SBUF, (one_rank ? nhr : c->nheld) * ws);
    if (!one_rank) pool_reserve(POOL_RBUF, c->nrecv * ws);
    if (!one_rank) pool_reserve(POOL_PB, c->npencil * ws);
  }
  return c;
}

void fdm_dev_free(void* ctx) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  if (!c) return;
  void* ds[] = {c->Sx, c->Sy, c->Sz, c->lx, c->ly, c->lz};
  for (void* p : ds) (void)devFree(p);
  int* is[] = {c->gsend, c->rpos, c->sidx, c->cdest, c->cstride, c->posA, c->tabB, c->posB, c->tabC};
  for (int* p : is) (void)devFree(p);
  for (int d = 0; d < 3; ++d) {
    if (!c->bl[d].on) continue;
    (void)devFree(c->bl[d].F);
    if (c->bl[d].rposx) (void)devFree(c->bl[d].rposx);
    if (c->fft_destroy) {
      (void)c->fft_destroy(c->bl[d].plan_f);
      (void)c->fft_destroy(c->bl[d].plan_b);
    }
  }
  if (c->fftlib) dlclose(c->fftlib);
  if (c->handle) c->destroy(c->handle);
  if (c->lib) dlclose(c->lib);
  free(c);
}

// 1 if the Bloch bases are available on this device build (an FFT library).
int fdm_dev_has_fft(void) {
#ifdef FDM_HAVE_FFT
  return 1;
#else
  return 0;
#endif
}

// The Bloch basis of direction dir (0: x, 2: z) of the slab scheme: E
// elements of N nodes, nb blocks, the first of sz1 entries, F the block
// matrices (2N x 2N x nb, double; converted to W here). Creates the batched
// FFT plans for this rank's slab (x) or pencil (z). Call after fdm_dev_setup.
void fdm_dev_bloch(void* ctx, int dir, int E, int N, int nb, int sz1, const double* F) {
#ifdef FDM_HAVE_FFT
  fdm_ctx* c = (fdm_ctx*)ctx;
  if (2 * N > FDM_MAXB || (dir != 0 && dir != 2)) {
    fprintf(stderr, "fdm_dev: Bloch basis: unsupported direction %d or order (2N = %d > %d)\n", dir, 2 * N,
            FDM_MAXB);
    exit(1);
  }
  if (!c->fftlib) {
    const char* names[] = FFT_LIB_ALT;
    for (size_t k = 0; k < sizeof(names) / sizeof(names[0]) && !c->fftlib; ++k)
      c->fftlib = dlopen(names[k], RTLD_NOW | RTLD_GLOBAL);
    if (!c->fftlib) {
      fprintf(stderr, "fdm_dev: cannot dlopen libcufft.so (nor its sonames): %s\n", dlerror());
      exit(1);
    }
    c->fft_r2c = (fn_fft_exec_t)must_sym(c->fftlib, c->wsize == 4 ? "cufftExecR2C" : "cufftExecD2Z");
    c->fft_c2r = (fn_fft_exec_t)must_sym(c->fftlib, c->wsize == 4 ? "cufftExecC2R" : "cufftExecZ2D");
    c->fft_destroy = (fn_fft_destroy_t)must_sym(c->fftlib, "cufftDestroy");
  }
  fn_fft_planmany_t planmany = (fn_fft_planmany_t)must_sym(c->fftlib, "cufftPlanMany");
  fn_fft_setstream_t setstream = (fn_fft_setstream_t)must_sym(c->fftlib, "cufftSetStream");
  bloch_dev* bd = &c->bl[dir];
  bd->E = E;
  bd->N = N;
  bd->nb = nb;
  bd->sz1 = sz1;
  bd->F = upload_w(c, F, (size_t)nb * 4 * N * N);
  int n[1] = {E}, ne[1] = {E}, nk[1] = {E / 2 + 1};
  const int Kc = E / 2 + 1;
  const int tf = c->wsize == 4 ? FFT_R2C : FFT_D2Z, tb = c->wsize == 4 ? FFT_C2R : FFT_Z2D;
  size_t ncomplex = 0;
  if (dir == 0) {
    // real: node m of column col, element e at m + N col + (N ncol) e (the FFT
    // layout of the slab, see bloch_x): batch index m + N col
    const long long ncol = (long long)c->nfy * c->nzl;
    const long long nbat = ncol * N;
    if (nbat > 0) {
      FFT_CHECK(planmany(&bd->plan_f, 1, n, ne, (int)nbat, 1, nk, (int)nbat, 1, tf, (int)nbat));
      FFT_CHECK(planmany(&bd->plan_b, 1, n, nk, (int)nbat, 1, ne, (int)nbat, 1, tb, (int)nbat));
      if (c->nrecv > 0) {
        DEV_CHECK(devMalloc((void**)&bd->rposx, c->nrecv * sizeof(int)));
        KLAUNCH(rposx_k, blocks_for(c->nrecv), c->stream, bd->rposx, (const int*)c->rpos, c->nrecv, c->nfx, N,
                ncol);
      }
    }
    ncomplex = (size_t)nbat * Kc;
    bd->on = nbat > 0 ? 1 : 0;
  } else {
    // real: column cl, node m, element e at cl + ncl (m + N e): batch index cl + ncl m
    const long long nbat = (long long)c->ncl * N;
    if (nbat > 0) {
      FFT_CHECK(planmany(&bd->plan_f, 1, n, ne, (int)nbat, 1, nk, (int)nbat, 1, tf, (int)nbat));
      FFT_CHECK(planmany(&bd->plan_b, 1, n, nk, (int)nbat, 1, ne, (int)nbat, 1, tb, (int)nbat));
    }
    ncomplex = (size_t)nbat * Kc;
    bd->on = nbat > 0 ? 1 : 0;
  }
  if (bd->on) {
    FFT_CHECK(setstream(bd->plan_f, c->stream));
    FFT_CHECK(setstream(bd->plan_b, c->stream));
  }
  if (2 * ncomplex * (size_t)c->wsize > g_pool_b[POOL_O] || !g_pool[POOL_O])
    pool_reserve(POOL_O, 2 * ncomplex * (size_t)c->wsize);
  DEV_CHECK(devGetLastError());
#else
  (void)ctx; (void)dir; (void)E; (void)N; (void)nb; (void)sz1; (void)F;
  fprintf(stderr, "fdm_dev: the Bloch bases need an FFT library (not wired in this build)\n");
  exit(1);
#endif
}

// The buffers the Fortran side exchanges (of type X): 1 sbuf (nheld), 2 rbuf
// (nrecv), 3 t (packed slab, nslab), 4 pb (pencil, npencil), 5, 6 the 2D
// scheme's send and receive buffers.
void* fdm_dev_ptr(void* ctx, int which) { return xptr((fdm_ctx*)ctx, which); }

// One rank: the exchange is a copy (on the stream, no synchronization).
void fdm_dev_copy(void* ctx, int from, int to, long long count) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  if (count > 0)
    DEV_CHECK(devMemcpyAsync(xptr(c, to), xptr(c, from), (size_t)count * c->xsize, devMemcpyDeviceToDevice,
                             c->stream));
}

void fdm_dev_sync(void* ctx) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  DEV_CHECK(devStreamSynchronize(c->stream));
}

// Host staging of an exchange buffer (no device MPI): after the stream's
// work; host has count elements of type X.
void fdm_dev_d2h(void* ctx, int which, void* host, long long count) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  if (count > 0)
    DEV_CHECK(devMemcpyAsync(host, xptr(c, which), (size_t)count * c->xsize, devMemcpyDeviceToHost, c->stream));
  DEV_CHECK(devStreamSynchronize(c->stream));
}

void fdm_dev_h2d(void* ctx, int which, const void* host, long long count) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  if (count > 0)
    DEV_CHECK(devMemcpyAsync(xptr(c, which), host, (size_t)count * c->xsize, devMemcpyHostToDevice, c->stream));
  DEV_CHECK(devStreamSynchronize(c->stream));  // the host buffer may be reused
}

// Step 1: sbuf = the held nodes of r (element layout, Neko's real F).
void fdm_dev_gather(void* ctx, const void* r) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  if (c->nheld == 0) return;
  if (c->fsize == 4)
    gather_t(c, (const float*)r);
  else
    gather_t(c, (const double*)r);
}

// Step 2 (after the node exchange sbuf -> rbuf): the slab from rbuf, the x
// and y transforms, the pack for the transpose into t.
void fdm_dev_slab_in(void* ctx) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  DISPATCH_W(slab_in_t, c);
}

// Step 3 (after the transpose t -> pb): the z transform, the scaling, back.
// null_idx: the local pencil index of the null mode, or -1.
void fdm_dev_pencil(void* ctx, double h1, double h2, long long null_idx) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  DISPATCH_W(pencil_t, c, h1, h2, null_idx);
}

// Step 4 (after the transpose back pb -> t): unpack, the y and x transforms
// back, the received values gathered into rbuf for the node exchange back.
void fdm_dev_slab_out(void* ctx) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  DISPATCH_W(slab_out_t, c);
}

// Step 5 (after the node exchange back rbuf -> sbuf): z in the element
// layout (Neko's real F), zero at Dirichlet nodes.
void fdm_dev_scatter(void* ctx, void* z) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  if (c->fsize == 4)
    scatter_t(c, (float*)z);
  else
    scatter_t(c, (double*)z);
  DEV_CHECK(devGetLastError());
}

// The number of entries of the device array h (n values of fsize bytes)
// that differ from ref by more than 1e-12 relative (the uniformity check of
// h1, h2).
long long fdm_dev_nonuniform(void* stream, const void* h, long long n, double ref, int fsize) {
  int* d = nullptr;
  int count = 0;
  DEV_CHECK(devMalloc((void**)&d, sizeof(int)));
  DEV_CHECK(devMemcpyAsync(d, &count, sizeof(int), devMemcpyHostToDevice, (devStream_t)stream));
  if (fsize == 4) {
    void (*k)(const float*, size_t, double, int*) = nonuniform_k<float>;
    KLAUNCH(k, blocks_for((size_t)n), (devStream_t)stream, (const float*)h, (size_t)n, ref, d);
  } else {
    void (*k)(const double*, size_t, double, int*) = nonuniform_k<double>;
    KLAUNCH(k, blocks_for((size_t)n), (devStream_t)stream, (const double*)h, (size_t)n, ref, d);
  }
  DEV_CHECK(devMemcpyAsync(&count, d, sizeof(int), devMemcpyDeviceToHost, (devStream_t)stream));
  DEV_CHECK(devStreamSynchronize((devStream_t)stream));
  (void)devFree(d);
  return count;
}

// The 2D scheme's tables and work slots.
void fdm_dev2_setup(void* ctx, long long nA, long long nB, long long nC, int nyA, int nzA, int nxB, int nyC,
                    int x0B, int y0C, const int* posA, const int* tabB, const int* posB, const int* tabC) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  c->twod = 1;
  c->nA = (size_t)nA;
  c->nB = (size_t)nB;
  c->nC = (size_t)nC;
  c->nyA = nyA;
  c->nzA = nzA;
  c->nxB = nxB;
  c->nyC = nyC;
  c->x0B = x0B;
  c->y0C = y0C;
  c->posA = upload(posA, c->nA);
  c->tabB = upload(tabB, c->nB);
  c->posB = upload(posB, c->nB);
  c->tabC = upload(tabC, c->nC);
  size_t m = c->nA > c->nB ? c->nA : c->nB;
  if (c->nC > m) m = c->nC;
  for (int k = POOL_S0; k <= (c->single ? POOL_S1 : POOL_S3); ++k) pool_reserve(k, m * (size_t)c->wsize);
  if (c->single) {
    fpool_reserve(FPOOL_S2, m);
    fpool_reserve(FPOOL_S3, m);
  }
}

void fdm_dev2_step(void* ctx, int which, double h1, double h2, long long null_idx) {
  fdm_ctx* c = (fdm_ctx*)ctx;
  if (c->single)
    dev2_step<double, float>(c, which, h1, h2, null_idx, fbuf(c, FPOOL_S2), fbuf(c, FPOOL_S3), fbuf(c, FPOOL_RBUF));
  else if (c->wsize == 4)
    dev2_step<float, float>(c, which, h1, h2, null_idx, buf<float>(c, POOL_S2), buf<float>(c, POOL_S3),
                            buf<float>(c, POOL_RBUF));
  else
    dev2_step<double, double>(c, which, h1, h2, null_idx, buf<double>(c, POOL_S2), buf<double>(c, POOL_S3),
                              buf<double>(c, POOL_RBUF));
}

// A few values from device memory (the Helmholtz coefficients), after the
// stream's work.
void fdm_dev_download(void* dst, const void* src, size_t bytes, void* stream) {
  DEV_CHECK(devStreamSynchronize((devStream_t)stream));
  DEV_CHECK(devMemcpy(dst, src, bytes, devMemcpyDeviceToHost));
}

}  // extern "C"
