#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <iostream>
#include <sstream>
#include <map>
#include <memory>
#include <mutex>
#include <cmath>
#include "allocation_stats_pybind.h"

namespace needle {
namespace cuda {

#define BASE_THREAD_NUM 256

#define TILE 4
typedef float scalar_t;
const size_t ELEM_SIZE = sizeof(scalar_t);

void CheckCuda(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

int CurrentDevice() {
  int device;
  CheckCuda(cudaGetDevice(&device));
  return device;
}

std::shared_ptr<AllocationStats> CudaStats(int device) {
  static std::mutex mutex;
  static std::map<int, std::shared_ptr<AllocationStats>> registry;
  std::lock_guard<std::mutex> lock(mutex);
  auto& stats = registry[device];
  if (!stats) stats = std::make_shared<AllocationStats>();
  return stats;
}

struct CudaArray {
  explicit CudaArray(const size_t count)
      : ptr(nullptr), size(count), device(CurrentDevice()), stats(CudaStats(device)) {
    try {
      size_t bytes = CheckedAllocationBytes(count, ELEM_SIZE);
      CheckCuda(cudaMalloc(&ptr, bytes));
      stats->allocated(bytes);
    } catch (...) {
      stats->allocation_failed();
      throw;
    }
  }
  CudaArray(const CudaArray&) = delete;
  CudaArray& operator=(const CudaArray&) = delete;
  ~CudaArray() {
    // A failed cudaFree must not falsely report released storage. Destructors
    // cannot throw; retain conservative live counts and expose failed_frees.
    if (cudaFree(ptr) == cudaSuccess) stats->freed(size*ELEM_SIZE);
    else stats->free_failed();
  }
  size_t ptr_as_int() { return (size_t)ptr; }
  scalar_t* ptr;
  size_t size;
  int device;
  std::shared_ptr<AllocationStats> stats;
};

class CudaEvent {
 public:
  CudaEvent() : device_(CurrentDevice()), recorded_(false) {
    CheckCuda(cudaEventCreate(&event_));
  }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
  ~CudaEvent() { cudaEventDestroy(event_); }
  void record() {
    check_device();
    CheckCuda(cudaGetLastError());  // surface preceding kernel launch errors
    CheckCuda(cudaEventRecord(event_, 0));  // same default stream as own kernels
    recorded_ = true;
  }
  void synchronize() {
    check_recorded();
    CheckCuda(cudaEventSynchronize(event_));
  }
  bool query() {
    check_recorded();
    cudaError_t status = cudaEventQuery(event_);
    if (status == cudaErrorNotReady) return false;
    CheckCuda(status);
    return true;
  }
  float elapsed_ms(const CudaEvent& end) const {
    check_recorded();
    end.check_recorded();
    if (device_ != end.device_) throw std::invalid_argument("CUDA events must use the same device");
    float ms;
    CheckCuda(cudaEventElapsedTime(&ms, event_, end.event_));
    if (!std::isfinite(ms) || ms < 0) throw std::runtime_error("invalid CUDA event interval");
    return ms;
  }
 private:
  void check_device() const {
    if (CurrentDevice() != device_) throw std::invalid_argument("CUDA event current-device mismatch");
  }
  void check_recorded() const {
    check_device();
    if (!recorded_) throw std::invalid_argument("CUDA event has not been recorded");
  }
  cudaEvent_t event_;
  int device_;
  bool recorded_;
};

struct CudaDims {
  dim3 block, grid;
};

CudaDims CudaOneDim(size_t size) {
  /**
   * Utility function to get cuda dimensions for 1D call
   */
  CudaDims dim;
  size_t num_blocks = (size + BASE_THREAD_NUM - 1) / BASE_THREAD_NUM;
  dim.block = dim3(BASE_THREAD_NUM, 1, 1);
  dim.grid = dim3(num_blocks, 1, 1);
  return dim;
}

#define MAX_VEC_SIZE 8
struct CudaVec {
  uint32_t size;
  int32_t data[MAX_VEC_SIZE];
};

CudaVec VecToCuda(const std::vector<int32_t>& x) {
  CudaVec shape;
  if (x.size() > MAX_VEC_SIZE) throw std::runtime_error("Exceeded CUDA supported max dimesions");
  shape.size = x.size();
  for (size_t i = 0; i < x.size(); i++) {
    shape.data[i] = x[i];
  }
  return shape;
}

////////////////////////////////////////////////////////////////////////////////
// Fill call
////////////////////////////////////////////////////////////////////////////////

__global__ void FillKernel(scalar_t* out, scalar_t val, size_t size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = val;
}

void Fill(CudaArray* out, scalar_t val) {
  CudaDims dim = CudaOneDim(out->size);
  FillKernel<<<dim.grid, dim.block>>>(out->ptr, val, out->size);
}

////////////////////////////////////////////////////////////////////////////////
// Compact and setitem cals
////////////////////////////////////////////////////////////////////////////////

// Untility function to convert contiguous index i to memory location from strides
__device__ size_t StridedIndex(size_t i, const CudaVec& shape, const CudaVec& strides,
                               size_t offset) {
  size_t idx = offset;
  for (int d = (int)shape.size - 1; d >= 0; d--) {
    idx += (i % shape.data[d]) * strides.data[d];
    i /= shape.data[d];
  }
  return idx;
}



__global__ void CompactKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                              CudaVec strides, size_t offset) {
  /**
   * The CUDA kernel for the compact opeation.  This should effectively map a single entry in the 
   * non-compact input a, to the corresponding item (at location gid) in the compact array out.
   * 
   * Args:
   *   a: CUDA pointer to a array
   *   out: CUDA point to out array
   *   size: size of out array
   *   shape: vector of shapes of a and out arrays (of type CudaVec, for past passing to CUDA kernel)
   *   strides: vector of strides of a array
   *   offset: offset of a array
   */
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;

  /// BEGIN SOLUTION
  if (gid < size) out[gid] = a[StridedIndex(gid, shape, strides, offset)];
  /// END SOLUTION
}

void Compact(const CudaArray& a, CudaArray* out, std::vector<int32_t> shape,
             std::vector<int32_t> strides, size_t offset) {
  /**
   * Compact an array in memory.  Unlike the C++ version, in CUDA this will primarily call the 
   * relevant CUDA kernel.  In this case, we illustrate how you should set this up (i.e., we give 
   * you the code for this fuction, and also the prototype for the CompactKernel() function).  For
   * the functions after this, however, you'll need to define these kernels as you see fit to 
   * execute the underlying function.
   * 
   * Args:
   *   a: non-compact represntation of the array, given as input
   *   out: compact version of the array to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *a* array (not out, which has compact strides)
   *   offset: offset of the *a* array (not out, which has zero offset, being compact)
   */

  // Nothing needs to be added here
  CudaDims dim = CudaOneDim(out->size);
  CompactKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, VecToCuda(shape),
                                         VecToCuda(strides), offset);
}


__global__ void EwiseSetitemKernel(const scalar_t* a, scalar_t* out, size_t size, CudaVec shape,
                                   CudaVec strides, size_t offset) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[StridedIndex(gid, shape, strides, offset)] = a[gid];
}

void EwiseSetitem(const CudaArray& a, CudaArray* out, std::vector<int32_t> shape,
                  std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items in a (non-compact) array using CUDA.  Yyou will most likely want to implement a
   * EwiseSetitemKernel() function, similar to those above, that will do the actual work.
   * 
   * Args:
   *   a: _compact_ array whose items will be written to out
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension for a and out
   *   strides: strides of the *out* array (not a, which has compact strides)
   *   offset: offset of the *out* array (not a, which has zero offset, being compact)
   */
  /// BEGIN SOLUTION
  CudaDims dim = CudaOneDim(a.size);
  EwiseSetitemKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, a.size, VecToCuda(shape),
                                              VecToCuda(strides), offset);
  /// END SOLUTION
}


__global__ void ScalarSetitemKernel(scalar_t val, scalar_t* out, size_t size, CudaVec shape,
                                    CudaVec strides, size_t offset) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[StridedIndex(gid, shape, strides, offset)] = val;
}

void ScalarSetitem(size_t size, scalar_t val, CudaArray* out, std::vector<int32_t> shape,
                   std::vector<int32_t> strides, size_t offset) {
  /**
   * Set items is a (non-compact) array
   * 
   * Args:
   *   size: number of elements to write in out array (note that this will note be the same as
   *         out.size, because out is a non-compact subset array);  it _will_ be the same as the 
   *         product of items in shape, but covenient to just pass it here.
   *   val: scalar value to write to
   *   out: non-compact array whose items are to be written
   *   shape: shapes of each dimension of out
   *   strides: strides of the out array
   *   offset: offset of the out array
   */
  /// BEGIN SOLUTION
  CudaDims dim = CudaOneDim(size);
  ScalarSetitemKernel<<<dim.grid, dim.block>>>(val, out->ptr, size, VecToCuda(shape),
                                               VecToCuda(strides), offset);
  /// END SOLUTION
}

////////////////////////////////////////////////////////////////////////////////
// Elementwise and scalar operations
////////////////////////////////////////////////////////////////////////////////


__global__ void EwiseAddKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] + b[gid];
}

void EwiseAdd(const CudaArray& a, const CudaArray& b, CudaArray* out) {
  /**
   * Add together two CUDA arrays.
   * Args:
   *   a: Input array 'a' to be added
   *   b: Input array 'b' to be added
   *   out: Output array to store the result of 'a + b'
   */
  CudaDims dim = CudaOneDim(out->size);

  // Kernel will execute on 'dim.grid' blocks, each containing 'dim.block' threads.
  EwiseAddKernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size);
}

__global__ void ScalarAddKernel(const scalar_t* a, scalar_t val, scalar_t* out, size_t size) {
  // Calculate the global index of the thread.
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) out[gid] = a[gid] + val;
}

void ScalarAdd(const CudaArray& a, scalar_t val, CudaArray* out) {
  /**
   * Add a scalar value to every element of a CUDA array.
   * Args:
   *   a: Input array 'a'
   *   val: Scalar value to be added
   *   out: Output array to store the result of 'a + val'
   */
  CudaDims dim = CudaOneDim(out->size);

  // Launch the ScalarAddKernel that will add the scalar 'val' to each element of array 'a', 
  // and store the result in array 'out'.
  ScalarAddKernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);
}

/**
 * In the code the follows, use the above template to create analogous elementise
 * and and scalar operators for the following functions.  See the numpy backend for
 * examples of how they should work.
 *   - EwiseMul, ScalarMul
 *   - EwiseDiv, ScalarDiv
 *   - ScalarPower
 *   - EwiseMaximum, ScalarMaximum
 *   - EwiseEq, ScalarEq
 *   - EwiseGe, ScalarGe
 *   - EwiseLog
 *   - EwiseExp
 *   - EwiseTanh
 *
 * If you implement all these naively, there will be a lot of repeated code, so
 * you are welcome (but not required), to use macros or templates to define these
 * functions (however you want to do so, as long as the functions match the proper)
 * signatures above.
 */

#define EWISE_BINARY(name, expr)                                                          \
  __global__ void Ewise##name##Kernel(const scalar_t* a, const scalar_t* b, scalar_t* out, \
                                      size_t size) {                                      \
    size_t gid = blockIdx.x * blockDim.x + threadIdx.x;                                   \
    if (gid < size) {                                                                     \
      scalar_t x = a[gid], y = b[gid];                                                    \
      out[gid] = (expr);                                                                  \
    }                                                                                     \
  }                                                                                       \
  void Ewise##name(const CudaArray& a, const CudaArray& b, CudaArray* out) {              \
    CudaDims dim = CudaOneDim(out->size);                                                 \
    Ewise##name##Kernel<<<dim.grid, dim.block>>>(a.ptr, b.ptr, out->ptr, out->size);      \
  }
#define SCALAR_BINARY(name, expr)                                                          \
  __global__ void Scalar##name##Kernel(const scalar_t* a, scalar_t y, scalar_t* out,       \
                                       size_t size) {                                     \
    size_t gid = blockIdx.x * blockDim.x + threadIdx.x;                                   \
    if (gid < size) {                                                                     \
      scalar_t x = a[gid];                                                                \
      out[gid] = (expr);                                                                  \
    }                                                                                     \
  }                                                                                       \
  void Scalar##name(const CudaArray& a, scalar_t val, CudaArray* out) {                   \
    CudaDims dim = CudaOneDim(out->size);                                                 \
    Scalar##name##Kernel<<<dim.grid, dim.block>>>(a.ptr, val, out->ptr, out->size);       \
  }
#define EWISE_UNARY(name, expr)                                                            \
  __global__ void Ewise##name##Kernel(const scalar_t* a, scalar_t* out, size_t size) {     \
    size_t gid = blockIdx.x * blockDim.x + threadIdx.x;                                   \
    if (gid < size) {                                                                     \
      scalar_t x = a[gid];                                                                \
      out[gid] = (expr);                                                                  \
    }                                                                                     \
  }                                                                                       \
  void Ewise##name(const CudaArray& a, CudaArray* out) {                                  \
    CudaDims dim = CudaOneDim(out->size);                                                 \
    Ewise##name##Kernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size);             \
  }

EWISE_BINARY(Mul, x * y)
SCALAR_BINARY(Mul, x * y)
EWISE_BINARY(Div, x / y)
SCALAR_BINARY(Div, x / y)
SCALAR_BINARY(Power, powf(x, y))
EWISE_BINARY(Maximum, fmaxf(x, y))
SCALAR_BINARY(Maximum, fmaxf(x, y))
EWISE_BINARY(Eq, (scalar_t)(x == y))
SCALAR_BINARY(Eq, (scalar_t)(x == y))
EWISE_BINARY(Ge, (scalar_t)(x >= y))
SCALAR_BINARY(Ge, (scalar_t)(x >= y))
EWISE_UNARY(Log, logf(x))
EWISE_UNARY(Exp, expf(x))
EWISE_UNARY(Tanh, tanhf(x))
EWISE_UNARY(Sin, sinf(x))
EWISE_UNARY(Cos, cosf(x))
EWISE_UNARY(Floor, floorf(x))

////////////////////////////////////////////////////////////////////////////////
// Matrix multiplication
////////////////////////////////////////////////////////////////////////////////

#define MM_BLOCK 16

__global__ void MatmulKernel(const scalar_t* a, const scalar_t* b, scalar_t* out, uint32_t M,
                             uint32_t N, uint32_t P) {
  // Shared-memory tiled matmul: each block cooperatively fetches MM_BLOCK x MM_BLOCK tiles
  // of a and b, and each thread computes one output entry.
  __shared__ scalar_t sa[MM_BLOCK][MM_BLOCK];
  __shared__ scalar_t sb[MM_BLOCK][MM_BLOCK];
  uint32_t row = blockIdx.y * MM_BLOCK + threadIdx.y;
  uint32_t col = blockIdx.x * MM_BLOCK + threadIdx.x;
  scalar_t acc = 0;
  for (uint32_t k0 = 0; k0 < N; k0 += MM_BLOCK) {
    uint32_t ka = k0 + threadIdx.x, kb = k0 + threadIdx.y;
    sa[threadIdx.y][threadIdx.x] = (row < M && ka < N) ? a[(size_t)row * N + ka] : 0;
    sb[threadIdx.y][threadIdx.x] = (kb < N && col < P) ? b[(size_t)kb * P + col] : 0;
    __syncthreads();
    for (int k = 0; k < MM_BLOCK; k++) acc += sa[threadIdx.y][k] * sb[k][threadIdx.x];
    __syncthreads();
  }
  if (row < M && col < P) out[(size_t)row * P + col] = acc;
}

void Matmul(const CudaArray& a, const CudaArray& b, CudaArray* out, uint32_t M, uint32_t N,
            uint32_t P) {
  /**
   * Multiply two (compact) matrices into an output (also comapct) matrix.  You will want to look
   * at the lecture and notes on GPU-based linear algebra to see how to do this.  Since ultimately
   * mugrade is just evaluating correctness, you _can_ implement a version that simply parallelizes
   * over (i,j) entries in the output array.  However, to really get the full benefit of this
   * problem, we would encourage you to use cooperative fetching, shared memory register tiling, 
   * and other ideas covered in the class notes.  Note that unlike the tiled matmul function in
   * the CPU backend, here you should implement a single function that works across all size
   * matrices, whether or not they are a multiple of a tile size.  As with previous CUDA
   * implementations, this function here will largely just set up the kernel call, and you should
   * implement the logic in a separate MatmulKernel() call.
   * 
   *
   * Args:
   *   a: compact 2D array of size m x n
   *   b: comapct 2D array of size n x p
   *   out: compact 2D array of size m x p to write the output to
   *   M: rows of a / out
   *   N: columns of a / rows of b
   *   P: columns of b / out
   */

  /// BEGIN SOLUTION
  dim3 block(MM_BLOCK, MM_BLOCK);
  dim3 grid((P + MM_BLOCK - 1) / MM_BLOCK, (M + MM_BLOCK - 1) / MM_BLOCK);
  MatmulKernel<<<grid, block>>>(a.ptr, b.ptr, out->ptr, M, N, P);
  /// END SOLUTION
}

////////////////////////////////////////////////////////////////////////////////
// Max and sum reductions
////////////////////////////////////////////////////////////////////////////////

__global__ void ReduceMaxKernel(const scalar_t* a, scalar_t* out, size_t size,
                                size_t reduce_size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) {
    const scalar_t* row = a + gid * reduce_size;
    scalar_t v = row[0];
    for (size_t j = 1; j < reduce_size; j++) v = fmaxf(v, row[j]);
    out[gid] = v;
  }
}

__global__ void ReduceSumKernel(const scalar_t* a, scalar_t* out, size_t size,
                                size_t reduce_size) {
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < size) {
    const scalar_t* row = a + gid * reduce_size;
    scalar_t v = 0;
    for (size_t j = 0; j < reduce_size; j++) v += row[j];
    out[gid] = v;
  }
}

void ReduceMax(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  /**
   * Reduce by taking maximum over `reduce_size` contiguous blocks.  Even though it is inefficient,
   * for simplicity you can perform each reduction in a single CUDA thread.
   * 
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   redice_size: size of the dimension to reduce over
   */
  /// BEGIN SOLUTION
  CudaDims dim = CudaOneDim(out->size);
  ReduceMaxKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, reduce_size);
  /// END SOLUTION
}



void ReduceSum(const CudaArray& a, CudaArray* out, size_t reduce_size) {
  /**
   * Reduce by taking summation over `reduce_size` contiguous blocks.  Again, for simplicity you 
   * can perform each reduction in a single CUDA thread.
   * 
   * Args:
   *   a: compact array of size a.size = out.size * reduce_size to reduce over
   *   out: compact array to write into
   *   redice_size: size of the dimension to reduce over
   */
  /// BEGIN SOLUTION
  CudaDims dim = CudaOneDim(out->size);
  ReduceSumKernel<<<dim.grid, dim.block>>>(a.ptr, out->ptr, out->size, reduce_size);
  /// END SOLUTION
}

}  // namespace cuda
}  // namespace needle

PYBIND11_MODULE(ndarray_backend_cuda, m) {
  namespace py = pybind11;
  using namespace needle;
  using namespace cuda;

  m.attr("__device_name__") = "cuda";
  m.attr("__tile_size__") = TILE;
  m.def("synchronize", [] {
    CheckCuda(cudaGetLastError());
    CheckCuda(cudaDeviceSynchronize());
  },
        py::call_guard<py::gil_scoped_release>());
  m.def("profiler_start", [] { CheckCuda(cudaProfilerStart()); });
  m.def("profiler_stop", [] { CheckCuda(cudaProfilerStop()); });
  m.def("allocation_stats", [] {
    auto d = AllocationStatsDict(CudaStats(CurrentDevice())->snapshot());
    d["device_id"] = CurrentDevice();
    return d;
  });
  m.def("reset_peak_allocation_stats", [] {
    auto d = AllocationStatsDict(CudaStats(CurrentDevice())->reset_peak());
    d["device_id"] = CurrentDevice();
    return d;
  });
  m.def("memory_info", [] {
    size_t free, total;
    CheckCuda(cudaMemGetInfo(&free, &total));
    py::dict d;
    d["device_id"] = CurrentDevice();
    d["free_bytes"] = free;
    d["total_bytes"] = total;
    return d;
  });
  py::class_<CudaEvent>(m, "Event")
      .def(py::init<>())
      .def("record", &CudaEvent::record)
      .def("synchronize", &CudaEvent::synchronize, py::call_guard<py::gil_scoped_release>())
      .def("query", &CudaEvent::query)
      .def("elapsed_ms", &CudaEvent::elapsed_ms);

  py::class_<CudaArray>(m, "Array")
      .def(py::init<size_t>(), py::return_value_policy::take_ownership)
      .def_readonly("size", &CudaArray::size)
      .def("ptr", &CudaArray::ptr_as_int);

  // return numpy array, copying from CPU
  m.def("to_numpy", [](const CudaArray& a, std::vector<size_t> shape, std::vector<size_t> strides,
                       size_t offset) {
    std::vector<size_t> numpy_strides = strides;
    std::transform(numpy_strides.begin(), numpy_strides.end(), numpy_strides.begin(),
                   [](size_t& c) { return c * ELEM_SIZE; });

    // copy memory to host
    scalar_t* host_ptr = (scalar_t*)std::malloc(a.size * ELEM_SIZE);
    if (host_ptr == 0) throw std::bad_alloc();
    cudaError_t err = cudaMemcpy(host_ptr, a.ptr, a.size * ELEM_SIZE, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));

    // return numpy array
    py::capsule deallocate_buffer(host_ptr, [](void* p) { free(p); });
    return py::array_t<scalar_t>(shape, numpy_strides, host_ptr + offset, deallocate_buffer);
  });

  // copy numpy array to GPU
  m.def("from_numpy", [](py::array_t<scalar_t> a, CudaArray* out) {
    cudaError_t err =
        cudaMemcpy(out->ptr, a.request().ptr, out->size * ELEM_SIZE, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  });

  m.def("fill", Fill);
  m.def("compact", Compact);
  m.def("ewise_setitem", EwiseSetitem);
  m.def("scalar_setitem", ScalarSetitem);
  m.def("ewise_add", EwiseAdd);
  m.def("scalar_add", ScalarAdd);

  m.def("ewise_mul", EwiseMul);
  m.def("scalar_mul", ScalarMul);
  m.def("ewise_div", EwiseDiv);
  m.def("scalar_div", ScalarDiv);
  m.def("scalar_power", ScalarPower);

  m.def("ewise_maximum", EwiseMaximum);
  m.def("scalar_maximum", ScalarMaximum);
  m.def("ewise_eq", EwiseEq);
  m.def("scalar_eq", ScalarEq);
  m.def("ewise_ge", EwiseGe);
  m.def("scalar_ge", ScalarGe);

  m.def("ewise_log", EwiseLog);
  m.def("ewise_exp", EwiseExp);
  m.def("ewise_tanh", EwiseTanh);
  m.def("ewise_sin", EwiseSin);
  m.def("ewise_cos", EwiseCos);
  m.def("ewise_floor", EwiseFloor);

  m.def("matmul", Matmul);

  m.def("reduce_max", ReduceMax);
  m.def("reduce_sum", ReduceSum);
}
