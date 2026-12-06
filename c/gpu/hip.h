#ifndef GPU_HIP_H
#define GPU_HIP_H

#include <hip/hip_runtime.h>
// hip_runtime.h includes hip_runtime_api.h but include the latter manually too to help linters.
#include <hip/hip_runtime_api.h>  // IWYU pragma: export
#include <hip/hip_complex.h>

// hipBlas v3 (rocm-7) removed hipblas complex types in favor of hipComplex.
// Older versions may still need the old types.
#include <hipblas/hipblas-version.h>
#if hipblasVersionMajor >= 3
        #include <hipblas/hipblas.h>
        #define gpublasDoubleComplex hipDoubleComplex
        #define gpublasComplex hipComplex
#else
        // Tell hipblas to internally use the new types if they are available.
        // Our own typedefs still use the old types. Slightly confusing but has worked so far.
        // Remove when dropping support for rocm < 7
        #define ROCM_MATHLIBS_API_USE_HIP_COMPLEX
        #include <hipblas/hipblas.h>
        #define gpublasDoubleComplex hipblasDoubleComplex
        #define gpublasComplex hipblasComplex
#endif

#define gpuMemcpyKind             hipMemcpyKind
#define gpuMemcpyDeviceToHost     hipMemcpyDeviceToHost
#define gpuMemcpyHostToDevice     hipMemcpyHostToDevice
#define gpuMemcpyDeviceToDevice   hipMemcpyDeviceToDevice
#define gpuSuccess                hipSuccess
#define gpuEventDefault           hipEventDefault
#define gpuEventBlockingSync      hipEventBlockingSync
#define gpuEventDisableTiming     hipEventDisableTiming

#define gpuStream_t               hipStream_t
#define gpuEvent_t                hipEvent_t
#define gpuError_t                hipError_t
#define gpuDeviceProp             hipDeviceProp_t
#define gpuPointerAttributes      hipPointerAttribute_t
#define gpuPointerGetAttributes   hipPointerGetAttributes
#define gpuMemoryTypeHost         hipMemoryTypeHost
#define gpuMemoryTypeDevice       hipMemoryTypeDevice

#ifdef __cplusplus
#define gpuDoubleComplex          XXXhipDoubleComplex
#define gpuFloatComplex           XXXhipFloatComplex
#define gpuCreal                  XXXhipCreal
#define gpuCimag                  XXXhipCimag
#define gpuCadd                   XXXhipCadd
#define gpuCaddf                  XXXhipCaddf
#define gpuCsub                   XXXhipCsub
#define gpuCsubf                  XXXhipCsubf
#define gpuCmul                   XXXhipCmul
#define gpuCmulf                  XXXhipCmulf
#define gpuConj                   XXXhipConj
#else
#define gpuDoubleComplex          hipDoubleComplex
#define gpuFloatComplex           hipFloatComplex
#define gpuCreal                  hipCreal
#define gpuCimag                  hipCimag
#define gpuCadd                   hipCadd
#define gpuCaddf                  hipCaddf
#define gpuCsub                   hipCsub
#define gpuCsubf                  hipCsubf
#define gpuCmul                   hipCmul
#define gpuCmulf                  hipCmulf
#define gpuConj                   hipConj
#endif

#define make_gpuDoubleComplex     make_hipDoubleComplex
#define make_gpuFloatComplex      make_hipFloatComplex

#ifdef __cplusplus
struct XXXhipDoubleComplex
{
   union
   {
      hipDoubleComplex number;
      struct
      {
        double x;
        double y;
      };
   };
   __host__ __device__ XXXhipDoubleComplex(const double& x, const double& y) : x(x), y(y) {};
   __host__ __device__ XXXhipDoubleComplex(const hipDoubleComplex& number) : number(number) {};
   //__host__ __device__ operator=(const XXXhipDoubleComplex& other) { this.number = other.number; }
   __host__ __device__ XXXhipDoubleComplex() {};
};


struct XXXhipFloatComplex
{
   union
   {
      hipFloatComplex number;
      struct
      {
        float x;
        float y;
      };
   };
   __host__ __device__ XXXhipFloatComplex(const float& x, const float& y) : x(x), y(y) {};
   __host__ __device__ XXXhipFloatComplex(const hipFloatComplex& number) : number(number) {};
   __host__ __device__ XXXhipFloatComplex() {};
};


__host__ __device__ static __inline__ double XXXhipCreal(XXXhipDoubleComplex z)
{
    return hipCreal(z.number);
}

__host__ __device__ static __inline__ double XXXhipCimag(XXXhipDoubleComplex z)
{
    return hipCimag(z.number);
}

__host__ __device__ static __inline__ XXXhipDoubleComplex XXXhipCadd(XXXhipDoubleComplex z1,
                                                          XXXhipDoubleComplex z2)
{
    return XXXhipDoubleComplex(hipCadd(z1.number, z2.number));
}

__host__ __device__ static __inline__ XXXhipFloatComplex XXXhipCaddf(XXXhipFloatComplex z1,
                                                                     XXXhipFloatComplex z2)
{
    return XXXhipFloatComplex(hipCaddf(z1.number, z2.number));
}

__host__ __device__ static __inline__ XXXhipFloatComplex XXXhipCmulf(XXXhipFloatComplex z1,
                                                                     XXXhipFloatComplex z2)
{
    return XXXhipFloatComplex(hipCmulf(z1.number, z2.number));
}

__host__ __device__ static __inline__ XXXhipFloatComplex XXXhipCsubf(XXXhipFloatComplex z1,
                                                                     XXXhipFloatComplex z2)
{
    return XXXhipFloatComplex(hipCsubf(z1.number, z2.number));
}


__host__ __device__ static __inline__ XXXhipDoubleComplex XXXhipCmul(XXXhipDoubleComplex z1,
                                                                     XXXhipDoubleComplex z2)
{
    return XXXhipDoubleComplex(hipCmul(z1.number, z2.number));
}

__host__ __device__ static __inline__ XXXhipDoubleComplex XXXhipCsub(XXXhipDoubleComplex z1,
                                                                     XXXhipDoubleComplex z2)
{
    return XXXhipDoubleComplex(hipCsub(z1.number, z2.number));
}

__host__ __device__ static __inline__ XXXhipDoubleComplex XXXhipConj(XXXhipDoubleComplex z1)
{
    return XXXhipDoubleComplex(hipConj(z1.number));
}
#endif


#define gpuGetLastError()         hipGetLastError()
#define gpuCheckLastError()       gpuSafeCall(hipGetLastError())
#define gpuGetErrorString(err)    hipGetErrorString(err)

#define gpuSetDevice(id)          gpuSafeCall(hipSetDevice(id))
#define gpuGetDevice(dev)         gpuSafeCall(hipGetDevice(dev))
#define gpuGetDeviceProperties(prop, dev) \
        gpuSafeCall(hipGetDeviceProperties(prop, dev))
#define gpuDeviceSynchronize()    gpuSafeCall(hipDeviceSynchronize())

#define gpuFree(p)                if ((p) != nullptr) gpuSafeCall(hipFree(p))
#define gpuFreeHost(p)            if ((p) != nullptr) gpuSafeCall(hipHostFree(p))
#define gpuMalloc(pp, size)       gpuSafeCall(hipMalloc((void**) (pp), size))
#define gpuHostAlloc(pp, size) \
        gpuSafeCall(hipHostMalloc((void**) (pp), size, hipHostMallocPortable))
#define gpuMemcpy(dst, src, count, kind) \
        gpuSafeCall(hipMemcpy(dst, src, count, kind))
#define gpuMemcpyAsync(dst, src, count, kind, stream) \
        gpuSafeCall(hipMemcpyAsync(dst, src, count, kind, stream))

#define gpuStreamCreate(stream)   gpuSafeCall(hipStreamCreate(stream))
#define gpuStreamDestroy(stream)  gpuSafeCall(hipStreamDestroy(stream))
#define gpuStreamWaitEvent(stream, event, flags) \
        gpuSafeCall(hipStreamWaitEvent(stream, event, flags))
#define gpuStreamSynchronize(stream) \
        gpuSafeCall(hipStreamSynchronize(stream))

#define gpuLaunchHostFunc(stream, fn, userData) \
        gpuSafeCall(hipLaunchHostFunc(stream, fn, userData))

#define gpuEventCreate(event)     gpuSafeCall(hipEventCreate(event))
#define gpuEventCreateWithFlags(event, flags) \
        gpuSafeCall(hipEventCreateWithFlags(event, flags))
#define gpuEventDestroy(event)    gpuSafeCall(hipEventDestroy(event))
#define gpuEventQuery(event)      hipEventQuery(event)
#define gpuEventRecord(event, stream) \
        gpuSafeCall(hipEventRecord(event, stream))
#define gpuEventSynchronize(event) \
        gpuSafeCall(hipEventSynchronize(event))
#define gpuEventElapsedTime(ms, start, end) \
        gpuSafeCall(hipEventElapsedTime(ms, start, end))

#define gpuLaunchKernel(kernel, dimGrid, dimBlock, shared, stream, ...) \
        kernel<<<dimGrid, dimBlock, shared, stream>>>(__VA_ARGS__)

#define gpublasStatus_t           hipblasStatus_t
#define gpublasHandle_t           hipblasHandle_t
#define gpublasOperation_t        hipblasOperation_t
#define gpublasDiagType_t         hipblasDiagType_t
#define gpublasFillMode_t         hipblasFillMode_t
#define gpublasPointerMode_t      hipblasPointerMode_t
#define gpublasSideMode_t         hipblasSideMode_t

#define gpublasCreate             hipblasCreate
#define gpublasGetStream          hipblasGetStream
#define gpublasSetStream          hipblasSetStream
#define gpublasGetPointerMode     hipblasGetPointerMode
#define gpublasSetPointerMode     hipblasSetPointerMode
#define gpublasGetMatrixAsync     hipblasGetMatrixAsync
#define gpublasSetMatrixAsync     hipblasSetMatrixAsync
#define gpublasDsyrk              hipblasDsyrk
#define gpublasDsyr2k             hipblasDsyr2k
#define gpublasDscal              hipblasDscal
#define gpublasZscal              hipblasZscal
#define gpublasDgemm              hipblasDgemm
#define gpublasZgemm              hipblasZgemm
#define gpublasDtrmm              hipblasDtrmm
#define gpublasZtrmm              hipblasZtrmm
#define gpublasDgemv              hipblasDgemv
#define gpublasZgemv              hipblasZgemv
#define gpublasDaxpy              hipblasDaxpy
#define gpublasZaxpy              hipblasZaxpy
#define gpublasZherk              hipblasZherk
#define gpublasZher2k             hipblasZher2k
#define gpublasDdot               hipblasDdot
#define gpublasZdotc              hipblasZdotc
#define gpublasZdotu              hipblasZdotu
#define gpublasSsyr2k             hipblasSsyr2k
#define gpublasCher2k             hipblasCher2k

#define GPUBLAS_OP_N                     HIPBLAS_OP_N
#define GPUBLAS_OP_T                     HIPBLAS_OP_T
#define GPUBLAS_OP_C                     HIPBLAS_OP_C
#define GPUBLAS_SIDE_LEFT                HIPBLAS_SIDE_LEFT
#define GPUBLAS_SIDE_RIGHT               HIPBLAS_SIDE_RIGHT
#define GPUBLAS_FILL_MODE_LOWER          HIPBLAS_FILL_MODE_LOWER
#define GPUBLAS_FILL_MODE_UPPER          HIPBLAS_FILL_MODE_UPPER
#define GPUBLAS_DIAG_NON_UNIT            HIPBLAS_DIAG_NON_UNIT
#define GPUBLAS_DIAG_UNIT                HIPBLAS_DIAG_UNIT
#define GPUBLAS_POINTER_MODE_HOST        HIPBLAS_POINTER_MODE_HOST
#define GPUBLAS_STATUS_SUCCESS           HIPBLAS_STATUS_SUCCESS
#define GPUBLAS_STATUS_NOT_INITIALIZED   HIPBLAS_STATUS_NOT_INITIALIZED
#define GPUBLAS_STATUS_ALLOC_FAILED      HIPBLAS_STATUS_ALLOC_FAILED
#define GPUBLAS_STATUS_INVALID_VALUE     HIPBLAS_STATUS_INVALID_VALUE
#define GPUBLAS_STATUS_ARCH_MISMATCH     HIPBLAS_STATUS_ARCH_MISMATCH
#define GPUBLAS_STATUS_MAPPING_ERROR     HIPBLAS_STATUS_MAPPING_ERROR
#define GPUBLAS_STATUS_EXECUTION_FAILED  HIPBLAS_STATUS_EXECUTION_FAILED
#define GPUBLAS_STATUS_INTERNAL_ERROR    HIPBLAS_STATUS_INTERNAL_ERROR

#endif
