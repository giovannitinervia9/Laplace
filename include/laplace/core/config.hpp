// Laplace: configuration shared by every layer.
//
// Every per-observation function (special functions, links, families,
// parameter maps, bases, penalties) is callable inside a Kokkos kernel, on the
// host and on the device. Such functions are marked LAPLACE_HD, throw no
// exception, allocate no memory, and use only Laplace's own implementations of
// the special functions (never the host libm or the CUDA built-ins), so that
// the same source gives the same result on every platform.
//
// Functions are templates on the scalar type; only double is validated for
// now.
#pragma once

#include <Kokkos_Macros.hpp>

#define LAPLACE_HD KOKKOS_INLINE_FUNCTION
#define LAPLACE_HD_FORCEINLINE KOKKOS_FORCEINLINE_FUNCTION
// A host and device function that is never inlined: compiled once per instantiation and called, not copied
// into every kernel that calls it (the engine's smooth-node paths, which do not depend on the distrib).
#if defined(__CUDACC__)
#define LAPLACE_HD_NOINLINE __host__ __device__ __noinline__
#elif defined(_MSC_VER)
#define LAPLACE_HD_NOINLINE __declspec(noinline)
#else
#define LAPLACE_HD_NOINLINE __attribute__((noinline))
#endif

// The lambda of a kernel written in a header, for the default execution space. With CUDA it runs on the device
// only. nvcc wraps a host and device lambda, such as KOKKOS_LAMBDA, in a type whose copy and destructor go
// through function pointers that every translation unit keeps for itself. The linker joins the copies of one
// kernel compiled in several units, so a unit can end up calling a pointer that only another unit has set, and
// the process stops. A lambda for the device alone is stored by value, without pointers. A kernel that may also
// run on the host in a CUDA build is a named function object.
#if defined(KOKKOS_ENABLE_CUDA)
#define LAPLACE_KERNEL_LAMBDA [=] __device__
#else
#define LAPLACE_KERNEL_LAMBDA KOKKOS_LAMBDA
#endif

// A table in device constant memory. With relocatable device code (-rdc) all
// units form one device program with one 64 KB constant bank, so the table is
// inline: one copy per program. Without it nvcc rejects an inline __constant__
// variable, and every unit has its own static copy.
#if defined(__CUDACC_RDC__)
#define LAPLACE_DEVICE_TABLE inline __constant__
#else
#define LAPLACE_DEVICE_TABLE static __constant__
#endif

// A table in ordinary device global memory, read through the caches. The
// constant bank is one 64 KB resource for the whole device program and it is
// nearly full, so a table of several kilobytes goes here instead. It is also
// the better place for a table whose index differs from thread to thread: the
// constant bank serves one address per cycle and serializes a divergent read,
// while a global read of a few kilobytes is served by the caches.
#if defined(__CUDACC_RDC__)
#define LAPLACE_DEVICE_GLOBAL_TABLE inline __device__ const
#else
#define LAPLACE_DEVICE_GLOBAL_TABLE static __device__ const
#endif

namespace laplace {

// The scalar type validated today.
using real = double;

}  // namespace laplace
