// Laplace: the device's per-thread stack reservation and launch error check.
//
// On CUDA the driver reserves each thread's stack (cudaLimitStackSize) for every resident thread. A kernel whose
// frame exceeds the limit makes the driver resize that reservation at every launch, so the engine raises the limit
// once, before an outer pass on the stack route, and keeps it raised across passes and models: process-wide state,
// held by the driver. The driver also grows the limit by itself, for good, when it launches a kernel whose frame
// exceeds it (a scratch-route kernel too), so release_device_stack_reservation() puts the limit back to CUDA's
// default whoever raised it; Laplace also calls it where a large device allocation finds the free memory short.
// clear_device_launch_error() and check_device_launch() bracket a kernel launch so that a launch refused by the
// device throws std::runtime_error instead of silently leaving the outputs unchanged.
//
// Host-only code. CUDA is used where KOKKOS_ENABLE_CUDA is defined, or LAPLACE_DEVICE_STACK_CUDA in a translation
// unit that includes the CUDA runtime without Kokkos; elsewhere every function does nothing.
#pragma once

#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>

// Kokkos's configuration first, so that every translation unit of one build compiles the same version of these inline
// functions whatever it included before this header (a unit that saw no Kokkos header compiled the host version, and
// the linker kept one of the two).
#if __has_include(<Kokkos_Macros.hpp>)
#include <Kokkos_Macros.hpp>
#endif

#if defined(KOKKOS_ENABLE_CUDA) || defined(LAPLACE_DEVICE_STACK_CUDA)
#include <cuda_runtime_api.h>
#define LAPLACE_DEVICE_STACK_HAS_CUDA 1
#endif

namespace laplace {

namespace detail_device_stack {

// CUDA's documented default of cudaLimitStackSize, the value the release puts back.
inline constexpr std::size_t cuda_default_stack_bytes = 1024;

// Serializes reading and setting the limit: the limit itself, held by the driver, is the process-wide record.
inline std::mutex& stack_lock() {
  static std::mutex m;
  return m;
}

// Raises the device's stack limit to `bytes` where it is lower; never lowers it.
inline void raise_device_stack(std::size_t bytes) {
#if defined(LAPLACE_DEVICE_STACK_HAS_CUDA)
  const std::lock_guard<std::mutex> g(stack_lock());
  std::size_t lim = 0;
  if (cudaDeviceGetLimit(&lim, cudaLimitStackSize) != cudaSuccess || lim >= bytes) return;
  cudaDeviceSetLimit(cudaLimitStackSize, bytes);
#else
  (void)bytes;
#endif
}

// Forgets the runtime's last error, so that check_device_launch() reads the error of the launch between the two.
inline void clear_device_launch_error() {
#if defined(LAPLACE_DEVICE_STACK_HAS_CUDA)
  (void)cudaGetLastError();
#endif
}

// Throws std::runtime_error when the kernel launched since clear_device_launch_error() was refused by the device.
// Kokkos reads that error only with KOKKOS_ENABLE_DEBUG_BOUNDS_CHECK; without this check the kernel's outputs would
// keep their initial values.
inline void check_device_launch(const char* kernel) {
#if defined(LAPLACE_DEVICE_STACK_HAS_CUDA)
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("laplace: the device refused to launch the kernel ") +
                             (kernel ? kernel : "") + ": " + cudaGetErrorString(e) +
                             " (a CUDA thread may have at most 512 KB of local memory)");
#else
  (void)kernel;
#endif
}

}  // namespace detail_device_stack

/**
 * \ingroup engine_row_kernels
 * \brief Gives back the device memory that a raised per-thread stack limit holds.
 *
 * On a CUDA device the engine raises the per-thread stack limit (`cudaLimitStackSize`) once before an outer pass whose
 * kernel needs more, and keeps it raised for later passes and later models, so that the driver does not resize the
 * reservation at every launch. The driver holds that limit for every resident thread: a limit of 16 KB holds about
 * 1.4 GB on a card with 86016 resident threads. The driver also raises the limit by itself, and keeps it raised, when
 * it launches any kernel whose frame exceeds it. This function waits for the device to finish its work and puts the
 * limit back to CUDA's default of 1024 bytes when it is above it, whoever raised it, which releases the reservation.
 * The next outer pass that needs the larger limit raises it again, at a one-time cost (28 ms measured for 16 KB,
 * 111 ms for 64 KB).
 *
 * Laplace calls it itself where a large device allocation (the scratch buffers of the engine's kernels, the device
 * block of the supernodal factorization) finds the free memory short. Call it after a fit when the device memory is
 * wanted for other work. It does nothing on the host, on a device that is not CUDA, and when the limit is at the
 * default.
 *
 * \return Whether a raised limit was put back.
 */
inline bool release_device_stack_reservation() {
#if defined(LAPLACE_DEVICE_STACK_HAS_CUDA)
  const std::lock_guard<std::mutex> g(detail_device_stack::stack_lock());
  std::size_t lim = 0;
  if (cudaDeviceGetLimit(&lim, cudaLimitStackSize) != cudaSuccess ||
      lim <= detail_device_stack::cuda_default_stack_bytes)
    return false;
  cudaDeviceSynchronize();
  return cudaDeviceSetLimit(cudaLimitStackSize, detail_device_stack::cuda_default_stack_bytes) == cudaSuccess;
#else
  return false;
#endif
}

}  // namespace laplace
