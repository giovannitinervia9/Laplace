// Tests the stack-frame helpers in row_model.hpp: power_of_two_above and, on CUDA, reading a
// kernel's local-memory frame size through Kokkos's internal launch API.
#include <doctest/doctest.h>

#include <laplace/core/device_stack.hpp>
#include <laplace/engine/row_model.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <type_traits>

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace laplace_test_stack_frame {

struct known_frame_kernel {
  Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space> out;
  int k;
  KOKKOS_FUNCTION void operator()(const int i) const {
    volatile double a[512];  // 4096 bytes in local memory: the index below is not known at compile time
    for (int j = 0; j < 512; ++j) a[j] = static_cast<double>(i + j);
    out(i) = a[(i * 7 + k) % 512];
  }
};

void run_known_frame_kernel(const Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space>& out, int k) {
  Kokkos::parallel_for("laplace::test::known_frame_kernel",
                       Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, out.extent_int(0)),
                       known_frame_kernel{out, k});
  Kokkos::fence();
}

}  // namespace laplace_test_stack_frame

TEST_CASE("engine stack frames: power_of_two_above") {
  using laplace::engine::detail_scratch::power_of_two_above;
  CHECK(power_of_two_above(1) == 1);
  CHECK(power_of_two_above(2) == 2);
  CHECK(power_of_two_above(3) == 4);
  CHECK(power_of_two_above(5) == 8);
  CHECK(power_of_two_above(4096) == 4096);
  CHECK(power_of_two_above(4097) == 8192);
  CHECK(power_of_two_above(17568) == 32768);
}

TEST_CASE("engine stack frames: the kernel's own frame is read through Kokkos") {
  Kokkos::View<double*, Kokkos::DefaultExecutionSpace::memory_space> out("out", 64);
  laplace_test_stack_frame::run_known_frame_kernel(out, 3);
  const auto host_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int i = 0; i < 64; ++i) {
    CHECK(host_out(i) == static_cast<double>(i + (i * 7 + 3) % 512));
  }
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Cuda>) {
    // The kernel holds 512 doubles in local memory, so its frame is at least 4096 bytes; a Kokkos
    // release that changes the internal API read by cuda_range_kernel_local_bytes makes this 0 and fails here.
    const std::size_t f =
        laplace::engine::detail_scratch::cuda_range_kernel_local_bytes<laplace_test_stack_frame::known_frame_kernel>();
    MESSAGE("local bytes of the known kernel: ", f);
    CHECK(f >= 4096);
  }
#endif
}

TEST_CASE("engine stack frames: a raised stack limit is kept and released") {
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Cuda>) {
    laplace::release_device_stack_reservation();  // start from no raise in force
    std::size_t before = 0;
    cudaDeviceGetLimit(&before, cudaLimitStackSize);
    const std::size_t want = before < 32768 ? 32768 : 2 * before;
    laplace::detail_device_stack::raise_device_stack(want);
    std::size_t raised = 0;
    cudaDeviceGetLimit(&raised, cudaLimitStackSize);
    CHECK(raised >= want);
    laplace::detail_device_stack::raise_device_stack(1024);  // never lowered
    std::size_t kept = 0;
    cudaDeviceGetLimit(&kept, cudaLimitStackSize);
    CHECK(kept == raised);
    CHECK(laplace::release_device_stack_reservation());
    std::size_t after = 0;
    cudaDeviceGetLimit(&after, cudaLimitStackSize);
    CHECK(after == before);
    CHECK_FALSE(laplace::release_device_stack_reservation());  // nothing left to release
  }
#else
  CHECK_FALSE(laplace::release_device_stack_reservation());
#endif
}
