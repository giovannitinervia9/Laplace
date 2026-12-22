// The scaled-score refusal on CUDA for finite mixtures of 3 or more components, and the device launch error check.

#include "regime_k_common.hpp"

#include <laplace/core/device_stack.hpp>
#include <laplace/engine/detail/recursion_passes.hpp>

#include <Kokkos_Core.hpp>

#include <stdexcept>

using namespace regime_k_test;

#if defined(KOKKOS_ENABLE_CUDA)
namespace regime_k_launch_test {

void launch_large_frame(int n) {
  Kokkos::View<double*> out("launch_large_frame_out", 4);
  laplace::detail_device_stack::clear_device_launch_error();
  Kokkos::parallel_for(
      "launch_large_frame", Kokkos::RangePolicy<>(0, 4), KOKKOS_LAMBDA(const int i) {
        double big[90000];
        for (int j = 0; j < n; ++j) big[j] = static_cast<double>(i + j);
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += big[(j * 7919) % n];
        out(i) = s;
      });
  laplace::detail_device_stack::check_device_launch("launch_large_frame");
  Kokkos::fence();
}

}  // namespace regime_k_launch_test
#endif

TEST_CASE("engine regime: the scaled score of a mixture of 3 or more components is refused where it is not compiled") {
  le::row_model m =
      le::build_row_model(regime_k_spec(3, read_data("engine_regime_k3_inner_data.csv")), poisson_mixture3::n_params);
  CHECK(m.rec.score_power == 0.0);
  CHECK_NOTHROW(le::detail_recursion::check_score_scaling<poisson_mixture3>(m));
  m.rec.score_power = 0.5;
  const bool compiled3 = le::detail_recursion::score_scaling_compiled<poisson_mixture3>();
  if (compiled3) {
    CHECK_NOTHROW(le::detail_recursion::check_score_scaling<poisson_mixture3>(m));
  } else {
    CHECK_THROWS_AS(le::detail_recursion::check_score_scaling<poisson_mixture3>(m), std::invalid_argument);
  }
  const bool compiled_po = le::detail_recursion::score_scaling_compiled<ld::poisson_distrib>();
  const bool compiled2 = le::detail_recursion::score_scaling_compiled<regime_test::poisson_mixture>();
  CHECK(compiled_po);
  CHECK(compiled2);
}

#if defined(KOKKOS_ENABLE_CUDA)
TEST_CASE("engine recursion: a launch the device refuses is reported") {
  CHECK_THROWS_AS(regime_k_launch_test::launch_large_frame(90000), std::runtime_error);
}
#else
TEST_CASE("engine recursion: the launch check does nothing on the host") {
  CHECK_NOTHROW(laplace::detail_device_stack::clear_device_launch_error());
  CHECK_NOTHROW(laplace::detail_device_stack::check_device_launch("host_launch"));
}
#endif
