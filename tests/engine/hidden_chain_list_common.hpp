// The passes of a hidden Markov chain under the two laws that the lists give them: the mixture itself
// (recursive_distrib_list) and chain_law over it (hidden_chain_distrib_list), called at one number of linear predictors.
#pragma once

#include "recursion_outer4_common.hpp"
#include "regime_common.hpp"
#include "regime_k_common.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace hidden_chain_test {

namespace le = laplace::engine;
namespace lr = laplace::engine::detail_recursion;
using regime_test::poisson_chain;
using regime_test::poisson_mixture;
using device_vector = Kokkos::View<double*, le::row_model_view::mem>;


// N coordinates of ordinary size
inline device_vector coordinates(int N) {
  const std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 1.5, 0.2, -0.1, 0.05, 0.15};
  device_vector xd("x", N);
  auto h = Kokkos::create_mirror_view(xd);
  for (int k = 0; k < N; ++k) h(k) = x[static_cast<std::size_t>(k) % x.size()];
  Kokkos::deep_copy(xd, h);
  return xd;
}

inline std::vector<double> host(const device_vector& v) {
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  return std::vector<double>(h.data(), h.data() + h.size());
}

// the bytes are equal at one thread; with more threads the order of the sums changes between two runs
inline void check_same(const std::string& label, const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  const bool one_thread = Kokkos::DefaultExecutionSpace().concurrency() == 1;
  double largest = 0.0, worst = 0.0;
  int differ = 0;
  for (std::size_t k = 0; k < a.size(); ++k) {
    REQUIRE(std::isfinite(a[k]));
    largest = std::max(largest, std::abs(a[k]));
    worst = std::max(worst, std::abs(a[k] - b[k]));
    differ += a[k] != b[k];
  }
  CHECK(largest > 0.0);
  MESSAGE(label, ": ", a.size(), " values, ", differ, " differ, by at most ", worst, " against ", largest);
  if (one_thread) CHECK(differ == 0);
  else CHECK(worst <= 1e-13 * largest);
}

}  // namespace hidden_chain_test
