// Shared helpers of test_recursion_joint.cpp and test_recursion_joint_fit.cpp. The models of the fit unit name distrib index 0
// only (Student t, nu held); those of the other unit also index 1 (negbin2), and neither names index 2.
#pragma once

#include <doctest/doctest.h>

#include <laplace/distrib/generic_info.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/recursion_step.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace joint_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

constexpr double reference_bound = 5e-14;
constexpr double route_bound = 1e-13;
constexpr double fd_grad_bound = 1e-8;
constexpr double fd_hess_bound = 1e-6;
constexpr double twin_expected_bound = 1e-7;
constexpr double inner_fit_grad_bound = 1e-10;

inline std::vector<double> perturbed_point(const std::vector<double>& truth) {
  rng r(5);
  std::vector<double> x = truth;
  for (double& v : x) v += 0.05 * r.norm();
  return x;
}

inline lo::newton_optimizer<> tight_inner() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-14;
  nt.stop_rule.resolution_multiple = 0.0;
  return nt;
}

// Sets the hook that forces the scratch route for its lifetime, and clears it when leaving the scope.
struct forced_scratch_guard {
  forced_scratch_guard() { le::detail_scratch::force_scratch_route = true; }
  ~forced_scratch_guard() { le::detail_scratch::force_scratch_route = false; }
  forced_scratch_guard(const forced_scratch_guard&) = delete;
  forced_scratch_guard& operator=(const forced_scratch_guard&) = delete;
};

template <class List>
le::row_assembly run_joint(const le::row_model& m, const std::vector<double>& x, le::row_quantity q) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  le::row_assembly a;
  le::assemble_row_model<List>(m, xd, q, a);
  return a;
}

template <class D>
std::vector<std::vector<double>> run_level_paths(const le::row_model& m, const D& instance,
                                                 const std::vector<double>& x) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  return le::detail_recursion::recursive_vector_level_paths<D>(
      m, instance, Kokkos::View<const double*, le::row_model_view::mem>(xd));
}

inline double worst_relative_diff(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]) / std::max(1.0, std::fabs(b[i])));
  }
  return worst;
}

struct reference_csv {
  std::map<std::tuple<std::string, int>, double> x0;
  std::map<std::tuple<std::string, std::string>, double> F;
  std::map<std::tuple<std::string, std::string, int>, double> g;
  std::map<std::tuple<std::string, std::string, int, int>, double> H;
};

inline reference_csv read_reference_csv(const std::string& filename) {
  reference_csv out;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + filename);
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
    const int i = std::stoi(c[3]);
    const int j = std::stoi(c[4]);
    if (c[2] == "x0") out.x0[{c[0], i}] = v;
    else if (c[2] == "F") out.F[{c[0], c[1]}] = v;
    else if (c[2] == "g") out.g[{c[0], c[1], i}] = v;
    else if (c[2] == "H") out.H[{c[0], c[1], i, j}] = v;
  }
  return out;
}

inline std::vector<double> read_x0(const reference_csv& ref, const std::string& model, int N) {
  std::vector<double> x0(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) x0[static_cast<std::size_t>(c)] = ref.x0.at({model, c});
  return x0;
}

// The gas_joint models of test_recursion_joint.cpp name distribs 0 and 1 of joint_distribs.
using joint_inner_distribs = le::recursive_distrib_list<held_student, ld::negbin2_distrib>;

}  // namespace joint_test
