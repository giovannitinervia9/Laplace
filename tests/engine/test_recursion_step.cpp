// The step type of gas in recursion_step.hpp, its value and its partial derivatives of orders 1 to 5,
// against mpmath references from the definition (tools/reference/engine_recursion_step.py), inside a
// Kokkos kernel, together with its host capability and input declarations.
#include <doctest/doctest.h>

#include <laplace/engine/recursion_step.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

using step_view = Kokkos::View<double**, Kokkos::LayoutRight>;
constexpr int n_step_values = 126;  // order 0, then 4, 10, 20, 35, and 56 derivatives

struct step_reference {
  std::vector<double> in;  // z, u, kappa, xi per point
  std::vector<double> hi;  // 126 hi values per point
  int n = 0;
};

step_reference read_step_reference() {
  step_reference r;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursion_step.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    std::string x;
    std::vector<double> v;
    while (std::getline(ss, x, ',')) v.push_back(std::strtod(x.c_str(), nullptr));
    REQUIRE(v.size() == 4 + 2 * n_step_values);
    for (int k = 0; k < 4; ++k) r.in.push_back(v[k]);
    for (int k = 0; k < n_step_values; ++k) r.hi.push_back(v[4 + 2 * k]);
    ++r.n;
  }
  return r;
}

}  // namespace

// The value and the derivatives of orders 1 to 5 at each point, in the order of the reference file.
void recursion_step_outputs(const step_view& in, const step_view& out) {
  Kokkos::parallel_for(
      "test_recursion_step", in.extent(0), KOKKOS_LAMBDA(const int i) {
        const double w[4] = {in(i, 0), in(i, 1), in(i, 2), in(i, 3)};
        double f1[4], f2[10], f3[20], f4[35], f5[56];
        laplace::engine::gas_step_type::d1(w, f1);
        laplace::engine::gas_step_type::d2(w, f2);
        laplace::engine::gas_step_type::d3(w, f3);
        laplace::engine::gas_step_type::d4(w, f4);
        laplace::engine::gas_step_type::d5(w, f5);
        out(i, 0) = laplace::engine::gas_step_type::value(w);
        for (int k = 0; k < 4; ++k) out(i, 1 + k) = f1[k];
        for (int k = 0; k < 10; ++k) out(i, 5 + k) = f2[k];
        for (int k = 0; k < 20; ++k) out(i, 15 + k) = f3[k];
        for (int k = 0; k < 35; ++k) out(i, 35 + k) = f4[k];
        for (int k = 0; k < 56; ++k) out(i, 70 + k) = f5[k];
      });
}

TEST_CASE("engine: gas_step_type value and derivatives of orders 1 to 5 against mpmath") {
  const step_reference r = read_step_reference();
  step_view in("in", r.n, 4), out("out", r.n, n_step_values);
  auto hin = Kokkos::create_mirror_view(in);
  for (int i = 0; i < r.n; ++i)
    for (int k = 0; k < 4; ++k) hin(i, k) = r.in[4 * i + k];
  Kokkos::deep_copy(in, hin);
  recursion_step_outputs(in, out);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int i = 0; i < r.n; ++i) {
    const double z = r.in[4 * i + 0], u = r.in[4 * i + 1], kappa = r.in[4 * i + 2], xi = r.in[4 * i + 3];
    const double out0 = h(i, 0), hi0 = r.hi[n_step_values * i];
    const double bound = 4.0 * 0x1p-52 * (std::fabs(kappa * u) + std::fabs(xi * z));
    CHECK(std::isfinite(out0));
    CHECK(std::fabs(out0 - hi0) <= bound);
    for (int k = 1; k < n_step_values; ++k) CHECK(h(i, k) == r.hi[n_step_values * i + k]);
  }
}

TEST_CASE("engine: gas_step_type declarations") {
  using namespace laplace::engine;
  const node_declaration d = declare_step(recursion_step_kind::gas);
  CHECK(d.n_inputs == 4);
  CHECK(d.max_order == 5);
  CHECK(d.locality == node_locality::recursive);
  CHECK(declare_step_input(recursion_step_kind::gas, 0).linearity == node_linearity::linear);
  CHECK(declare_step_input(recursion_step_kind::gas, 1).linearity == node_linearity::linear);
  CHECK(declare_step_input(recursion_step_kind::gas, 2).linearity == node_linearity::nonlinear);
  CHECK(declare_step_input(recursion_step_kind::gas, 3).linearity == node_linearity::nonlinear);
  CHECK(gas_step_type::max_nonzero_order == 2);
  CHECK(gas_step_type::n_states == 1);
  CHECK(gas_step_type::lag == 1);
}
