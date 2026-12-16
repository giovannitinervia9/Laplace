// Model-level checks for recursive row models: validation refusals, filtered path properties,
// equivalence to a non-recursive model when the step is zero, and block-size invariance.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/outer_rows.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

namespace le = laplace::engine;
using namespace engine_test;

}  // namespace

TEST_CASE("engine: recursion refusals") {
  {
    auto s = gas_reference_spec(false);
    s.reduction.kind = le::row_reduction_kind::weighted_sum;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.reduction.kind = le::row_reduction_kind::log_sum_exp;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.reduction.recursion.lag = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.reduction.recursion.step = 1;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.reduction.recursion.state_predictor = 4;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.reduction.recursion.step_value = {2};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.reduction.recursion.step_value = {2, 9};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.reduction.recursion.start = le::row_recursion_start::free;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.reduction.recursion.expected = le::row_leaf_matrix::gauss_newton;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.weight.assign(s.y.size(), 1.0);
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.reduction.recursion.series.pop_back();
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    auto s = gas_reference_spec(false);
    s.reduction.recursion.order[1] = s.reduction.recursion.order[0];
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    const le::row_model m = le::build_row_model(gas_reference_spec(false), 2, 16);
    Kokkos::View<double*, le::row_model_view::mem> xd("x", m.n_coordinates());
    le::row_assembly a;
    CHECK_THROWS_AS((le::assemble_row_model<le::distrib_list<held_student>>(m, xd, le::row_quantity::value, a)),
                    std::invalid_argument);
  }
  {
    const le::row_model m = le::build_row_model(gas_reference_spec(false), 2, 16);
    const int N = m.n_coordinates();
    Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
    Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
    Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v("v", N, 1);
    std::vector<double> out;
    for (int order : {3, 4})
      CHECK_THROWS_WITH_AS((le::assemble_outer_row_model<recursive_distribs>(m, order, xd, hi, v, 1, out)),
                           doctest::Contains("recursion"), std::invalid_argument);
  }
}

TEST_CASE("engine: recursion path") {
  const le::row_model_spec s = gas_reference_spec(false);
  const le::row_model m = le::build_row_model(s, 2, 16);
  const std::vector<double> x0 = detail::read_gas_reference_x0();

  std::vector<double> x_zero = x0;
  x_zero[4] = 0.0;
  const std::vector<double> z_zero = le::recursion_path<recursive_distribs>(m, x_zero);
  REQUIRE(z_zero.size() == s.y.size());
  for (double v : z_zero) CHECK(v == 0.0);

  const std::vector<double> z = le::recursion_path<recursive_distribs>(m, x0);
  REQUIRE(z.size() == s.y.size());
  for (std::size_t i = 0; i < z.size(); ++i) {
    if (s.reduction.recursion.order[i] == 0.0) CHECK(z[i] == 0.0);
    else CHECK(z[i] != 0.0);
  }
}

TEST_CASE("engine: recursion switched off equals the model without recursion") {
  const le::row_model_spec s_rec = gas_reference_spec(false);
  le::row_model_spec s_sum = s_rec;
  s_sum.reduction.kind = le::row_reduction_kind::sum;

  const le::row_model m_rec = le::build_row_model(s_rec, 2, 16);
  const le::row_model m_sum = le::build_row_model(s_sum, 2, 16);
  const int N = m_rec.n_coordinates();
  REQUIRE(N == m_sum.n_coordinates());

  std::vector<double> x = detail::read_gas_reference_x0();
  x[4] = 0.0;
  x[5] = 0.0;

  const auto v_rec = run(m_rec, x, le::row_quantity::value);
  const auto v_sum = run(m_sum, x, le::row_quantity::value);
  CHECK(std::fabs(v_rec.value - v_sum.value) <= 1e-14 * std::max(1.0, std::fabs(v_sum.value)));

  const auto g_rec = run(m_rec, x, le::row_quantity::gradient);
  const auto g_sum = run(m_sum, x, le::row_quantity::gradient);
  for (int i = 0; i < N; ++i) {
    if (i == 4 || i == 5) continue;
    CHECK(std::fabs(g_rec.gradient[i] - g_sum.gradient[i]) <= 1e-14 * std::max(1.0, std::fabs(g_sum.gradient[i])));
  }

  const std::vector<double> H_rec = dense_information(m_rec, run(m_rec, x, le::row_quantity::observed_information));
  const std::vector<double> H_sum = dense_information(m_sum, run(m_sum, x, le::row_quantity::observed_information));
  for (int r = 0; r < N; ++r) {
    if (r == 4 || r == 5) continue;
    for (int c = 0; c < N; ++c) {
      if (c == 4 || c == 5) continue;
      const std::size_t idx = static_cast<std::size_t>(r) * N + c;
      CHECK(std::fabs(H_rec[idx] - H_sum[idx]) <= 1e-14 * std::max(1.0, std::fabs(H_sum[idx])));
    }
  }
}

TEST_CASE("engine: recursion blocks") {
  std::vector<double> truth;
  const le::row_model_spec s = gas_simulated_spec(2, 200, false, 13, &truth);
  const le::row_model m1 = le::build_row_model(s, 2, 1);
  const le::row_model m16 = le::build_row_model(s, 2, 16);

  const auto v1 = run(m1, truth, le::row_quantity::value);
  const auto v16 = run(m16, truth, le::row_quantity::value);
  CHECK(std::fabs(v1.value - v16.value) <= 1e-12 * std::max(1.0, std::fabs(v16.value)));

  const auto g1 = run(m1, truth, le::row_quantity::gradient);
  const auto g16 = run(m16, truth, le::row_quantity::gradient);
  double worst_g = 0.0, scale_g = 0.0;
  for (std::size_t i = 0; i < g16.gradient.size(); ++i) {
    worst_g = std::max(worst_g, std::fabs(g1.gradient[i] - g16.gradient[i]));
    scale_g = std::max(scale_g, std::fabs(g16.gradient[i]));
  }
  REQUIRE(scale_g > 0.0);
  CHECK(worst_g <= 1e-12 * scale_g);

  const std::vector<double> ho1 = dense_information(m1, run(m1, truth, le::row_quantity::observed_information));
  const std::vector<double> ho16 = dense_information(m16, run(m16, truth, le::row_quantity::observed_information));
  double worst_ho = 0.0, scale_ho = 0.0;
  for (std::size_t i = 0; i < ho16.size(); ++i) {
    worst_ho = std::max(worst_ho, std::fabs(ho1[i] - ho16[i]));
    scale_ho = std::max(scale_ho, std::fabs(ho16[i]));
  }
  REQUIRE(scale_ho > 0.0);
  CHECK(worst_ho <= 1e-12 * scale_ho);

  const std::vector<double> he1 = dense_information(m1, run(m1, truth, le::row_quantity::expected_information));
  const std::vector<double> he16 = dense_information(m16, run(m16, truth, le::row_quantity::expected_information));
  double worst_he = 0.0, scale_he = 0.0;
  for (std::size_t i = 0; i < he16.size(); ++i) {
    worst_he = std::max(worst_he, std::fabs(he1[i] - he16[i]));
    scale_he = std::max(scale_he, std::fabs(he16[i]));
  }
  REQUIRE(scale_he > 0.0);
  CHECK(worst_he <= 1e-12 * scale_he);
}

namespace {

// Sets the hook that forces the scratch route for its lifetime, and clears it when leaving the scope.
struct recursion_forced_scratch {
  recursion_forced_scratch() { le::detail_scratch::force_scratch_route = true; }
  ~recursion_forced_scratch() { le::detail_scratch::force_scratch_route = false; }
  recursion_forced_scratch(const recursion_forced_scratch&) = delete;
  recursion_forced_scratch& operator=(const recursion_forced_scratch&) = delete;
};

void compare_routes(const le::row_model& m, const std::vector<double>& x) {
  struct quantity_case {
    le::row_quantity q;
    const char* name;
  };
  const quantity_case cases[] = {
      {le::row_quantity::value, "value"},
      {le::row_quantity::gradient, "gradient"},
      {le::row_quantity::observed_information, "observed_information"},
      {le::row_quantity::expected_information, "expected_information"},
  };
  for (const auto& c : cases) {
    const auto stack = run(m, x, c.q);
    le::row_assembly scratch;
    {
      recursion_forced_scratch g;
      scratch = run(m, x, c.q);
    }

    const double dv = std::fabs(scratch.value - stack.value);
    const double sv = std::max(1.0, std::fabs(stack.value));
    CHECK(dv <= 1e-13 * sv);
    if (c.q == le::row_quantity::value) {
      MESSAGE(std::string(c.name), ": max relative ", dv / sv);
      continue;
    }

    REQUIRE(scratch.gradient.size() == stack.gradient.size());
    double wg = 0.0, sg = 0.0;
    for (std::size_t i = 0; i < stack.gradient.size(); ++i) {
      wg = std::max(wg, std::fabs(scratch.gradient[i] - stack.gradient[i]));
      sg = std::max(sg, std::fabs(stack.gradient[i]));
    }
    REQUIRE(sg > 0.0);
    CHECK(wg <= 1e-13 * sg);
    if (c.q == le::row_quantity::gradient) {
      MESSAGE(std::string(c.name), ": max relative ", wg / sg);
      continue;
    }

    const std::vector<double> hs = dense_information(m, stack);
    const std::vector<double> hr = dense_information(m, scratch);
    REQUIRE(hr.size() == hs.size());
    double wh = 0.0, sh = 0.0;
    for (std::size_t i = 0; i < hs.size(); ++i) {
      wh = std::max(wh, std::fabs(hr[i] - hs[i]));
      sh = std::max(sh, std::fabs(hs[i]));
    }
    REQUIRE(sh > 0.0);
    CHECK(wh <= 1e-13 * sh);
    MESSAGE(std::string(c.name), ": max relative ", wh / sh);
  }
}

}  // namespace

TEST_CASE("engine: recursion scratch route equals stack route") {
  {
    std::vector<double> truth;
    const le::row_model_spec s = gas_simulated_spec(3, 150, true, 29, &truth);
    const le::row_model m = le::build_row_model(s, 2, 4);
    compare_routes(m, truth);
  }
  {
    const le::row_model_spec s = gas_reference_spec(true);
    const le::row_model m = le::build_row_model(s, 2, 3);
    compare_routes(m, detail::read_gas_reference_x0());
  }
}
