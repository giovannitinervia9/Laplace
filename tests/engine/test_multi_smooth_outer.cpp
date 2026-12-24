// Models with several smooth_of_value nodes (detail/smooth_set.hpp, smooth_list_rows.hpp, smooth_list_outer.hpp):
//   - the rows: gradient and observed information against central differences;
//   - the outer passes of orders 4 and 5 against differences and polarization (outer_order5_checks.hpp);
//   - with formulas, two smooths of one argument added together against one smooth with the sum of the coefficients.
#include <doctest/doctest.h>

#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>

#include "multi_smooth_models.hpp"
#include "outer_order5_checks.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace multi_smooth_outer_test {

using namespace outer_order5_test;
using multi_smooth_test::make_model;

dvec to_device(const std::vector<double>& v) {
  dvec d("x", v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t j = 0; j < v.size(); ++j) h(j) = v[j];
  Kokkos::deep_copy(d, h);
  return d;
}

le::row_assembly rows(const le::row_model& m, const std::vector<double>& x, le::row_quantity q) {
  le::row_assembly a;
  le::assemble_row_model<order5_distribs>(m, to_device(x), q, a);
  return a;
}

void check_rows(const char* name) {
  INFO(name);
  const auto mm = make_model(name, 60, 4, 5u);
  const le::row_model m = le::build_row_model(mm.spec, static_cast<int>(mm.spec.param_value.size()));
  CHECK(m.view.n_smooths == static_cast<int>(mm.spec.smooths.size()));
  const int N = m.n_coordinates();
  std::vector<double> x = mm.x0;
  for (int g = 0; static_cast<int>(x.size()) < N; ++g) x.push_back(0.2 * std::sin(g + 1.0));
  const auto a = rows(m, x, le::row_quantity::observed_information);
  const double h = 1e-5;
  std::vector<std::vector<double>> H(N);
  double g_err = 0.0, g_scale = 0.0, h_err = 0.0, h_scale = 0.0;
  for (int j = 0; j < N; ++j) {
    auto xp = x, xm = x;
    xp[j] += h, xm[j] -= h;
    const auto p = rows(m, xp, le::row_quantity::gradient), q = rows(m, xm, le::row_quantity::gradient);
    const double fd = (rows(m, xp, le::row_quantity::value).value - rows(m, xm, le::row_quantity::value).value) / (2.0 * h);
    g_err = std::max(g_err, std::abs(fd - a.gradient[j])), g_scale = std::max(g_scale, std::abs(a.gradient[j]));
    for (int r = 0; r < N; ++r) H[j].push_back((p.gradient[r] - q.gradient[r]) / (2.0 * h));
  }
  for (int q = 0; q < m.view.information_size; ++q) {
    h_err = std::max(h_err, std::abs(a.information[q] - H[m.information_column[q]][m.information_row[q]]));
    h_scale = std::max(h_scale, std::abs(a.information[q]));
  }
  MESSAGE(std::string(name), ": gradient error ", g_err / g_scale, ", information error ", h_err / h_scale);
  CHECK(g_err <= 1e-9 * g_scale);
  CHECK(h_err <= 2e-9 * h_scale);
}

void check_outer(const char* name) {
  INFO(name);
  const auto mm = make_model(name, 60, 4, 6u);
  const order5_errors e = check_case(mm.spec, mm.x0);
  const phi_errors p = check_phi(mm.spec, mm.x0);
  MESSAGE(std::string(name), ": relative errors h_ab ", e.h_err / e.h_scale, ", k_ab ", e.k_err / e.k_scale, ", order 4 ",
          e.prefix / e.prefix_scale, ", phi ", p.err / p.scale, ", phi by order 5 ", p.orders / p.scale);
  CHECK(e.prefix <= 1e-14 * e.prefix_scale);  // the lists of orders 4 and 5 sum in different orders
  CHECK(e.h_scale > 0.0);
  CHECK(e.h_err <= 1e-8 * e.h_scale);
  CHECK(e.k_scale > 0.0);
  CHECK(e.k_err <= 1e-13 * e.k_scale);
  CHECK(p.scale > 0.0);
  CHECK(p.err <= 4e-9 * p.scale);
  CHECK(p.orders <= 1e-14 * p.scale);
}

}  // namespace multi_smooth_outer_test

using namespace multi_smooth_outer_test;

TEST_CASE("engine several smooths: rows against differences") {
  for (const char* name : {"two", "nested", "link", "three"}) check_rows(name);
}

TEST_CASE("engine several smooths: outer passes of orders 4 and 5, two smooths") { check_outer("two"); }
TEST_CASE("engine several smooths: outer passes of orders 4 and 5, a smooth of a smooth") {
  check_outer("nested");
  check_outer("link");
}
TEST_CASE("engine several smooths: outer passes of orders 4 and 5, three smooths") { check_outer("three"); }

#ifdef LAPLACE_TEST_HAS_FORMULA
// mu = s_0(eta_0) + s_1(eta_0) with the same basis is one smooth with coefficients c_0 + c_1
TEST_CASE("engine several smooths: two smooths added together are one smooth") {
  constexpr int J = multi_smooth_test::smooth_dimension;
  auto one = make_model("one", 60, 4, 7u);
  auto two = one;
  const int extra = one.spec.n_global;  // the coefficients of the second smooth
  le::row_model_spec& s = two.spec;
  le::smooth_of_value_block b = s.smooths[0];
  b.coefficient_first = extra;
  s.smooths.push_back(b), s.n_global += J;
  for (int& c : s.design.back().coefficient) c += J;  // the group effects come after the new coefficients
  s.nodes.push_back(s.nodes[0]);
  const int second = s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
  s.param_value[0] = le::add_formula_node(s, "f + g", {{"f", s.n_predictors}, {"g", second}});
  const pass_case c1 = make_case(one.spec, one.x0, 0);
  pass_case c2 = make_case(two.spec, one.x0, 0);
  const int first = one.spec.smooths[0].coefficient_first;
  // coordinate j of the first model is the sum of the coordinates of the second that map to it
  std::vector<int> to(c2.N);
  for (int j = 0; j < c2.N; ++j) to[j] = j < extra ? j : j < extra + J ? first + j - extra : j - J;
  // the point and the directions of the second model, split unevenly between the two smooths
  auto split = [&](const double* v1, double* v2) {
    for (int j = 0; j < c2.N; ++j)
      v2[j] = j >= first && j < first + J ? 0.7 * v1[j] : j >= extra && j < extra + J ? 0.3 * v1[to[j]] : v1[to[j]];
  };
  split(c1.x.data(), c2.x.data());
  split(c1.mvec.data(), c2.mvec.data());
  for (int a = 0; a < c1.A; ++a) split(c1.v.data() + a * c1.N, c2.v.data() + a * c2.N);
  const auto r1 = rows(c1.m, c1.x, le::row_quantity::observed_information);
  const auto r2 = rows(c2.m, c2.x, le::row_quantity::observed_information);
  CHECK(r2.value == doctest::Approx(r1.value).epsilon(1e-14));
  double err = 0.0, scale = 0.0;
  for (int j = 0; j < c2.N; ++j) {
    err = std::max(err, std::abs(r2.gradient[j] - r1.gradient[to[j]]));
    scale = std::max(scale, std::abs(r1.gradient[to[j]]));
  }
  CHECK(err <= 1e-14 * scale);
  // T[v_a, v_b], the third derivatives along two directions, do not depend on the covariance
  const le::outer_pass_layout l1{c1.N, c1.A, c1.I}, l2{c2.N, c2.A, c2.I};
  const auto o1 = run_pass<4>(c1, 4, c1.x, {}, {}, c1.mvec), o2 = run_pass<4>(c2, 4, c2.x, {}, {}, c2.mvec);
  double err3 = 0.0, scale3 = 0.0;
  for (int ab = 0; ab < l1.n_pairs(); ++ab)
    for (int j = 0; j < c2.N; ++j) {
      const double want = o1[l1.third_pair(ab) + to[j]];
      err3 = std::max(err3, std::abs(o2[l2.third_pair(ab) + j] - want)), scale3 = std::max(scale3, std::abs(want));
    }
  MESSAGE("two smooths as one: value ", r2.value - r1.value, ", gradient ", err / scale, ", third derivatives ",
          err3 / scale3);
  CHECK(scale3 > 0.0);
  CHECK(err3 <= 1e-14 * scale3);
}
#endif
