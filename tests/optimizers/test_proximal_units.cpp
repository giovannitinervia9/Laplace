// Unit, origin, scaling, and edge-case tests for proximal_newton_optimizer on
// quadratic lasso problems (host only).

#include "quadratic_lasso.hpp"

#include <doctest/doctest.h>

#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/laplace2.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/optimizers/penalized_objective.hpp>
#include <laplace/optimizers/proximal_newton.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace proximal_units_test {

namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lpen = laplace::penalty;
using namespace quadratic_lasso_test;

constexpr double decrement_bound = 1e-10;
constexpr double slope_bound = 1e-7;

struct regression_data {
  int n_rows = 0;
  int p = 0;
  std::vector<double> X;  // n_rows x p, row-major
  std::vector<double> y;  // length n_rows
};

// Regression y on a constant column and 5 correlated predictors (60 rows).
regression_data make_base_regression() {
  regression_data d;
  d.n_rows = 60;
  d.p = 6;
  d.X.resize(static_cast<std::size_t>(d.n_rows * d.p));
  d.y.resize(static_cast<std::size_t>(d.n_rows));

  std::mt19937 e(20270101u);
  const double beta_true[6] = {1.5, 2.0, -1.5, 0.8, 0.0, 0.0};
  const double s_common = std::sqrt(0.7);
  const double s_unique = std::sqrt(0.3);
  for (int i = 0; i < d.n_rows; ++i) {
    d.X[static_cast<std::size_t>(i * d.p + 0)] = 1.0;
    const double common = normal_draw(e);
    double mu = beta_true[0];
    for (int j = 1; j < d.p; ++j) {
      const double xij = s_common * common + s_unique * normal_draw(e);
      d.X[static_cast<std::size_t>(i * d.p + j)] = xij;
      mu += beta_true[j] * xij;
    }
    d.y[static_cast<std::size_t>(i)] = mu + 0.5 * normal_draw(e);
  }
  return d;
}

// Build a quadratic lasso problem from (X, y) with H = X' X and least-squares
// centre c computed in long double. When omit_col >= 0, column omit_col is
// aliased with column 0: c[omit_col] is set to 0 and the remaining columns are
// solved in long double.
problem build_regression_problem(const regression_data& d, const std::vector<double>& lam,
                                 const std::vector<bool>& penalized, int omit_col = -1) {
  const int p = d.p;
  problem o;
  o.n = p;
  o.H.assign(static_cast<std::size_t>(p * p), 0.0);
  o.c.assign(static_cast<std::size_t>(p), 0.0);
  o.lam = lam;
  o.penalized = penalized;

  std::vector<long double> Hld(static_cast<std::size_t>(p * p), 0.0L);
  std::vector<long double> rhs(static_cast<std::size_t>(p), 0.0L);
  for (int i = 0; i < d.n_rows; ++i) {
    const long double yi = static_cast<long double>(d.y[static_cast<std::size_t>(i)]);
    for (int j = 0; j < p; ++j) {
      const long double xij = static_cast<long double>(d.X[static_cast<std::size_t>(i * p + j)]);
      rhs[static_cast<std::size_t>(j)] += xij * yi;
      for (int k = 0; k < p; ++k)
        Hld[static_cast<std::size_t>(j * p + k)] +=
            xij * static_cast<long double>(d.X[static_cast<std::size_t>(i * p + k)]);
    }
  }
  for (int j = 0; j < p * p; ++j) o.H[static_cast<std::size_t>(j)] = static_cast<double>(Hld[static_cast<std::size_t>(j)]);

  std::vector<int> active;
  for (int j = 0; j < p; ++j)
    if (j != omit_col) active.push_back(j);
  const int m = static_cast<int>(active.size());
  std::vector<long double> A(static_cast<std::size_t>(m * m)), b(static_cast<std::size_t>(m)), z;
  for (int r = 0; r < m; ++r) {
    b[static_cast<std::size_t>(r)] = rhs[static_cast<std::size_t>(active[static_cast<std::size_t>(r)])];
    for (int k = 0; k < m; ++k)
      A[static_cast<std::size_t>(r * m + k)] =
          Hld[static_cast<std::size_t>(active[static_cast<std::size_t>(r)] * p + active[static_cast<std::size_t>(k)])];
  }
  const bool solved = solve_linear(A, b, m, z);
  REQUIRE(solved);
  for (int r = 0; r < m; ++r) o.c[static_cast<std::size_t>(active[static_cast<std::size_t>(r)])] = static_cast<double>(z[static_cast<std::size_t>(r)]);
  return o;
}

template <class Problem>
Problem wrap_problem(const problem& p) {
  if constexpr (std::is_same_v<Problem, problem>) return p;
  else return Problem(p);
}

template <class Problem>
void check_origin_of_columns(const char* label) {
  const auto base = make_base_regression();
  const int p = base.p;
  const std::vector<double> lam = {0.0, 35.0, 35.0, 35.0, 35.0, 35.0};
  const std::vector<bool> penalized = {false, true, true, true, true, true};
  const double shifts[4] = {0.0, 10.0, 100.0, 1e4};

  lo::proximal_newton_optimizer<> pn;
  pn.stop_rule.tolerance = 1e-12;

  std::vector<double> slopes0(static_cast<std::size_t>(p), 0.0);
  double scale = 0.0;
  long proxes0 = 0;

  for (int si = 0; si < 4; ++si) {
    regression_data shifted = base;
    for (int i = 0; i < shifted.n_rows; ++i)
      for (int j = 1; j < p; ++j) shifted.X[static_cast<std::size_t>(i * p + j)] += shifts[si];

    auto prob = wrap_problem<Problem>(build_regression_problem(shifted, lam, penalized));
    const auto xs = exact_minimum(prob);
    REQUIRE(xs.size() == static_cast<std::size_t>(p));

    lo::optimizer_vector x0("x0", p);
    const auto r = lo::minimize(pn, prob, x0);
    const long double dec = exact_decrement(prob, r.point, xs);
    MESSAGE(std::string(label), " shift ", shifts[si], ": status ", int(r.status), ", it ", r.iterations,
            ", proxes ", prob.coordinate_proxes, ", exact decrement ", static_cast<double>(dec));
    CHECK(lo::optimizer_succeeded(r.status));
    CHECK(dec <= decrement_bound);

    if (si == 0) {
      proxes0 = prob.coordinate_proxes;
      for (int j = 1; j < p; ++j) {
        slopes0[static_cast<std::size_t>(j)] = r.point(j);
        scale = std::max(scale, std::abs(r.point(j)));
      }
      REQUIRE(scale > 0.0);
    } else {
      for (int j = 1; j < p; ++j) {
        CHECK((r.point(j) != 0.0) == (slopes0[static_cast<std::size_t>(j)] != 0.0));
        CHECK(std::abs(r.point(j) - slopes0[static_cast<std::size_t>(j)]) <= slope_bound * scale);
      }
      CHECK(prob.coordinate_proxes <= 2 * proxes0);
    }
  }
}

template <class Problem>
void check_scales_of_columns(const char* label) {
  const auto base = make_base_regression();
  const int p = base.p;
  const std::vector<double> lam0 = {0.0, 35.0, 35.0, 35.0, 35.0, 35.0};
  const std::vector<bool> penalized = {false, true, true, true, true, true};

  lo::proximal_newton_optimizer<> pn;
  pn.stop_rule.tolerance = 1e-12;

  auto prob0 = wrap_problem<Problem>(build_regression_problem(base, lam0, penalized));
  const auto xs0 = exact_minimum(prob0);
  lo::optimizer_vector x0("x0", p);
  const auto r0 = lo::minimize(pn, prob0, x0);
  REQUIRE(lo::optimizer_succeeded(r0.status));
  CHECK(exact_decrement(prob0, r0.point, xs0) <= decrement_bound);

  regression_data scaled = base;
  std::vector<double> factor(static_cast<std::size_t>(p), 1.0);
  std::vector<double> lam_s = lam0;
  for (int j = 0; j < p - 1; ++j) {
    const double f = std::pow(10.0, -3.0 + 6.0 * static_cast<double>(j) / 4.0);
    factor[static_cast<std::size_t>(j + 1)] = f;
    lam_s[static_cast<std::size_t>(j + 1)] = lam0[static_cast<std::size_t>(j + 1)] * f;
    for (int i = 0; i < scaled.n_rows; ++i) scaled.X[static_cast<std::size_t>(i * p + j + 1)] *= f;
  }

  auto prob_s = wrap_problem<Problem>(build_regression_problem(scaled, lam_s, penalized));
  const auto xs_s = exact_minimum(prob_s);
  const auto r_s = lo::minimize(pn, prob_s, x0);
  const long double dec_s = exact_decrement(prob_s, r_s.point, xs_s);
  MESSAGE(std::string(label), ": base it ", r0.iterations, " proxes ", prob0.coordinate_proxes,
          "; scaled it ", r_s.iterations, " proxes ", prob_s.coordinate_proxes,
          ", exact decrement ", static_cast<double>(dec_s));
  CHECK(lo::optimizer_succeeded(r_s.status));
  CHECK(dec_s <= decrement_bound);

  double scale = 0.0;
  for (int j = 1; j < p; ++j) scale = std::max(scale, std::abs(r0.point(j)));
  REQUIRE(scale > 0.0);
  for (int j = 1; j < p; ++j)
    CHECK(std::abs(r_s.point(j) * factor[static_cast<std::size_t>(j)] - r0.point(j)) <= slope_bound * scale);
  CHECK(r_s.iterations == r0.iterations);
  CHECK(prob_s.coordinate_proxes == prob0.coordinate_proxes);
}

template <class Problem>
void check_all_penalized(const char* label) {
  const auto base = make_base_regression();
  const int p = base.p;
  const std::vector<double> lam(static_cast<std::size_t>(p), 35.0);
  const std::vector<bool> penalized(static_cast<std::size_t>(p), true);
  auto prob = wrap_problem<Problem>(build_regression_problem(base, lam, penalized));
  const auto xs = exact_minimum(prob);

  lo::proximal_newton_optimizer<> pn;
  pn.stop_rule.tolerance = 1e-12;
  lo::optimizer_vector x0("x0", p);
  const auto r = lo::minimize(pn, prob, x0);
  const long double dec = exact_decrement(prob, r.point, xs);
  MESSAGE(std::string(label), ": status ", int(r.status), ", it ", r.iterations,
          ", exact decrement ", static_cast<double>(dec));
  CHECK(lo::optimizer_succeeded(r.status));
  CHECK(dec <= decrement_bound);
}

template <class Problem>
void check_none_penalized(const char* label) {
  const auto base = make_base_regression();
  const int p = base.p;
  const std::vector<double> lam(static_cast<std::size_t>(p), 0.0);
  const std::vector<bool> penalized(static_cast<std::size_t>(p), false);
  auto prob = wrap_problem<Problem>(build_regression_problem(base, lam, penalized));
  const auto xs = exact_minimum(prob);

  lo::proximal_newton_optimizer<> pn;
  pn.stop_rule.tolerance = 1e-12;
  lo::optimizer_vector x0("x0", p);
  const auto r = lo::minimize(pn, prob, x0);
  const long double dec = exact_decrement(prob, r.point, xs);
  MESSAGE(std::string(label), ": status ", int(r.status), ", it ", r.iterations,
          ", proxes ", prob.coordinate_proxes, ", exact decrement ", static_cast<double>(dec));
  CHECK(lo::optimizer_succeeded(r.status));
  CHECK(r.iterations == 1);
  CHECK(prob.coordinate_proxes == 0);
  CHECK(dec <= decrement_bound);
}

template <class Problem>
void check_penalized_aliased_with_constant(const char* label) {
  regression_data d = make_base_regression();
  const int p = d.p;
  for (int i = 0; i < d.n_rows; ++i) d.X[static_cast<std::size_t>(i * p + 1)] = 3.0;

  const std::vector<double> lam = {0.0, 35.0, 35.0, 35.0, 35.0, 35.0};
  const std::vector<bool> penalized = {false, true, true, true, true, true};
  problem base_prob = build_regression_problem(d, lam, penalized, 1);
  // Enforce exact collinearity between column 1 and 3 * column 0 in H.
  for (int j = 0; j < p; ++j) {
    base_prob.H[static_cast<std::size_t>(1 * p + j)] = 3.0 * base_prob.H[static_cast<std::size_t>(0 * p + j)];
    base_prob.H[static_cast<std::size_t>(j * p + 1)] = base_prob.H[static_cast<std::size_t>(1 * p + j)];
  }
  base_prob.H[static_cast<std::size_t>(1 * p + 1)] = 9.0 * base_prob.H[0];

  auto prob = wrap_problem<Problem>(base_prob);
  const auto xs = exact_minimum(prob);
  REQUIRE(xs.size() == static_cast<std::size_t>(p));

  lo::proximal_newton_optimizer<> pn;
  pn.stop_rule.tolerance = 1e-12;
  lo::optimizer_vector x0("x0", p);
  const auto r = lo::minimize(pn, prob, x0);
  const long double dec = exact_decrement(prob, r.point, xs);
  MESSAGE(std::string(label), ": status ", int(r.status), ", it ", r.iterations,
          ", slope[1] ", r.point(1), ", exact decrement ", static_cast<double>(dec));
  CHECK(lo::optimizer_succeeded(r.status));
  CHECK(r.point(1) == 0.0);
  CHECK(dec <= decrement_bound);
}

template <class Problem>
void check_two_equal_unpenalized_no_repair(const char* label) {
  regression_data d = make_base_regression();
  const int p = d.p;
  for (int i = 0; i < d.n_rows; ++i) d.X[static_cast<std::size_t>(i * p + 1)] = 1.0;

  const std::vector<double> lam = {0.0, 0.0, 35.0, 35.0, 35.0, 35.0};
  const std::vector<bool> penalized = {false, false, true, true, true, true};
  problem base_prob = build_regression_problem(d, lam, penalized, 1);
  for (int j = 0; j < p; ++j) {
    base_prob.H[static_cast<std::size_t>(1 * p + j)] = base_prob.H[static_cast<std::size_t>(0 * p + j)];
    base_prob.H[static_cast<std::size_t>(j * p + 1)] = base_prob.H[static_cast<std::size_t>(0 * p + j)];
  }
  base_prob.H[static_cast<std::size_t>(1 * p + 1)] = base_prob.H[0];

  // Exact minimum on the reduced 5-column problem (dropping the duplicate
  // column 1), embedded back with coordinate 1 at 0; every minimizer of the
  // 6-column problem differs only in the nullspace of H, so exact_decrement is
  // invariant.
  regression_data reduced;
  reduced.n_rows = d.n_rows;
  reduced.p = p - 1;
  reduced.X.resize(static_cast<std::size_t>(d.n_rows * reduced.p));
  reduced.y = d.y;
  for (int i = 0; i < d.n_rows; ++i) {
    reduced.X[static_cast<std::size_t>(i * reduced.p + 0)] = d.X[static_cast<std::size_t>(i * p + 0)];
    for (int j = 2; j < p; ++j)
      reduced.X[static_cast<std::size_t>(i * reduced.p + j - 1)] = d.X[static_cast<std::size_t>(i * p + j)];
  }
  const problem red_prob = build_regression_problem(
      reduced, {0.0, 35.0, 35.0, 35.0, 35.0}, {false, true, true, true, true});
  const auto xs_red = exact_minimum(red_prob);
  REQUIRE(xs_red.size() == static_cast<std::size_t>(p - 1));
  std::vector<long double> xs(static_cast<std::size_t>(p), 0.0L);
  xs[0] = xs_red[0];
  for (int j = 2; j < p; ++j) xs[static_cast<std::size_t>(j)] = xs_red[static_cast<std::size_t>(j - 1)];

  auto prob = wrap_problem<Problem>(base_prob);
  lo::proximal_newton_optimizer<> pn;
  pn.stop_rule.tolerance = 1e-12;
  pn.eigen_floor = std::numeric_limits<double>::infinity();
  pn.sparse_floor = 0.0;
  pn.sparse_shift_start = std::numeric_limits<double>::infinity();

  lo::optimizer_vector x0("x0", p);
  const double f0 = prob.value(x0) + prob.nonsmooth_value(x0);
  const auto r = lo::minimize(pn, prob, x0);
  const long double dec = exact_decrement(prob, r.point, xs);
  MESSAGE(std::string(label), ": status ", int(r.status), ", it ", r.iterations,
          ", f0 ", f0, ", f ", r.value, ", exact decrement ", static_cast<double>(dec));
  CHECK(r.value <= f0);
  if (r.status == lo::optimizer_status::converged) CHECK(dec <= decrement_bound);
}

// Smooth objective on two coordinates whose curvature is indefinite near x1 = 0
// when e > 0: s(x) = a x0^2 / 2 + c x0 x1 - e x1^2 / 2 + q x1^4 / 4 + k x0^4 / 4 + b0 x0 + b1 x1.
struct held_kink_dense {
  using curvature_type = lo::dense_curvature_matrix;
  double a, c, e, q, k, b0, b1;

  double value(const lo::optimizer_point& v) const {
    const double x0 = v(0), x1 = v(1);
    const double x0_2 = x0 * x0, x1_2 = x1 * x1;
    return 0.5 * a * x0_2 + c * x0 * x1 - 0.5 * e * x1_2 + 0.25 * q * x1_2 * x1_2 + 0.25 * k * x0_2 * x0_2 +
           b0 * x0 + b1 * x1;
  }
  double value_gradient(const lo::optimizer_point& v, const lo::optimizer_vector& g) const {
    const double x0 = v(0), x1 = v(1);
    g(0) = a * x0 + c * x1 + k * x0 * x0 * x0 + b0;
    g(1) = c * x0 - e * x1 + q * x1 * x1 * x1 + b1;
    return value(v);
  }
  double value_gradient_curvature(const lo::optimizer_point& v, const lo::optimizer_vector& g,
                                  curvature_type& H) const {
    const double x0 = v(0), x1 = v(1);
    H(0, 0) = a + 3.0 * k * x0 * x0;
    H(0, 1) = c;
    H(1, 0) = c;
    H(1, 1) = -e + 3.0 * q * x1 * x1;
    return value_gradient(v, g);
  }
};

using lasso_penalty =
    lpen::distrib_penalty<ld::independent_product_distrib<ld::univariate_as_multivariate<ld::laplace2_distrib>>>;

lasso_penalty make_lasso(int d) {
  return lasso_penalty(ld::independent_product_distrib<ld::univariate_as_multivariate<ld::laplace2_distrib>>(
      ld::independent_product_component<ld::univariate_as_multivariate<ld::laplace2_distrib>>{{}, d, 1, nullptr}));
}

}  // namespace proximal_units_test

TEST_CASE("proximal Newton: the origin of the columns") {
  using namespace proximal_units_test;
  check_origin_of_columns<problem>("dense");
  check_origin_of_columns<sparse_problem>("sparse");
}

TEST_CASE("proximal Newton: the scales of the columns") {
  using namespace proximal_units_test;
  check_scales_of_columns<problem>("dense");
  check_scales_of_columns<sparse_problem>("sparse");
}

TEST_CASE("proximal Newton: no coordinate without a penalty") {
  using namespace proximal_units_test;
  check_all_penalized<problem>("dense");
  check_all_penalized<sparse_problem>("sparse");
}

TEST_CASE("proximal Newton: every coordinate without a penalty") {
  using namespace proximal_units_test;
  check_none_penalized<problem>("dense");
  check_none_penalized<sparse_problem>("sparse");
}

TEST_CASE("proximal Newton: a penalized column aliased with the constant") {
  using namespace proximal_units_test;
  check_penalized_aliased_with_constant<problem>("dense");
  check_penalized_aliased_with_constant<sparse_problem>("sparse");
}

TEST_CASE("proximal Newton: two equal columns without a penalty, no repair of the curvature") {
  using namespace proximal_units_test;
  check_two_equal_unpenalized_no_repair<problem>("dense");
  check_two_equal_unpenalized_no_repair<sparse_problem>("sparse");
}

TEST_CASE("proximal Newton: every penalized coordinate held") {
  using namespace proximal_units_test;
  held_kink_dense smooth{2.0, 1.0, 3.0, 1.0, 0.0, -1.0, 0.5};
  const double lam = 5.0;
  lo::penalized_objective<held_kink_dense, lasso_penalty> objective(smooth, 2,
                                                                    lo::attach_penalty(make_lasso(1), 1, {lam}));
  lo::proximal_newton_optimizer<> pn;
  pn.stop_rule.tolerance = 1e-12;
  lo::optimizer_vector x0("x0", 2);
  x0(0) = 3.0;
  x0(1) = 0.0;

  const auto r = lo::minimize(pn, objective, x0);
  MESSAGE("held kink: status ", int(r.status), ", it ", r.iterations, ", held_restricted ",
          r.held_restricted_iterations, ", eigen_modified ", r.eigen_modified_iterations,
          ", point (", r.point(0), ", ", r.point(1), ")");
  CHECK(lo::optimizer_succeeded(r.status));
  CHECK(std::abs(r.point(0) - 0.5) <= 1e-12);
  CHECK(std::abs(r.point(1) - 0.0) <= 1e-12);
  CHECK(r.held_restricted_iterations >= 1);
  CHECK(r.eigen_modified_iterations == 0);
}
