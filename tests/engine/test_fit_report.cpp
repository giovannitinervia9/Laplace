// What fit_marginal() hands over with the optimum (engine/marginal_criterion.hpp): the outer Hessian, the mode and the
// pivots at the returned point, taken from the record of the last Hessian without any evaluation more; and
// factorized_inner_curvature (engine/inner_curvature.hpp), the same readings for a model without hyperparameters to
// estimate. Host code: the kernels are launched by the library's functions.

#include <laplace/engine/law_operations.hpp>
#include <laplace/optimizers/bfgs.hpp>

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <stdexcept>

namespace {

namespace ld = laplace::distrib;
using namespace engine_test;
using namespace fit_accessor_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;

constexpr double bound_hessian = 1e-10;
constexpr double bound_algebra = 1e-13;

struct group_model {
  le::row_model_spec s = gauss_spec(400, 10, 31);
  le::row_model m = le::build_row_model(s, 2, 7);
  std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  criterion make(std::vector<double> x0) const { return criterion(m, pen, {{log_link()}}, {2}, {}, std::move(x0), tight()); }
  std::vector<double> zeros() const { return std::vector<double>(m.n_coordinates(), 0.0); }
};

void check_filled(const le::marginal_fit_report& r, const criterion& crit) {
  REQUIRE(r.outer_hessian_available);
  const std::size_t A = r.optimizer.point.extent(0);
  REQUIRE(r.outer_hessian.size() == A * A);
  REQUIRE(r.inner_point_at_optimum.size() == r.inner_point.size());
  CHECK(r.inner_pivots.available);
  CHECK(r.determinant_pivots.available);
  CHECK(r.inner_pivots.smallest > 0.0);
  REQUIRE(crit.last_outer_hessian().outer_point.size() == A);
  for (std::size_t a = 0; a < A; ++a) CHECK(crit.last_outer_hessian().outer_point[a] == r.optimizer.point(a));
}

}  // namespace

TEST_CASE("fit report: the outer Hessian, the mode and the pivots at the optimum") {
  const group_model gm;
  auto crit = gm.make(gm.zeros());
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-12;
  const auto r = le::fit_marginal(crit, vec({std::log(0.4), -0.2}), outer);
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  check_filled(r, crit);
  CHECK(r.criterion_at_optimum);
  CHECK(r.inner_point_at_optimum == r.inner_point);
  CHECK(r.counts.evaluations[2] == r.optimizer.curvature_evaluations);
  // the inner objective at the mode, against a fresh evaluation, and the iterations of its fits
  {
    le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> obj(gm.m, gm.pen, {std::exp(r.optimizer.point(0))});
    const double f = obj.value(vec(r.inner_point));
    MESSAGE("inner value ", r.inner_value_at_optimum, ", against the objective ", std::abs(f - r.inner_value_at_optimum) / std::abs(f));
    CHECK(std::abs(f - r.inner_value_at_optimum) <= 1e-13 * std::abs(f));
    CHECK(crit.inner_value() == r.inner_value_at_optimum);
    CHECK(crit.inner_iterations() == r.inner_iterations_at_optimum);
    // the predicted start can already be the mode, and then the last fit has no iteration
    CHECK(r.counts.inner_iterations > r.inner_iterations_at_optimum);
  }
  const std::vector<double> u(r.optimizer.point.data(), r.optimizer.point.data() + 2);
  double err = 0.0;
  for (int a = 0; a < 2; ++a) {
    double d[2][2];
    for (int k = 0; k < 2; ++k) {
      const double h = k == 0 ? 1e-3 : 5e-4;
      auto up = u, um = u;
      up[a] += h, um[a] -= h;
      auto cp = gm.make(r.inner_point), cm = gm.make(r.inner_point);
      lo::optimizer_vector gp("gp", 2), gd("gm", 2);
      (void)cp.value_gradient(vec(up), gp), (void)cm.value_gradient(vec(um), gd);
      for (int b = 0; b < 2; ++b) d[k][b] = (gp(b) - gd(b)) / (2.0 * h);
    }
    for (int b = 0; b < 2; ++b) err = std::max(err, std::abs((4.0 * d[1][b] - d[0][b]) / 3.0 - r.outer_hessian[b + 2 * a]));
  }
  err /= largest(r.outer_hessian);
  // the log determinant of the pivots against that of a factorization of the free block, by the entries
  matrix sum = dense(crit.log_likelihood_information());
  const matrix S = dense(crit.penalty_curvature());
  const int n = gm.m.n_coordinates();
  laplace::sparse::sparse_ldlt f;
  std::vector<int> col{0}, row;
  std::vector<double> val;
  for (int c = 0; c < n; ++c) {
    for (int q = c; q < n; ++q) {
      const std::size_t e = q + static_cast<std::size_t>(n) * c;
      row.push_back(q);
      val.push_back(c == 2 || q == 2 ? (q == c ? 1.0 : 0.0) : sum[e] + S[e]);
    }
    col.push_back(static_cast<int>(row.size()));
  }
  REQUIRE(f.factorize(n, col.data(), row.data(), val.data()) == laplace::sparse::sparse_ldlt_outcome::positive_definite);
  const double ed = std::abs(f.log_abs_determinant() - r.inner_pivots.log_abs_determinant) / std::abs(f.log_abs_determinant());
  MESSAGE("outer Hessian against differences ", err, ", log determinant ", ed, ", pivots from ", r.inner_pivots.smallest, " to ",
          r.inner_pivots.largest, ", factor nonzeros ", r.inner_pivots.factor_nonzeros);
  CHECK(err <= bound_hessian);
  CHECK(ed <= bound_algebra);
}

// The Hessian is computed at every accepted point, the start included, before the budget is looked at.
TEST_CASE("fit report: an outer search that ends on its budget") {
  const group_model gm;
  for (int budget : {0, 1}) {
    auto crit = gm.make(gm.zeros());
    lo::newton_optimizer<> outer;
    outer.max_iterations = budget;
    outer.stop_rule.tolerance = 1e-12;
    const auto r = le::fit_marginal(crit, vec({std::log(0.4), -0.2}), outer);
    CHECK(r.optimizer.status == lo::optimizer_status::iteration_budget);
    CHECK(r.optimizer.iterations == budget);
    check_filled(r, crit);
    CHECK(r.criterion_at_optimum);
    CHECK(r.inner_point_at_optimum == r.inner_point);
  }
  // and an inner budget too short for the mode leaves nothing to read
  auto crit = gm.make(gm.zeros());
  crit.set_inner_iteration_budget(1);
  CHECK_FALSE(std::isfinite(crit.value(vec({std::log(0.4), -0.2}))));
  CHECK(crit.counts().inner_iterations == 1);
  CHECK(crit.counts().last_inner_failure == lo::optimizer_status::iteration_budget);
  CHECK_FALSE(crit.has_point());
  CHECK_THROWS_AS(crit.set_inner_iteration_budget(0), std::invalid_argument);
  crit.set_inner_iteration_budget(200);
  CHECK(std::isfinite(crit.value(vec({std::log(0.4), -0.2}))));
}

TEST_CASE("fit report: an outer optimizer without curvature leaves no Hessian") {
  const group_model gm;
  auto crit = gm.make(gm.zeros());
  const auto r = le::fit_marginal(crit, vec({std::log(0.4), -0.2}), lo::bfgs_optimizer<>{});
  CHECK(crit.counts().evaluations[2] == 0);
  CHECK_FALSE(r.outer_hessian_available);
  CHECK(r.outer_hessian.empty());
  CHECK(r.inner_point_at_optimum.empty());
  CHECK_FALSE(r.inner_pivots.available);
  // nor does a Hessian of an earlier fit pass for one of this fit
  (void)le::fit_marginal(crit, vec({std::log(0.4), -0.2}));
  REQUIRE(!crit.last_outer_hessian().outer_point.empty());
  const auto again = le::fit_marginal(crit, r.optimizer.point, lo::bfgs_optimizer<>{});
  CHECK_FALSE(again.outer_hessian_available);
}

// A line search that asks for more decrease than a quadratic gives and may try one step refuses the first one: the
// optimizer returns the start, and the criterion is left where the step was tried.
TEST_CASE("fit report: the record stays at the returned point after a line search that fails") {
  const group_model gm;
  auto crit = gm.make(gm.zeros());
  lo::newton_optimizer<> outer;
  outer.line_search.sufficient_decrease = 0.9, outer.line_search.max_evaluations = 1;
  const auto r = le::fit_marginal(crit, vec({std::log(0.4), -0.2}), outer);
  const std::vector<double> u(r.optimizer.point.data(), r.optimizer.point.data() + 2);
  MESSAGE("status ", static_cast<int>(r.optimizer.status), " after ", r.optimizer.iterations, " iterations, criterion at (",
          crit.last_outer_point()[0], ", ", crit.last_outer_point()[1], "), optimum at (", u[0], ", ", u[1], ")");
  CHECK(r.optimizer.status == lo::optimizer_status::line_search_failed);
  check_filled(r, crit);
  CHECK(crit.last_outer_point() != u);
  CHECK_FALSE(r.criterion_at_optimum);
  // evaluated there, the criterion answers at the optimum
  (void)crit.value(r.optimizer.point);
  CHECK(crit.last_outer_point() == u);
  CHECK(difference(crit.inner_point(), r.inner_point_at_optimum) <= 1e-7);
}

// y = X b + e with a known scale sigma: H = X'X / sigma^2, S the ridge 1 / tau^2 on the group effects.
TEST_CASE("fit report: factorized_inner_curvature against the closed form of a Gaussian regression") {
  const int n = 60, G = 4, N = 3 + G;
  const double log_sigma = -0.4, tau = 0.7, weight = std::exp(-2.0 * log_sigma);
  std::vector<double> x(n), one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 2, s.distrib = GAUSS, s.n_global = 3;
  s.n_groups = G, s.group_width = 1;
  matrix X(static_cast<std::size_t>(n) * N, 0.0);
  for (int i = 0; i < n; ++i) {
    x[i] = std::sin(1.7 * i);
    s.group.push_back((i * i + i / 3) % G);
    s.y.push_back(0.5 + 0.8 * x[i] + 0.3 * std::cos(2.9 * i));
    X[i] = 1.0, X[i + n] = x[i], X[i + static_cast<std::size_t>(n) * (3 + s.group[i])] = 1.0;
  }
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {link_node(1)};
  s.param_value = {0, 2};
  const auto m = le::build_row_model(s, 2, 7);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, -1, tau)};
  using objective = le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix>;
  objective obj(m, pen, {}, le::row_curvature::observed, {2});
  std::vector<double> x0(N, 0.0);
  x0[2] = log_sigma;
  const auto r = le::fit_inner(obj, vec(x0), tight());
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  le::factorized_inner_curvature<engine_distribs> at(obj, r.optimizer.point, {2});

  matrix A(static_cast<std::size_t>(N) * N, 0.0), H = A;
  for (int c = 0; c < N; ++c)
    for (int q = 0; q < N; ++q) {
      for (int i = 0; i < n; ++i) H[q + N * c] += weight * X[i + static_cast<std::size_t>(n) * q] * X[i + static_cast<std::size_t>(n) * c];
      A[q + N * c] = H[q + N * c] + (q == c && c >= 3 ? 1.0 / (tau * tau) : 0.0);
    }
  std::vector<char> keep(N, 1);
  keep[2] = 0;
  const matrix P = inverse_on(A, keep);
  const auto w = wave(N, 0.7), Pw = times(P, w);
  const double es = difference(at.inverse_curvature_times(w), Pw) / largest(Pw);
  double ee = 0.0, hat = 0.0, total = 0.0;
  for (int c = 0; c < N; ++c)
    for (int q = 0; q < N; ++q) {
      if (c >= 3 && q >= 3 && c != q) continue;  // two groups never meet
      ee = std::max(ee, std::abs(at.inverse_curvature_entry(q, c) - P[q + N * c]) / largest(P));
    }
  // the trace of the hat matrix X P X' W
  for (int i = 0; i < n; ++i)
    for (int c = 0; c < N; ++c)
      for (int q = 0; q < N; ++q) hat += weight * X[i + static_cast<std::size_t>(n) * c] * P[c + N * q] * X[i + static_cast<std::size_t>(n) * q];
  for (double d : at.degrees_of_freedom()) total += d;
  MESSAGE("closed form: solve ", es, ", entry ", ee, ", degrees of freedom ", total, " against the hat matrix ", std::abs(total - hat));
  CHECK(es <= bound_algebra);
  CHECK(ee <= bound_algebra);
  CHECK(std::abs(total - hat) <= bound_algebra * hat);
  CHECK(at.pivots().available);
  CHECK(at.pivots().smallest > 0.0);
  CHECK(at.penalty_curvature().value.size() == static_cast<std::size_t>(G));

  // refusals: a coordinate held by the objective and not named, one outside, and a curvature without a factor
  CHECK_THROWS_AS((le::factorized_inner_curvature<engine_distribs>(obj, r.optimizer.point)), std::invalid_argument);
  CHECK_THROWS_AS((le::factorized_inner_curvature<engine_distribs>(obj, r.optimizer.point, {N})), std::invalid_argument);
  objective flat(m, {}, {}, le::row_curvature::observed, {2});  // the intercept and the group effects are collinear
  lo::optimizer_vector far = vec(x0);
  far(2) = 200.0;  // the information of the location underflows to nearly nothing
  CHECK_THROWS_AS((le::factorized_inner_curvature<engine_distribs>(flat, far, {2})), std::invalid_argument);
}

// The class compiled in Laplace::engine for a model that carries its law gives what the list gives.
TEST_CASE("fit report: factorized_inner_curvature on the table of operations of a law") {
  const auto s = gauss_spec(200, 5, 31);
  const auto m = le::build_row_model(s, 2, 7);
  auto carried = le::build_row_model(s, 2, 7);
  le::attach_law(carried, le::law_operations_on<engine_distribs>());
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, -1, 0.5)};
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> a(m, pen);
  le::law_objective<lo::sparse_curvature_matrix> b(carried, pen);
  const auto r = le::fit_inner(a, vec(std::vector<double>(m.n_coordinates(), 0.0)), tight());
  le::factorized_inner_curvature<engine_distribs> fa(a, r.optimizer.point);
  le::factorized_inner_curvature<le::law_table> fb(b, r.optimizer.point);
  const auto w = wave(m.n_coordinates(), 0.7), x = fa.inverse_curvature_times(w);
  const double e = difference(fb.inverse_curvature_times(w), x) / largest(x);
  MESSAGE("table against list ", e);
  CHECK(e <= bound_algebra);
}
