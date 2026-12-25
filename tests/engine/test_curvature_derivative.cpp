// The derivative of the inner curvature along the criterion (laplace_marginal_criterion::curvature_derivative()) on models
// without kinks: against differences over refits, against closed forms, with outer coordinates that are shared or have no
// effect, and the refusals. Host code: the kernels are launched by the library's functions.

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include "curvature_derivative_checks.hpp"
#include "engine_models.hpp"

#include <stdexcept>

namespace {

namespace ld = laplace::distrib;
using namespace engine_test;
using namespace curvature_derivative_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;

struct smooth_case {
  le::row_model model;
  std::vector<le::penalty_term> penalties;
  std::vector<le::penalty_hyperparameter> hyper;
  std::vector<int> outer, fixed;
  std::vector<double> u;
  le::marginal_determinant_information info = le::marginal_determinant_information::observed;
  std::vector<double> zeros() const { return std::vector<double>(static_cast<std::size_t>(model.n_coordinates()), 0.0); }
  std::unique_ptr<criterion> make(const std::vector<double>& start) const {
    auto c = std::make_unique<criterion>(model, penalties, hyper, outer, fixed, start, tight());
    c->set_determinant_information(info);
    return c;
  }
};

void check_case(const std::string& what, const smooth_case& s) {
  INFO(what);
  auto make = [&](const std::vector<double>& x) { return s.make(x); };
  auto crit = s.make(s.zeros());
  REQUIRE(std::isfinite(crit->value(vec(s.u))));
  check_differences(what, *crit, s.u, 2e-3, make);
}

smooth_case gaussian_case() {
  const auto s = gauss_spec(400, 10, 31);
  return {le::build_row_model(s, 2, 7), {group_gaussian_prior(s, 0, 0, 1.0)}, {{log_link()}}, {2}, {}, {std::log(0.4), -0.2}};
}

// mu = X b with an intercept, the last column a group when `groups` > 0; log sigma is the last global coordinate
le::row_model_spec mean_spec(const std::vector<std::vector<double>>& x, const std::vector<double>& y, int groups) {
  le::row_model_spec s;
  const int p = static_cast<int>(x.size());
  const std::vector<double> one(y.size(), 1.0);
  s.n_predictors = 2;
  s.distrib = GAUSS;
  s.n_global = p + 1;
  s.y = y;
  for (int j = 0; j < p; ++j) s.design.push_back(le::design_column(0, x[j], j));
  s.design.push_back(le::design_column(1, one, p));
  if (groups > 0) {
    s.n_groups = groups, s.group_width = 1;
    for (std::size_t i = 0; i < y.size(); ++i) s.group.push_back(static_cast<int>(i) % groups);
    s.design.push_back(le::design_group_effect(s, 0, one, 0));
  }
  s.nodes = {link_node(1)};
  s.param_value = {0, 2};
  return s;
}

// nu(w) = 2 (w'Pw)^2 / (g' W g), g the derivative of w'Pw and W the inverse of the Hessian of the criterion
double satterthwaite(criterion& c, const std::vector<double>& u, const std::vector<double>& w) {
  const int A = static_cast<int>(u.size());
  lo::optimizer_vector gradient("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  REQUIRE(std::isfinite(c.value_gradient_curvature(vec(u), gradient, H)));
  const auto y = c.inverse_curvature_times(w);
  const auto g = c.curvature_derivative().quadratic_forms(y);
  double variance = 0.0;
  if (A == 1) variance = g[0] * g[0] / H(0, 0);
  else {
    REQUIRE(A == 2);
    const double det = H(0, 0) * H(1, 1) - H(0, 1) * H(1, 0);
    variance = (g[0] * g[0] * H(1, 1) - 2.0 * g[0] * g[1] * H(0, 1) + g[1] * g[1] * H(0, 0)) / det;
  }
  const double v = dot(w, y);
  return 2.0 * v * v / variance;
}

}  // namespace

TEST_CASE("curvature derivative: Gaussian with a group prior and a coefficient on the criterion, both determinants") {
  auto s = gaussian_case();
  check_case("observed", s);
  s.info = le::marginal_determinant_information::expected;
  check_case("expected", s);
}

TEST_CASE("curvature derivative: a Student t prior, and a covariance over the effects of two predictors") {
  {
    const auto s = gauss_spec(400, 10, 34);
    check_case("Student t prior", {le::build_row_model(s, 2, 7),
                                   {univariate_prior(ld::student_t1_distrib{}, s.n_global, s.n_groups, 1, {0, 1}, {1.0, 4.0})},
                                   {{log_link()}, {log_link()}}, {}, {}, {std::log(0.4), std::log(3.0)}});
  }
  {
    const auto s = gauss2_spec(500, 12, 37);
    using chol = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
    chol S;
    S.dim = 2, S.b = laplace::bijector::log_cholesky_bijector{2};
    using mvg = ld::mvgaussian1_distrib<chol>;
    std::vector<std::vector<int>> reps;
    for (int g = 0; g < s.n_groups; ++g) reps.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
    check_case("covariance", {le::build_row_model(s, 2, 7),
                              {le::make_penalty_term(laplace::penalty::distrib_penalty<mvg>{mvg(S)}, reps, {0, 1, 2})},
                              {{}, {}, {}}, {2}, {}, {-0.7, 0.1, -1.5, -0.2}});
  }
}

TEST_CASE("curvature derivative: two crossed groupings, a hyperparameter that two penalties share") {
  const auto s = crossed_spec(600, 8, 6, 39);
  const int first = s.n_global + 2 * s.n_groups;
  smooth_case c{le::build_row_model(s, 2, 7),
                {univariate_prior(ld::gaussian1_distrib{}, s.n_global, s.n_groups, 2, {0}, {1.0}),
                 univariate_prior(ld::gaussian1_distrib{}, first, s.crossed[0].n_groups, 1, {0}, {1.0}),
                 univariate_prior(ld::gaussian1_distrib{}, s.n_global + 1, s.n_groups, 2, {1}, {1.0})},
                {{log_link()}, {log_link()}}, {}, {}, {std::log(0.4), std::log(0.35)}};
  check_case("crossed", c);
}

TEST_CASE("curvature derivative: linear regression against its closed form") {
  const int n = 20, p = 5;
  rng r(5);
  std::vector<std::vector<double>> x(p, std::vector<double>(n, 1.0));
  std::vector<double> y(n);
  for (int i = 0; i < n; ++i) {
    y[i] = 1.0;
    for (int j = 1; j < p; ++j) x[j][i] = r.norm(), y[i] += 0.3 * j * x[j][i];
    y[i] += 0.7 * r.norm();
  }
  const smooth_case s{le::build_row_model(mean_spec(x, y, 0), 2), {}, {}, {p}, {}, {std::log(0.7)}};
  auto crit = s.make(s.zeros());
  const auto fit = le::fit_marginal(*crit, vec(s.u), tight());
  REQUIRE(lo::optimizer_succeeded(fit.optimizer.status));
  const std::vector<double> u = {fit.optimizer.point(0)};
  auto w = wave(p + 1, 0.7);
  w[p] = 0.0;
  const double nu = satterthwaite(*crit, u, w);
  const matrix d = dense(crit->curvature_derivative(), 0);
  double error = 0.0, scale = 0.0;
  for (int j = 0; j < p; ++j)
    for (int k = 0; k < p; ++k) {
      const double exact = -2.0 * dot(x[j], x[k]) * std::exp(-2.0 * u[0]);
      error = std::max(error, std::abs(d[j + (p + 1) * k] - exact)), scale = std::max(scale, std::abs(exact));
    }
  MESSAGE("regression: -2 X'X / sigma^2 ", error / scale, ", degrees of freedom ", nu, " - ", n - p, " = ", nu - (n - p));
  CHECK(error <= 1e-13 * scale);
  CHECK(std::abs(nu - (n - p)) <= 1e-9 * (n - p));

  // with sigma held the curvature of the mean does not depend on a coefficient on the criterion
  const smooth_case held{s.model, {}, {}, {1}, {p}, {0.3}};
  auto c = held.make(held.zeros());
  REQUIRE(std::isfinite(c->value(vec(held.u))));
  const auto forms = c->curvature_derivative().quadratic_forms(c->inverse_curvature_times(w));
  REQUIRE(forms.size() == 1);
  CHECK(forms[0] == 0.0);

  // an outer coordinate that no row reads: its matrix is there, and zero
  auto spec = mean_spec(x, y, 0);
  spec.n_global = p + 2;
  const smooth_case unread{le::build_row_model(spec, 2), {}, {}, {p, p + 1}, {}, {std::log(0.7), 0.4}};
  auto idle = unread.make(unread.zeros());
  REQUIRE(std::isfinite(idle->value(vec(unread.u))));
  const auto e = idle->curvature_derivative();
  REQUIRE(e.n_outer == 2);
  REQUIRE(e.value.size() == 2 * e.row.size());
  CHECK(largest(dense(e, 0)) > 0.0);
  CHECK(largest(dense(e, 1)) == 0.0);
  CHECK(e.quadratic_forms(wave(e.n, 0.7))[1] == 0.0);
}

TEST_CASE("curvature derivative: the constant of a balanced grouping has one degree of freedom less than its groups") {
  const int groups = 8, size = 5;
  rng r(11);  // the variance between the groups is estimated above zero
  std::vector<double> y(groups * size), effect(groups);
  for (double& e : effect) e = 0.8 * r.norm();
  for (int i = 0; i < groups * size; ++i) y[i] = 1.0 + effect[i % groups] + 0.6 * r.norm();
  const auto spec = mean_spec({std::vector<double>(y.size(), 1.0)}, y, groups);
  const smooth_case s{le::build_row_model(spec, 2), {group_gaussian_prior(spec, 0, 0, 1.0)}, {{log_link()}}, {1}, {},
                      {std::log(0.8), std::log(0.6)}};
  auto crit = s.make(s.zeros());
  const auto fit = le::fit_marginal(*crit, vec(s.u), tight());
  REQUIRE(lo::optimizer_succeeded(fit.optimizer.status));
  std::vector<double> w = s.zeros();
  w[0] = 1.0;
  const double nu = satterthwaite(*crit, {fit.optimizer.point(0), fit.optimizer.point(1)}, w);
  MESSAGE("balanced grouping: degrees of freedom ", nu, " - ", groups - 1, " = ", nu - (groups - 1));
  // exact at the minimum only: a decrement of 1e-15 leaves the outer vector within about 3e-8 of it
  CHECK(std::abs(nu - (groups - 1)) <= 1e-7 * (groups - 1));
}

TEST_CASE("curvature derivative: the evaluations of a criterion that was asked, and the refusals") {
  const auto s = gaussian_case();
  check_asked_against_silent("smooth", s.u, [&](const std::vector<double>& x) { return s.make(x); }, s.zeros());
  auto crit = s.make(s.zeros());
  CHECK_THROWS_AS((void)crit->curvature_derivative(), std::logic_error);
  REQUIRE(std::isfinite(crit->value(vec(s.u))));
  const auto d = crit->curvature_derivative();
  const long passes = crit->counts().outer_passes[1];
  CHECK_NOTHROW((void)crit->curvature_derivative(d.value.size()));
  CHECK(crit->counts().outer_passes[1] == passes + 1);
  std::string text;
  try {
    (void)crit->curvature_derivative(d.value.size() - 1);
  } catch (const std::length_error& e) {
    text = e.what();
  }
  CHECK(text.find(std::to_string(d.value.size()) + " numbers") != std::string::npos);
  CHECK(crit->counts().outer_passes[1] == passes + 1);  // refused before the pass
  CHECK_THROWS_AS((void)d.quadratic_forms(std::vector<double>(d.n + 1, 0.0)), std::invalid_argument);
}
