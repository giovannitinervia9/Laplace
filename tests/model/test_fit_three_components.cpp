// fit() on laws with three components (a mixture, hidden states), standard errors of K = 3 shares, and a
// Gaussian mixture of two spreads.
#include "../../src/model/fitted_model_data.hpp"
#include "fit_common.hpp"

#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

double poisson(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

lm::model_description two_means(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("count", law);
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

lm::start_value start(const std::string& equation, double value) { return {equation, "intercept", "intercept", value}; }

int place_of(const lm::lowered_model& low, const std::string& equation) {
  const auto at = std::ranges::find(low.coordinates, equation, &lm::lowered_coordinate::equation);
  REQUIRE(at != low.coordinates.end());
  return static_cast<int>(at - low.coordinates.begin());
}

// the engine by hand from the same point, on the criterion or, for `likelihood`, over all the coordinates at once
std::pair<double, numbers> by_hand(const lm::lowered_model& low, const numbers& x, const std::vector<int>& outer,
                                   const std::vector<int>& held, bool likelihood) {
  if (!likelihood) {
    const hand_fit h(with_compiled_law(low.spec, low.law), {}, {}, outer, held, x);
    numbers at;
    for (std::size_t j = 0; j < x.size(); ++j) at.push_back(h.x(j));
    return {h.report.optimizer.value, at};
  }
  const le::row_model model = with_compiled_law(low.spec, low.law);
  le::law_objective<lo::sparse_curvature_matrix> objective(model, {}, {}, le::row_curvature::observed_else_expected, held);
  const auto r = le::fit_inner(objective, lo::optimizer_point(vector_of(x)), lo::newton_optimizer<>{});
  return {r.optimizer.value, numbers(r.optimizer.point.data(), r.optimizer.point.data() + x.size())};
}

lm::fitted_model compare_three(const lm::model_description& m, const lm::data_table& t, const numbers& starts_of_mu,
                               const labels& equations_on_criterion, lm::fit_method method) {
  REQUIRE(starts_of_mu.size() == 3);
  const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  numbers x(low.coordinates.size(), 0.0);
  const labels mu_equations{"mu[1]", "mu[2]", "mu[3]"};
  std::vector<lm::start_value> user_starts;
  for (std::size_t k = 0; k < 3; ++k) {
    x[static_cast<std::size_t>(place_of(low, mu_equations[k]))] = starts_of_mu[k];
    user_starts.push_back(start(mu_equations[k], starts_of_mu[k]));
  }
  std::vector<int> outer, held;
  for (const std::string& e : equations_on_criterion) {
    outer.push_back(place_of(low, e));
    user_starts.push_back(start(e, 0.1));  // the weights and the moves take starts too
  }
  std::ranges::sort(outer);
  for (const lm::held_coordinate& h : low.held) held.push_back(h.coordinate);
  const auto [value, at] = by_hand(low, x, outer, held, method == lm::fit_method::penalized_likelihood);

  const lm::fitted_model from_user = lm::fit(m, t, {.method = method, .starts = user_starts});
  CAPTURE(from_user.certificate().reason);
  CHECK(from_user.certificate().state == lm::certificate_state::converged);
  const lm::fitted_model automatic = lm::fit(m, t, {.method = method});
  CAPTURE(automatic.certificate().reason);
  CHECK(automatic.certificate().state == lm::certificate_state::converged);

  check_close("criterion from user starts", from_user.criterion().value, value, 1e-9);
  check_close("criterion without starts", automatic.criterion().value, value, 1e-9);
  for (const labels& equations : {mu_equations, equations_on_criterion})
    for (const std::string& e : equations) {
      const int j = place_of(low, e);
      const double sign = low.coordinates[static_cast<std::size_t>(j)].negated ? -1.0 : 1.0;
      check_close("coefficient of " + e, coefficient(from_user, e, "intercept"), sign * at[static_cast<std::size_t>(j)], 1e-6);
      CHECK(coefficient(from_user, e, "intercept", "standard_error") > 0.0);
    }
  CHECK(from_user.coefficient_table().row_count() == 3 + equations_on_criterion.size());
  for (const std::string& e : mu_equations)
    check_close("constant " + e, constant(automatic, e), std::exp(at[static_cast<std::size_t>(place_of(low, e))]), 1e-5);
  return automatic;
}

lm::data_table three_mixture_data() {
  et::rng r(63);
  numbers y;
  for (int i = 0; i < 900; ++i) {
    const double u = r.unif();
    const double mean = u < 0.3 ? 0.8 : (u < 0.7 ? 5.0 : 14.0);
    y.push_back(poisson(r, mean));
  }
  lm::data_table t;
  t.add_column("count", std::move(y));
  return t;
}

lm::data_table three_hidden_state_data() {
  et::rng r(65);
  const double means[3] = {0.8, 5.0, 14.0};
  numbers y, time;
  int state = 0;
  for (int i = 0; i < 900; ++i) {
    const double u = r.unif();
    if (u >= 0.8) state = (state + (u < 0.9 ? 1 : 2)) % 3;
    y.push_back(poisson(r, means[state]));
    time.push_back(static_cast<double>(i));
  }
  lm::data_table t;
  t.add_column("count", std::move(y));
  t.add_column("time", std::move(time));
  return t;
}

numbers softmax_ratios(const numbers& c) {
  numbers a = c;
  a.push_back(0.0);
  const double peak = *std::ranges::max_element(a);
  numbers p(a.size(), 0.0);
  double total = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) p[i] = std::exp(a[i] - peak), total += p[i];
  for (double& v : p) v /= total;
  return p;
}

// the inverse of the information of all the coordinates, by Gauss and Jordan
numbers inverse_information(const lm::fitted_model_data& d) {
  const std::size_t n = d.x.size();
  numbers a(n * n, 0.0), b(n * n, 0.0);
  for (std::size_t q = 0; q < d.information.value.size(); ++q) {
    const auto i = static_cast<std::size_t>(d.information.row[q]), j = static_cast<std::size_t>(d.information.column[q]);
    a[i * n + j] = a[j * n + i] = d.information.value[q];
  }
  for (std::size_t i = 0; i < n; ++i) b[i * n + i] = 1.0;
  for (std::size_t p = 0; p < n; ++p) {
    const double pivot = a[p * n + p];
    for (std::size_t j = 0; j < n; ++j) a[p * n + j] /= pivot, b[p * n + j] /= pivot;
    for (std::size_t i = 0; i < n; ++i) {
      if (i == p) continue;
      const double f = a[i * n + p];
      for (std::size_t j = 0; j < n; ++j) a[i * n + j] -= f * a[p * n + j], b[i * n + j] -= f * b[p * n + j];
    }
  }
  return b;
}

void check_share_errors(const lm::fitted_model& f, const labels& coef_equations, const labels& prob_names) {
  const auto& d = f.data();
  const bool likelihood = f.plan().route == lm::fit_route::penalized_likelihood;
  const numbers covariance = likelihood ? inverse_information(d) : d.criterion_covariance;
  const std::size_t n_u = likelihood ? d.x.size() : d.u.size();
  const std::size_t m = coef_equations.size();
  REQUIRE(prob_names.size() == m + 1);
  REQUIRE(covariance.size() == n_u * n_u);

  numbers c(m, 0.0);
  std::vector<std::size_t> u_idx(m, 0);
  for (std::size_t b = 0; b < m; ++b) {
    c[b] = coefficient(f, coef_equations[b], "intercept");
    const int j = place_of(d.lowered, coef_equations[b]);
    u_idx[b] = static_cast<std::size_t>(j);
    if (likelihood) continue;
    const auto at = std::ranges::find(d.on_criterion, j);
    REQUIRE(at != d.on_criterion.end());
    u_idx[b] = d.penalties.coordinates.size() + static_cast<std::size_t>(at - d.on_criterion.begin());
  }

  constexpr double step = 1e-5;
  std::vector<numbers> g(m + 1, numbers(m, 0.0));
  for (std::size_t b = 0; b < m; ++b) {
    numbers cp = c, cm = c;
    cp[b] += step;
    cm[b] -= step;
    const numbers pp = softmax_ratios(cp), pm = softmax_ratios(cm);
    for (std::size_t k = 0; k < m + 1; ++k) g[k][b] = (pp[k] - pm[k]) / (2.0 * step);
  }

  for (std::size_t k = 0; k < m + 1; ++k) {
    double var = 0.0;
    for (std::size_t r = 0; r < m; ++r)
      for (std::size_t s = 0; s < m; ++s)
        var += g[k][r] * covariance[u_idx[r] + n_u * u_idx[s]] * g[k][s];
    check_close("standard error of " + prob_names[k], constant(f, prob_names[k], "standard_error"), std::sqrt(var), 1e-7);
  }
}

const numbers three_starts{std::log(1.0), std::log(5.0), std::log(13.0)};

}  // namespace

TEST_CASE("fit: a mixture of three Poisson laws") {
  const lm::model_description m = two_means(lm::named_distrib("poisson").mixture(3));
  const lm::fitted_model f = compare_three(m, three_mixture_data(), three_starts, {"component_weight[1]", "component_weight[2]"},
                                           lm::fit_method::marginal_laplace);
  CHECK(constant(f, "mu[1]") < constant(f, "mu[2]"));
  CHECK(constant(f, "mu[2]") < constant(f, "mu[3]"));
  check_close("weights sum to 1",
              constant(f, "component_weight[1]") + constant(f, "component_weight[2]") + constant(f, "component_weight[3]"),
              1.0, 1e-15);
}

TEST_CASE("fit: three hidden states") {
  const lm::model_description m = two_means(lm::named_distrib("poisson").hidden_states(3, {.order = "time"}));
  const lm::fitted_model f = compare_three(
      m, three_hidden_state_data(), three_starts,
      {"transition[1, 2]", "transition[1, 3]", "transition[2, 1]", "transition[2, 3]", "transition[3, 1]", "transition[3, 2]"},
      lm::fit_method::penalized_likelihood);
  for (int a = 1; a <= 3; ++a) {
    double total = 0.0;
    for (int b = 1; b <= 3; ++b) total += constant(f, "transition[" + std::to_string(a) + ", " + std::to_string(b) + "]");
    check_close("moves from state " + std::to_string(a) + " sum to 1", total, 1.0, 1e-15);
  }
}

TEST_CASE("fit: standard errors of weights and moves for three components") {
  const lm::fitted_model fm = lm::fit(two_means(lm::named_distrib("poisson").mixture(3)), three_mixture_data(),
                                      {.method = lm::fit_method::marginal_laplace});
  CAPTURE(fm.certificate().reason);
  CHECK(fm.certificate().state == lm::certificate_state::converged);
  check_share_errors(fm, {"component_weight[1]", "component_weight[2]"},
                     {"component_weight[1]", "component_weight[2]", "component_weight[3]"});

  const lm::fitted_model fh =
      lm::fit(two_means(lm::named_distrib("poisson").hidden_states(3, {.order = "time"})), three_hidden_state_data());
  CAPTURE(fh.certificate().reason);
  CHECK(fh.certificate().state == lm::certificate_state::converged);
  for (int a = 1; a <= 3; ++a) {
    labels coef_equations, prob_names;
    for (int b = 1; b <= 3; ++b) {
      if (b == a) continue;
      const std::string name = "transition[" + std::to_string(a) + ", " + std::to_string(b) + "]";
      coef_equations.push_back(name);
      prob_names.push_back(name);
    }
    prob_names.push_back("transition[" + std::to_string(a) + ", " + std::to_string(a) + "]");
    check_share_errors(fh, coef_equations, prob_names);
  }
}

TEST_CASE("fit: a Gaussian mixture of two spreads") {
  et::rng r(66);
  numbers y;
  for (int i = 0; i < 800; ++i) y.push_back(r.norm() * (r.unif() < 0.6 ? 0.5 : 3.0));
  lm::data_table t;
  t.add_column("y", std::move(y));

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1").mixture(2));
  m.parameter("mu") = lm::intercept_term();
  m.parameter("sigma").per_component() = lm::intercept_term();

  const lm::fitted_model f = lm::fit(m, t, {.starts = {start("sigma[1]", std::log(0.5)), start("sigma[2]", std::log(3.0))}});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(std::fabs(constant(f, "sigma[1]") - 0.5) < 0.15);
  CHECK(std::fabs(constant(f, "sigma[2]") - 3.0) < 0.6);

  const lm::fitted_model g = lm::fit(m, t);
  CAPTURE(g.certificate().reason);
  CHECK(g.certificate().state == lm::certificate_state::converged);
  check_close("criterion without starts", g.criterion().value, f.criterion().value, 1e-9);
}
