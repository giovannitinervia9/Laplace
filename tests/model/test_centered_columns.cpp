// Shift invariance of penalized_term_options::centered across shifts 0, 1, 50 and 1e4, and equivalence to centering the
// columns by hand with the constant and its standard error transformed back to the origin of the data.
#include "centered_columns_common.hpp"

using namespace centered_test;

namespace {

constexpr int n_rows = 150;

constexpr double ridge_mu_bound = 1e-11;
constexpr double ridge_sigma_bound = 1e-11;
constexpr double ridge_sigma_factor_bound = 1e-11;
constexpr double lasso_sigma_bound = 1e-11;
constexpr double ridge_poisson_bound = 1e-11;
constexpr double ridge_both_bound = 1e-11;

double transformed_constant_error(const lm::fitted_model& fh, const std::string& equation, const std::string& label,
                                  const numbers& mean) {
  const lm::named_covariance v = fh.covariance();
  const std::size_t size = v.names.row_count();
  std::vector<std::size_t> idx(1 + static_cast<std::size_t>(p_columns));
  idx[0] = row_of(v.names, {{"equation", equation}, {"label", label}});
  for (int j = 0; j < p_columns; ++j) {
    idx[1 + static_cast<std::size_t>(j)] =
        row_of(v.names, {{"equation", equation}, {"term", "penalized(X)"}, {"label", "X[" + std::to_string(j + 1) + "]"}});
  }
  double a[1 + p_columns];
  a[0] = 1.0;
  for (int j = 0; j < p_columns; ++j) a[1 + j] = -mean[static_cast<std::size_t>(j)];

  double var = 0.0;
  for (std::size_t p = 0; p < idx.size(); ++p) {
    if (!std::isfinite(v.values[idx[p] * size + idx[p]])) continue;
    for (std::size_t q = 0; q < idx.size(); ++q) {
      if (!std::isfinite(v.values[idx[q] * size + idx[q]])) continue;
      var += a[p] * v.values[idx[p] * size + idx[q]] * a[q];
    }
  }
  return std::sqrt(var);
}

void check_against_by_hand(const lm::fitted_model& f0, const lm::fitted_model& fh, const shifted_data& d0,
                           const std::string& equation, double bound, const labels& constant_labels = {"intercept"}) {
  REQUIRE(f0.certificate().state == lm::certificate_state::converged);
  REQUIRE(fh.certificate().state == lm::certificate_state::converged);
  check_close(equation + " vs by hand: criterion", f0.criterion().value, fh.criterion().value, bound);
  check_close(equation + " vs by hand: conditional log-likelihood", f0.conditional_log_likelihood(),
              fh.conditional_log_likelihood(), bound);

  double mean_dot_b = 0.0;
  for (int j = 0; j < p_columns; ++j) {
    const double bh = slope(fh, equation, j);
    mean_dot_b += d0.mean[static_cast<std::size_t>(j)] * bh;
    check_close(equation + " vs by hand: slope " + std::to_string(j + 1), slope(f0, equation, j), bh, bound);
    check_close_or_nan(equation + " vs by hand: slope error " + std::to_string(j + 1),
                       slope(f0, equation, j, "standard_error"), slope(fh, equation, j, "standard_error"), bound);
  }

  for (const std::string& label : constant_labels) {
    check_close(equation + " vs by hand: " + label, coefficient(f0, equation, label),
                coefficient(fh, equation, label) - mean_dot_b, bound);
    check_close(equation + " vs by hand: " + label + " standard error",
                coefficient(f0, equation, label, "standard_error"),
                transformed_constant_error(fh, equation, label, d0.mean), bound);
  }
}

template <class BuildModel>
void check_invariance(BuildModel&& build_model, const std::vector<std::pair<std::string, labels>>& equations,
                      double bound) {
  const lm::fit_options o = options();
  const shifted_data d0(n_rows, 0.0, as_given);
  const lm::fitted_model f0 = lm::fit(build_model(d0.sd, true), d0.table, o);

  for (const double s : {1.0, 50.0, 1e4}) {
    CAPTURE(s);
    const shifted_data ds(n_rows, s, as_given);
    const lm::fitted_model fs = lm::fit(build_model(ds.sd, true), ds.table, o);
    for (const auto& [eq, const_labels] : equations) check_same(fs, f0, eq, s, bound, const_labels);
  }

  const shifted_data dh(n_rows, 0.0, by_hand);
  const lm::fitted_model fh = lm::fit(build_model(dh.sd, false), dh.table, o);
  for (const auto& [eq, const_labels] : equations) check_against_by_hand(f0, fh, d0, eq, bound, const_labels);
}

}  // namespace

TEST_CASE("centered columns: ridge in mu with the intercept on the criterion") {
  const auto build = [](const numbers& sd, bool centered) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") =
        mu_intercept(true) + lm::penalized_term("X", lm::ridge_law(), {.weights = sd, .centered = centered});
    return m;
  };
  check_invariance(build, {{"mu", {"intercept"}}}, ridge_mu_bound);
}

TEST_CASE("centered columns: ridge in sigma") {
  const auto build = [](const numbers& sd, bool centered) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = mu_intercept(false);
    m.parameter("sigma") =
        lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.weights = sd, .centered = centered});
    return m;
  };
  check_invariance(build, {{"sigma", {"intercept"}}}, ridge_sigma_bound);
}

TEST_CASE("centered columns: ridge in sigma beside a factor coded in full") {
  const auto build = [](const numbers& sd, bool centered) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = mu_intercept(false);
    m.parameter("sigma") = lm::linear_term("f", {.coding = lm::factor_coding::full}) +
                           lm::penalized_term("X", lm::ridge_law(), {.weights = sd, .centered = centered});
    return m;
  };
  check_invariance(build, {{"sigma", {"f[a]", "f[b]"}}}, ridge_sigma_factor_bound);
}

TEST_CASE("centered columns: lasso in sigma with lambda held") {
  const auto build = [](const numbers& sd, bool centered) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = mu_intercept(false);
    m.parameter("sigma") =
        lm::intercept_term() +
        lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(8.0)}), {.weights = sd, .centered = centered});
    return m;
  };
  check_invariance(build, {{"sigma", {"intercept"}}}, lasso_sigma_bound);
}

TEST_CASE("centered columns: ridge for poisson with the intercept on the criterion") {
  const auto build = [](const numbers& sd, bool centered) {
    lm::model_description m;
    m.response("k", lm::named_distrib("poisson"));
    m.parameter("mu") =
        mu_intercept(true) + lm::penalized_term("X", lm::ridge_law(), {.weights = sd, .centered = centered});
    return m;
  };
  check_invariance(build, {{"mu", {"intercept"}}}, ridge_poisson_bound);
}

TEST_CASE("centered columns: ridge in sigma and a second ridge in mu, both centered") {
  const auto build = [](const numbers& sd, bool centered) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") =
        mu_intercept(true) + lm::penalized_term("X", lm::ridge_law(), {.weights = sd, .centered = centered});
    m.parameter("sigma") =
        lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.weights = sd, .centered = centered});
    return m;
  };
  check_invariance(build, {{"mu", {"intercept"}}, {"sigma", {"intercept"}}}, ridge_both_bound);
}

TEST_CASE("centered columns: without centering, a shift of 5 changes the criterion of a ridge in sigma") {
  const auto build = [](const numbers& sd) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = mu_intercept(false);
    m.parameter("sigma") =
        lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.weights = sd, .centered = false});
    return m;
  };
  const shifted_data d0(n_rows, 0.0, as_given);
  const shifted_data d5(n_rows, 5.0, as_given);
  const lm::fitted_model f0 = lm::fit(build(d0.sd), d0.table, options());
  const lm::fitted_model f5 = lm::fit(build(d5.sd), d5.table, options());
  REQUIRE(f0.certificate().state == lm::certificate_state::converged);
  REQUIRE(f5.certificate().state == lm::certificate_state::converged);
  CHECK(std::fabs(f5.criterion().value - f0.criterion().value) > 1.0);
}
