// Fits of multivariate response laws whose precision has the zeros of a graph against Gaussian closed forms.
#include "fit_vector_common.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace fit_vector_test;
using pairs = std::vector<std::pair<int, int>>;

constexpr double error_bound = 1e-9;

const matrix factor = {1.0, 0.0, 0.0, 0.5, 0.8, 0.0, 0.4, 0.3, 0.9};
const pairs full = {{1, 2}, {1, 3}, {2, 3}};
const pairs chain = {{1, 2}, {2, 3}};

lm::structure_description inverse(pairs p) {
  return lm::correlation_inverse_structure(lm::graph_correlation(std::move(p)));
}

}  // namespace

TEST_CASE("zeros in the inverse against the Gaussian closed forms") {
  const vector_data v = sample(400, factor, 3, 106);

  const lm::fitted_model f_full = fitted(v, lm::mvgaussian2_distrib(lm::scaled_structure(inverse(full))));
  check_close("full inverse log-likelihood", f_full.conditional_log_likelihood(), gaussian_maximum(v, v.covariance),
              value_bound);

  matrix V = v.covariance;
  V[2] = V[6] = V[1] * V[5] / V[4];

  const lm::fitted_model f = fitted(v, lm::mvgaussian2_distrib(lm::scaled_structure(inverse(chain))));
  check_close("chain inverse log-likelihood", f.conditional_log_likelihood(), gaussian_maximum(v, V), value_bound);
  check_close("chain sd[a]", std::exp(free_value(f, "sd[a]")), std::sqrt(V[0]), estimate_bound);
  check_close("chain sd[b]", std::exp(free_value(f, "sd[b]")), std::sqrt(V[4]), estimate_bound);
  check_close("chain sd[c]", std::exp(free_value(f, "sd[c]")), std::sqrt(V[8]), estimate_bound);

  const double A = V[1] / std::sqrt(V[0] * V[4]);
  const double B = V[5] / std::sqrt(V[4] * V[8]);
  const double n = static_cast<double>(v.n);
  const double a2 = 1.0 - A * A;
  const double b2 = 1.0 - B * B;
  const double expected_corr[3] = {A, A * B, B};
  const double expected_se[3] = {
      a2 / std::sqrt(n),
      std::sqrt((B * B * a2 * a2 + A * A * b2 * b2 + A * A * B * B * a2 * b2) / n),
      b2 / std::sqrt(n),
  };

  const lm::result_table c = f.correlation_table();
  REQUIRE(c.row_count() == 3);
  const numbers& estimate = c.numbers("estimate");
  const numbers& error = c.numbers("standard_error");
  const labels& state = c.text("state");
  for (std::size_t i = 0; i < 3; ++i) {
    const std::string idx = std::to_string(i);
    check_close("chain correlation " + idx, estimate[i], expected_corr[i], estimate_bound);
    CHECK(state[i] == "estimated");
    check_close("chain correlation standard error " + idx, error[i], expected_se[i], error_bound);
  }
}

TEST_CASE("one scale over the inverse") {
  const vector_data v = sample(400, factor, 3, 106);

  const lm::fitted_model f = fitted(v, lm::mvgaussian2_distrib(lm::common_scale_structure(inverse(full))));
  const lm::fitted_model ref =
      fitted(v, lm::mvgaussian_distrib(lm::common_scale_structure(lm::unstructured_correlation())));

  check_close("common scale inverse log-likelihood", f.conditional_log_likelihood(), ref.conditional_log_likelihood(),
              value_bound);
  const lm::result_table cf = f.correlation_table();
  const lm::result_table cr = ref.correlation_table();
  REQUIRE(cf.row_count() == 3);
  REQUIRE(cr.row_count() == 3);
  for (std::size_t i = 0; i < 3; ++i) {
    check_close("common scale correlation " + std::to_string(i), cf.numbers("estimate")[i], cr.numbers("estimate")[i],
                estimate_bound);
  }
}

TEST_CASE("the power exponential with shape one is Gaussian") {
  const vector_data v = sample(400, factor, 3, 106);

  const lm::fitted_model ref = fitted(v, lm::mvgaussian2_distrib(lm::scaled_structure(inverse(chain))));

  lm::model_description m;
  m.response(v.names, lm::mvpowerexp2_distrib(lm::scaled_structure(inverse(chain))));
  m.parameter("beta") = lm::intercept_term().hold(0.0);
  const lm::fitted_model f = lm::fit(m, v.table, {.method = lm::fit_method::penalized_likelihood});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  check_close("power exponential chain log-likelihood", f.conditional_log_likelihood(),
              ref.conditional_log_likelihood(), value_bound);
  const lm::result_table cf = f.correlation_table();
  const lm::result_table cr = ref.correlation_table();
  REQUIRE(cf.row_count() == 3);
  REQUIRE(cr.row_count() == 3);
  for (std::size_t i = 0; i < 3; ++i) {
    check_close("power exponential chain correlation " + std::to_string(i), cf.numbers("estimate")[i],
                cr.numbers("estimate")[i], estimate_bound);
  }
}
