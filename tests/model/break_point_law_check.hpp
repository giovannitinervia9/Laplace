// Shared check of fit() with one random jump against the likelihood in closed form.
#pragma once

#include "break_point_exact.hpp"
#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace break_point_exact {

inline void check_law(const std::string& name, const jump_data& d, const laplace::model::model_description& m,
                      const laplace::model::data_table& t, const row_log_density& f, const std::string& other) {
  namespace lm = laplace::model;
  // no intervals, which take most of the time of a fit
  const lm::fitted_model fit = lm::fit(m, t, {.break_points = lm::break_point_fit_settings{.intervals = false}});
  CAPTURE(name);
  CAPTURE(fit.certificate().reason);
  REQUIRE(fit.certificate().state == lm::certificate_state::converged);
  CHECK(fit.certificate().route == lm::fit_route::break_points);
  REQUIRE(fit.certificate().break_points.has_value());

  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  const numbers p = {std::log(fit.hyper_table().numbers("estimate")[0]),
                     fit_test::coefficient(fit, "mu", "intercept"),
                     fit_test::coefficient(fit, "mu.change[1]", "intercept"),
                     fit_test::coefficient(fit, "mu.position[1]", "intercept"),
                     other.empty() ? 0.0 : fit_test::coefficient(fit, other, "intercept")};
  const numbers se = {fit.hyper_table().numbers("free_standard_error")[0],
                      fit_test::coefficient(fit, "mu", "intercept", "standard_error"),
                      fit_test::coefficient(fit, "mu.change[1]", "intercept", "standard_error"),
                      fit_test::coefficient(fit, "mu.position[1]", "intercept", "standard_error"),
                      other.empty() ? nan : fit_test::coefficient(fit, other, "intercept", "standard_error")};
  const std::vector<int> held = other.empty() ? std::vector<int>{4} : std::vector<int>{};

  const double error = fit.certificate().break_points->log_likelihood_error;
  const double exact_ll = exact_log_likelihood(d, p, f);
  const double ll_diff = std::fabs(fit.log_likelihood().value - exact_ll);
  MESSAGE(name << ": log-likelihood difference " << ll_diff << ", error " << error << ", numerical_error "
               << fit.certificate().break_points->numerical_error);
  CHECK(ll_diff <= 4.0 * error + 1e-6);

  const exact_maximum exact = maximize_exact(d, p, held, f);
  double max_dist = 0.0, max_rel = 0.0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    if (other.empty() && i == 4) continue;
    const double dist = std::fabs(p[i] - exact.p[i]) / exact.standard_error[i];
    const double rel = std::fabs(se[i] - exact.standard_error[i]) / exact.standard_error[i];
    max_dist = std::max(max_dist, dist);
    max_rel = std::max(max_rel, rel);
    CHECK(dist <= 0.05);
    CHECK(rel <= 0.05);
  }
  MESSAGE(name << ": largest distance " << max_dist << " se, largest relative se difference " << max_rel);

  const lm::result_table& sb = fit.subject_break_points();
  REQUIRE(sb.row_count() == static_cast<std::size_t>(d.subjects));
  double max_pos = 0.0, max_sd = 0.0;
  for (int g = 0; g < d.subjects; ++g) {
    const auto ug = static_cast<std::size_t>(g);
    const subject_answer ans = exact_subject(d, g, p, f);
    const double pos_diff = std::fabs(sb.numbers("position")[ug] - ans.position_mean) / ans.position_deviation;
    const double sd_diff =
        std::fabs(sb.numbers("position_standard_deviation")[ug] - ans.position_deviation) / ans.position_deviation;
    max_pos = std::max(max_pos, pos_diff);
    max_sd = std::max(max_sd, sd_diff);
    CHECK(pos_diff <= 0.1);
    CHECK(sd_diff <= 0.1);
  }
  MESSAGE(name << ": largest subject position difference " << max_pos << ", largest deviation difference " << max_sd);
}

}  // namespace break_point_exact
