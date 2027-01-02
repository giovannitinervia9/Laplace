// Shared by the tests of the optimizers chosen in fit_options: the comparison of a fit with that of Newton.
#pragma once

#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace optimizer_fit_test {

using namespace fit_test;

inline long count_of(const lm::fitted_model& f, const std::string& event) {
  for (const lm::certificate_event& e : f.certificate().events)
    if (e.name == event) return e.count;
  return 0;
}

// Two fits that end with a decrement of at most `tolerance` each have values that differ by about twice that, and estimates
// that differ by at most 2 sqrt(2 tolerance) standard errors.
inline void check_same_end(const std::string& what, const lm::fitted_model& f, const lm::fitted_model& newton,
                           double tolerance = 1e-6) {
  CAPTURE(what);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == newton.certificate().state);
  const double value = std::fabs(f.criterion().value - newton.criterion().value);
  double worst = 0.0;
  const numbers a = f.coefficient_table().numbers("estimate"), b = newton.coefficient_table().numbers("estimate"),
                se = newton.coefficient_table().numbers("standard_error");
  REQUIRE(a.size() == b.size());
  for (std::size_t j = 0; j < a.size(); ++j) {
    if (std::isfinite(se[j]) && se[j] > 0.0) worst = std::max(worst, std::fabs(a[j] - b[j]) / se[j]);
    else if (std::isfinite(b[j])) CHECK(std::fabs(a[j] - b[j]) <= 1e-6 * (1.0 + std::fabs(b[j])));
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    const auto& c = f.certificate();
    const lm::search_summary& s = c.criterion_search ? *c.criterion_search : c.coefficient_search;
    std::printf("%-44s value %.2g, estimates %.2g se; %s, %ld iterations, %ld gradients, decrement %.2g; %.2f s\n", what.c_str(),
                value, worst, s.status.c_str(), s.iterations, s.gradient_evaluations, s.decrement, c.elapsed_seconds);
    std::fflush(stdout);
  }
  CHECK(value <= 3.0 * tolerance);
  CHECK(worst <= 2.0 * std::sqrt(2.0 * tolerance));
}

// The optimizers of a smooth function but Newton, with settings for about ten numbers of size one.
inline std::vector<lo::smooth_optimizer_choice> other_optimizers() {
  return {lo::trust_region_settings{},
          lo::bfgs_settings{},
          lo::lbfgs_settings{},
          lo::conjugate_gradient_settings{},
          lo::barzilai_borwein_settings{},
          lo::gradient_descent_settings{.max_iterations = 5000},
          lo::adam_settings{.max_iterations = 5000, .learning_rate = 0.05},
          lo::bundle_settings{},
          lo::nelder_mead_settings{},
          lo::compass_settings{}};
}

inline lo::any_optimizer_choice as_inner(const lo::smooth_optimizer_choice& choice) {
  return std::visit([](const auto& settings) { return lo::any_optimizer_choice(settings); }, choice);
}

// 40 groups of 5 counts with an effect of each group and a smooth in z
struct grouped_counts {
  lm::data_table table;
  grouped_counts() {
    et::rng r(71);
    numbers y, x, z;
    std::vector<int> id;
    labels names;
    for (int g = 0; g < 40; ++g) {
      names.push_back("g" + std::to_string(g + 1));
      const double b = 0.5 * r.norm();
      for (int i = 0; i < 5; ++i) {
        x.push_back(r.norm()), z.push_back(r.unif()), id.push_back(g);
        const double mean = std::exp(0.8 + 0.4 * x.back() + std::sin(6.0 * z.back()) + b);
        double k = 0.0, p = r.unif();
        for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
        y.push_back(k);
      }
    }
    table.add_column("y", std::move(y));
    table.add_column("x", std::move(x));
    table.add_column("z", std::move(z));
    table.add_factor("id", std::move(id), std::move(names));
  }
  static lm::model_description model(bool smooth = true) {
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("id", {"1"});
    if (smooth) m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::smooth_term("z") + lm::random_term("id", {"1"});
    return m;
  }
};

}  // namespace optimizer_fit_test
