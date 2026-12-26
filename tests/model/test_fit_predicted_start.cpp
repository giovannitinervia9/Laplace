// fit() on a smooth of a moving value: the predicted inner starts keep the searches over the coefficients short.
#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>

using namespace fit_test;

TEST_CASE("fit: a smooth of a moving value, the searches over the coefficients stay short") {
  struct case_spec {
    std::string name;
    int seed;
    double expected;
    long bound;
  };
  const std::vector<case_spec> cases = {
      {"linear_smooth", 1, -170.65073826453, 60},
      {"exponential_smooth", 5, -158.43967280745, 100},
      {"logistic_smooth", 1, 1030.6307573045, 60},
  };

  for (const auto& c : cases) {
    const bool logistic = c.name == "logistic_smooth";
    const bool linear = c.name == "linear_smooth";
    et::rng r(c.seed);
    numbers y, time;
    for (int i = 0; i < 2000; ++i) {
      time.push_back(10.0 * r.unif());
      const double mean = logistic ? 1.0 + 3.0 / (1.0 + std::exp(-(time.back() - 5.0) / 0.8))
                                   : linear ? 1.0 + 0.3 * time.back() : 4.0 * std::exp(-0.14 * time.back());
      y.push_back(mean + std::exp(-1.5 + std::sin(2.0 * mean)) * r.norm());
    }
    lm::data_table t;
    t.add_column("y", y);
    t.add_column("time", time);
    lm::model_description m;
    const auto eta = m.value(
        "eta", logistic ? lm::term_sum(lm::curve_term("logistic4", "time"))
                        : linear ? lm::intercept_term() + lm::linear_term("time")
                                 : lm::term_sum(lm::formula_term(
                                       "c * exp(-b * time)", {{"c", lm::intercept_term()}, {"b", lm::intercept_term()}})));
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = eta;
    m.parameter("sigma") =
        lm::intercept_term() +
        lm::smooth_of_term(eta, linear ? lm::smooth_of_term_options{.dimension = 6, .range = lm::value_range{0.0, 5.0}}
                                       : lm::smooth_of_term_options{.dimension = 6});

    long total = 0;
    std::map<long, long> per_search;
    const lm::fit_progress_callback watch = [&](const lm::fit_progress& p) {
      if (p.phase == lm::fit_phase::coefficient_search) {
        ++total;
        ++per_search[p.coefficient_searches];
      }
      return lm::fit_request::proceed;
    };
    const lm::fitted_model f = lm::fit(m, t, {}, watch);
    long longest = 0;
    for (const auto& [search_id, steps] : per_search) longest = std::max(longest, steps);

    CAPTURE(c.name);
    CAPTURE(f.certificate().reason);
    MESSAGE(c.name, ": total ", total, ", longest ", longest);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    CHECK(std::abs(f.criterion().value - c.expected) <= 2e-6 * (1.0 + std::abs(c.expected)));
    CHECK(total <= c.bound);
    CHECK(longest <= 50);
  }
}
