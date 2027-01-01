// Simulated responses of scaled-score recursions (gamma and poisson) and of a series whose scaled score does not exist.
#include "recursion_models.hpp"
#include "simulated_series_common.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace {
using namespace simulated_series_test;
using engine_test::score_distribs;
constexpr double draw_bound = 1e-12;
}  // namespace

TEST_CASE("engine simulated series: gamma with scaled scores") {
  for (const double d : {0.0, 0.5, 1.0}) {
    std::vector<double> x;
    const auto s = engine_test::score_simulated_spec("gamma", 6, 40, d, 31u, &x);
    check_draws<score_distribs, ld::gamma1_distrib>("gamma, d = " + std::to_string(d), s, ld::gamma1_distrib::n_params,
                                                    x, 211u, 0u, draw_bound);
  }
}

TEST_CASE("engine simulated series: poisson with scaled scores") {
  for (const double d : {0.0, 0.5, 1.0}) {
    std::vector<double> x;
    const auto s = engine_test::score_simulated_spec("poisson", 6, 40, d, 31u, &x);
    check_draws<score_distribs, ld::poisson_distrib>("poisson, d = " + std::to_string(d), s,
                                                     ld::poisson_distrib::n_params, x, 223u, 0u, draw_bound);
  }
}

TEST_CASE("engine simulated series: the units after a scaled score that does not exist are NaN") {
  // log mu = -800 underflows, so the information of the Poisson law is 0 at the first unit of each series
  const auto s = engine_test::score_reference_spec("poisson", 1.0);
  const le::row_model m = le::build_row_model(s, ld::poisson_distrib::n_params);
  std::vector<double> x = engine_test::read_score_x0("poisson");
  x[0] = -800.0;
  const std::vector<double> y = le::row_model_simulated_responses<score_distribs>(m, x, 227u, 0u);
  REQUIRE(y.size() == s.y.size());
  const auto& r = s.reduction.recursion;
  for (std::size_t i = 0; i < y.size(); ++i) {
    bool first = true;
    for (std::size_t j = 0; j < y.size(); ++j)
      first = first && !(r.series[j] == r.series[i] && r.order[j] < r.order[i]);
    if (first) {
      CHECK(std::isfinite(y[i]));
      CHECK(y[i] == 0.0);
    } else {
      CHECK(std::isnan(y[i]));
    }
  }
}
