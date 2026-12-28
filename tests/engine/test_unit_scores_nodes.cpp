// The scores of the units with smooths of moving values (two smooths and one smooth), a finite mixture by row, and a
// censored Weibull law.
#include "censored_fit.hpp"
#include "engine_instances.hpp"
#include "mixture_common.hpp"
#include "multi_smooth_models.hpp"
#include "unit_scores_common.hpp"

namespace {
namespace uv = unit_values_test;
using namespace unit_scores_test;

constexpr double difference_bound = 2e-9;
constexpr double sum_bound = 2e-15;
}  // namespace

TEST_CASE("engine unit scores: two smooths of moving values") {
  const auto c = multi_smooth_test::make_model("two", 200, 10, 11u);
  const le::row_model m = le::build_row_model(c.spec, 2);
  (void)check_scores<engine_test::engine_smooth_distribs>("two smooths", m, uv::padded(c.x0, m), difference_bound,
                                                          sum_bound);
}

TEST_CASE("engine unit scores: one smooth of a moving value") {
  const auto c = multi_smooth_test::make_model("one", 200, 10, 11u);
  const le::row_model m = le::build_row_model(c.spec, 2);
  (void)check_scores<engine_test::engine_smooth_distribs>("one smooth", m, uv::padded(c.x0, m), difference_bound,
                                                          sum_bound);
}

TEST_CASE("engine unit scores: finite mixture by row") {
  const auto s = mixture_test::poisson_mixture_spec(150, 10, 13u);
  const le::row_model m = le::build_row_model(s, 3);
  (void)check_scores<le::distrib_list<mixture_test::poisson_mixture>>(
      "mixture", m, uv::padded({0.2, 0.4, 1.8, -0.3, -0.6}, m), difference_bound, sum_bound);
}

TEST_CASE("engine unit scores: censored Weibull") {
  using namespace censored_fit_test;
  const auto s = censored_spec(WEIBULL, 160, 0, 17u);
  const le::row_model m = le::build_row_model(s, 2);
  (void)check_scores<le::distrib_list<cens_weibull>>("censored", m, {0.5, 0.6, 0.3, 0.4}, difference_bound, sum_bound);
}
