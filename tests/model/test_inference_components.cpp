// The degrees of freedom and the profiles of fits of laws with components: coordinates with the opposite
// sign of the coefficient of the description.
#include "after_fit_common.hpp"

#include <laplace/model/profile.hpp>

using namespace after_fit_test;

namespace {

const numbers counts{1, 0, 2, 9, 11, 1, 2, 8, 10, 12, 0, 1, 9, 7, 3, 1};

// The first mean is integrated, the second is on the criterion with the weights or the moves.
lm::model_description two_means(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("y", law);
  m.parameter("mu").component(1) = lm::intercept_term();
  m.parameter("mu").component(2) = lm::intercept_term().role(lm::coordinate_role::on_criterion);
  return m;
}
lm::fitted_model fitted(const lm::model_description& m, const lm::data_table& t) {
  return lm::fit(m, t, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-10,
                        .starts = {{"mu[1]", "intercept", "intercept", 0.2}, {"mu[2]", "intercept", "intercept", 2.2}}});
}

}  // namespace

TEST_CASE("inference: latent classes count the means and the weight") {
  lm::data_table t;
  t.add_column("y", counts);
  t.add_factor("g", std::vector<int>{0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6}, {"a", "b", "c", "d", "e", "f", "h"});
  const lm::fitted_model f = fitted(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), t);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table k = f.degrees_of_freedom_table();
  CHECK(k.row_count() == 4);  // two means, the weight and the total
  CHECK(k.numbers("coefficients").back() == 3.0);
  for (std::size_t i = 0; i + 1 < k.row_count(); ++i) CHECK(!k.text("equation")[i].empty());
  CHECK(std::isfinite(k.numbers("corrected_degrees_of_freedom").back()));
}

TEST_CASE("profile: a move between hidden states has the sign of the description") {
  numbers time;
  for (std::size_t i = 0; i < counts.size(); ++i) time.push_back(static_cast<double>(i));
  lm::data_table t;
  t.add_column("y", counts);
  t.add_column("time", time);
  const lm::model_description m = two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time"}));
  const lm::fitted_model f = fitted(m, t);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::fitted_profile p = lm::profile(f, t, {"transition[1, 2]", "intercept", "intercept"}, {.level = 0.5, .points = 5});
  const double estimate = coefficient(f, "transition[1, 2]", "intercept"), lower = p.interval.numbers("lower")[0],
               upper = p.interval.numbers("upper")[0];
  CHECK(p.interval.numbers("estimate")[0] == estimate);
  CHECK(p.interval.text("lower_state")[0] == "found");
  CHECK(p.interval.text("upper_state")[0] == "found");
  CHECK(lower < estimate);
  CHECK(estimate < upper);
  const numbers &value = p.points.numbers("value"), &root = p.points.numbers("signed_root");
  CHECK(value == p.points.numbers("free_value"));
  for (std::size_t i = 0; i < value.size(); ++i) {
    if (i > 0) CHECK(value[i] > value[i - 1]);
    if (value[i] != estimate) CHECK((root[i] > 0.0) == (value[i] > estimate));
  }
  // the criterion of the model that the description holds there
  const double bound = 0.6744897501960817;  // the normal quantile of 0.75
  for (const double end : {lower, upper}) {
    lm::model_description held = m;
    held.transition(1, 2) = lm::intercept_term().hold(end);
    const lm::fitted_model g = fitted(held, t);
    REQUIRE(g.certificate().state == lm::certificate_state::converged);
    check_close("root at an end", std::sqrt(2.0 * (g.criterion().value - f.criterion().value)), bound, 1e-6);
  }

  // the mean of a component is the exponential of its constant
  const lm::fitted_profile mean = lm::profile(f, t, {"mu[2]"}, {.points = 0});
  const lm::fitted_profile constant_of_mean = lm::profile(f, t, {"mu[2]", "intercept", "intercept"}, {.points = 0});
  for (const char* side : {"estimate", "lower", "upper"})
    check_close(side, std::log(mean.interval.numbers(side)[0]), constant_of_mean.interval.numbers(side)[0], 1e-13);
}
