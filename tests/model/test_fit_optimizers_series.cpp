// The optimizers of the options in models of a series: a score-driven recursion and hidden states.
#include "optimizer_fit_common.hpp"

using namespace optimizer_fit_test;

namespace {

double poisson(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

void compare(const std::string& what, const lm::model_description& m, const lm::data_table& t, const lm::fit_options& base,
             bool outer) {
  const lm::fitted_model newton = lm::fit(m, t, base);
  CAPTURE(newton.certificate().reason);
  REQUIRE(newton.certificate().state == lm::certificate_state::converged);
  for (const lo::smooth_optimizer_choice& choice :
       {lo::smooth_optimizer_choice(lo::bfgs_settings{}), lo::smooth_optimizer_choice(lo::lbfgs_settings{})}) {
    const std::string name(lo::optimizer_name(choice));
    lm::fit_options o = base;
    o.inner_optimizer = as_inner(choice);
    check_same_end(what + ", inner " + name, lm::fit(m, t, o), newton);
    if (!outer) continue;
    o = base;
    o.outer_optimizer = choice;
    check_same_end(what + ", outer " + name, lm::fit(m, t, o), newton);
  }
}

}  // namespace

TEST_CASE("fit, optimizers: a score-driven recursion") {
  et::rng r(5);
  numbers y, time;
  double z = 0.0;
  for (int i = 0; i < 300; ++i) {
    const double mean = std::exp(1.2 + z);
    y.push_back(poisson(r, mean)), time.push_back(i);
    z = 0.08 * (y.back() - mean) + 0.8 * z;
  }
  lm::data_table t;
  t.add_column("y", std::move(y)), t.add_column("time", std::move(time));
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::score_driven_term({.order = "time"});
  compare("recursion, likelihood", m, t, {.method = lm::fit_method::penalized_likelihood}, false);
  compare("recursion, criterion", m, t, {.method = lm::fit_method::marginal_laplace}, true);
}

TEST_CASE("fit, optimizers: two hidden states") {
  et::rng r(9);
  numbers y, time;
  int state = 0;
  for (int i = 0; i < 300; ++i) {
    if (r.unif() < (state == 0 ? 0.1 : 0.2)) state = 1 - state;
    y.push_back(poisson(r, state == 0 ? 2.0 : 8.0)), time.push_back(i);
  }
  lm::data_table t;
  t.add_column("y", std::move(y)), t.add_column("time", std::move(time));
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").hidden_states(2, {.order = "time"}));
  m.parameter("mu").per_component() = lm::intercept_term();
  compare("hidden states, likelihood", m, t, {}, false);
}
