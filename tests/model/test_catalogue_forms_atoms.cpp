// The forms with one point of mass, poisson inflated and gamma1 adjusted at zero, against their lists.
#include "catalogue_form_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/poisson.hpp>

namespace {
using namespace catalogue_form_test;
using inflated_poisson = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated>;
using adjusted_gamma = ld::atom_mixture_distrib<ld::gamma1_distrib, ld::atom_mode::adjusted>;

// the last parameter, the log-ratio of the mass, reads its predictor without a link
small_model atom_model(small_model a) {
  a.spec.nodes.pop_back();
  a.spec.param_value.back() = a.spec.n_predictors - 1;
  return a;
}
}  // namespace

TEST_CASE("compiled forms: poisson inflated at zero") {
  const small_model a = atom_model(log_mean_model(
      200, 10, 51, [](auto& r, double mu) { return r.unif() < 0.2 ? 0.0 : poisson_draw(r, mu); }, {-1.0}));
  compare_form<le::distrib_list<inflated_poisson>>(
      list_case(inflated_poisson{.parent = {1.0}, .atom_alr = {0.0}, .point = {0.0}}, a),
      catalogue_case(lm::named_distrib("poisson").inflated_at(0), {}, a));
}

TEST_CASE("compiled forms: gamma1 adjusted at zero") {
  const small_model a = atom_model(log_mean_model(
      200, 10, 52, [](auto& r, double mu) { return r.unif() < 0.25 ? 0.0 : mu * r.gamma(4.0) / 4.0; }, {-1.4, -1.0}));
  compare_form<le::distrib_list<adjusted_gamma>>(
      list_case(adjusted_gamma{.parent = {1.0, 1.0}, .atom_alr = {0.0}, .point = {0.0}}, a),
      catalogue_case(lm::named_distrib("gamma1").adjusted_at(0), {}, a));
}
