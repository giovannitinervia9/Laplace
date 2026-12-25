// gamma1 adjusted at zero with its dispersion held.
#include "catalogue_form_held.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/gamma1.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::gamma1_distrib;}  // namespace

TEST_CASE("compiled forms: gamma1 adjusted at zero with a held dispersion") {
  small_model a = log_mean_model(
      200, 10, 72, [](auto& r, double mu) { return r.unif() < 0.25 ? 0.0 : mu * r.gamma(4.0) / 4.0; }, {-1.0});
  a.spec.nodes.pop_back(), a.spec.param_value.back() = 1;  // the log-ratio of the mass has no link
  const auto held = ld::fixed<ld::coord_of<D>("phi")>(D{1.0, 1.0}, 0.25);
  check_held(ld::atom_mixture_distrib<std::remove_const_t<decltype(held)>, ld::atom_mode::adjusted>{
                 .parent = held, .atom_alr = {0.0}, .point = {0.0}},
             lm::named_distrib("gamma1").hold("phi", 0.25).adjusted_at(0), {}, a, "phi", 0.25);
}
