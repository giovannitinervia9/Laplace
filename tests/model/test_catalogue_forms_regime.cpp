// poisson with a hidden chain of two states against its list.
#include "catalogue_form_regime.hpp"

using namespace catalogue_form_test;

TEST_CASE("compiled forms: poisson with two hidden states") {
  const small_model a =
      with_group_prior(regime_test::regime_reference_spec(), {0.1, 0.25, 1.4, 0.35, 1.5, 0.0, 0.0, 0.0});
  compare_form<le::hidden_chain_distrib_list<regime_mixture>>(
      list_case(regime_mixture{}, a), catalogue_case(lm::named_distrib("poisson").hidden_states(2, {.order = "t"}), {}, a));
}
