// The mixture of two Poisson laws, per row and per group, against its lists.
#include "../engine/latent_class_common.hpp"
#include "../engine/mixture_common.hpp"
#include "catalogue_form_common.hpp"

namespace {
using namespace catalogue_form_test;
using D = ld::finite_mixture_distrib<ld::poisson_distrib, 2>;
}  // namespace

TEST_CASE("compiled forms: poisson with two components") {
  const small_model a = with_group_prior(mixture_test::poisson_mixture_spec(400, 10, 811), {0.1, 0.3, 1.5, -0.2, -0.5});
  compare_form<le::distrib_list<D>>(list_case(D{}, a), catalogue_case(lm::named_distrib("poisson").mixture(2), {}, a));
}

TEST_CASE("compiled forms: poisson with two latent classes") {
  const small_model a = with_group_prior(latent_class_test::latent_reference_spec("p2"),
                                         {0.4, 0.3, 2.2, 0.4, 0.0, -0.3, -0.2, -0.1, -0.8, 0.4, 1.0});
  compare_form<le::latent_class_distrib_list<D>>(
      list_case(D{}, a), catalogue_case(lm::named_distrib("poisson").latent_classes(2, {.by = "g"}), {}, a));
}
