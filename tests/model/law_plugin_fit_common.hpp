// The model of the tests that fit a law of a library, and its fit by the engine on the list of the type, which has a unit of
// its own: the kernels of the law are compiled there alone.
#pragma once

#include "catalogue_form_common.hpp"

namespace law_plugin_test {

using namespace catalogue_form_test;

inline constexpr int fit_rows = 300, fit_groups = 12;

inline small_model exponential_model() {
  return log_mean_model(fit_rows, fit_groups, 41,
                        [](engine_test::rng& r, double mu) { return -mu * std::log(r.unif()); });
}

// on the list of the law compiled in the program: the criterion with its derivatives, and the outer fit
outcome list_criterion();
outcome list_fit();

}  // namespace law_plugin_test
