// A law of a library of compiled laws is fitted as the same law compiled in the program: by the engine, and by fit().
#include "law_plugin_common.hpp"
#include "law_plugin_fit_common.hpp"

#include <laplace/model/description.hpp>
#include <laplace/model/fit.hpp>

namespace {
using namespace law_plugin_test;
const lm::distrib_description exponential = lm::named_distrib("exponential");
}  // namespace

TEST_CASE("law plugin: a law of the library is fitted as the same law compiled in the program") {
  load();
  const law_case catalogue = catalogue_case(exponential, {}, exponential_model());
  const auto unchanged = [](auto&) {};
  const outcome a = list_criterion(), b = list_fit();
  check_runs(a), check_runs(b);
  check_equal("exponential, criterion", a, criterion<le::law_table>(catalogue, unchanged));
  check_equal("exponential, marginal fit", b, marginal_fit<le::law_table>(catalogue, unchanged));
}

TEST_CASE("law plugin: fit() with a law of the library gives the numbers of the same law compiled in the program") {
  load();
  const small_model a = exponential_model();
  std::vector<std::string> names;
  for (int g = 0; g < fit_groups; ++g) names.push_back("g" + std::to_string(g));
  lm::data_table data;
  data.add_column("y", a.spec.y);
  data.add_column("x", a.spec.design[1].value);
  data.add_factor("group", a.spec.group, names);
  lm::model_description m;
  m.response("y", exponential);
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("group");
  // the standard deviation starts where the fit of the engine starts
  const lm::fitted_model f = lm::fit(m, data, {.starts = {{"mu", "random(group)", "sd[1]", std::exp(a.u0)}}});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  // the engine on the list of the type: outer point (log sd), criterion, inner point (intercept, x, effects)
  const outcome hand = list_fit();
  check_runs(hand);
  const auto close = [](const char* what, double p, double q, double bound) {
    const double error = std::abs(p - q) / std::max(1.0, std::abs(q));
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("fit, %s: %.3g\n", what, error);
    CAPTURE(what);
    CHECK(error <= bound);
  };
  close("criterion", f.criterion().value, hand.entries[1].numbers[0], 1e-12);
  close("standard deviation", f.hyper_table().numbers("estimate")[0], std::exp(hand.entries[0].numbers[0]), 1e-12);
  const std::vector<double>&estimate = f.coefficient_table().numbers("estimate"), &inner = hand.entries[2].numbers;
  REQUIRE(estimate.size() == inner.size());
  for (std::size_t j = 0; j < inner.size(); ++j) close("coefficient", estimate[j], inner[j], 1e-12);
}
