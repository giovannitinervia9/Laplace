// The counts of check() against the engine's model that lower_plain_model() builds, for mixtures, latent classes and chains
// of hidden states.
#include "plan_common.hpp"

#include <laplace/engine/row_model.hpp>
#include <laplace/model/plain_lowering.hpp>

using namespace plan_test;

namespace {

void check_counts(const std::string& name, const lm::model_description& m) {
  CAPTURE(name);
  const lm::data_table data = small_table();
  const laplace::engine::row_model_spec spec = lm::lower_plain_model(m, data, lm::validate(m, data)).spec;
  CHECK(accepted(m) == "");
  if (!refusals(m).empty()) return;
  const lm::model_plan p = plan_of(m);
  CHECK(count_of(p, "linear predictors") == spec.n_predictors);
  CHECK(count_of(p, "nodes") == static_cast<std::int64_t>(spec.nodes.size()));
  CHECK(count_of(p, "coefficients outside groupings") == spec.n_global);
  CHECK(count_of(p, "parameters of the law") == static_cast<std::int64_t>(spec.param_value.size()));
}

lm::model_description means(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("count", law);
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

lm::distrib_description poisson() { return lm::named_distrib("poisson"); }

}  // namespace

TEST_CASE("plan counts: those of the engine's model, for mixtures and latent classes") {
  using namespace lm;
  check_counts("mixture", means(poisson().mixture(3)));
  check_counts("classes", means(poisson().latent_classes(2, {.by = "g"})));

  model_description m = means(poisson().latent_classes(2, {.by = "g"}));
  m.parameter("mu").per_component() = intercept_term() + m.value("u", random_term("g"));
  check_counts("classes with effects", m);
}

TEST_CASE("plan counts: those of the engine's model, for hidden states") {
  using namespace lm;
  const hidden_states_options series{.order = "x", .series = "g"};
  check_counts("two states", means(poisson().hidden_states(2, series)));
  check_counts("three states", means(poisson().hidden_states(3, {.order = "x", .series = "g", .initial = free_initial()})));
}
