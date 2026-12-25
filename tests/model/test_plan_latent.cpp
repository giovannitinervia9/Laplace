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

  m = means(poisson().mixture(2));
  const auto shared = m.value("shared", intercept_term() + linear_term("x"));
  m.parameter("mu").component(1) = shared;
  m.parameter("mu").component(2).link(identity_map()) = shared;
  check_counts("one value for two components", m);

  // four predictors, the limit of latent classes
  m = means(poisson().latent_classes(3, {.by = "g"}));
  const auto second = m.value("second", intercept_term() + linear_term("x"));
  m.parameter("mu").component(2) = second;
  m.parameter("mu").component(3).link(identity_map()) = second;
  check_counts("one value for two classes", m);
}

TEST_CASE("plan counts: those of the engine's model, for hidden states") {
  using namespace lm;
  const hidden_states_options series{.order = "x", .series = "g"};
  check_counts("two states", means(poisson().hidden_states(2, series)));
  check_counts("three states", means(poisson().hidden_states(3, {.order = "x", .series = "g", .initial = free_initial()})));

  const auto moves = [&](const term_sum& equation) {  // of the two moves, which read one value
    model_description m = means(poisson().hidden_states(2, series));
    const auto move = m.value("move", equation);
    m.transition(1, 2) = move;
    m.transition(2, 1) = move;
    return m;
  };
  check_counts("one constant for two moves", moves(intercept_term()));
  check_counts("one equation for two moves", moves(intercept_term() + linear_term("z")));

  model_description m = moves(intercept_term());
  const auto mean = m.value("mean", intercept_term() + linear_term("x"));
  m.parameter("mu").component(1) = mean;
  m.parameter("mu").component(2).link(identity_map()) = mean;
  m.transition(1, 2) = intercept_term() + linear_term("z");
  check_counts("an equation for one move and a constant for the other", m);
}
