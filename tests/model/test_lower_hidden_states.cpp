// Chains of hidden states: the models that the engine's tests write by hand, rebuilt from a description, then the names and
// the sign of the moves, the first state, and what is refused.
#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include <doctest/doctest.h>

#include "../engine/regime_k_common.hpp"
#include "latent_lowering_common.hpp"

using namespace lower_test;

namespace {

lm::distrib_description chain(const std::string& law, int count, lm::hidden_states_options options) {
  return lm::named_distrib(law).hidden_states(count, std::move(options));
}

lm::data_table chain_table(const le::row_model_spec& s, int x) {
  lm::data_table t = table_of(s, x);
  t.add_column("t", s.reduction.recursion.order);
  return t;
}

// the counts of the small table, in the series `g`, with a mean for each state
lm::model_description small_chain(int count, lm::hidden_states_options options = {.order = "x", .series = "g"}) {
  lm::model_description m;
  m.response("count", chain("poisson", count, std::move(options)));
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

}  // namespace

TEST_CASE("lowering: chains of hidden states with constant moves, written by hand for the engine") {
  for (const int K : {3, 4}) {
    CAPTURE(K);
    const auto d = regime_k_test::read_data(K == 3 ? "engine_regime_k3_inner_data.csv" : "engine_regime_k4_inner_data.csv");
    const le::row_model_spec s = regime_k_test::regime_k_spec(K, d);
    check_same_model(lowered(shared_effects(chain("poisson", K, {.order = "t", .series = "g"}), K == 3),
                             chain_table(s, K == 3 ? 1 : -1)), s);
  }

  // a symmetric chain: one constant for both moves
  const le::row_model_spec s = regime_k_test::regime2_vector_spec();
  lm::model_description m = shared_effects(chain("poisson", 2, {.order = "t", .series = "g"}));
  const lm::term_sum move = m.value("move", lm::intercept_term());
  m.transition(1, 2) = move;
  m.transition(2, 1) = move;
  const auto l = lowered(m, chain_table(s, 1));
  check_same_model(l, s);
  CHECK(l.coordinates[4].negated);
  CHECK(l.coordinates[4].parameters == std::vector<int>{2, 3});
}

TEST_CASE("lowering: two hidden states whose moves depend on a variable, written by hand for the engine") {
  le::row_model_spec s = regime_test::regime_reference_spec();
  const lm::data_table t = chain_table(s, 1);
  // the hand-written model has a constant alone, and the logarithm of staying over moving: add the variable, and the sign
  const numbers one(s.y.size(), 1.0), x = s.design[1].value;
  s.design.resize(5);
  s.design.push_back(le::design_column(3, x, 5));
  s.n_global = 6;
  for (const int p : {0, 1}) s.design.push_back(le::design_group_effect(s, p, one, 0));
  s.nodes.push_back(engine_test::link_node(3));
  s.nodes.back().link = laplace::bijector::scalar_bijector::affine(0.0, -1.0);
  s.reduction.recursion.step_value = {6, 6};

  lm::model_description m = shared_effects(chain("poisson", 2, {.order = "t", .series = "g"}));
  const lm::term_sum move = m.value("move", lm::intercept_term() + lm::linear_term("x"));
  m.transition(1, 2) = move;
  m.transition(2, 1) = move;
  const auto l = lowered(m, t);
  check_same_model(l, s);
  CHECK(!l.coordinates[4].negated);
  CHECK(l.coordinates[5].parameters == std::vector<int>{2, 3});
}

TEST_CASE("lowering: the names and the signs of a chain, and its first state") {
  lm::model_description m = small_chain(3, {.order = "x", .series = "g", .initial = lm::free_initial()});
  m.transition(2, 1) = lm::intercept_term().hold(-1.5);
  auto l = lowered(m);
  check_coordinates(l, {"mu[1] | intercept | intercept", "mu[2] | intercept | intercept", "mu[3] | intercept | intercept",
                        "transition[1, 2] | intercept | intercept", "transition[1, 3] | intercept | intercept",
                        "transition[2, 1] | intercept | intercept", "transition[2, 3] | intercept | intercept",
                        "transition[3, 1] | intercept | intercept", "transition[3, 2] | intercept | intercept",
                        "initial_state[1] | intercept | intercept", "initial_state[2] | intercept | intercept"});
  CHECK(parameter_lines(l) == labels{"mu 1 0", "mu 2 0", "mu 3 0", "transition 1 2", "transition 1 3", "transition 2 1",
                                     "transition 2 3", "transition 3 1", "transition 3 2", "initial_state 1 0",
                                     "initial_state 2 0"});
  CHECK(l.held == std::vector<lm::held_coordinate>{{5, 1.5}});
  CHECK(!l.coordinates[2].negated);
  CHECK(l.coordinates[3].negated);
  CHECK(!l.coordinates[9].negated);
  CHECK(l.coordinates[8].parameters == std::vector<int>{8});
  CHECK(l.coordinates[10].parameters == std::vector<int>{10});
  const le::row_recursion& r = l.spec.reduction.recursion;
  CHECK(static_cast<int>(r.start) == static_cast<int>(le::row_recursion_start::free));
  CHECK(r.start_slots == std::vector<int>{9, 10});
  CHECK(r.step_slot == std::vector<int>{3, 4, 5, 6, 7, 8});
  CHECK_NOTHROW(le::build_row_model(l.spec, 5));
  const std::string uniform = "The hidden states have equal probabilities in the first row of each series.";
  CHECK(!decided(l, "", "", uniform));

  m = small_chain(2, {.order = "x", .series = "g", .initial = lm::free_initial()});
  m.transition(1, 2) = lm::intercept_term() + lm::linear_term("z");
  // two means that share an effect would need a fifth predictor; one state predictor and two moves need five already
  check_refused(m, code::capacity_exceeded,
                "the model needs 5 linear predictors, 1 of them for the probabilities of the states, and with 2 hidden states "
                "the engine holds 4 in this version. Share a parameter between the components, or use fewer of them");
  const lm::term_sum move = m.value("move", lm::intercept_term() + lm::linear_term("z"));
  m.transition(1, 2) = move;
  m.transition(2, 1) = move;
  l = lowered(m);
  CHECK(l.spec.reduction.recursion.start_slot == 4);
  CHECK(l.coordinates[4].equation == "initial_state[1]");
  CHECK_NOTHROW(le::build_row_model(l.spec, 3));
  CHECK(decided(lowered(small_chain(2)), "", "", uniform));
}

TEST_CASE("lowering: what a chain of hidden states does not hold is refused") {
  lm::model_description two;
  two.response("y", chain("gaussian1", 2, {.order = "x"}));
  two.parameter("mu").per_component() = lm::intercept_term();
  two.parameter("sigma").per_component() = lm::intercept_term();
  check_refused(two, code::capacity_exceeded,
                "the model needs 5 linear predictors, 1 of them for the probabilities of the states, and with 2 hidden states "
                "the engine holds 4 in this version. Share a parameter between the components, or use fewer of them");

  lm::model_description m = small_chain(3);
  m.transition(3, 1) = lm::intercept_term() + lm::linear_term("z");
  check_refused(m, code::unsupported_combination,
                "equation of `transition[3, 1]`: with 3 hidden states each move is a constant in this version. Leave the "
                "equation out, or use 2 hidden states");

  check_refused(small_chain(2, {.order = "x", .initial = lm::free_initial()}), code::not_identified,
                "equation of `initial_state[1]`: there is one series, and one first state says nothing of its probability. Leave "
                "`initial` out, and the states have equal probabilities in the first row");

  m = small_chain(2);
  const lm::term_sum shared = m.value("shared", lm::intercept_term());
  m.parameter("mu").component(1) = shared;
  m.transition(1, 2) = shared;
  check_refused(m, code::unsupported_combination,
                "equation of `shared`, term `intercept`: a constant is read by a move between states and by an equation that is "
                "not of a move. Give each its own constant");
}
