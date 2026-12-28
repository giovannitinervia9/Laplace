// One law registered for a smooth of a value and for a score-driven recursion through one object: here the recursion gives
// the numbers of its own list, in test_law_capabilities_smooth.cpp the smooth. What a recursion and a hidden chain need,
// and the refusals of the union. Two members are compiled in other files.
#include "law_table_common.hpp"
#include "recursion_models.hpp"
#include "regime_common.hpp"
#include "regime_k_common.hpp"

#include <laplace/engine/law_operations_union.hpp>

// in test_law_capabilities_smooth.cpp and test_law_table_regime.cpp
extern template const laplace::engine::law_operations&
laplace::engine::law_operations_on<laplace::engine::smooth_distrib_list<engine_test::held_student>>();
extern template const laplace::engine::law_operations&
laplace::engine::law_operations_on<regime_test::regime_distribs>();

namespace law_capabilities_test {
const laplace::engine::law_operations& smooth_and_recursion() {
  return laplace::engine::law_operations_on<laplace::engine::smooth_distrib_list<engine_test::held_student>,
                                            engine_test::recursive_distribs>();
}
}  // namespace law_capabilities_test

namespace {
using namespace law_table_test;
using engine_test::held_student;
using engine_test::recursive_distribs;
using law_capabilities_test::smooth_and_recursion;
using le::law_capabilities;
using smooth_list = le::smooth_distrib_list<held_student>;

le::row_model_spec gas_spec(std::vector<double>* truth = nullptr) {
  return engine_test::gas_simulated_spec(6, 40, true, 41u, truth);
}

law_case gas_case() {
  std::vector<double> truth;
  const auto s = gas_spec(&truth);
  law_case c;
  c.name = "gas through the union";
  c.model = le::build_row_model(s, held_student::n_params);
  le::attach_law(c.model, smooth_and_recursion());
  c.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  c.hyperparameters = {{engine_test::log_link()}};
  c.x0 = truth;
  c.u0 = {std::log(0.4)};
  return c;
}

std::string union_refusal(std::vector<const le::law_operations*> members) {
  return outcome_of([&] {
           const le::law_operations_union u(std::move(members));
           return std::vector<entry>{};
         })
      .refusal;
}
}  // namespace

TEST_CASE("engine law capabilities: one law for a smooth of a value and for a recursion, the recursion") {
  const law_capabilities expected{
      .rows = true, .smooth_of_value = true, .score_recursion = true, .third_cumulant = true};
  CHECK(smooth_and_recursion().n_laws() == 1);
  CHECK(smooth_and_recursion().capabilities(0) == expected);
  const law_case gas = gas_case();
  compare_rows<recursive_distribs>(gas, 3);
  compare_criterion<recursive_distribs>(gas);
  const auto s_table = le::row_model_unit_scores<le::law_table>(gas.model, gas.x0);
  const auto s_list = le::row_model_unit_scores<recursive_distribs>(gas.model, gas.x0);
  CHECK(s_table.row_begin == s_list.row_begin);
  CHECK(s_table.coordinate == s_list.coordinate);
  CHECK(s_table.value == s_list.value);
}

TEST_CASE("engine law capabilities: the refusals of the union") {
  const auto& smooth = le::law_operations_on<smooth_list>();
  const auto& recursion = le::law_operations_on<recursive_distribs>();
  CHECK(union_refusal({}) == "law_operations_union: no members");
  CHECK(union_refusal({&smooth, nullptr}) == "law_operations_union: a null member");
  CHECK(union_refusal({&smooth, &recursion}) == "");
  CHECK(union_refusal({&smooth, &le::law_operations_on<regime_test::regime_distribs>()}) ==
        "law_operations_union: law 0 is not the same in every member; list the same laws in the same order");

  // a chain on the union of the two lists: refused with what they compile together, before a start is looked for
  law_case c;
  c.name = "regime2";
  const auto s = regime_test::regime_reference_spec();
  c.model = le::build_row_model(s, regime_test::poisson_mixture::n_params);
  le::attach_law(c.model, smooth_and_recursion());
  c.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  c.hyperparameters = {{engine_test::log_link()}};
  c.x0 = std::vector<double>(static_cast<std::size_t>(c.model.n_coordinates()), 0.0);
  c.u0 = {0.0};
  const std::string text =
      ": the model needs a hidden chain of 2 states, which is not compiled for its law (law 0 of the table, compiled for: "
      "plain rows, a smooth of a value, a score-driven recursion, a third cumulant); attach law_operations_on() with a "
      "hidden_chain_distrib_list or a recursive_distrib_list of a finite_mixture_distrib of 2 components, alone or joined "
      "with other lists";
  check_uncompiled("rows", rows<le::law_table>(c, le::row_quantity::value), "assemble_row_model" + text);
  check_uncompiled("start", start<le::law_table>(c), "row_model_start_value" + text);
  check_uncompiled("criterion", criterion<le::law_table>(c, {}), "row model" + text);
  c.model.distrib = 1;  // outside the table: the text of the list
  check_uncompiled("index", criterion<le::law_table>(c, {}), "row model: the distrib index is outside the list");
}

TEST_CASE("engine law capabilities: what a recursion and a hidden chain need") {
  law_capabilities c{.rows = true, .score_recursion = true};
  CHECK(le::required_capabilities(le::build_row_model(gas_spec(), held_student::n_params)) == c);
  c = {.rows = true, .hidden_states = 2};
  CHECK(le::required_capabilities(
            le::build_row_model(regime_test::regime_reference_spec(), regime_test::poisson_mixture::n_params)) == c);
  CHECK(le::required_capabilities(le::build_row_model(regime_k_test::regime2_vector_spec(), 3)) == c);
  c.hidden_states = 3;
  const auto d = regime_k_test::read_data("engine_regime_k3_inner_data.csv");
  CHECK(le::required_capabilities(
            le::build_row_model(regime_k_test::regime_k_spec(3, d), regime_k_test::poisson_mixture3::n_params)) == c);
}
