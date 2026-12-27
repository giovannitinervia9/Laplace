// check(): what a model uses of each capacity, at the limit and one above it, and the limits against those of the engine.
#include "plan_common.hpp"

#include "../../src/model/plan_checks.hpp"

#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/detail/vector_unit_values.hpp>
#include <laplace/engine/recursion_step.hpp>
#include <laplace/engine/row_model.hpp>

using namespace plan_test;

namespace {

std::int64_t predictors(const lm::model_description& m) { return count_of(plan_of(m), "linear predictors"); }
std::int64_t nodes(const lm::model_description& m) { return count_of(plan_of(m), "nodes"); }

// a formula of k parameters, each a constant
lm::plain_term formula_of(int k) {
  std::string text = "0";
  std::vector<lm::nonlinear_parameter> parameters;
  for (int i = 1; i <= k; ++i) {
    const std::string name = "p" + std::to_string(i);
    text += " + " + name + " * x^" + std::to_string(i);
    parameters.push_back({name, lm::intercept_term()});
  }
  return lm::formula_term(text, parameters);
}

lm::distrib_description poisson_chain(int states) {
  return lm::named_distrib("poisson").hidden_states(states, {.order = "x"});
}

}  // namespace

TEST_CASE("plan counts: the predictors of an equation") {
  using namespace lm;
  CHECK(predictors(gaussian(intercept_term() + linear_term("x") + smooth_term("z") + random_term("g"))) == 2);
  CHECK(predictors(gaussian(formula_of(3))) == 4);
  CHECK(predictors(gaussian(linear_term("x") + formula_of(3))) == 5);
  // a value that two equations read is one predictor
  model_description m = gaussian(intercept_term());
  const auto eta = m.value("eta", intercept_term() + linear_term("x"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = intercept_term() + smooth_of_term(eta, {.dimension = 6});
  CHECK(predictors(m) == 2);
}

TEST_CASE("plan counts: the nodes of links, formulas, curves and sums") {
  using namespace lm;
  CHECK(nodes(gaussian(intercept_term())) == 1);  // the logarithm of sigma
  model_description m = gaussian(intercept_term());
  m.parameter("sigma").link(identity_map()) = intercept_term();
  CHECK(nodes(m) == 0);
  CHECK(nodes(gaussian(formula_of(2))) == 2);
  CHECK(nodes(gaussian(linear_term("x") + formula_of(2))) == 3);
  CHECK(nodes(with_law(box_cox_response("y"), named_distrib("gaussian1"))) == 3);
  // the value of a parameter is on its natural scale and is read without a new node
  m = gaussian(intercept_term() + linear_term("x"));
  m.parameter("sigma").link(log_map()) = formula_term("a + b * log(1 + m^2)", {{"a", intercept_term()}, {"b", intercept_term()},
                                                               {"m", m.parameter("mu").value()}});
  CHECK(predictors(m) == 3);
  CHECK(nodes(m) == 2);
}

TEST_CASE("plan counts: predictors at the limit of latent classes and one above") {
  using namespace lm;
  model_description m = with_law("count", named_distrib("poisson").latent_classes(2, {.by = "g"}));
  m.parameter("mu").per_component() = intercept_term();
  CHECK(predictors(m) == 3);
  m = with_law("count", named_distrib("poisson").latent_classes(3, {.by = "g"}));
  m.parameter("mu").per_component() = intercept_term();
  check_refusal(m, code::capacity_exceeded,
                "the model needs 5 linear predictors and latent classes hold 4: 3 for `mu`, 2 for the weights. Share a "
                "parameter between the components, or use fewer of them");
}

TEST_CASE("plan counts: predictors of a chain of 2 and of 3 states") {
  using namespace lm;
  model_description m = with_law("count", poisson_chain(3));
  m.parameter("mu").per_component() = intercept_term();
  CHECK(predictors(m) == 5);  // above 4, below the 8 of a longer chain
  m = with_law("y", named_distrib("gaussian1").hidden_states(2, {.order = "x"}));
  m.parameter("mu").per_component() = intercept_term();
  CHECK(predictors(m) == 4);
  m.parameter("sigma").per_component() = intercept_term();
  check_refusal(m, code::capacity_exceeded,
                "the model needs 5 linear predictors and a chain of 2 states holds 4: 2 for `mu`, 2 for `sigma`, 1 for the "
                "states. Share a parameter between the components, or use fewer of them");
}

TEST_CASE("plan counts: nodes at the limit and one above") {
  using namespace lm;
  const auto sum_of = [](int formulas) {  // each formula is a node, then their sum and the link of sigma
    term_sum sum = linear_term("x");
    for (int k = 1; k <= formulas; ++k)
      sum = sum + formula_term("exp(-" + std::to_string(k) + " * p * x)", {{"p", intercept_term()}});
    return gaussian(sum);
  };
  CHECK(nodes(sum_of(6)) == 8);
  check_refusal(sum_of(7), code::capacity_exceeded,
                "the model needs 9 nodes and the engine holds 8: 1 for links, 8 for formulas, curves and sums that contain "
                "them, 0 for smooths of a value. Write a formula that is read by another inside it, or give a parameter the "
                "link `identity_map()`");
  // six formulas that one more reads: validate() counts the same nodes and refuses a seventh
  const term_sum inner = formula_of(1);
  std::vector<nonlinear_parameter> read;
  for (const char* name : {"a", "b", "c", "d", "e", "f"}) read.push_back({name, inner});
  CHECK(nodes(gaussian(formula_term("a + b + c + d + e + f", read))) == 8);
}

TEST_CASE("plan counts: the parameters of the law of a chain, the weights included") {
  using namespace lm;
  model_description m = with_law("y", named_distrib("student_t1").hidden_states(3, {.order = "x"}));
  m.parameter("mu").per_component() = intercept_term();
  check_refusal(m, code::capacity_exceeded,
                "the law of the response has 11 parameters, the weights of the components included, and a chain of 3 states "
                "holds 8");
}

TEST_CASE("plan counts: the predictors under one parameter of the law of a vector") {
  using namespace lm;
  const auto reading = [](int k) {
    model_description m = with_law({"y", "y2"}, mvgaussian_distrib());
    m.parameter("y.mu") = formula_of(k - 6) + formula_of(6);
    return m;
  };
  CHECK(accepted(reading(12)) == "");
  check_refusal(reading(13), code::capacity_exceeded,
                "parameter `y.mu`: it reads 13 linear predictors, and the engine holds 12 for a parameter of the law of a "
                "vector");
}

TEST_CASE("plan counts: the coefficients of latent classes") {
  using namespace lm;
  const auto with_smooth = [](int dimension) {
    model_description m = with_law("count", named_distrib("poisson").latent_classes(2, {.by = "g"}));
    m.parameter("mu").component(1) = intercept_term();
    m.parameter("mu").component(2) = intercept_term() + smooth_term("x", {.dimension = dimension});
    return m;
  };
  CHECK(accepted(with_smooth(30)) == "");  // 29 of the smooth, 2 constants, 1 weight
  check_refusal(with_smooth(31), code::capacity_exceeded,
                "latent classes hold 32 coefficients in a block, and here there are 33: those outside groupings and those of "
                "one level");
}

TEST_CASE("plan counts: memory") {
  using namespace lm;
  const model_description m = gaussian(intercept_term() + linear_term("x"));
  CHECK(count_of(plan_of(m), "coefficients outside groupings") == 3);
  CHECK(count_of(plan_of(m), "bytes of the dense block of a thread") == 96);  // 8 (2 * 3 + 3 * 4 / 2)
  fit_options o;
  o.threads = 2;
  o.memory_limit = 192;
  CHECK(accepted(m, small_table(), o) == "");
  o.memory_limit = 191;
  check_refusal(m, code::capacity_exceeded,
                "the largest part of a dense block of 3 is 1 coefficient of `intercept`; it takes 96 bytes per thread and 192 "
                "bytes on 2 threads, above the limit of 191 bytes. Declare them as effects of a grouping, reduce them, or raise "
                "`memory_limit`",
                o);
}

TEST_CASE("plan counts: the limits are those of the engine") {
  namespace plan = laplace::model::detail_plan;
  CHECK(plan::joint_coefficient_limit == laplace::engine::gas_joint_step_type::max_terms);
  CHECK(plan::joint_state_limit == laplace::engine::gas_joint_step_type::max_states);
  CHECK(plan::class_coefficient_limit == laplace::engine::row_stack_local_capacity);
  CHECK(plan::class_criterion_limit == laplace::engine::detail_latent::latent_direction_capacity);
  CHECK(plan::long_chain_criterion_limit == laplace::engine::row_outer_stack_direction_capacity);
  CHECK(plan::vector_value_limit == laplace::engine::detail_vector::vector_unit_direction_capacity);
}

TEST_CASE("plan counts: a law of a vector has no limit of nodes and takes 250 linear predictors") {
  using namespace lm;
  std::vector<std::string> columns;
  data_table t = small_table();
  std::vector<distrib_description> margins;
  for (int k = 1; k <= 8; ++k) {
    columns.push_back("r" + std::to_string(k));
    margins.push_back(named_distrib("gamma1"));
    t.add_column(columns.back(), numbers{1, 2, 3, 4, 5, 6.0 + k});
  }
  const model_plan plan = plan_of(with_law(columns, copula_distrib(margins, unstructured_correlation())), t);
  const auto count = [&](const std::string& what) {
    return *std::ranges::find(plan.counts, what, &planned_count::what);
  };
  CHECK(count("nodes").count == 16);
  CHECK_FALSE(count("nodes").limit.has_value());
  CHECK(count("linear predictors").count == 44);
  CHECK(count("linear predictors").limit == 250);
  CHECK(count("parameters of the law").limit == 250);
}
