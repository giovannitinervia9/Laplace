// validate(): values, blocks and recursions declared by name, circles, what cannot be fitted together, and the counts.
#include "validate_common.hpp"

using namespace validate_test;
using lm::intercept_term;
using lm::linear_term;
using lm::named_distrib;

namespace {

lm::plain_term formula(const std::string& text, int parameters) {
  std::vector<lm::nonlinear_parameter> list;
  for (int k = 1; k <= parameters; ++k) list.push_back({"p" + std::to_string(k), intercept_term()});
  return lm::formula_term(text, list);
}

}  // namespace

TEST_CASE("validate definitions: names declared") {
  lm::model_description m = gaussian(intercept_term());
  m.value("eta", linear_term("x"));
  check_error(m, code::missing_statement, "the value `eta` is declared, and no equation contains it");
  m = lm::model_description();
  m.response("y", named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g", .size = 2});
  m.parameter("mu") = intercept_term() + u[1];
  check_error(m, code::missing_statement, "the coordinate `u[2]` is declared, and no equation contains it");
  m.parameter("mu") = intercept_term() + u[1] + m.value("u", linear_term("x"));
  m.parameter("sigma") = intercept_term() + u[2];
  check_error(m, code::duplicate_name, "a value and a block are both named `u`");
}

TEST_CASE("validate definitions: blocks") {
  const auto with_block = [](lm::effects_options options, auto&& say) {
    lm::model_description m = gaussian(intercept_term());
    auto u = m.effects("u", std::move(options));
    say(u);
    m.parameter("mu") = intercept_term() + u[1];
    return m;
  };
  const auto nothing = [](auto&) {};
  check_valid(with_block({.by = "g", .size = 1}, nothing));
  check_error(with_block({.by = "x", .size = 1}, nothing), code::wrong_kind,
              "block `u`: column `x` is a numeric column, not a factor");
  check_error(with_block({.by = "g", .size = 1}, [](auto& u) { u.role(lm::on_criterion); }), code::not_applicable,
              "block `u`: its coefficients have a law and are always integrated: they cannot be on the criterion");

  // across the levels
  const auto across = [&](lm::structure_description s, std::string order) {
    return with_block({.by = "g", .size = 1}, [&](auto& u) { u.across_levels(s, {.order = order}); });
  };
  const std::string at = "block `u`, structure across the levels: ";
  check_valid(across(lm::random_walk_structure(1), "of_g"));
  check_valid(across(lm::known_precision("K"), ""));
  check_error(across(lm::random_walk_structure(1), ""), code::missing_statement,
              at + "the column `order`, which orders the levels, is missing");
  check_error(across(lm::random_walk_structure(3), "of_g"), code::invalid_number,
              at + "a random walk of order 3 needs more than 3 levels");
  check_error(across(lm::random_walk_structure(1), "x"), code::not_constant_in_level,
              at + "column `x` must have one value in each level of `g`, and in the level `a` it is 1 at row 1 and 2 at row 2");
  check_error(across(lm::random_walk_structure(1), "one"), code::repeated_position,
              at + "the levels `a` and `b` of `g` have the same position in `one`");
  check_error(across(lm::known_precision("K"), "of_g"), code::contradictory_statement,
              at + "a known precision matches the levels by label and takes no order");
  check_error(across(lm::known_precision("K2"), ""), code::unknown_label,
              at + "auxiliary matrix `K2` has no row with the label `c`; its labels are `a`, `b`");
  check_error(across(lm::diagonal_structure(), "of_g"), code::not_applicable,
              at + "`diagonal` is not a structure of the levels of a grouping; those are `random_walk`, "
                   "`ar1_correlation`, `known_precision`");
}

TEST_CASE("validate definitions: equations of hyperparameters") {
  const auto with_hyper = [](lm::term_sum equation) {
    lm::model_description m = gaussian(intercept_term());
    auto u = m.effects("u", {.by = "g", .size = 1});
    u.hyper("sd") = std::move(equation);
    m.parameter("mu") = intercept_term() + u[1];
    return m;
  };
  const std::string at = "block `u`, hyperparameter `sd`: ";
  check_valid(with_hyper(intercept_term() + linear_term("of_g")));
  check_error(with_hyper(intercept_term() + linear_term("x")), code::not_constant_in_level,
              at + "column `x` must have one value in each level of `g`, and in the level `a` it is 1 at row 1 and 2 at row 2");
  check_error(with_hyper(intercept_term() + lm::smooth_term("of_g")), code::unsupported_combination,
              at + "`smooth(of_g)` cannot enter it: the equation of a hyperparameter takes a constant, linear terms and "
                   "offsets in this version");
}

TEST_CASE("validate definitions: laws of the coordinates and couplings") {
  lm::model_description m = with_law("y", named_distrib("gamma1"));
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", named_distrib("gaussian1"));
  u.coordinate("b");
  m.parameter("mu") = intercept_term() + u["a"];
  m.parameter("phi") = intercept_term() + u["b"];
  check_error(m, code::missing_statement,
              "block `u`: its coordinate `b` has no law, and other coordinates have one");
  m.parameter("phi") = intercept_term() + u["c"];
  try {
    lm::validate(m, small_table());
    FAIL("nothing was refused");
  } catch (const lm::model_validation_error& error) {
    REQUIRE(error.errors().size() == 3);  // the coordinate, the law of `b`, and `b` in no equation
    CHECK(std::string(error.errors()[0].what()) ==
          "parameter `phi`, term `u[c]`: the block `u` has no coordinate `c`; its coordinates are `a`, `b`");
  }
}

TEST_CASE("validate definitions: a coordinate read at another column") {
  lm::model_description m = with_law("y", named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g", .size = 1});
  m.parameter("mu") = u[1].at("h") - u[1].at("g");
  check_error(m, code::unknown_label,
              "parameter `mu`, term `u[1].at(h)`: the level `u` of `h` is not a level of `g`, the grouping of the block `u`");
}

TEST_CASE("validate definitions: recursions") {
  const auto with_recursion = [](auto&& say) {
    lm::model_description m = with_law("y", named_distrib("student_t1").hold("nu", 5.0));
    auto g = m.score_driven("f", {.order = "x"});
    g.level("sigma");
    say(m, g);
    m.parameter("sigma") = intercept_term() + g["sigma"];
    return m;
  };
  check_valid(with_recursion([](auto&, auto&) {}));
  check_error(with_recursion([](auto&, auto& g) { g.level("sigma").score_of("nu", {1}); }), code::contradictory_statement,
              "recursion `f`, level of `sigma`: `nu` is held at a value and has no score");
  check_error(with_recursion([](auto&, auto& g) { g.level("sigma").score_of("shape", {1}); }), code::unknown_name,
              "recursion `f`, level of `sigma`: `student_t1` has no parameter `shape`; its parameters are `sigma`, `mu`, "
              "`nu`");
  check_error(with_recursion([](auto&, auto& g) { g.level("sigma").level_of("sigma", {9}); }), code::capacity_exceeded,
              "recursion `f`, level of `sigma`: it reads `sigma` at lag 9 and the engine holds 8 lags");
  check_error(with_recursion([](auto&, auto& g) { g.level("sigma").level_of("mu", {1}); }), code::unknown_name,
              "recursion `f`, level of `sigma`: it is moved by the level of `mu`, which the recursion does not have; its "
              "levels are `sigma`");
  check_error(with_recursion([](auto&, auto& g) { g.level("sigma").inside(intercept_term() + linear_term("z")); }),
              code::not_identified,
              "recursion `f`, level of `sigma`, terms inside the step: the constant of a recursion is that of the equation of "
              "`sigma`, and a second one is given. Remove `intercept_term()` here");
  check_error(with_recursion([](auto& m, auto& g) { m.parameter("mu") = intercept_term() + g["sigma"]; }),
              code::not_applicable,
              "parameter `mu`, term `f[sigma]`: it is the level of `sigma`, which is moved by the score of that parameter. "
              "Add it to the equation of `sigma`");
}

TEST_CASE("validate definitions: circles") {
  lm::model_description m = gaussian(intercept_term());
  m.parameter("mu") = lm::formula_term("a * x", {{"a", m.parameter("sigma").value()}});
  m.parameter("sigma") = intercept_term() + m.parameter("mu").value();
  check_error(m, code::cyclic_definition,
              "parts of the model read each other in a circle: parameter `mu` reads parameter `sigma` reads parameter `mu`");
}

TEST_CASE("validate definitions: what cannot be fitted together") {
  const std::string end = " cannot be in one model in this version";
  lm::model_description m = with_law("y", named_distrib("gaussian1").hidden_states(2, {.order = "x"}));
  m.parameter("mu").per_component() = intercept_term() + lm::score_driven_term({.order = "x"});
  check_error(m, code::unsupported_combination, "a score-driven recursion and hidden states" + end);
  m = gaussian(intercept_term() + lm::score_driven_term({.order = "x"}));
  m.weights("y");
  check_error(m, code::unsupported_combination, "a score-driven recursion and weights of the rows" + end);
  m = with_law({"y", "y2"}, lm::mvgaussian_distrib());
  m.parameter("y.mu") = intercept_term() + lm::break_point_term("x");
  check_error(m, code::unsupported_combination, "a break-point term and the law of a vector" + end);
  m = with_law(lm::box_cox_response("y"), named_distrib("gaussian1"));
  m.parameter("sigma") = intercept_term() + lm::smooth_of_term(m.parameter("mu").value());
  check_error(m, code::unsupported_combination, "a Box-Cox response and a smooth of a value of the model" + end);
  m = with_law("y", named_distrib("gaussian1").latent_classes(2, {.by = "g"}));
  m.parameter("mu").per_component() = intercept_term() + lm::random_term("h");
  check_error(m, code::unsupported_combination,
              "latent classes take the effects of their own grouping only, `g`, and the model has effects of `h`");
  m.parameter("mu").per_component() = intercept_term() + lm::random_term("g");
  check_valid(m);
}

TEST_CASE("validate definitions: more than the engine holds") {
  lm::data_table t = small_table();
  for (const char* name : {"g1", "g2", "g3"}) t.add_factor(name, codes{0, 1, 2, 0, 1, 2}, labels{"a", "b", "c"});
  check_error(gaussian(intercept_term() + lm::random_term("g") + lm::random_term("h") + lm::random_term("g1") +
                       lm::random_term("g2") + lm::random_term("g3")),
              t, code::capacity_exceeded,
              "the model needs 5 groupings and the engine holds 4: `g`, `g1`, `g2`, `g3`, `h`");

  check_valid(gaussian(formula("p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 * x", 8)));
  check_error(gaussian(formula("p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9 * x", 9)), code::capacity_exceeded,
              "`formula(p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9 * x)` has 9 parameters and the engine holds 8 in a "
              "formula");
  // a formula that another one reads keeps its own parameters
  const auto read_by_another = [](lm::term_sum inner) {
    return gaussian(lm::formula_term("a + b", {{"a", std::move(inner)}, {"b", intercept_term()}}));
  };
  check_valid(read_by_another(formula("p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 * x", 8)));
  check_error(read_by_another(formula("p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9 * x", 9)), code::capacity_exceeded,
              "`formula(p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9 * x)` has 9 parameters and the engine holds 8 in a "
              "formula");

  // a matrix of 21 responses has 231 parameters; with 20 the law has 230 in all
  std::vector<std::string> columns;
  for (int k = 1; k <= 21; ++k) {
    columns.push_back("r" + std::to_string(k));
    t.add_column(columns.back(), numbers{1, 2, 3, 4, 5, 6.0 + k});
  }
  check_error(with_law(columns, lm::mvgaussian_distrib(lm::unstructured_structure())), t, code::capacity_exceeded,
              "the model needs 252 parameters of the law of the response and the engine holds 250. Use a structure with fewer "
              "parameters, such as `factor_structure(1)` or `scaled_structure(ar1_correlation())`, or fewer responses");
  check_valid(with_law(columns, lm::mvgaussian_distrib(lm::scaled_structure(lm::ar1_correlation()))), t);
  columns.pop_back();
  check_valid(with_law(columns, lm::mvgaussian_distrib(lm::unstructured_structure())), t);

  // one node for the link of the scale and one for each formula
  lm::term_sum sum = formula("p1 * x", 1);
  for (int k = 0; k < 7; ++k) sum = sum + formula("p1 * x + " + std::to_string(k), 1);
  check_error(gaussian(sum), code::capacity_exceeded,
              "the model needs 9 nodes and the engine holds 8: 1 for the links of `sigma`, 8 for formulas and curves. Hold a "
              "parameter, or give one the link `identity_map()`, which needs no node");

  // so is a formula that another one reads
  const auto nested = [](int inner) {
    std::vector<lm::nonlinear_parameter> read;
    std::string text = "0";
    for (int k = 1; k <= inner; ++k) {
      read.push_back({"q" + std::to_string(k), formula("p1 * x + " + std::to_string(k), 1)});
      text += " + " + read.back().name;
    }
    return gaussian(lm::formula_term(text, read));
  };
  check_valid(nested(6));
  check_error(nested(7), code::capacity_exceeded,
              "the model needs 9 nodes and the engine holds 8: 1 for the links of `sigma`, 8 for formulas and curves. Hold a "
              "parameter, or give one the link `identity_map()`, which needs no node");
}
