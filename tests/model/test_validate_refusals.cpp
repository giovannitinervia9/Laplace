// validate(): the refusals that the tests by subject leave out, one case per check.
#include "validate_common.hpp"

#include <cmath>
#include <limits>

using namespace validate_test;
using lm::intercept_term;
using lm::linear_term;
using lm::named_distrib;

namespace {

constexpr double infinite = std::numeric_limits<double>::infinity();
const std::string constant = " Give it a constant at least";

lm::model_description held(lm::hyper_setting setting) {
  return with_law("y", named_distrib("gaussian1").hyper("mu", std::move(setting)));
}

// a block whose one coordinate is in the mean
template <class Say>
lm::model_description with_block(Say&& say, std::string by = "g") {
  lm::model_description m = gaussian(intercept_term());
  auto u = m.effects("u", {.by = std::move(by), .size = 1});
  say(u);
  m.parameter("mu") = intercept_term() + u[1];
  return m;
}

}  // namespace

TEST_CASE("validate refusals: settings of a hyperparameter") {
  using enum lm::hyper_state;
  check_error(held({hold, {1.0, 2.0}, {}, {}}), code::contradictory_statement,
              "response: `mu` is held, which takes exactly one number");
  check_error(held({candidates, {1.0}, lm::log_spaced_values{1.0, 2.0, 3}, {}}), code::contradictory_statement,
              "response: `mu` has both a list and a grid of candidate values");
  check_error(held({candidates, {}, lm::log_spaced_values{2.0, 1.0, 3}, {}}), code::invalid_number,
              "response: `mu`: a grid of candidate values needs 0 < from < to and at least 2 values");
  const lm::data_spaced_values from_data{5, 0.1};
  check_error(held({candidates, {1.0}, {}, {}, from_data}), code::contradictory_statement,
              "response: `mu` has both a list and a grid of candidate values");
  check_error(held({candidates, {}, lm::log_spaced_values{1.0, 2.0, 3}, {}, from_data}), code::contradictory_statement,
              "response: `mu` has two grids of candidate values");
  check_error(held({hold, {1.0}, {}, {}, from_data}), code::contradictory_statement,
              "response: `mu` is held, which takes exactly one number");
  check_error(held({estimate, {}, {}, {}, from_data}), code::contradictory_statement,
              "response: `mu` is estimated and is given numbers");
  for (const lm::data_spaced_values wrong : {lm::data_spaced_values{1, 0.1}, lm::data_spaced_values{5, 1.0}})
    check_error(held({candidates, {}, {}, {}, wrong}), code::invalid_number,
                "response: `mu`: a grid from the data needs 0 < ratio < 1 and at least 2 values");
  check_error(held({candidates, {}, {}, "tau", from_data}), code::not_applicable,
              "response: `mu` is the shared hyperparameter `tau`, and a grid from the data is made for one block of "
              "coefficients. Give the candidates as numbers");
  check_error(held({hold, {infinite}, {}, {}}), code::invalid_number,
              "response: `mu` is given inf, which is not a finite number");
}

TEST_CASE("validate refusals: the law of the response") {
  check_error(with_law("y", named_distrib("gaussian1").truncated({.above = -infinite})), code::invalid_number,
              "response: the bounds of a truncation must be finite");
  lm::distrib_description law = named_distrib("poisson");
  for (int k = 0; k < 7; ++k) law.inflated_at(k);
  check_error(with_law("count", law), code::capacity_exceeded,
              "response: the law has 7 points of mass and the engine holds 6");
  law = named_distrib("gaussian1");
  law.components = lm::component_description{.kind = lm::component_kind::mixture, .count = 1};
  check_error(with_law("y", law), code::invalid_number, "response: at least 2 components are needed");
  check_error(with_law("y", named_distrib("gaussian1").mixture(7)), code::capacity_exceeded,
              "response: the law has 7 components and the engine holds 6");
  check_error(with_law("y", named_distrib("gaussian1").hidden_states(5, {.order = "x"})), code::capacity_exceeded,
              "response: the law has 5 hidden states and the engine holds 4");
  check_error(with_law(lm::column_response("one").entry("zero"), named_distrib("vonmises")), with_column("zero", numbers(6, 0.0)), code::not_applicable,
              "response: `vonmises` is the law of an angle: it is neither censored nor limited to a window");
  check_error(with_law(lm::box_cox_response("x"), named_distrib("poisson")), code::not_applicable,
              "response: `poisson` is a discrete law, and a Box-Cox transform is continuous");
  check_error(with_law(lm::response_description(std::vector<std::string>{}), named_distrib("gaussian1")),
              code::length_mismatch, "response: it needs one column, and 0 are given");
  lm::data_table t = with_column("never", {infinite, 1, 1, 1, 1, 1});
  t.add_column("event", numbers{0, 1, 1, 1, 1, 1});
  check_error(with_law(lm::right_censored_response("never", "event"), named_distrib("weibull")), t, code::outside_support,
              "response: column `never` is inf at row 1, which leaves no value");
  lm::data_table empty;
  empty.add_column("y", numbers{});
  check_error(gaussian(intercept_term()), empty, code::missing_value, "the data have no rows");
}

TEST_CASE("validate refusals: dimensions of a vector response") {
  lm::data_table t = small_table();
  std::vector<std::string> columns;
  const auto grow = [&](int d) {
    while (static_cast<int>(columns.size()) < d) {
      columns.push_back("r" + std::to_string(columns.size() + 1));
      t.add_column(columns.back(), numbers{1, 2, 3, 4, 5, 6});
    }
  };
  grow(17);
  check_error(with_law(columns, lm::copula_distrib(std::vector<lm::distrib_description>(17, named_distrib("gaussian1").hold("sigma", 1.0)),
                                                   lm::ar1_correlation())),
              t, code::capacity_exceeded, "response: the response has 17 columns, and `copula` takes at most 16");
  check_error(with_law(columns, lm::mvgaussian_distrib(lm::scaled_structure(lm::graph_correlation({{1, 2}}))).hold("sd", 1.0)),
              t, code::capacity_exceeded,
              "response: a graph correlation has at most 16 coordinates, and here there are 17");
  const auto inverse = lm::correlation_inverse_structure(lm::graph_correlation({{1, 2}}));
  check_error(with_law(columns, lm::mvgaussian2_distrib(lm::scaled_structure(inverse))), t, code::capacity_exceeded,
              "response: a graph correlation has at most 16 coordinates, and here there are 17");
  grow(33);
  check_error(with_law(columns, lm::mvgaussian_distrib(lm::scaled_structure(lm::ar1_correlation())).hold("sd", 1.0).hold("mu", 0.0)),
              t, code::capacity_exceeded, "response: the response has 33 columns, and `mvgaussian` takes at most 32");

  lm::model_description m = with_law(lm::column_response({"count", "rest"}).field("size", "size"), lm::multinomial_distrib());
  lm::data_table counts = with_column("rest", {5, 2, 4, 3, 0, 1});
  m.parameter("mu") = intercept_term();
  check_valid(m, counts);
  m.parameter("mu").link(lm::log_map()) = intercept_term();
  check_error(m, counts, code::not_applicable,
              "parameter `mu`: it is a share of a whole: its scale is the logarithm of its ratio to the reference, and it "
              "takes no link");
}

TEST_CASE("validate refusals: transitions, roles and options of terms") {
  lm::model_description m = with_law("y", named_distrib("gaussian1").hidden_states(2, {.order = "x"}));
  m.transition(1, 1) = intercept_term();
  check_error(m, code::not_applicable,
              "transition from state 1 to state 1: the probability of staying in a state follows from the others and has no "
              "equation");
  check_error(gaussian(linear_term("x").hold(1.0).hold("x", 2.0)), code::contradictory_statement,
              "parameter `mu`, term `linear(x)`: all its coefficients are held, and some are held again by label");
  check_error(gaussian(linear_term("x").hold("x", 2.0).role("x", lm::integrated)), code::contradictory_statement,
              "parameter `mu`, term `linear(x)`: its coefficient `x` is held and is given a role");

  const auto smooth = [](lm::smooth_options options) { return gaussian(intercept_term() + lm::smooth_term("x", options)); };
  const std::string at = "parameter `mu`, term `smooth(x)`: ";
  check_error(smooth({.degree = -1}), code::invalid_number, at + "the degree of a spline must not be negative");
  check_error(smooth({.basis = lm::smooth_basis::fourier, .dimension = 6, .period = 12.0}), code::invalid_number,
              at + "a Fourier basis has the constant and pairs of a sine and a cosine, so its dimension is odd, not 6");
  check_error(smooth({.dimension = 1}), code::invalid_number,
              at + "a basis of one function has no curve. Give a dimension of at least 2");
  check_error(smooth({.degree = 0}), code::invalid_number,
              at + "pieces of degree 0 have no derivative to penalize. Give a degree of at least 1");
  check_error(smooth({.dimension = 12, .degree = 11}), code::invalid_number,
              at + "its pieces have degree 11, and the splines of the library have degree 10 at most");
  check_error(smooth({.penalty = lm::harmonic_penalty(12.0, 3)}), code::invalid_number,
              at + "its penalty is on an operator of order 7, and those of the library have order 6 at most");
  check_error(smooth({.penalty = lm::derivative_penalty(0)}), code::invalid_number,
              at + "the order of the derivative in the penalty must be at least 1");
  check_error(smooth({.penalty = lm::harmonic_penalty(1.0, 0)}), code::invalid_number,
              at + "the penalty needs at least one frequency");
  const lm::distrib_description ridge = lm::ridge_law();
  check_error(gaussian(intercept_term() + lm::penalized_term("X", ridge, {.difference_order = 0})), code::invalid_number,
              "parameter `mu`, term `penalized(X)`: the order of the differences must be at least 1");
  check_error(gaussian(intercept_term() + lm::penalized_term("X", named_distrib("quadratic"))), code::missing_statement,
              "parameter `mu`, term `penalized(X)`: the law `quadratic` needs the name of a matrix of the data");
  check_error(gaussian(lm::formula_term("a * x", {{"a", intercept_term()}, {"a", intercept_term()}})), code::duplicate_name,
              "parameter `mu`, term `formula(a * x)`, `a`: it is given twice");
  check_error(gaussian(intercept_term() + lm::smooth_of_term(lm::term_sum(), {.dimension = 5})), code::missing_statement,
              "parameter `mu`, term `" + lm::term_identifier(lm::smooth_of_term(lm::term_sum())) + "`: the curve has no argument");
}

TEST_CASE("validate refusals: a parameter that stands for several") {
  lm::model_description m = with_law({"y", "y2"}, lm::mvgaussian_distrib());
  m.parameter("sd") = intercept_term() + m.parameter("mu").value();
  check_error(m, code::not_applicable,
              "parameter `sd`, term `value(mu)`: `mu` stands for 2 parameters, and one value is read here. Name one of them, "
              "such as `y.mu`");
}

TEST_CASE("validate refusals: score-driven terms and break-points") {
  check_error(gaussian(intercept_term() + lm::score_driven_term({.order = "x", .scaling = infinite}).named("f")),
              code::invalid_number, "parameter `mu`, term `f`: the power of the scaling is not a finite number");
  check_error(gaussian(intercept_term() +
                       lm::score_driven_term({.order = "x", .start = lm::free_start(lm::term_sum())}).named("f")),
              code::missing_statement,
              "parameter `mu`, term `f`, start: a free start needs an equation. Give it a constant for one value");

  const auto breaks = [](lm::break_point_content content) {
    lm::plain_term t;
    t.content = std::move(content);
    return gaussian(intercept_term() + t.named("b"));
  };
  const std::string at = "parameter `mu`, term `b`";
  check_error(breaks({"x", {.count = 0}, {}, {}, {}}), code::invalid_number,
              at + ": the number of break-points must be at least 1");
  check_error(breaks({"x", {.count = 1}, {{2, intercept_term()}}, {}, {}}), code::invalid_number,
              at + ", position 2: there is no such break-point");
  check_error(breaks({"x", {.count = 1}, {}, {}, {{0, intercept_term()}}}), code::not_applicable,
              at + ": jumps beside the changes are for the kind `slope_and_jump`");
}

TEST_CASE("validate refusals: copies and levels of a block") {
  lm::model_description m = gaussian(intercept_term());
  auto u = m.coefficients("u", {.size = 1, .copies = 2});
  m.parameter("mu") = intercept_term() + u[1] * lm::column("x");
  check_error(m, code::missing_statement,
              "parameter `mu`, term `u[1] * x`: the block `u` has 2 copies, and none is named. Say which copy the coordinate "
              "is of");
  m.parameter("mu") = intercept_term() + u.copy(1)[1] * lm::column("x");
  check_valid(m);
  m.parameter("mu") = intercept_term() + u.copy(1)[1].at("g");
  check_error(m, code::not_applicable,
              "parameter `mu`, term `" + lm::term_identifier(u.copy(1)[1].at("g")) +
                  "`: the block `u` has no grouping, and a level of one is named");
}

TEST_CASE("validate refusals: the law of a block") {
  lm::model_description m = gaussian(intercept_term());
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", named_distrib("gaussian1"));
  u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  m.parameter("mu") = intercept_term() + u["a"];
  check_error(m, code::length_mismatch, "block `u`: a coupling joins at least two coordinates");
  u.coordinate("b");
  m.parameter("sigma") = intercept_term() + u["b"];
  check_error(m, code::missing_statement, "block `u`: its coordinate `b` has no law, and a coupling joins laws of the coordinates");

  m = gaussian(intercept_term());
  auto v = m.effects("v", {.by = "g"});
  v.coordinate("a", named_distrib("gaussian1"));
  v.coordinate("b", named_distrib("gaussian1"));
  v.joined_by({"clayton", lm::unstructured_correlation()});
  m.parameter("mu") = intercept_term() + v["a"];
  m.parameter("sigma") = intercept_term() + v["b"];
  check_error(m, code::unknown_name, "block `v`: there is no copula `clayton`; the copulas are `gaussian` and `student`");

  m = gaussian(intercept_term());
  m.effects("w", {.by = "g"});
  check_error(m, code::missing_statement,
              "block `w`: it has no coordinates. Give its size, or add coordinates by name");
  // effects joined by a coupling beside a penalty with kinks
  m = gaussian(intercept_term());
  auto c = m.effects("c", {.by = "g"});
  c.coordinate("a", named_distrib("gaussian1"));
  c.coordinate("b", named_distrib("gaussian1"));
  c.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  m.parameter("mu") = intercept_term() + c["a"] + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(1.0)}));
  m.parameter("sigma") = intercept_term() + c["b"];
  check_error(m, code::unsupported_combination,
              "effects joined by a coupling and a penalty with kinks cannot be in one model in this version");
}

TEST_CASE("validate refusals: levels and hyperparameters of a block") {
  lm::data_table t = small_table();
  t.add_auxiliary_matrix("bare", lm::dense_matrix(numbers{2, 0, 0, 0, 2, 0, 0, 0, 2}, 3, 3, lm::matrix_order::row_major));
  check_error(with_block([](auto& u) { u.across_levels(lm::known_precision("bare")); }), t, code::missing_statement,
              "block `u`, structure across the levels: the auxiliary matrix `bare` has no labels to match with the levels of "
              "`g`");
  check_error(with_block([](auto& u) {
                u.law(lm::mvstudent_distrib().hold("nu", 4.0));
                u.hyper("nu") = intercept_term() + linear_term("of_g");
              }),
              code::contradictory_statement, "block `u`, hyperparameter `nu`: it has a setting in the law and an equation");
  check_error(with_block([](auto& u) { u.hyper("sd") = lm::term_sum(); }), code::missing_statement,
              "block `u`, hyperparameter `sd`: its equation has no terms." + constant);
  lm::model_description m = gaussian(intercept_term());
  auto u = m.coefficients("u", {.size = 1});
  u.hyper("sd") = lm::term_sum(intercept_term());
  m.parameter("mu") = intercept_term() + u[1] * lm::column("x");
  check_error(m, code::not_applicable,
              "block `u`, hyperparameter `sd`: an equation reads columns of the grouping, and the block has none");
}

TEST_CASE("validate refusals: recursions and values") {
  lm::model_description m = gaussian(intercept_term());
  m.score_driven("f", {.order = "x"});
  check_error(m, code::missing_statement, "recursion `f`: it has no level. Declare one, for the parameter that it moves");
  m = with_law("y", named_distrib("student_t1"));
  auto f = m.score_driven("f", {.order = "x", .scaling = infinite});
  f.level("mu");
  m.parameter("mu") = intercept_term() + f["mu"];
  check_error(m, code::invalid_number, "recursion `f`: the power of the scaling is not a finite number");
  m = with_law("y", named_distrib("student_t1"));
  auto h = m.score_driven("h", {.order = "x"});
  h.level("mu").score_of("sigma", {1, 1});
  m.parameter("mu") = intercept_term() + h["mu"];
  check_error(m, code::contradictory_statement, "recursion `h`, level of `mu`: a lag of `sigma` is given twice");
  m.parameter("mu") = intercept_term() + h["mu"] + h["sigma"];
  h.level("mu").score_of("sigma", {1});
  check_error(m, code::unknown_name,
              "parameter `mu`, term `h[sigma]`: the recursion `h` has no level for `sigma`; its levels are `mu`. Declare this "
              "level in the recursion");
  m = lm::model_description();
  m.response("y", named_distrib("gaussian1"));
  m.parameter("mu") = intercept_term() + m.value("", linear_term("x"));
  check_error(m, code::empty_name, "a value has the empty name");
  m = lm::model_description();
  m.response("y", named_distrib("gaussian1"));
  m.parameter("mu") = intercept_term() + m.value("eta", lm::term_sum());
  check_error(m, code::missing_statement, "value `eta`: it has no terms");
}

TEST_CASE("validate refusals: more linear predictors than the engine holds") {
  // eight parameters of each of five formulas
  lm::term_sum sum = intercept_term();
  for (int f = 0; f < 5; ++f) {
    std::vector<lm::nonlinear_parameter> parameters;
    std::string text = std::to_string(f) + " * x";
    for (int k = 1; k <= 8; ++k) {
      parameters.push_back({"p" + std::to_string(k), intercept_term()});
      text += " + p" + std::to_string(k);
    }
    sum = sum + lm::formula_term(text, parameters);
  }
  check_error(gaussian(sum), code::capacity_exceeded, "the model needs 42 linear predictors and the engine holds 32");
}

TEST_CASE("validate refusals: blocks, recursions and responses changed by hand") {
  lm::model_description m = gaussian(intercept_term());
  auto joint = m.effects("j", {.by = "g", .size = 2});
  joint.law(lm::mvgaussian_distrib()).joined_by(lm::gaussian_coupling(lm::ar1_correlation()));
  m.parameter("mu") = intercept_term() + joint[1];
  m.parameter("sigma") = intercept_term() + joint[2];
  check_error(m, code::contradictory_statement,
              "block `j`: it has a joint law, and laws or a coupling for its coordinates");

  m = gaussian(intercept_term());
  auto u = m.coefficients("u", {.size = 1});
  u.across_levels(lm::random_walk_structure(1), {.order = "x"});
  m.parameter("mu") = intercept_term() + u[1] * lm::column("x");
  check_error(m, code::not_applicable, "block `u`, structure across the levels: the block has no grouping");

  m = gaussian(intercept_term());
  auto v = m.effects("v", {.by = "g", .size = 1});
  lm::block_coordinate_term second = v[1];
  std::get<lm::block_coordinate_content>(second.content).copy = 2;
  m.parameter("mu") = intercept_term() + second;
  check_error(m, code::not_applicable,
              "parameter `mu`, term `" + lm::term_identifier(second) + "`: the block `v` has levels, not copies");

  m = gaussian(intercept_term());
  auto w = m.effects("w", {.by = "g"});
  w.coordinate("");
  m.parameter("mu") = intercept_term() + w[""];
  check_error(m, code::empty_name, "block `w`: a coordinate has the empty name");

  m = gaussian(intercept_term());
  auto f = m.score_driven("f", {.order = "x"});
  f.level("mu");
  m.parameter("mu") = intercept_term() + f["mu"];
  m.content().recursions.at("f").levels.at("mu").level_of["mu"] = {0};
  check_error(m, code::invalid_number, "recursion `f`, level of `mu`: a lag of `mu` is below 1");

  m = lm::model_description();
  m.content().response = lm::response_description("y");
  check_error(m, code::missing_statement, "response: the response has no law");
}

TEST_CASE("validate refusals: the pairs of parts that cannot be fitted together") {
  const auto refused = [](const lm::model_description& m, const std::string& pair) {
    check_error(m, code::unsupported_combination, pair + " cannot be in one model in this version");
  };
  const lm::term_sum driven = intercept_term() + lm::score_driven_term({.order = "x"});
  const lm::term_sum broken = intercept_term() + lm::break_point_term("x");
  const auto curve = [](lm::model_description& m) {
    return intercept_term() + lm::smooth_of_term(m.value("eta", linear_term("z")), {.dimension = 5});
  };
  const lm::distrib_description chain = named_distrib("gaussian1").hidden_states(2, {.order = "x"});
  const lm::distrib_description classes = named_distrib("gaussian1").latent_classes(2, {.by = "g"});
  const lm::response_description box_cox = lm::box_cox_response("y");
  const auto with_mean = [](lm::model_description m, const lm::term_sum& mean) {
    if (m.content().distrib->components)
      m.parameter("mu").per_component() = mean;
    else
      m.parameter("mu") = mean;
    return m;
  };
  const auto with_curve = [&](lm::model_description m) {
    const lm::term_sum mean = curve(m);
    return with_mean(std::move(m), mean);
  };
  const lm::model_description plain = with_law("y", named_distrib("gaussian1"));

  refused(with_mean(with_law("y", classes), driven), "a score-driven recursion and latent classes");
  refused(with_mean(with_law(box_cox, named_distrib("gaussian1")), driven), "a score-driven recursion and a Box-Cox response");
  lm::model_description m = with_law({"y", "y2"}, lm::mvgaussian_distrib());
  m.parameter("y.mu") = driven;
  refused(m, "a score-driven recursion and the law of a vector");
  m = plain;
  m.parameter("mu") = curve(m) + lm::score_driven_term({.order = "x"});
  refused(m, "a score-driven recursion and a smooth of a value of the model");
  refused(with_law(box_cox, chain), "hidden states and a Box-Cox response");
  refused(with_curve(with_law("y", chain)), "hidden states and a smooth of a value of the model");
  m = with_law("y", chain);
  m.weights("y");
  refused(m, "hidden states and weights of the rows");
  refused(with_law(box_cox, classes), "latent classes and a Box-Cox response");
  refused(with_curve(with_law("y", classes)), "latent classes and a smooth of a value of the model");
  refused(with_mean(plain, driven + lm::break_point_term("z")), "a break-point term and a score-driven recursion");
  refused(with_mean(with_law("y", chain), broken), "a break-point term and hidden states");
  refused(with_mean(with_law("y", classes), broken), "a break-point term and latent classes");
  refused(with_mean(with_law(box_cox, named_distrib("gaussian1")), broken), "a break-point term and a Box-Cox response");
}
