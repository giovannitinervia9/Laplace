// check() and the lowering on one model: smooths, groupings, laws of coefficients, and what a component reads.
#include "plan_same_common.hpp"

using namespace plan_same_test;
using namespace lm;

namespace {

term_sum one() { return intercept_term(); }
distrib_description gauss() { return named_distrib("gaussian1"); }
const value_range range{0.0, 7.0};

}  // namespace

TEST_CASE("plan and lowering: the coefficients of a smooth with and without the constant") {
  check_same("alone", gaussian(smooth_term("x")));
  check_same("two", gaussian(smooth_term("x") + smooth_term("z", {.dimension = 6})));
  check_same("by a number", gaussian(one() + smooth_term("x", {.by = "z"})));
  check_same("by a factor", gaussian(one() + linear_term("g") + smooth_term("x", {.by = "g"})));
  check_same("beside a held constant", gaussian(intercept_term().hold(1.0) + smooth_term("x")));
  check_same("beside all the levels", gaussian(linear_term("g", {.coding = factor_coding::full}) + smooth_term("x")));
  check_same("Fourier", gaussian(smooth_term("x", {.basis = smooth_basis::fourier, .period = 9.0})));
  check_same("a penalty of order 5", gaussian(one() + smooth_term("x", {.penalty = harmonic_penalty(3.0, 2)})));
  check_same("a surface", gaussian(one() + tensor_smooth_term({"x", "z"})));
  CHECK(count_of(plan_of(gaussian(one() + tensor_smooth_term({"x", "z"}))), "coefficients outside groupings") == 26);  // 5 * 5 - 1
  check_same("a surface with margins", gaussian(tensor_smooth_term({"x", "z"}, {.margins = {{.degree = 5}, {}}})));
  model_description m = with_law("y", gauss());
  const auto v = m.value("v", smooth_term("x"));
  m.parameter("mu") = v;
  m.parameter("sigma") = one() + v;
  check_same("read with a constant and without", m);
  m.parameter("mu") = one() + v;
  check_same("read with a constant twice", m);
  m.parameter("mu") = smooth_term("z") + v;
  check_same("read beside a smooth and a constant", m);
}

TEST_CASE("plan and lowering: a block with one coordinate that has its own law") {
  model_description m = with_law("y", gauss());
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("level", gauss());
  m.parameter("mu") = one() + u["level"];
  SUBCASE("without an equation") { check_same("without", m); }
  SUBCASE("with an equation") {
    u.hyper("level.sigma") = one() + linear_term("of_g");
    check_same("with", m);
  }
}

TEST_CASE("plan and lowering: smooths of a value") {
  const auto curve = [](smooth_of_term_options options = {}) {
    options.range = range;
    return smooth_of_term(linear_term("x"), options);
  };
  check_same("alone", gaussian(curve()));
  check_same("beside a constant", gaussian(one() + curve()));
  check_same("Legendre", gaussian(one() + curve({.basis = smooth_basis::legendre, .dimension = 7})));
  check_same("two", gaussian(one() + curve() + smooth_of_term(linear_term("z"), {.dimension = 5, .range = range})));
  check_same("a coefficient held", gaussian(one() + curve().hold("basis[1]", 0.0)));
  check_both_refuse("periodic", gaussian(one() + curve({.basis = smooth_basis::fourier})), code::unsupported_combination,
                    "term `smooth_of(linear(x))`: a smooth of a value of the model has a B-spline or a Legendre basis, not a "
                    "periodic one, in this version");
  check_both_refuse("too many functions", gaussian(one() + curve({.basis = smooth_basis::legendre, .dimension = 40})),
                    code::capacity_exceeded, "the basis has 40 functions that are not zero at a point, and the engine holds 32");
}

TEST_CASE("plan and lowering: groupings and what they hold in a block") {
  const auto with = [](const auto& equation, int size = 1) {
    model_description m = with_law("y", gauss());
    const auto a = m.effects("a", {.by = "g", .size = size});
    m.parameter("mu") = one() + equation(a);
    return m;
  };
  check_same("two columns", with([](const auto& a) { return a[1].at("first") - a[1].at("second"); }));
  check_same("its own and two", with([](const auto& a) { return a[1] + a[1].at("first") - a[1].at("second") + a[2]; }, 2));
  check_same("a column with effects too", with([](const auto& a) { return a[1].at("first") - a[1].at("second") + random_term("first"); }));
  check_same("effects of the same levels", with([](const auto& a) { return a[1].at("first") - a[1].at("second") + random_term("g", {"x"}); }));
  check_both_refuse("five", with([](const auto& a) {
                      return a[1] + a[1].at("first") + random_term("first") + random_term("second") + random_term("h");
                    }),
                    code::capacity_exceeded, "the model needs 5 groupings, one for each column that gives the level of a row");
  model_description m = with_law("y", gauss());
  auto u = m.effects("u", {.by = "g", .size = 1});
  u.hyper("sd") = one() + linear_term("of_g");
  m.parameter("mu") = one() + u[1];
  check_same("an equation of a standard deviation", m);
}

TEST_CASE("plan and lowering: laws across the levels with every hyperparameter held") {
  fit_options o;
  o.method = fit_method::penalized_likelihood;
  const auto with = [](const structure_description& structure, const std::string& order, bool with_correlation = false) {
    model_description m = with_law("y", gauss());
    auto u = m.effects("u", {.by = "g", .size = 1});
    u.across_levels(structure, {.order = order});
    u.hyper("sd") = hold_value(0.5);
    if (with_correlation) u.hyper("correlation") = hold_value(0.3);
    m.parameter("mu") = one() + u[1];
    return m;
  };
  check_same("random walk", with(random_walk_structure(1), "of_g"), same_table(), o);
  check_same("random walk of order two", with(random_walk_structure(2), "of_g"), same_table(), o);
  check_same("AR(1)", with(ar1_correlation(), "of_g", true), same_table(), o);
  check_same("a known precision", with(known_precision("K"), ""), same_table(), o);
}

TEST_CASE("plan and lowering: groups, weights and joined laws of coefficients") {
  const auto with = [](const distrib_description& law, const penalized_term_options& options) {
    return gaussian(one() + penalized_term("X", law, options));
  };
  check_same("a weight of zero", with(ridge_law(), {.weights = {0.0, 2.0}}));
  check_same("groups", with(mvgaussian_distrib(), {.groups = {1, 1}}));
  data_table t = same_table();
  t.add_auxiliary_matrix("bare", dense_matrix(numbers{2.0, 0.5, 0.5, 3.0}, 2, 2, matrix_order::row_major));
  check_same("a known precision", with(mvgaussian_distrib(known_precision("bare")), {}), t);
  check_same("a known precision in groups", with(mvgaussian_distrib(known_precision("bare")), {.groups = {1, 1}}), t);
  check_both_refuse("independent law", with(ridge_law(), {.groups = {1, 2}}), code::not_applicable,
                    "its columns are in groups, and the law `ridge` gives independent coefficients, on which groups have no effect");
  check_both_refuse("weights", with(mvgaussian_distrib(), {.groups = {1, 1}, .weights = {1.0, 2.0}}), code::unsupported_combination,
                    "groups cannot be together with weights or differences in this version");
  check_both_refuse("weights of zero", with(ridge_law(), {.weights = {0.0, 0.0}}), code::contradictory_statement,
                    "every weight of the penalty is zero. Use a linear term for these columns, which has no penalty");
  check_both_refuse("unequal", gaussian(one() + penalized_term({"X", "x"}, mvgaussian_distrib(), {.groups = {1, 1, 2}})),
                    code::unsupported_combination, "its groups have different numbers of columns, and the law `mvgaussian` has parameters");
  model_description joined = with_law("y", gauss());
  for (const char* parameter : {"mu", "sigma"})
    joined.parameter(parameter) = one() + penalized_term("X", mvgaussian_distrib().hold("sd[sigma]", 0.5)).joined("both");
  check_same("the coordinates of a joined law are the equations", joined);
  model_description m = with_law("y", gauss());
  for (const char* parameter : {"mu", "sigma"})
    m.parameter(parameter) = one() + penalized_term("X", mvgaussian_distrib(), {.weights = {1.0, 2.0}}).joined("both");
  check_both_refuse("joined", m, code::unsupported_combination,
                    "terms joined as `both`: their law joins the coefficients of a column, and takes no weights, groups, differences");
}

TEST_CASE("plan and lowering: weights of the components and parameters that they read") {
  const auto counts = [](const distrib_description& law) {
    model_description m = with_law("count", law);
    m.parameter("mu").per_component() = one();
    return m;
  };
  model_description m = counts(named_distrib("poisson").mixture(3));
  m.component_weight() = one() + linear_term("x");
  check_same("mixture", m);
  m = counts(named_distrib("poisson").latent_classes(2, {.by = "g"}));
  m.component_weight() = one() + linear_term("of_g");
  check_same("classes", m);
  m.component_weight() = one() + m.parameter("mu").component(1).value();
  check_both_refuse("classes that read a parameter", m, code::unsupported_combination,
                    "equation of `component_weight[1]`: the weight of a latent class is a sum of terms linear in their coefficients");

  m = with_law("y", gauss().mixture(2));
  m.parameter("mu").per_component() = one();
  m.parameter("sigma").link(identity_map()).per_component() = one() + m.parameter("mu").value();
  check_same("each its own mean", m);
  m.parameter("sigma") = one() + m.parameter("mu").value();
  check_both_refuse("one equation for two means", m, code::unsupported_combination,
                    "`mu` differs between the components, and an equation that they share reads it");
}
