// validate(): the terms of an equation, one by one.
#include "validate_common.hpp"

#include <cmath>

using namespace validate_test;
using lm::formula_term;
using lm::intercept_term;
using lm::linear_term;
using lm::smooth_term;

TEST_CASE("validate terms: sums") {
  check_error(gaussian(lm::term_sum()), code::missing_statement,
              "parameter `mu`: its equation has no terms. Give it a constant at least");
  check_error(gaussian(intercept_term() + linear_term("x") + intercept_term()), code::not_identified,
              "parameter `mu`: the constant enters more than once, in `intercept`, `intercept`. Keep one of them; a factor "
              "beside a constant takes the coding `treatment` or `sum`");
  check_error(gaussian(intercept_term() + linear_term("g", {.coding = lm::factor_coding::full})), code::not_identified,
              "parameter `mu`: the constant enters more than once, in `intercept`, `linear(g)`. Keep one of them; a factor "
              "beside a constant takes the coding `treatment` or `sum`");
  check_valid(gaussian(linear_term("g", {.coding = lm::factor_coding::full})));
  check_error(gaussian(linear_term({"x", "z"}) + linear_term("x")), code::not_identified,
              "parameter `mu`: the column `x` enters twice, with a coefficient each time");
  check_error(gaussian(linear_term("x").named("a") + linear_term("z").named("a")), code::duplicate_name,
              "parameter `mu`: two terms are named `a`");
}

TEST_CASE("validate terms: roles and held values") {
  check_error(gaussian(intercept_term() + linear_term("x").role(lm::on_criterion).hold(1.0)), code::contradictory_statement,
              "parameter `mu`, term `linear(x)`: its coefficients are held and are given a role");
  check_error(gaussian(intercept_term() + linear_term("x").hold({1.0, 2.0})), code::length_mismatch,
              "parameter `mu`, term `linear(x)`: it has 1 coefficient, and 2 held values are given");
  check_error(gaussian(linear_term("g").hold({1.0, 2.0, 3.0})), code::length_mismatch,
              "parameter `mu`, term `linear(g)`: it has 2 coefficients, and 3 held values are given");
  check_valid(gaussian(linear_term("g").hold({1.0, 2.0})));
  check_error(gaussian(intercept_term().hold(INFINITY)), code::invalid_number,
              "parameter `mu`, term `intercept`: a held value is not a finite number");
  check_error(gaussian(lm::offset_term("x").hold(1.0)), code::not_applicable,
              "parameter `mu`, term `offset(x)`: it has no coefficients of its own, so it takes no role and no held value");
  check_error(gaussian(intercept_term() + lm::random_term("g").role(lm::on_criterion)), code::not_applicable,
              "parameter `mu`, term `random(g)`: its coefficients have a law and are always integrated: they cannot be on "
              "the criterion");
  check_valid(gaussian(intercept_term() + linear_term("x").role(lm::on_criterion)));
  // of a smooth: the part without a penalty
  check_valid(gaussian(intercept_term() + smooth_term("x").role(lm::on_criterion)));
  check_error(gaussian(intercept_term() + smooth_term("x").role(lm::on_criterion).hold("basis[1]", 0.0)), code::contradictory_statement,
              "parameter `mu`, term `smooth(x)`: some of its coefficients are held by their labels, which name the functions of the whole "
              "basis, and its role puts the part without a penalty on the criterion");
}

TEST_CASE("validate terms: linear terms and offsets") {
  check_error(gaussian(linear_term(std::vector<std::string>{})), code::missing_statement,
              "parameter `mu`, term `linear()`: no column is given");
  check_error(gaussian(intercept_term() + linear_term("single")), code::not_identified,
              "parameter `mu`, term `linear(single)`: the factor `single` has fewer than two levels");
  check_error(gaussian(lm::offset_term("g")), code::wrong_kind,
              "parameter `mu`, term `offset(g)`: column `g` is a factor, not a numeric column");
  check_error(gaussian(linear_term("")), code::empty_name,
              "parameter `mu`, term `linear()`: a column is given the empty name");
  check_valid(gaussian(intercept_term() + linear_term({"x", "g", "X"}) + lm::offset_term("z")));
}

TEST_CASE("validate terms: smooth terms") {
  const auto smooth = [](lm::smooth_options options) { return gaussian(intercept_term() + smooth_term("x", options)); };
  const std::string at = "parameter `mu`, term `smooth(x)`: ";
  check_error(smooth({.dimension = 0}), code::invalid_number, at + "the dimension of a basis must be at least 1");
  check_error(smooth({.dimension = 3, .degree = 3}), code::invalid_number,
              at + "splines of degree 3 need a dimension above it, not 3");
  check_error(smooth({.basis = lm::smooth_basis::fourier, .degree = 3, .period = 12.0}), code::not_applicable,
              at + "the basis is not made of pieces and takes no `degree`");
  check_error(smooth({.degree = 2, .penalty = lm::derivative_penalty(3)}), code::invalid_number,
              at + "the derivative of order 3 of a spline of degree 2 is zero");
  check_error(smooth({.dimension = 4, .penalty = lm::derivative_penalty(4)}), code::invalid_number,
              at + "a penalty on the derivative of order 4 leaves nothing to penalize in dimension 4");
  check_error(smooth({.penalty = lm::oscillator_penalty(-1.0)}), code::invalid_number,
              at + "the period of the penalty must be positive");
  check_error(smooth({.by = "X"}), code::wrong_kind,
              "parameter `mu`, term `smooth(x, by = X)`: column `X` is a dense matrix, not a numeric column or a factor");
  check_error(gaussian(intercept_term() + smooth_term("g")), code::wrong_kind,
              "parameter `mu`, term `smooth(g)`: column `g` is a factor, not a numeric column");
  check_valid(smooth({.dimension = 5, .degree = 3, .penalty = lm::derivative_penalty(2), .by = "g"}));

  // the period of a periodic basis has no default
  const std::string no_period = "a periodic basis needs its period, which the range of the data does not give. "
                                "Give `period`: months 1 to 12 have period 12, not the range 11";
  check_error(smooth({.basis = lm::smooth_basis::cyclic}), code::missing_statement, at + no_period);
  check_error(smooth({.basis = lm::smooth_basis::fourier}), code::missing_statement, at + no_period);
  check_error(smooth({.basis = lm::smooth_basis::cyclic, .penalty = lm::harmonic_penalty(12.0)}), code::missing_statement,
              at + no_period);
  check_error(smooth({.basis = lm::smooth_basis::cyclic, .period = 0.0}), code::invalid_number,
              at + "the period of the basis must be positive");
  check_error(smooth({.basis = lm::smooth_basis::cyclic, .period = 12.0, .origin = std::nan("")}), code::invalid_number,
              at + "the origin of the period is not a finite number");
  check_error(smooth({.period = 12.0}), code::not_applicable, at + "the basis is not periodic and takes no `period`");
  check_error(smooth({.basis = lm::smooth_basis::legendre, .origin = 1.0}), code::not_applicable,
              at + "the basis is not periodic and takes no `origin`");
  check_valid(smooth({.basis = lm::smooth_basis::cyclic, .period = 12.0, .origin = 1.0}));
  const auto of_value = [](lm::smooth_of_term_options options) {
    return gaussian(intercept_term() + lm::smooth_of_term(linear_term("x"), options));
  };
  CHECK_THROWS_WITH_AS(lm::validate(of_value({.basis = lm::smooth_basis::cyclic})),
                       doctest::Contains("a periodic basis needs its period, which is the length of `range`. Give `range`"),
                       lm::model_validation_error);
  CHECK_NOTHROW(lm::validate(of_value({.basis = lm::smooth_basis::cyclic, .range = lm::value_range{0.0, 1.0}})));

  const auto tensor = [](std::vector<std::string> columns, lm::tensor_smooth_options options = {}) {
    return gaussian(intercept_term() + lm::tensor_smooth_term(std::move(columns), std::move(options)));
  };
  check_error(tensor({"x"}), code::missing_statement,
              "parameter `mu`, term `tensor_smooth(x)`: a surface needs at least two columns. Use a smooth for one");
  check_error(tensor({"x", "x"}), code::duplicate_name,
              "parameter `mu`, term `tensor_smooth(x, x)`: the column `x` is given twice");
  check_error(tensor({"x", "z"}, {.margins = {{.dimension = 5}}}), code::length_mismatch,
              "parameter `mu`, term `tensor_smooth(x, z)`: 1 margins are given for 2 columns");
  check_error(tensor({"x", "z"}, {.margins = {{.dimension = 5}, {.dimension = -1}}}), code::invalid_number,
              "parameter `mu`, term `tensor_smooth(x, z)`, margin 2: the dimension of a basis must be at least 1");
  check_valid(tensor({"x", "z"}));
}

TEST_CASE("validate terms: random terms") {
  const auto random = [](std::vector<std::string> columns, lm::random_term_options options = {}) {
    return gaussian(intercept_term() + lm::random_term("g", std::move(columns), std::move(options)).named("u"));
  };
  const std::string at = "parameter `mu`, term `u`: ";
  check_valid(random({"1", "x"}, {.structure = lm::unstructured_structure()}));
  check_error(random({"1", "x", "x"}), code::duplicate_name, at + "the column `x` is given twice");
  check_error(random({}), code::missing_statement, at + "the effects multiply nothing. Give `\"1\"` for the constant");
  check_error(random({"1", "h"}), code::wrong_kind, at + "column `h` is a factor, not a numeric column");
  check_error(random({"1"}, {.structure = lm::diagonal_structure(), .law = lm::mvstudent_distrib()}),
              code::contradictory_statement,
              at + "it is given a structure, which is that of a Gaussian law, and a law. State the structure in the law");
  check_error(random({"1"}, {.law = lm::mvstudent_distrib().hold("nu", 4.0), .hyper = {{"nu", lm::hold_value(5.0)}}}),
              code::contradictory_statement,
              at + "`nu` is held at 4 in the law and held at 5 beside it. State the hyperparameter once");
  check_error(random({"1"}, {.hyper = {{"sd", {lm::hyper_state::estimate, {2.0}, {}, {}}}}}), code::contradictory_statement,
              at + "`sd` is estimated and is given numbers");
  // one hyperparameter under two states
  check_error(gaussian(intercept_term() + lm::random_term("g", {.hyper = {{"sd", lm::shared("s")}}}) +
                       lm::random_term("h", {.hyper = {{"sd", lm::hold_value(1.0).shared("s")}}})),
              code::contradictory_statement,
              "parameter `mu`, term `random(h)`: `sd` is the shared hyperparameter `s`, held at 1 here and estimated in "
              "parameter `mu`, term `random(g)`. Give every setting of a shared hyperparameter the same state and numbers");
}

TEST_CASE("validate terms: penalized terms") {
  const auto penalized = [](lm::distrib_description law, lm::penalized_term_options options = {}) {
    return gaussian(intercept_term() + lm::penalized_term("X", std::move(law), std::move(options)));
  };
  const std::string at = "parameter `mu`, term `penalized(X)`: ";
  const lm::distrib_description lasso = lm::lasso_law({.lambda = lm::hold_value(0.1)});
  check_valid(penalized(lasso));
  check_valid(penalized(lasso, {.groups = {1, 2}, .weights = {1.0, 0.0}, .difference_order = 1}));
  check_error(penalized(lm::lasso_law({.lambda = lm::estimate_value()})), code::unsupported_combination,
              at + "`lambda` of `lasso` cannot be estimated in this version. Hold it, or give candidate values and a rule that "
                   "chooses among them");
  check_error(penalized(lasso, {.groups = {1}}), code::length_mismatch, at + "1 groups are given for 2 columns");
  check_error(penalized(lasso, {.groups = {1, 3}}), code::invalid_number,
              at + "the groups must be numbered from one, without gaps");
  check_error(penalized(lasso, {.weights = {1.0, -1.0}}), code::invalid_number,
              at + "the weights of the penalty must be finite and not negative");
  check_error(penalized(lasso, {.difference_order = 2}), code::invalid_number,
              at + "2 coefficients have no differences of order 2");
  lm::distrib_description quadratic = lm::named_distrib("quadratic");
  quadratic.matrix = "K";
  check_error(penalized(quadratic), code::length_mismatch, at + "the matrix `K` has 3 rows for 2 coefficients");
  quadratic.matrix = "wide";
  check_error(penalized(quadratic), code::invalid_shape,
              at + "the auxiliary matrix `wide` of the law `quadratic` must be square");
  quadratic.matrix = "K2";
  check_valid(penalized(quadratic));

  check_error(gaussian(intercept_term() + lm::penalized_term("X", lasso).joined("s")), code::missing_statement,
              "only one penalized term is joined as `s`, and a joint law needs at least two");
  lm::model_description m = gaussian(intercept_term() + lm::penalized_term("X", lasso).joined("s"));
  m.parameter("sigma") = intercept_term() + lm::penalized_term("x", lasso).joined("s");
  check_error(m, code::contradictory_statement,
              "parameter `sigma`, term `penalized(x)`: the terms joined as `s` must have the same columns, law and options");
}

TEST_CASE("validate terms: a known precision of the coefficients") {
  lm::data_table t = small_table();
  const auto add = [&](const std::string& name, numbers m, std::int64_t n, labels rows) {
    t.add_auxiliary_matrix(name, lm::dense_matrix(std::move(m), n, n, lm::matrix_order::row_major), std::move(rows));
  };
  add("bare", {2, 0, 0, 2}, 2, {});
  add("columns", {2, 0, 0, 2}, 2, {"z", "x"});
  add("equations", {2, 0, 0, 2}, 2, {"sigma", "mu"});
  const auto law = [](const std::string& matrix) { return lm::mvgaussian_distrib(lm::known_precision(matrix)); };
  const auto penalized = [&](const std::string& matrix, lm::penalized_term_options options = {}) {
    return gaussian(intercept_term() + lm::penalized_term({"x", "z"}, law(matrix), std::move(options)));
  };
  const std::string at = "parameter `mu`, term `penalized(x, z)`: ";
  check_valid(penalized("bare"), t);
  check_valid(penalized("columns"), t);
  check_error(penalized("K"), t, code::length_mismatch, at + "the matrix `K` has 3 rows for 2 coefficients");
  check_error(penalized("wide"), t, code::invalid_shape,
              at + "the auxiliary matrix `wide` of `known_precision` must be square");
  check_error(penalized("K2"), t, code::unknown_label,
              at + "auxiliary matrix `K2` has no row with the label `x`; its labels are `a`, `b`");

  // in groups the rows are the columns of a group, in order
  check_valid(penalized("bare", {.groups = {1, 1}}), t);
  check_error(penalized("bare", {.groups = {1, 2}}), t, code::length_mismatch,
              at + "the matrix `bare` has 2 rows for 1 coefficient");
  check_error(penalized("columns", {.groups = {1, 1}}), t, code::unknown_label,
              at + "its columns are in groups, and the matrix `columns` has labels, which cannot name the columns of every "
                   "group. Give the matrix without labels, with its rows in the order of the columns of a group");

  // of terms that are joined the coordinates are the equations
  const auto joined = [&](const std::string& matrix) {
    lm::model_description m = gaussian(intercept_term() + lm::penalized_term("x", law(matrix)).joined("s"));
    m.parameter("sigma") = intercept_term() + lm::penalized_term("x", law(matrix)).joined("s");
    return m;
  };
  check_valid(joined("equations"), t);
  check_error(joined("columns"), t, code::unknown_label,
              "terms joined as `s`: auxiliary matrix `columns` has no row with the label `mu`; its labels are `z`, `x`");
  check_error(joined("bare"), t, code::missing_statement,
              "terms joined as `s`: the auxiliary matrix `bare` has no labels to match with the equations of the terms");
  check_error(joined("K"), t, code::length_mismatch, "terms joined as `s`: the matrix `K` has 3 rows for 2 coefficients");

  // the coordinates of a level have no such matrix, whichever way it is stated
  const std::string levels = "`known_precision` is a structure of the levels of a grouping, not of the coordinates of a vector";
  check_error(gaussian(lm::random_term("g", {"1", "x"}, {.structure = lm::known_precision("bare")})), t, code::not_applicable,
              "parameter `mu`, term `random(g: 1, x)`: " + levels);
  check_error(gaussian(lm::random_term("g", {"1", "x"}, {.law = law("bare")})), t, code::not_applicable,
              "parameter `mu`, term `random(g: 1, x)`: " + levels);
  lm::model_description m;
  auto u = m.coefficients("u", {.size = 2});
  u.law(law("bare"));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = intercept_term() + lm::column("x") * u[1] + lm::column("z") * u[2];
  check_error(m, t, code::not_applicable, "block `u`: " + levels);
}

TEST_CASE("validate terms: formulas") {
  const std::vector<lm::nonlinear_parameter> a = {{"a", intercept_term()}};
  check_valid(gaussian(formula_term("a * exp(-x / 1e1) + pi", a)));
  check_error(gaussian(formula_term("a * exp(-w)", a)), code::unknown_name,
              "parameter `mu`, term `formula(a * exp(-w))`: `w` is neither a parameter of the formula nor a column of the "
              "data; the names are `y`, `x`, `z`, `g`, `h`, `X`, `a`, `y2`, `one`, `day` and 4 more");
  check_error(gaussian(formula_term("x + z", a)), code::unknown_name,
              "parameter `mu`, term `formula(x + z)`: the formula does not read its parameter `a`");
  check_error(gaussian(formula_term("a * g", a)), code::wrong_kind,
              "parameter `mu`, term `formula(a * g)`: column `g` is a factor, not a numeric column");
  check_error(gaussian(formula_term(" ")), code::missing_statement,
              "parameter `mu`, term `formula( )`: the formula is empty");
  check_error(gaussian(formula_term("a * x", {{"a", lm::term_sum()}})), code::missing_statement,
              "parameter `mu`, term `formula(a * x)`, `a`: its equation has no terms. Give it a constant at least");
  check_error(gaussian(formula_term("a * x", {{"a", intercept_term() + linear_term("w")}})), code::unknown_name,
              "parameter `mu`, term `formula(a * x)`, `a`, term `linear(w)`: the data have no column `w`; their columns are "
              "`y`, `x`, `z`, `g`, `h`, `X`, `y2`, `one`, `day`, `size` and 3 more");
  check_error(gaussian(formula_term("a * x", {{"a", intercept_term(), {}, NAN}})), code::invalid_number,
              "parameter `mu`, term `formula(a * x)`, `a`: its starting value is not a finite number");
}

TEST_CASE("validate terms: curves") {
  check_valid(gaussian(lm::curve_term("logistic3", "x", {{"A", intercept_term() + linear_term("z")}})));
  check_error(gaussian(lm::curve_term("logistic", "x")), code::unknown_name,
              "parameter `mu`, term `curve(logistic, x)`: there is no curve `logistic`; the curves are `logistic3`, "
              "`logistic4`, `gompertz`, `hill`, `richards5`, `biexponential`, `compartment1`, `gamma_pulse`, "
              "`weibull_growth`, `michaelis_menten` and 2 more");
  check_error(gaussian(lm::curve_term("gompertz", "x", {{"B", intercept_term()}})), code::unknown_name,
              "parameter `mu`, term `curve(gompertz, x)`: the curve `gompertz` has no parameter `B`; its parameters are `A`, "
              "`s`, `xm`");
  check_valid(gaussian(lm::curve_term("compartment1", {"one", "x"})));
  check_error(gaussian(lm::curve_term("compartment1", "x")), code::contradictory_statement,
              "parameter `mu`, term `curve(compartment1, x)`: the curve `compartment1` is a function of 2 columns, `D`, `t`, and "
              "1 is given");
  check_error(gaussian(lm::curve_term("hill", {"x", "one"})), code::contradictory_statement,
              "parameter `mu`, term `curve(hill, x, one)`: the curve `hill` is a function of one column, and 2 are given");
  check_error(gaussian(lm::curve_term("hill", "z")), code::invalid_number,
              "parameter `mu`, term `curve(hill, z)`: the curve `hill` needs a column that is not negative, and `z` is -1 at "
              "row 2");
}

TEST_CASE("validate terms: score-driven terms and break-points") {
  const auto driven = [](lm::score_driven_options options) {
    return gaussian(intercept_term() + lm::score_driven_term(options).named("f"));
  };
  const std::string at = "parameter `mu`, term `f`: ";
  check_valid(driven({.order = "x", .score_lags = 2, .state_lags = 4}));
  check_error(driven({.order = "x", .score_lags = 5}), code::capacity_exceeded,
              at + "it has 5 lags of the score and the engine holds 4");
  check_error(driven({.order = "x", .state_lags = 0}), code::invalid_number,
              at + "the lags of the state must be at least 1");
  check_error(driven({.order = ""}), code::missing_statement,
              at + "the column `order`, which orders the rows, is missing");
  check_error(driven({.order = "x", .start = lm::given_start("g")}), code::wrong_kind,
              "parameter `mu`, term `f`, start: column `g` is a factor, not a numeric column");
  check_error(gaussian(intercept_term() +
                       lm::score_driven_term({.order = "x"}).named("f").coefficient("kappa[2]", intercept_term())),
              code::unknown_name,
              at + "the recursion has no coefficient `kappa[2]`; its coefficients are `kappa[1]`, `xi[1]`");
  check_error(gaussian(formula_term("a * x", {{"a", intercept_term() + lm::score_driven_term({.order = "x"}).named("f")}})),
              code::not_applicable,
              "parameter `mu`, term `formula(a * x)`, `a`, term `f`: it is moved by the score of the parameter in whose "
              "equation it is, and this is not the equation of a parameter");

  check_error(gaussian(intercept_term() + lm::break_point_term("one")), code::not_identified,
              "parameter `mu`, term `break_point(one)`: column `one` is 1 in every row: nothing can change along it");
  check_error(gaussian(intercept_term() + lm::break_point_term("x").position(lm::term_sum())), code::missing_statement,
              "parameter `mu`, term `break_point(x)`, position: its equation has no terms. Give it a constant at least");
}

TEST_CASE("validate terms: values and parameters read by name") {
  check_error(gaussian(intercept_term() + lm::detail_description::make_term<lm::plain_term>(lm::value_content{"eta"})),
              code::unknown_name, "parameter `mu`, term `eta`: the model has no value `eta`, and declares none");
  lm::model_description m = gaussian(intercept_term() + linear_term("x"));
  m.parameter("sigma") = intercept_term() + lm::smooth_of_term(m.parameter("mu").value(), {.dimension = 6});
  check_valid(m);
  m.parameter("sigma") = intercept_term() + lm::smooth_of_term(m.parameter("nu").value(), {.dimension = 6});
  check_error(m, code::unknown_name,
              "parameter `sigma`, term `smooth_of(value(nu))`, argument, term `value(nu)`: `gaussian1` has no parameter `nu`; its "
              "parameters are `mu`, `sigma`");
  m.parameter("sigma") =
      intercept_term() + lm::smooth_of_term(m.parameter("mu").value(), {.range = lm::value_range{2.0, 1.0}});
  check_error(m, code::bounds_out_of_order,
              "parameter `sigma`, term `smooth_of(value(mu))`: the interval of the argument goes from 2 to 1");
}
