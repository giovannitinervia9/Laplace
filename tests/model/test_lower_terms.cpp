// lower_plain_model(), the terms without a basis or a grouping, the response and the parameters of its law.
#include <doctest/doctest.h>

#include "lower_common.hpp"

#include <cmath>
#include <limits>

using namespace lower_test;
using map = laplace::bijector::scalar_bijector_map;

namespace {
const le::design_entries& entries(const lm::lowered_model& m, std::size_t k) { return m.spec.design.at(k); }
}  // namespace

TEST_CASE("lowering: the codings of a factor") {
  // g is a a b b c c
  const auto treatment = lowered(gaussian(lm::intercept_term() + lm::linear_term("g")));
  CHECK(entries(treatment, 1).width == 1);
  CHECK(entries(treatment, 1).value == numbers{0, 0, 1, 1, 1, 1});
  CHECK(entries(treatment, 1).coefficient == codes{-1, -1, 1, 1, 2, 2});
  check_coordinates(treatment, {"mu | intercept | intercept", "mu | linear(g) | g[b]", "mu | linear(g) | g[c]",
                                "sigma | intercept | intercept"});
  CHECK(decided(treatment, "mu", "linear(g)", "The level `a` of `g` is the reference and has no coefficient."));

  const auto sum = lowered(gaussian(lm::intercept_term() + lm::linear_term("g", {.coding = lm::factor_coding::sum})));
  CHECK(entries(sum, 1).width == 2);
  CHECK(entries(sum, 1).value == numbers{1, 0, 1, 0, 1, 0, 1, 0, -1, -1, -1, -1});
  CHECK(entries(sum, 1).coefficient == codes{1, -1, 1, -1, 2, -1, 2, -1, 1, 2, 1, 2});
  CHECK(decided(sum, "mu", "linear(g)",
                "The coefficients of `g` sum to zero: that of the level `c` is minus the sum of the others."));

  const auto full = lowered(gaussian(lm::linear_term("g", {.coding = lm::factor_coding::full})));
  CHECK(entries(full, 0).value == numbers(6, 1.0));
  CHECK(entries(full, 0).coefficient == codes{0, 0, 1, 1, 2, 2});
  CHECK(full.decisions.empty());
}

TEST_CASE("lowering: a level without rows has no coefficient") {
  auto t = small_table();
  t.add_factor("f", codes{1, 1, 3, 3, 3, 1}, labels{"p", "q", "r", "s"});
  const auto m = lowered(gaussian(lm::intercept_term() + lm::linear_term("f")), t);
  check_coordinates(m, {"mu | intercept | intercept", "mu | linear(f) | f[s]", "sigma | intercept | intercept"});
  CHECK(entries(m, 1).coefficient == codes{-1, -1, 1, 1, 1, -1});
  CHECK(decided(m, "mu", "linear(f)", "The levels of `f` without rows have no coefficients: `p`, `r`."));

  t.add_factor("only_q", codes{1, 1, 1, 1, 1, 1}, labels{"p", "q"});
  check_refused(gaussian(lm::intercept_term() + lm::linear_term("only_q")), code::not_identified,
                "equation of `mu`, term `linear(only_q)`: the factor `only_q` has one level in the rows used: `q`", t);
}

TEST_CASE("lowering: matrices of columns") {
  auto t = small_table();
  // rows: (5, 0, 0), (0, 0, 0), (0, 6, 7), (8, 0, 0), (0, 0, 0), (0, 0, 9)
  t.add_sparse_matrix("W", {lm::sparse_format::compressed_rows, 6, 3, codes{0, 1, 1, 3, 4, 4, 5}, codes{0, 1, 2, 0, 2},
                            numbers{5, 6, 7, 8, 9}});
  const auto m = lowered(gaussian(lm::intercept_term() + lm::linear_term({"X", "x"}) + lm::linear_term("W")), t);
  CHECK(entries(m, 1).width == 2);
  CHECK(entries(m, 1).value == numbers{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, 2});
  CHECK(entries(m, 1).coefficient == codes{1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2});
  CHECK(entries(m, 2).coefficient == codes(6, 3));
  CHECK(entries(m, 3).width == 2);
  CHECK(entries(m, 3).value == numbers{5, 0, 0, 0, 6, 7, 8, 0, 0, 0, 9, 0});
  CHECK(entries(m, 3).coefficient == codes{4, -1, -1, -1, 5, 6, 4, -1, -1, -1, 6, -1});
  check_coordinates(m, {"mu | intercept | intercept", "mu | linear(X, x) | X[1]", "mu | linear(X, x) | X[2]",
                        "mu | linear(X, x) | x", "mu | linear(W) | W[1]", "mu | linear(W) | W[2]", "mu | linear(W) | W[3]",
                        "sigma | intercept | intercept"});
}

TEST_CASE("lowering: offsets, weights and the rows kept") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  auto t = validate_test::with_column("e", {1, 2, nan, 4, 5, 6});
  auto d = gaussian(lm::intercept_term() + lm::offset_term("e") + lm::offset_term("z") + lm::linear_term("x"));
  d.weights("size");
  const auto m = lowered(d, t, lm::missing_rule::drop_rows);
  CHECK(m.spec.y == numbers{1.5, 2.0, 3.0, 2.5, 1.0});
  CHECK(m.spec.weight == numbers(5, 5.0));
  CHECK(m.spec.offset == std::vector<numbers>{{1.5, 1.0, 4.0, 6.0, 5.5}, {}});
  CHECK(entries(m, 1).value == numbers{1, 2, 4, 5, 6});
  CHECK(m.coordinates.size() == 3);
}

TEST_CASE("lowering: held coefficients stay in the design and are listed") {
  const lm::smooth_options o{.dimension = 4, .penalty = lm::derivative_penalty(1)};
  using held = std::vector<lm::held_coordinate>;
  const auto m = lowered(gaussian(lm::intercept_term().hold(2.0) + lm::linear_term({"x", "z"}).hold("x", 3.0) +
                                  lm::linear_term("g").hold({4.0, 5.0}) + lm::smooth_term("z", o).hold("basis[2]", 0.0) +
                                  lm::random_term("h", {"1", "x"}).hold("h[v], x", -1.0)));
  // 0 constant, 1 x, 2 z, 3 and 4 g, 5 to 8 the smooth, 9 sigma, 10 to 13 the levels u and v of h
  CHECK(m.held == held{{0, 2.0}, {1, 3.0}, {3, 4.0}, {4, 5.0}, {6, 0.0}, {13, -1.0}});
  CHECK(m.coordinates[13].label == "h[v], x");
  check_same_spec(m.spec, lowered(gaussian(lm::intercept_term().hold(0.0) + lm::linear_term({"x", "z"}) + lm::linear_term("g") +
                                           lm::smooth_term("z", o) + lm::random_term("h", {"1", "x"}))).spec);
  CHECK(lowered(gaussian(lm::random_term("g").hold(0.0))).held == held{{1, 0.0}, {2, 0.0}, {3, 0.0}});
  CHECK(lowered(gaussian(lm::intercept_term())).held.empty());

  check_refused(gaussian(lm::intercept_term() + lm::linear_term({"x", "z"}).hold("q", 1.0)), code::unknown_name,
                "equation of `mu`, term `linear(x, z)`: it has no coefficient `q`; its coefficients are `x`, `z`");
  auto t = small_table();
  t.add_factor("f", codes{0, 0, 1, 1, 1, 0}, labels{"p", "q", "r"});
  check_refused(gaussian(lm::intercept_term() + lm::linear_term("f").hold({1.0, 2.0})), code::length_mismatch,
                "equation of `mu`, term `linear(f)`: it has 1 coefficient in the rows used, and 2 held values are given", t);
}

TEST_CASE("lowering: each term keeps the statements it comes from") {
  lm::model_description d;
  const auto smooth = lm::smooth_term("x", {.dimension = 4, .hyper = {{"smoothing", lm::hold_value(2.0)}}});
  const auto sparse = lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(1.5)}));
  const auto line = lm::linear_term("z").role("z", lm::on_criterion).named("slope");
  auto value = d.value("value", smooth);
  auto u = d.effects("u", {.by = "g", .size = 1});
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + line + sparse + value + u[1];
  const auto m = lowered(d);
  std::vector<std::optional<lm::model_term>> sources;
  for (const auto& t : m.terms) sources.push_back(t.source);
  // the last one is the constant of sigma, for which nothing is written
  CHECK(sources == std::vector<std::optional<lm::model_term>>{lm::intercept_term(), line, sparse, smooth, std::nullopt,
                                                              lm::intercept_term()});
}

TEST_CASE("lowering: the parameters that each coordinate feeds") {
  const auto fed = [](const lm::lowered_model& m) {
    std::vector<std::vector<int>> f;
    for (const auto& c : m.coordinates) f.push_back(c.parameters);
    return f;
  };
  using lists = std::vector<std::vector<int>>;
  lm::model_description d;
  auto shared = d.value("shared", lm::linear_term("x"));
  auto b = d.coefficients("b", {.size = 2});
  auto u = d.effects("u", {.by = "g", .size = 2});
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + shared + b[1] + b[2] * lm::column("z") + u[1];
  d.parameter("sigma") = lm::intercept_term() + shared + b[2] * lm::column("x") + u[2] + u[1] * lm::column("x");
  // constant, x, the two of b, constant of sigma; then the two effects of a, b and c
  CHECK(fed(lowered(d)) == lists{{0}, {0, 1}, {0}, {0, 1}, {1}, {0, 1}, {1}, {0, 1}, {1}, {0, 1}, {1}});

  // a level without rows feeds what the others do
  auto t = small_table();
  t.add_factor("f", codes{0, 0, 2, 2, 2, 0}, labels{"p", "q", "r"});
  CHECK(fed(lowered(gaussian(lm::intercept_term() + lm::random_term("f")), t)) == lists{{0}, {1}, {0}, {0}, {0}});
}

TEST_CASE("lowering: a value read by two equations has its coefficients once") {
  lm::model_description d;
  auto eta = d.value("eta", lm::linear_term("x") + lm::linear_term("g") + lm::smooth_term("z", {.dimension = 4}));
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = eta;  // the constant is in the other equation alone, and the curve is one
  d.parameter("sigma") = lm::intercept_term() + eta;
  const auto m = lowered(d);
  check_coordinates(m, {"eta | linear(x) | x", "eta | linear(g) | g[b]", "eta | linear(g) | g[c]",
                        "eta | smooth(z) | basis[1]", "eta | smooth(z) | basis[2]", "eta | smooth(z) | basis[3]",
                        "sigma | intercept | intercept"});
  REQUIRE(m.spec.design.size() == 7);
  CHECK(m.smooths.size() == 1);
  CHECK(m.smooths[0].dropped_column == 3);
  for (std::size_t k = 0; k < 3; ++k) {
    CHECK(entries(m, k).predictor == 0);
    CHECK(entries(m, k + 4).predictor == 1);
    CHECK(entries(m, k).value == entries(m, k + 4).value);
    CHECK(entries(m, k).coefficient == entries(m, k + 4).coefficient);
  }
}

TEST_CASE("lowering: two terms with one name are told apart") {
  const lm::smooth_options wave{.basis = lm::smooth_basis::cyclic, .dimension = 5, .period = 6.0};
  const auto m = lowered(gaussian(lm::intercept_term() + lm::smooth_term("x", {.dimension = 5}) + lm::smooth_term("x", wave) +
                                  lm::random_term("g").named("own")));
  REQUIRE(m.terms.size() == 5);
  CHECK(m.terms[1].term == "smooth(x)");
  CHECK(m.terms[2].term == "smooth(x) (2)");
  CHECK(m.terms[3].term == "own");
}

TEST_CASE("lowering: links and held parameters") {
  lm::model_description d;
  d.response("y", lm::named_distrib("student_t1").hold("nu", 5.0));
  d.parameter("mu").link(lm::affine_map(1.0, 2.0)) = lm::intercept_term() + lm::linear_term("x");
  d.parameter("sigma").link(lm::softplus_map(3.0)) = lm::intercept_term();
  const auto m = lowered(d);
  // nu is the third predictor, an offset on its natural scale
  CHECK(m.spec.n_predictors == 3);
  CHECK(m.spec.param_value == std::vector<int>{3, 4, 2});
  CHECK(m.spec.offset == std::vector<numbers>{{}, {}, numbers(6, 5.0)});
  REQUIRE(m.spec.nodes.size() == 2);
  CHECK(m.spec.nodes[0].input[0] == 0);
  CHECK(m.spec.nodes[0].link.map == map::affine);
  CHECK(m.spec.nodes[0].link.location == 1.0);
  CHECK(m.spec.nodes[0].link.scale == 2.0);
  CHECK(m.spec.nodes[1].link.map == map::softplus);
  CHECK(m.spec.nodes[1].link.sharpness == 3.0);
  CHECK(m.coordinates.size() == 3);
  CHECK(m.parameters[2] == lm::lowered_parameter{"nu", lm::identity_map(), 5.0});
  CHECK_NOTHROW(le::build_row_model(m.spec, 3));
}

TEST_CASE("lowering: every map of a link") {
  const std::vector<std::pair<lm::map_description, map>> maps = {
      {lm::log_map(), map::log}, {lm::inverse_map(), map::inverse}, {lm::inverse_sq_map(), map::inverse_sq},
      {lm::sqrt_map(), map::sqrt}, {lm::power_map(3.0), map::power}, {lm::power_map(0.5), map::sqrt},
      {lm::lower_bounded_map(0.0), map::lower_bounded}, {lm::box_cox_map(0.5), map::box_cox},
      {lm::asinh_map(), map::asinh}, {lm::yeo_johnson_map(0.5), map::yeo_johnson},
      {lm::atanh_map(), map::atanh}, {lm::logit_map(), map::logit}, {lm::probit_map(), map::probit},
      {lm::cauchit_map(), map::cauchit}, {lm::cloglog_map(), map::cloglog}, {lm::loglog_map(), map::loglog},
      {lm::bounded_map(-2.0, 7.0), map::bounded}, {lm::upper_bounded_map(9.0), map::upper_bounded}};
  for (const auto& [description, expected] : maps) {
    CAPTURE(description.name);
    auto d = gaussian(lm::intercept_term());
    d.parameter("mu").link(description);
    // validate() has its own opinion of a link for this parameter, which is not in question here
    const auto m = lm::lower_plain_model(d, small_table(), {0, 1, 2, 3, 4, 5});
    REQUIRE(m.spec.nodes.size() == 2);
    CHECK(m.spec.nodes[0].link.map == expected);
  }
  auto d = gaussian(lm::intercept_term());
  d.parameter("mu").link(lm::bounded_map(-2.0, 7.0));
  const auto link = lm::lower_plain_model(d, small_table(), {0, 1}).spec.nodes[0].link;
  CHECK(link.lower == -2.0);
  CHECK(link.upper == 7.0);
}

TEST_CASE("lowering: the response of a vector law, its matrix and its missing components") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto t = validate_test::with_column("y3", {1, nan, 3, 4, 5, 6});
  lm::model_description d;
  d.response({"y", "y3"}, lm::mvstudent_distrib().hold("sd[y3]", 2.0));
  d.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const auto m = lowered(d, t);
  CHECK(m.spec.response_dimension == 2);
  REQUIRE(m.spec.y.size() == 12);
  CHECK(m.spec.y[0] == 1.5);
  CHECK(m.spec.y[1] == 1.0);
  CHECK(std::isnan(m.spec.y[3]));
  labels names;
  for (const auto& p : m.parameters) names.push_back(p.name);
  CHECK(names == labels{"y.mu", "y3.mu", "sd[y]", "sd[y3]", "correlation", "nu"});
  // the standard deviations and the correlation are on the free scale of the matrix, nu has a node
  CHECK(m.spec.param_value == std::vector<int>{0, 1, 2, 3, 4, 6});
  CHECK(m.spec.nodes.size() == 1);
  CHECK(m.spec.offset[3] == numbers(6, std::log(2.0)));
  // the equation of `mu` is that of each coordinate, with coefficients of its own
  check_coordinates(m, {"y.mu | intercept | intercept", "y.mu | linear(x) | x", "y3.mu | intercept | intercept",
                        "y3.mu | linear(x) | x", "sd[y] | intercept | intercept", "correlation | intercept | intercept",
                        "nu | intercept | intercept"});

  d.parameter("correlation").link(lm::identity_map());
  check_refused(d, code::unsupported_combination,
                "equation of `correlation`: the law takes it on the scale of `atanh`, and no other link. Leave the link out", t);
}

TEST_CASE("lowering: a copula whose margin holds a parameter") {
  lm::model_description d;
  d.response({"y", "y2"}, lm::copula_distrib({lm::named_distrib("gaussian1").hold("sigma", 2.0), lm::named_distrib("gamma1")},
                                             lm::unstructured_correlation()));
  const auto m = lowered(d);
  labels names;
  for (const auto& p : m.parameters) names.push_back(p.name);
  CHECK(names == labels{"y.mu", "y.sigma", "y2.mu", "y2.phi", "correlation"});
  // the parameters of the margins are on their natural scale, the correlation on the free one
  CHECK(m.spec.param_value == std::vector<int>{0, 1, 5, 6, 4});
  CHECK(m.spec.offset[1] == numbers(6, 2.0));
  CHECK(m.spec.n_global == 4);
}

TEST_CASE("lowering: shares are read on the scale of the law") {
  auto t = validate_test::with_column("p", {0.2, 0.5, 0.1, 0.3, 0.6, 0.4});
  t.add_column("q", numbers{0.8, 0.5, 0.9, 0.7, 0.4, 0.6});
  lm::model_description d;
  d.response({"p", "q"}, lm::dirichlet_distrib());
  const auto m = lowered(d, t);
  REQUIRE(m.parameters.size() == 2);
  CHECK(m.parameters[0].link.name == "alr");
  CHECK(m.spec.param_value == std::vector<int>{0, 2});
  REQUIRE(m.spec.nodes.size() == 1);
  CHECK(m.spec.nodes[0].input[0] == 1);
  CHECK(m.spec.nodes[0].link.map == map::log);
}

TEST_CASE("lowering: the data of a law and a point of mass") {
  lm::model_description d;
  d.response(lm::column_response("count").field("size", "size"), lm::named_distrib("binomial").inflated_at(0));
  const auto m = lowered(d);
  CHECK(m.spec.data_column == std::vector<numbers>{numbers(6, 5.0)});
  CHECK(m.spec.distrib_data == std::vector<int>{0});
  // the law reads the logarithm of the ratio of the mass to the rest
  CHECK(m.spec.param_value == std::vector<int>{2, 1});
  CHECK(m.spec.nodes.size() == 1);
  CHECK(m.parameters[1] == lm::lowered_parameter{"mass_at_0", lm::logit_map(), {}});
}

TEST_CASE("lowering: the parts of a model that are not sums of linear terms are refused") {
  const std::string end = " is not among the parts of a model whose parameters are sums of terms linear in their coefficients";
  check_refused(gaussian(lm::formula_term("a * x", {{"a", lm::intercept_term()}})), code::unsupported_combination,
                "equation of `mu`, term `formula(a * x)`: a term of this kind" + end);
  const auto law = [](lm::response_description r, lm::distrib_description l) {
    return validate_test::with_law(std::move(r), std::move(l));
  };
  check_refused(law(lm::box_cox_response("y"), lm::named_distrib("gaussian1")), code::unsupported_combination,
                "a Box-Cox response" + end);
  check_refused(law(lm::interval_response("x", "x"), lm::named_distrib("gaussian1")), code::unsupported_combination,
                "a censored response" + end);
  check_refused(law("y", lm::named_distrib("gaussian1").mixture(2)), code::unsupported_combination,
                "a law with components" + end);
  check_refused(law("y", lm::named_distrib("student_t1").hyper("nu", lm::candidate_values({3.0, 5.0}))),
                code::unsupported_combination, "equation of `nu`: a parameter chosen among candidates" + end);
}
