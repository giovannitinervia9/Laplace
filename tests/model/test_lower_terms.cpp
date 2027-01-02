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
  d.parameter("mu") = eta;  // it has no other constant, so the curve keeps its own
  d.parameter("sigma") = lm::intercept_term() + eta;
  const auto m = lowered(d);
  check_coordinates(m, {"eta | linear(x) | x", "eta | linear(g) | g[b]", "eta | linear(g) | g[c]",
                        "eta | smooth(z) | basis[1]", "eta | smooth(z) | basis[2]", "eta | smooth(z) | basis[3]",
                        "eta | smooth(z) | basis[4]", "sigma | intercept | intercept"});
  REQUIRE(m.spec.design.size() == 7);
  CHECK(m.smooths.size() == 1);
  CHECK(m.smooths[0].dropped_column == -1);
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
  auto t = validate_test::with_column("y3", {1, 2, 3, 4, 5, 6});
  lm::model_description d;
  d.response({"y", "y3"}, lm::mvstudent_distrib().hold("sd[y3]", 2.0));
  d.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const auto m = lowered(d, t);
  CHECK(m.spec.response_dimension == 2);
  REQUIRE(m.spec.y.size() == 12);
  CHECK(m.spec.y[0] == 1.5);
  CHECK(m.spec.y[1] == 1.0);
  CHECK(m.spec.y[3] == 2.0);
  // a missing component stays in its place, with the structure that takes it
  t.add_column("hole", numbers{1, nan, 3, 4, 5, 6});
  lm::model_description free;
  free.response({"y", "hole"}, lm::mvstudent_distrib(lm::unstructured_structure()));
  const auto with_hole = lowered(free, t);
  REQUIRE(with_hole.spec.y.size() == 12);
  CHECK(std::isnan(with_hole.spec.y[3]));
  CHECK(with_hole.spec.y[2] == 2.0);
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

TEST_CASE("lowering: the engine's binomial and beta-binomial models with a number of trials by row") {
  // binomial_spec() and betabinom_spec() of tests/engine/test_discrete.cpp, local to that file, on other numbers
  const int n = 12;
  const numbers one(n, 1.0), y{0, 3, 1, 2, 7, 0, 5, 11, 4, 9, 2, 6};
  numbers x, w, size;
  codes group;
  for (int i = 0; i < n; ++i) {
    x.push_back(std::sin(1.3 * i));
    w.push_back(std::cos(0.7 * i));
    size.push_back(y[static_cast<std::size_t>(i)] + i % 5);
    group.push_back(i % 4);
  }
  size[0] = 1.0;
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  t.add_column("w", w);
  t.add_column("size", size);
  t.add_factor("g", group, labels{"a", "b", "c", "d"});
  const auto link = [](int input, map kind) {
    le::pointwise_node node;
    node.kind = le::pointwise_node_kind::link;
    node.input[0] = input;
    node.link = laplace::bijector::scalar_bijector{kind};
    return node;
  };
  le::row_model_spec s;
  s.y = y;
  s.n_groups = 4;
  s.group_width = 1;
  s.group = group;
  s.data_column = {size};
  s.distrib_data = {0};
  s.n_predictors = 1;
  s.n_global = 2;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {link(0, map::logit)};
  s.param_value = {1};
  lm::model_description d;
  const lm::response_description response = lm::column_response("y").field("size", "size");
  d.response(response, lm::named_distrib("binomial"));
  d.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g");
  check_same_spec(lowered(d, t).spec, s);

  s.n_predictors = 2;
  s.n_global = 4;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {link(0, map::logit), link(1, map::log)};
  s.param_value = {2, 3};
  d.response(response, lm::named_distrib("betabinom"));
  d.parameter("sigma") = lm::intercept_term() + lm::linear_term("w");
  check_same_spec(lowered(d, t).spec, s);
}

TEST_CASE("lowering: a multinomial law with a number of trials by row") {
  auto t = validate_test::with_column("others", {5, 2, 5, 3, 2, 1});
  t.add_column("trials", numbers{5, 5, 6, 5, 7, 5});
  const auto by_size = [](const char* size) {
    return validate_test::with_law(lm::column_response({"count", "others"}).field("size", size), lm::multinomial_distrib());
  };
  const auto m = lowered(by_size("trials"), t);
  CHECK(m.spec.y == numbers{0, 5, 3, 2, 1, 5, 2, 3, 5, 2, 4, 1});
  CHECK(m.spec.data_column.empty());
  CHECK(m.spec.distrib_data.empty());
  // the law of size 0 cannot see a wrong total: it is refused before the lowering
  CHECK_THROWS_AS(lowered(by_size("size"), t), lm::model_error);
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
  CHECK(m.parameters[1] == lm::lowered_parameter{"mass_at_0", lm::logit_map(), {}, 0, 0, true});
}

TEST_CASE("lowering: the parts of a model that are not sums of linear terms are refused") {
  const std::string end = " is not among the parts of a model whose parameters are sums of terms linear in their coefficients";
  const auto law = [](lm::response_description r, lm::distrib_description l) {
    return validate_test::with_law(std::move(r), std::move(l));
  };
  check_refused(law("y", lm::named_distrib("student_t1").hyper("nu", lm::candidate_values({3.0, 5.0}))),
                code::unsupported_combination, "equation of `nu`: a parameter chosen among candidates" + end);
}
