// Round-trip tests of description_from_text() and fit_options_from_text() (laplace/model/description.hpp).
#include <doctest/doctest.h>

#include "description_models.hpp"
#include "../../src/model/description_names.hpp"

#include <bit>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#ifndef LAPLACE_TEST_MODEL_DIR
#error "LAPLACE_TEST_MODEL_DIR must point to tests/data/model"
#endif

using namespace model_description_test;

namespace {

std::string read_file_text(const std::string& path) {
  std::ifstream file(path);
  REQUIRE(file.is_open());
  std::ostringstream ss;
  ss << file.rdbuf();
  return ss.str();
}

void check_round_trip(const lm::model_description& m) {
  CHECK(lm::description_from_text(lm::description_text(m)) == m);
}

void check_round_trip(const lm::fit_options& o) { CHECK(lm::fit_options_from_text(lm::fit_options_text(o)) == o); }

std::uint64_t double_bits(double v) { return std::bit_cast<std::uint64_t>(v); }

}  // namespace

TEST_CASE("description reader: round trip of all reference models and frozen files") {
  for (const auto& [name, make] : all_models()) {
    CAPTURE(name);
    const lm::model_description m = make();
    CHECK(lm::description_from_text(lm::description_text(m)) == m);
    const std::string frozen = read_file_text(std::string(LAPLACE_TEST_MODEL_DIR) + "/" + name + ".json");
    CHECK(lm::description_from_text(frozen) == m);
  }
}

TEST_CASE("description reader: round trip of every kind of term") {
  // intercept with all common term options
  check_round_trip(with_equation(lm::intercept_term()
                                     .named("b0")
                                     .role(lm::on_criterion)
                                     .role("1", lm::integrated)
                                     .hold(std::vector<double>{1.5})
                                     .hold("1", 2.0)));

  // linear, offset
  check_round_trip(with_equation(lm::linear_term({"x1", "x2"}, {.coding = lm::factor_coding::sum}) +
                                 lm::offset_term("log_n")));

  // smooth with every option
  check_round_trip(with_equation(lm::smooth_term(
      "x", {.basis = lm::smooth_basis::cyclic,
            .dimension = 12,
            .degree = 3,
            .penalty = lm::harmonic_penalty(24.0, 2),
            .period = 24.0,
            .origin = 1.0,
            .by = "group",
            .hyper = {{"sigma", lm::hold_value(0.5).shared("s")}}})));

  // tensor_smooth with margins, by, hyper
  check_round_trip(with_equation(lm::tensor_smooth_term(
      {"x", "z"}, {.margins = {{.basis = lm::smooth_basis::bspline,
                                .dimension = 8,
                                .degree = 3,
                                .penalty = lm::derivative_penalty(2)},
                               {.basis = lm::smooth_basis::fourier,
                                .dimension = 6,
                                .penalty = lm::oscillator_penalty(12.0, 1),
                                .period = 12.0,
                                .origin = 0.0}},
                   .by = "g",
                   .hyper = {{"sigma", lm::candidate_values({0.1, 1.0})}}})));

  // the penalty of differences, an interval for the basis, one smoothing parameter for the levels or for the margins
  check_round_trip(with_equation(lm::smooth_term("x", {.penalty = lm::difference_penalty(2),
                                                       .range = lm::value_range{-1.5, 2.25},
                                                       .by = "g",
                                                       .common_to_levels = true})));
  check_round_trip(with_equation(lm::tensor_smooth_term({"x", "z"}, {.margins = {{.range = lm::value_range{0.0, 1.0}}, {}},
                                                                     .common_to_margins = true,
                                                                     .by = "g",
                                                                     .common_to_levels = true})));

  // random with structure, law, hyper
  check_round_trip(with_equation(lm::random_term("id", {"1", "t"},
                                                 {.structure = lm::factor_structure(2),
                                                  .law = lm::mvstudent_distrib(lm::diagonal_structure()),
                                                  .hyper = {{"sigma", lm::estimate_value()}}})));

  // penalized with groups, weights, difference_order, joined
  check_round_trip(with_equation(
      lm::penalized_term(
          {"x1", "x2", "x3"},
          lm::elastic_net_law(
              {.lambda = lm::candidate_values(lm::grid_from_data(20, 0.25)), .alpha = lm::hold_value(0.5)}),
          {.groups = {1, 1, 2}, .weights = {1.0, 2.0, 0.5}, .difference_order = 1})
          .joined("joint")));

  // formula and curve with parameters (link, start, terms)
  check_round_trip(with_equation(lm::formula_term(
      "a + b * x", {{"a", lm::intercept_term(), lm::identity_map(), 1.0},
                    {"b", lm::linear_term("z"), lm::log_map(), 0.5}})));
  check_round_trip(with_equation(lm::curve_term(
      "compartment1", {"dose", "time"}, {{"ka", lm::intercept_term(), lm::log_map(), 0.2}})));

  // value, parameter_value (with and without component), block_coordinate (copy, at, multipliers, subtracted),
  // recursion_level
  {
    lm::model_description m;
    auto v = m.value("eta", lm::intercept_term() + lm::linear_term("x"));
    auto u = m.coefficients("beta", {.size = 2, .copies = 3});
    auto r = m.score_driven("rec", {.order = "t"});
    r.level("mu");
    m.parameter("mu") = v + m.parameter("sigma").value() + m.parameter("sigma").component(2).value() +
                        u.copy(2)[1].at("idx") * lm::column("w1") * lm::column("w2") - u.copy(3)[2] + r["mu"];
    check_round_trip(m);
  }

  // smooth_of with every option
  check_round_trip(with_equation(lm::smooth_of_term(
      lm::intercept_term() + lm::linear_term("x"), {.basis = lm::smooth_basis::legendre,
                                                    .dimension = 7,
                                                    .degree = 2,
                                                    .penalty = lm::derivative_penalty(2),
                                                    .range = lm::value_range{-2.0, 3.0},
                                                    .by = "z",
                                                    .hyper = {{"sigma", lm::shared("sh")}}})));

  // coefficients that are one number
  check_round_trip(with_equation(lm::intercept_term().share("intercept", "a") +
                                 lm::linear_term({"x", "z"}).share("x", "b").share("z", "b").hold("x", 0.5)));

  // score_driven term with every option
  check_round_trip(with_equation(lm::score_driven_term({.order = "day",
                                                        .series = "id",
                                                        .score_lags = 2,
                                                        .state_lags = 1,
                                                        .scaling = 0.5,
                                                        .start = lm::free_start(lm::intercept_term())})
                                     .coefficient("kappa[1]", lm::intercept_term() + lm::linear_term("z"))));

  // break_point with slope_and_jump, all and numbered positions/changes/jumps
  check_round_trip(with_equation(lm::break_point_term("t", {.kind = lm::slope_and_jump_change, .count = 2})
                                     .position(lm::intercept_term())
                                     .position(1, lm::linear_term("z"))
                                     .change(lm::intercept_term())
                                     .change(2, lm::linear_term("w"))
                                     .jump(lm::intercept_term())
                                     .jump(1, lm::offset_term("o"))));
}

TEST_CASE("description reader: round trip of laws, structures and properties") {
  // truncation (above/below and from/to)
  check_round_trip(with_law(lm::named_distrib("poisson").truncated({.above = 0.0, .below = 10.0})));
  check_round_trip(with_law(lm::named_distrib("gaussian1").truncated({.from = -1.5, .to = 2.5})));

  // atoms
  check_round_trip(with_law(lm::named_distrib("negbin2").inflated_at(0.0).adjusted_at(1.0)));

  // components of each kind
  check_round_trip(with_law(lm::named_distrib("gaussian1").mixture(3)));
  check_round_trip(with_law(lm::named_distrib("poisson").latent_classes(2, {.by = "group"})));
  check_round_trip(with_law(lm::named_distrib("gamma1").hidden_states(
      3, {.order = "t", .series = "s", .initial = lm::free_initial()})));

  // couplings
  check_round_trip(with_law(lm::copula_distrib(
      {lm::named_distrib("gaussian1"), lm::named_distrib("gamma1")}, lm::student_coupling(lm::ar1_correlation()))));
  check_round_trip(with_law(lm::copula_distrib(
      {lm::named_distrib("gaussian1"), lm::named_distrib("weibull")},
      lm::gaussian_coupling(lm::toeplitz_correlation()))));

  // transformed laws
  check_round_trip(with_law(lm::named_distrib("gaussian1").transformed(lm::affine_map(1.0, 2.0))));
  check_round_trip(with_law(lm::named_distrib("gamma1").transformed(lm::box_cox_map(0.5))));

  // scaled, graph, known_precision, quadratic
  check_round_trip(with_law(lm::mvgaussian_distrib(lm::scaled_structure(lm::compound_symmetry_correlation()))));
  check_round_trip(with_law(lm::mvgaussian_distrib(lm::graph_correlation({{1, 2}, {2, 3}}))));
  check_round_trip(with_law(lm::mvgaussian_distrib(lm::known_precision("Q"))));
  check_round_trip(with_law(lm::quadratic_law("K")));

  // laws of shares with a reference
  check_round_trip(with_law(lm::multinomial_distrib({.reference = "b"})));
  check_round_trip(with_law(lm::dirichlet_distrib({.reference = "c"})));

  // a law without a response description
  lm::model_description distrib_only;
  distrib_only.content().distrib = lm::named_distrib("gaussian1");
  check_round_trip(distrib_only);
}

TEST_CASE("description reader: round trip of responses, parameters, blocks and recursions") {
  // every kind of response
  {
    lm::model_description m;
    m.response(lm::column_response({"y1", "y2"}).entry("e").exit("x").field("size", "n"),
               lm::named_distrib("binomial"));
    check_round_trip(m);
  }
  {
    lm::model_description m;
    m.response(lm::interval_response("lo", "hi"), lm::named_distrib("weibull"));
    check_round_trip(m);
  }
  {
    lm::model_description m;
    m.response(lm::right_censored_response("t", "ev"), lm::named_distrib("weibull"));
    check_round_trip(m);
  }
  {
    lm::model_description m;
    m.response(lm::left_censored_response("t", "ev"), lm::named_distrib("weibull"));
    check_round_trip(m);
  }
  {
    lm::model_description m;
    m.response(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
    check_round_trip(m);
  }
  {
    // non-standard column count for box_cox writes "columns"
    lm::model_description m;
    m.response(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
    m.content().response->columns.push_back("y2");
    check_round_trip(m);
  }

  // parameter per component and with single components; component weights; transitions; row weights; named value
  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1").hidden_states(2, {.order = "t"}));
    m.parameter("mu").per_component().link(lm::identity_map()) = lm::intercept_term() + lm::linear_term("x");
    m.parameter("mu").component(1).link(lm::log_map()) = lm::intercept_term();
    m.parameter("mu").component(2) = lm::term_sum{};
    m.component_weight() = lm::intercept_term();
    m.component_weight(2) = lm::linear_term("z");
    m.transition(1, 2) = lm::intercept_term() + lm::linear_term("w");
    m.transition(2, 1) = lm::intercept_term();
    m.weights("wt");
    m.value("v", lm::linear_term("x"));
    check_round_trip(m);
  }

  // block with every option: coordinates, law, coupling, across_levels, hyper setting and equation, role, copies
  {
    lm::model_description m;
    auto u = m.effects("hospital", {.by = "hosp"});
    u.coordinate("a");
    u.coordinate("b", lm::named_distrib("gamma1").hold("mu", 1.0));
    u.law(lm::mvgaussian_distrib(lm::unstructured_structure()));
    u.joined_by(lm::gaussian_coupling(lm::ar1_correlation()));
    u.across_levels(lm::random_walk_structure(2), {.order = "year"});
    u.hyper("sigma") = lm::hold_value(0.5);
    u.hyper("correlation") = lm::intercept_term() + lm::linear_term("size");
    u.role(lm::on_criterion);
    auto c = m.coefficients("coef", {.size = 3, .copies = 4});
    m.parameter("mu") = u["a"] + c.copy(2)[1];
    check_round_trip(m);
  }

  // block without a penalty, with coefficients held by label
  {
    lm::model_description m;
    auto c = m.coefficients("coef", {.size = 3, .copies = 2});
    c.law(lm::flat_law());
    c.hold("copy[1], 2", -0.25).hold("copy[2], 3", 1.5);
    m.parameter("mu") = c.copy(1)[1];
    check_round_trip(m);
  }

  // recursion with two levels
  {
    lm::model_description m;
    auto g = m.score_driven("dyn", {.order = "t", .series = "id", .scaling = 0.5});
    g.start(lm::given_start("y0"));
    g.level("mu")
        .score_of("mu", {1, 2})
        .level_of("sigma", {1})
        .inside(lm::linear_term("x"))
        .coefficient("kappa[1]", lm::intercept_term())
        .start(lm::free_start(lm::intercept_term()));
    g.level("sigma").score_of("sigma", {}).level_of("sigma", {});
    m.parameter("mu") = g["mu"];
    m.parameter("sigma") = g["sigma"];
    check_round_trip(m);
  }
}

TEST_CASE("description reader: every enumerator of every enumeration") {
  using lm::detail_description_names::names_of;

  for (const auto& entry : names_of(lm::hyper_state{})) {
    lm::hyper_setting s;
    s.state = entry.first;
    check_round_trip(with_law(lm::named_distrib("gaussian1").hyper("sigma", s)));
  }
  for (const auto& entry : names_of(lm::atom_kind{})) {
    lm::distrib_description d = lm::named_distrib("poisson");
    d.atoms.push_back({entry.first, 0.0});
    check_round_trip(with_law(d));
  }
  for (const auto& entry : names_of(lm::component_kind{})) {
    lm::distrib_description d = lm::named_distrib("gaussian1");
    d.components = lm::component_description{.kind = entry.first, .count = 2};
    check_round_trip(with_law(d));
  }
  for (const auto& entry : names_of(lm::chain_initial_law{})) {
    check_round_trip(with_law(
        lm::named_distrib("gaussian1").hidden_states(2, {.order = "t", .initial = entry.first})));
  }
  for (const auto& entry : names_of(lm::coordinate_role{})) {
    check_round_trip(with_equation(lm::intercept_term().role(entry.first)));
  }
  for (const auto& entry : names_of(lm::factor_coding{})) {
    check_round_trip(with_equation(lm::linear_term("f", {.coding = entry.first})));
  }
  for (const auto& entry : names_of(lm::smooth_basis{})) {
    check_round_trip(with_equation(lm::smooth_term("x", {.basis = entry.first})));
  }
  for (const auto& entry : names_of(lm::smooth_penalty_kind{})) {
    lm::smooth_penalty p;
    p.kind = entry.first;
    check_round_trip(with_equation(lm::smooth_term("x", {.penalty = p})));
  }
  for (const auto& entry : names_of(lm::recursion_start_kind{})) {
    lm::recursion_start s;
    s.kind = entry.first;
    check_round_trip(with_equation(lm::score_driven_term({.order = "t", .start = s})));
  }
  for (const auto& entry : names_of(lm::break_point_change{})) {
    check_round_trip(with_equation(lm::break_point_term("t", {.kind = entry.first, .count = 1})));
  }
  for (const auto& entry : names_of(lm::response_kind{})) {
    lm::model_description m;
    lm::response_description r("y");
    r.kind = entry.first;
    if (r.kind == lm::response_kind::joint) r = lm::joint_response({"x", lm::right_censored_response("y", "event")});
    m.response(r, lm::named_distrib("gaussian1"));
    check_round_trip(m);
  }
  for (const auto& entry : names_of(lm::fit_method{})) {
    lm::fit_options o;
    o.method = entry.first;
    check_round_trip(o);
  }
  for (const auto& entry : names_of(lm::information_kind{})) {
    lm::fit_options o;
    o.determinant_information = entry.first;
    check_round_trip(o);
  }
  for (const auto& entry : names_of(lm::curvature_kind{})) {
    lm::fit_options o;
    o.inner_curvature = entry.first;
    check_round_trip(o);
  }
  for (const auto& entry : names_of(lm::kink_correction_kind{})) {
    lm::fit_options o;
    o.kink_correction = entry.first;
    check_round_trip(o);
  }
  for (const auto& entry : names_of(lm::kink_integral_kind{})) {
    lm::fit_options o;
    o.kink_integral = entry.first;
    check_round_trip(o);
  }
  for (const auto& entry : names_of(lm::missing_rule{})) {
    lm::fit_options o;
    o.missing = entry.first;
    check_round_trip(o);
  }
  for (const auto& entry : names_of(lm::device_kind{})) {
    lm::fit_options o;
    o.device = entry.first;
    check_round_trip(o);
  }
  for (const auto& entry : names_of(lm::selection_kind{})) {
    lm::fit_options o;
    o.selection = lm::selection_rule{.kind = entry.first};
    check_round_trip(o);
  }
}

TEST_CASE("description reader: fit options round trip and empty text") {
  CHECK(lm::fit_options_from_text("") == lm::fit_options{});
  check_round_trip(lm::fit_options{});

  lm::fit_options o;
  o.method = lm::fit_method::marginal_laplace;
  o.determinant_information = lm::information_kind::observed;
  o.inner_curvature = lm::curvature_kind::observed_else_expected;
  o.kink_correction = lm::kink_correction_kind::cubic;
  o.kink_integral = lm::kink_integral_kind::orthant_sum;
  o.kink_orthant_limit = 3;
  o.inner_tolerance = 1e-6;
  o.outer_tolerance = 0.5;
  o.iteration_budget = 200;
  o.starts = {{"mu", "smooth(times)", "3", 1.5}};
  o.restarts = 4;
  o.least_distinct_values_per_segment = 12;
  o.selection = lm::cross_validation({.folds = 5});
  o.missing = lm::missing_rule::drop_rows;
  o.memory_limit = 8000000000ull;
  o.seed = 18446744073709551615ull;
  o.threads = 16;
  o.device = lm::device_kind::cpu;
  check_round_trip(o);

  lm::fit_options p;
  p.method = lm::fit_method::penalized_likelihood;
  p.determinant_information = lm::information_kind::expected;
  p.inner_curvature = lm::curvature_kind::observed;
  p.kink_correction = lm::kink_correction_kind::none;
  p.kink_integral = lm::kink_integral_kind::expectation_propagation;
  p.selection = lm::information_criterion("aic");
  p.missing = lm::missing_rule::refuse;
  p.device = lm::device_kind::gpu;
  check_round_trip(p);

  for (const lm::selection_rule& r :
       {lm::cross_validation({.folds = 5, .by = "hospital", .one_standard_error = true}),
        lm::information_criterion("conditional_bic"), lm::information_criterion("conditional_bic", 12.5),
        lm::marginal_criterion_rule()}) {
    lm::fit_options one;
    one.selection = r;
    check_round_trip(one);
  }
}

TEST_CASE("description reader: numbers keep their bits and whole floats read as integers") {
  const double inf = std::numeric_limits<double>::infinity();
  for (const double v : {0.1 + 0.2, 5e-324, 1.7976931348623157e308, -1e-300, inf, -inf}) {
    CAPTURE(v);
    const lm::model_description held = with_law(lm::named_distrib("gaussian1").hold("mu", v));
    const lm::model_description read_held = lm::description_from_text(lm::description_text(held));
    const double back = read_held.content().distrib->parameters.at("mu").values.at(0);
    CHECK(double_bits(back) == double_bits(v));
  }

  // infinities in a truncation
  {
    const lm::model_description m = with_law(lm::named_distrib("gaussian1").truncated({.above = -inf, .below = inf}));
    const lm::model_description back = lm::description_from_text(lm::description_text(m));
    CHECK(double_bits(*back.content().distrib->truncation->above) == double_bits(-inf));
    CHECK(double_bits(*back.content().distrib->truncation->below) == double_bits(inf));
  }

  // 2^53 + 1 as a double value reads as 9007199254740992
  {
    const lm::model_description m = lm::description_from_text(
        R"json({"format": 1, "response": {"distrib": {"name": "gaussian1", "parameters": {"mu": {"state": "hold", "value": 9007199254740993}}}}})json");
    const double back = m.content().distrib->parameters.at("mu").values.at(0);
    CHECK(double_bits(back) == double_bits(9007199254740992.0));
  }

  // seed 18446744073709551615 is kept
  {
    lm::fit_options o;
    o.seed = 18446744073709551615ull;
    const lm::fit_options back = lm::fit_options_from_text(lm::fit_options_text(o));
    REQUIRE(back.seed.has_value());
    CHECK(*back.seed == 18446744073709551615ull);
  }

  // whole floating-point numbers read as integers
  for (const char* number : {"20.0", "2e1"}) {
    CAPTURE(std::string(number));
    const std::string text = std::string(R"json({"format": 1, "parameters": {"mu": {"terms": [{"kind": "smooth", "column": "x", "dimension": )json") +
                             number + R"json(}]}}})json";
    const lm::model_description m = lm::description_from_text(text);
    const auto& smooth = std::get<lm::smooth_content>(m.content().parameters.at("mu").equation.terms->terms.at(0).content);
    REQUIRE(smooth.options.dimension.has_value());
    CHECK(*smooth.options.dimension == 20);
  }
}

TEST_CASE("description reader: the options of a fit with break-points") {
  using namespace laplace::engine;
  const auto same = [](const lm::break_point_fit_settings& b) {
    lm::fit_options o;
    o.break_points = b;
    const std::string text = lm::fit_options_text(o);
    CAPTURE(text);
    const lm::fit_options back = lm::fit_options_from_text(text);
    REQUIRE(back.break_points.has_value());
    CHECK(*back.break_points == b);
  };
  same({});
  same({.points = 512, .max_points = 2048, .tolerance = 0.25, .places = 3, .intervals = false, .refine_standard_errors = false});
  for (const interval_statistic& s :
       {interval_statistic(wald_statistic{}), interval_statistic(score_statistic{}), interval_statistic(gradient_statistic{}),
        interval_statistic(wald_statistic{covariance_kind::conditional, wald_reference::chi_squared}),
        interval_statistic(wald_statistic{covariance_kind::with_criterion_uncertainty, wald_reference::satterthwaite})})
    same({.interval = {s, 0.9, 12}});
  for (const char* wrong : {R"json({"format": 1, "break_points": {"interval": {"statistic": "exact"}}})json",
                            R"json({"format": 1, "break_points": {"interval": {"statistic": "lrt", "reference": "chi_squared"}}})json",
                            R"json({"format": 1, "break_points": {"point": 3}})json"}) {
    CAPTURE(std::string(wrong));
    CHECK_THROWS_AS(lm::fit_options_from_text(wrong), lm::model_error);
  }
}
