// lowered_start_values() on models that the search of the engine does not take as they are: sums, formulas inside formulas,
// two parameters with a formula, recursions, a transformed response.
#include <doctest/doctest.h>

#include "start_common.hpp"

using namespace start_test;

namespace {

const lm::term_sum one = lm::intercept_term();

[[maybe_unused]] double at(const numbers& x, const lm::lowered_model& m, const std::string& equation, const std::string& label = "intercept") {
  return x.at(static_cast<std::size_t>(coordinate(m, equation, label)));
}

}  // namespace

TEST_CASE("starts: models without a formula") {
  const auto data = curve_table();
  auto d = gaussian(one + lm::linear_term("t"));
  auto low = lowered(d, data);
  le::row_model m = build(low);
  CHECK(starts_of(d, data) == le::row_model_start_values<le::law_table>(m));

#ifdef LAPLACE_TEST_HAS_FORMULA
  // the sum of a constant and of a smooth is a formula of the engine: the constant has the start of the law
  const auto sum = gaussian(one + lm::smooth_of_term(lm::linear_term("t"), {.dimension = 5, .range = lm::value_range{0, 10}}));
  const auto starts = starts_of(sum, data);
  low = lowered(sum, data);
  REQUIRE(starts.size() == 1);
  double mean = 0.0;
  for (const double y : low.spec.y) mean += y / 60.0;
  CHECK(at(starts[0], low, "mu") == doctest::Approx(mean).epsilon(1e-14));
  CHECK(at(starts[0], low, "mu", "basis[1]") == 0.0);
  // and it stays there when the formula of another parameter reads the mean
  lm::model_description reader = sum;
  reader.parameter("sigma").link(lm::log_map()) =
      lm::formula_term("a + b * w + 0 * m", {{"a", one}, {"b", one}, {"m", reader.parameter("mu").value()}});
  const auto read = lowered(reader, data);
  const numbers x = starts_of(reader, data).at(0);
  CHECK(at(x, read, "mu") == at(starts[0], low, "mu"));
  CHECK(at(x, read, "mu", "basis[1]") == 0.0);
  CHECK(at(x, read, "sigma.b") != 0.0);
#endif
}

#ifdef LAPLACE_TEST_HAS_FORMULA

namespace {

// predictors with a constant each and, in the first, the column w; a formula of the first ones feeds the mean
le::row_model_spec formula_spec(const lm::data_table& data, const std::string& text, int parameters, const numbers& extra = {}) {
  le::row_model_spec s;
  s.y = column(data, "y");
  s.n_predictors = parameters + 1;
  s.n_global = parameters + 2;
  const numbers ones(s.y.size(), 1.0);
  s.design = {le::design_column(0, ones, 0), le::design_column(0, column(data, "w"), 1)};
  std::vector<std::pair<std::string, int>> read;
  for (int r = 1; r <= parameters; ++r) s.design.push_back(le::design_column(r, ones, r + 1));
  for (int r = 0; r < parameters; ++r) read.emplace_back("v" + std::to_string(r), r);
  s.data_column = {column(data, "t")};
  std::vector<std::pair<std::string, int>> of_data{{"d0", 0}};
  if (!extra.empty()) s.data_column.push_back(extra), of_data.emplace_back("d1", 1);
  const int curve = le::add_formula_node(s, text, read, of_data);
  s.nodes.push_back(engine_test::link_node(parameters));
  s.param_value = {curve, curve + 1};
  return s;
}

// the largest distance between the mean at x and y
double largest_error(lm::lowered_model low, const numbers& x) {
  const le::row_model m = build(low);
  const auto v = le::row_model_unit_law_values<le::law_table>(m, x);
  double worst = 0.0;
  for (int i = 0; i < v.n_units; ++i) worst = std::max(worst, std::abs(v.parameters[2 * static_cast<std::size_t>(i)] - low.spec.y[static_cast<std::size_t>(i)]));
  return worst;
}

}  // namespace

TEST_CASE("starts: a curve beside other terms") {
  const auto data = curve_table();
  const auto d = gaussian(one + lm::linear_term("w") + lm::curve_term("logistic3", "t"));
  const auto low = lowered(d, data);
  const auto starts = starts_of(d, data);
  // the whole mean is one formula, in which the constant is a parameter
  const auto s = formula_spec(data, "v0 + (v1 * plogis((d0 - v2) / exp(v3)))", 4);
  const auto expected = engine_starts(s, s.param_value[0]);
  REQUIRE(starts.size() == expected.size());
  for (std::size_t k = 0; k < starts.size(); ++k) check_equal(starts[k], expected[k].x, 0, 5);
  CHECK(largest_error(low, starts[0]) < 0.5);  // y goes from 1 to 6

  // effects with a law are zero at the start, and the search is that of the curve
  const auto effects = gaussian(lm::random_term("g") + lm::curve_term("logistic3", "t"));
  const auto with_effects = lowered(effects, data);
  check_equal(starts_of(effects, data).at(0), starts_of(gaussian(lm::curve_term("logistic3", "t")), data).at(0), 0,
              coordinate(with_effects, "mu.s") + 1);
}

TEST_CASE("starts: a formula inside another, and through a link") {
  const auto data = curve_table();
  const auto inner = lm::formula_term("p + q * t", {{"p", one + lm::linear_term("w")}, {"q", one}});
  const auto d = gaussian(lm::formula_term("scale * exp(rate) + 1.5e0", {{"scale", inner, lm::log_map()}, {"rate", one}}));
  const auto starts = starts_of(d, data);
  const auto s = formula_spec(data, "exp((v0 + v1 * d0)) * exp(v2) + 1.5e0", 3);
  const auto expected = engine_starts(s, s.param_value[0]);
  REQUIRE(starts.size() == expected.size());
  check_equal(starts[0], expected[0].x, 0, 4);
}

TEST_CASE("starts: formulas for two parameters") {
  const auto data = curve_table();
  const auto one_curve = lm::curve_term("logistic4", "t");
  const auto spread = lm::formula_term("a + b * w", {{"a", one}, {"b", one}});
  lm::model_description d = gaussian(one_curve);
  d.parameter("sigma").link(lm::log_map()) = spread;
  const auto low = lowered(d, data);
  const auto both = starts_of(d, data);

  const auto alone = gaussian(one_curve);
  check_equal(both.at(0), starts_of(alone, data).at(0), 0, 4);
  lm::model_description other = gaussian(one);
  other.parameter("sigma").link(lm::log_map()) = spread;
  const auto second = starts_of(other, data);
  lm::model_description by_default = gaussian(one);  // the default link of sigma is the logarithm too
  by_default.parameter("sigma") = spread;
  CHECK(starts_of(by_default, data) == second);
  CHECK(at(both[0], low, "sigma.a") == second.at(0).at(1));
  CHECK(at(both[0], low, "sigma.b") == second.at(0).at(2));
  CHECK(at(both[0], low, "sigma.b") != 0.0);

  // a formula that reads the mean finds there the values of the curve at its start
  lm::model_description power = gaussian(one_curve);
  power.parameter("sigma").link(lm::log_map()) = lm::formula_term("a + b * m", {{"a", one}, {"b", one}, {"m", power.parameter("mu").value()}});
  const auto read = lowered(power, data);
  const auto x = starts_of(power, data);
  check_equal(x.at(0), both[0], 0, 4);
  numbers mean(60);
  const numbers t = column(data, "t");
  const auto natural = [&](int j) { return x[0][static_cast<std::size_t>(j)]; };  // L, A, xm, log s
  for (std::size_t i = 0; i < mean.size(); ++i) {
    const double p = 1.0 / (1.0 + std::exp(-(t[i] - natural(2)) / std::exp(natural(3))));
    mean[i] = natural(0) * (1.0 - p) + natural(1) * p;
  }
  lm::data_table with_mean = data;
  with_mean.add_column("m", mean);
  lm::model_description column_of_mean = gaussian(one);
  column_of_mean.parameter("sigma").link(lm::log_map()) = lm::formula_term("a + b * m", {{"a", one}, {"b", one}});
  const auto expected = starts_of(column_of_mean, with_mean);
  CHECK(at(x[0], read, "sigma.a") == doctest::Approx(expected.at(0).at(1)).epsilon(1e-9));
  CHECK(at(x[0], read, "sigma.b") == doctest::Approx(expected.at(0).at(2)).epsilon(1e-9));
}

TEST_CASE("starts: a curve beside a state driven by scores") {
  const auto data = curve_table();
  const auto curve = lm::curve_term("michaelis_menten", "t");
  const auto d = gaussian(curve + lm::score_driven_term({.order = "t"}));
  const auto low = lowered(d, data);
  const auto starts = starts_of(d, data);
  REQUIRE(starts.size() == 4);
  const auto alone = starts_of(gaussian(curve), data);
  for (const numbers& x : starts) check_equal(x, alone.at(0), coordinate(low, "mu.A"), coordinate(low, "mu.K") + 1);
  CHECK(at(starts[0], low, "mu.kappa[1]") == 0.05);
  CHECK(at(starts[3], low, "mu.kappa[1]") == 0.2);
}

TEST_CASE("starts: a transformed response") {
  const auto data = curve_table();
  lm::model_description d = validate_test::with_law(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::curve_term("logistic4", "t");
  const auto low = lowered(d, data);
  const auto starts = starts_of(d, data);
  lm::data_table shifted = data;
  numbers y = column(data, "y");
  for (double& v : y) v -= 1.0;
  shifted.add_column("less", y);
  lm::model_description plain = validate_test::with_law("less", lm::named_distrib("gaussian1"));
  plain.parameter("mu") = lm::curve_term("logistic4", "t");
  check_equal(starts.at(0), starts_of(plain, shifted).at(0), 0, 5);
  CHECK(at(starts[0], low, "exponent") == 1.0);
}

TEST_CASE("starts: the interval of a smooth of a value") {
  const auto data = curve_table();
  const auto model = [&](std::optional<lm::value_range> range, lm::smooth_basis basis = lm::smooth_basis::bspline) {
    lm::model_description d;
    const auto eta = d.value("eta", lm::curve_term("logistic4", "t"));
    d.response("y", lm::named_distrib("gaussian1"));
    d.parameter("mu") = eta;
    d.parameter("sigma").link(lm::log_map()) = one + lm::smooth_of_term(eta, {.basis = basis, .dimension = 5, .range = range});
    return d;
  };
  const auto rows = lm::validate(model({}), data);
  for (const auto basis : {lm::smooth_basis::bspline, lm::smooth_basis::legendre}) {
    const auto low = lm::lower_model_with_ranges(model({}, basis), data, rows, build);
    // the values of the curve at its start, from its formula
    const numbers x = starts_of(gaussian(lm::curve_term("logistic4", "t")), data).at(0);
    double lower = 1e300, upper = -1e300;
    for (const double t : column(data, "t")) {
      const double p = 1.0 / (1.0 + std::exp(-(t - x[2]) / std::exp(x[3])));
      const double v = x[0] * (1.0 - p) + x[1] * p;
      lower = std::min(lower, v), upper = std::max(upper, v);
    }
    const auto& margin = low.smooths.at(0).margins.at(0);
    CHECK(margin.lower == doctest::Approx(lower - 0.25 * (upper - lower)).epsilon(1e-12));
    CHECK(margin.upper == doctest::Approx(upper + 0.25 * (upper - lower)).epsilon(1e-12));
    // the same model as with that interval in the description
    const auto written = lm::lower_plain_model(model(lm::value_range{margin.lower, margin.upper}, basis), data, rows);
    check_same_spec(low.spec, written.spec);
    CHECK(low.smooths == written.smooths);
    REQUIRE(low.decisions.size() == written.decisions.size() + 1);
    CHECK(low.decisions.back().text.starts_with("The option `range` is not given: at the starting values the argument goes from "));
    // new rows take the interval of the fit
    const auto again = lm::lower_new_rows(model({}, basis), low, data, rows);
    check_same_spec(again.spec, [&] { auto s = low.spec; s.y.assign(60, s.y[0]); return s; }());
  }
  {  // one end is given: the other is that of the model without a range
    const auto free = lm::lower_model_with_ranges(model({}), data, rows, build).smooths.at(0).margins.at(0);
    const auto from = lm::lower_model_with_ranges(model(lm::value_range{.from = free.lower - 1.0}), data, rows, build);
    CHECK(from.smooths.at(0).margins.at(0).lower == free.lower - 1.0);
    CHECK(from.smooths.at(0).margins.at(0).upper == doctest::Approx(free.upper).epsilon(1e-12));
    CHECK(from.decisions.back().text.starts_with("The option `range` gives no upper end: at the starting values the argument goes from "));
    CHECK(from.decisions.back().text.ends_with(", and a quarter of this length is added at that end."));
    const auto to = lm::lower_model_with_ranges(model(lm::value_range{.to = free.upper + 1.0}), data, rows, build);
    CHECK(to.smooths.at(0).margins.at(0).lower == doctest::Approx(free.lower).epsilon(1e-12));
    CHECK(to.smooths.at(0).margins.at(0).upper == free.upper + 1.0);
    CHECK(to.decisions.back().text.starts_with("The option `range` gives no lower end: "));
    try {
      lm::lower_model_with_ranges(model(lm::value_range{.to = free.lower - 1.0}), data, rows, build);
      FAIL_CHECK("no error");
    } catch (const lm::model_error& e) {
      CHECK(static_cast<int>(e.code()) == static_cast<int>(code::missing_statement));
      CHECK(std::string(e.what()).ends_with(", all on the other side of the end that `range` gives. Give `range`"));
    }
  }
  // nothing to look for: the builder is not called
  const auto given = model(lm::value_range{0.0, 8.0});
  check_same_spec(lm::lower_model_with_ranges(given, data, rows, nullptr).spec, lm::lower_plain_model(given, data, rows).spec);

  const auto refused = [&](const lm::model_description& d, const std::string& text) {
    try {
      lm::lower_model_with_ranges(d, data, rows, build);
      FAIL("no error");
    } catch (const lm::model_error& e) {
      CHECK(static_cast<int>(e.code()) == static_cast<int>(code::missing_statement));
      CHECK(std::string(e.what()) == text);
    }
  };
  lm::model_description flat;
  const auto eta = flat.value("eta", one + lm::linear_term("t"));
  flat.response("y", lm::named_distrib("gaussian1"));
  flat.parameter("mu") = eta;
  flat.parameter("sigma").link(lm::log_map()) = one + lm::smooth_of_term(eta).named("s");
  refused(flat, "equation of `sigma`, term `s`: the basis needs the interval of its argument, and at the starting values it is the "
                "same in every row. Give `range`");
}

#endif
