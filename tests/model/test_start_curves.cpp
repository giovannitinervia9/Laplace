// lowered_start_values() on one formula or curve, against the search of the engine on the same data.
#include <doctest/doctest.h>

#ifdef LAPLACE_TEST_HAS_FORMULA

#include "start_common.hpp"

using namespace start_test;
namespace nl = nonlinear_start_test;

namespace {

const lm::term_sum one = lm::intercept_term();

// a value goes to the coefficients of its equation by least squares
doctest::Approx placed(double v) { return doctest::Approx(v).epsilon(1e-14); }

// the specification of a curve whose parameters are constants, with a constant scale after them
le::row_model_spec curve_spec(const lm::data_table& data, const char* formula, const std::vector<std::string>& names,
                              const std::vector<int>& log_links, const std::vector<std::string>& columns) {
  le::row_model_spec s;
  const int J = static_cast<int>(names.size());
  s.n_predictors = s.n_global = J + 1;
  s.y = column(data, "y");
  for (int r = 0; r <= J; ++r) s.design.push_back(le::design_column(r, numbers(s.y.size(), 1.0), r));
  const auto log_of = [&](int input) {
    s.nodes.push_back(engine_test::link_node(input));
    return J + static_cast<int>(s.nodes.size());
  };
  std::vector<std::pair<std::string, int>> read, of_data;
  for (int j = 0; j < J; ++j) read.emplace_back(names[j], log_links[j] ? log_of(j) : j);
  for (const std::string& c : columns) of_data.emplace_back(c, static_cast<int>(s.data_column.size())), s.data_column.push_back(column(data, c));
  const int curve = le::add_formula_node(s, formula, read, of_data);
  s.param_value = {curve, log_of(J)};
  return s;
}

}  // namespace

TEST_CASE("starts: the named curves") {
  for (const le::nonlinear_model_entry& entry : le::nonlinear_model_table()) {
    CAPTURE(entry.name);
    const nl::nl_case c = nl::make_case(entry.kind, nl::nl_response_law::gaussian_noise);
    lm::data_table data;
    data.add_column("y", c.spec.y);
    lm::column_list columns("t");
    data.add_column("t", c.spec.data_column.at(entry.data.size() - 1));
    if (entry.data.size() == 2) {
      data.add_column("dose", c.spec.data_column.at(0));
      columns = {"dose", "t"};
    }
    const auto starts = starts_of(gaussian(lm::curve_term(entry.name, columns)), data);
    const auto expected = engine_starts(c.spec, c.curve);
    REQUIRE(starts.size() == expected.size());
    const int J = static_cast<int>(entry.parameters.size());
    for (std::size_t k = 0; k < starts.size(); ++k) {
      check_equal(starts[k], expected[k].x, 0, J);
      CHECK(starts[k].at(static_cast<std::size_t>(J)) == doctest::Approx(expected[k].x.at(static_cast<std::size_t>(J))).epsilon(1e-14));
    }
  }
}

TEST_CASE("starts: equations of the parameters, coefficients with a law and held ones") {
  const auto data = curve_table();
  const auto d = gaussian(lm::curve_term("logistic3", "t", {{"A", one + lm::linear_term("w") + lm::random_term("g")},
                                                             {"xm", one + lm::smooth_term("w", {.dimension = 4})}}));
  const auto low = lowered(d, data);
  const auto penalties = lm::lower_penalties(d, data, low);
  const auto starts = lm::lowered_start_values(low, penalties, build);

  // the engine leaves out what its penalties read
  le::row_model_spec s = low.spec;
  const le::row_model m = built(s);
  const auto terms = lm::make_lowered_penalty_terms(penalties, 0);
  const le::penalty_set set(terms, numbers(penalties.coordinates.size(), 1.0), m.n_coordinates());
  const auto expected = le::nonlinear_start_values<gaussian_list>(m, s, low.nonlinear_terms.at(0).value, set);
  REQUIRE(starts.size() == 1);
  check_equal(starts[0], expected.at(0).x, 0, coordinate(low, "sigma"));
  check_equal(starts[0], expected.at(0).x, coordinate(low, "sigma") + 1, m.n_coordinates());

  // a coefficient held at its place in the best fit leaves the others there; an equation that is held is a constant
  lm::model_description h = gaussian(lm::curve_term("logistic3", "t", {{"A", lm::intercept_term().hold(3.0) + lm::linear_term("w")},
                                                                         {"xm", lm::intercept_term().hold(5.0)}}));
  const auto held = lowered(h, data);
  const auto x = lm::lowered_start_values(held, lm::lower_penalties(h, data, held), build);
  CHECK(x.at(0).at(static_cast<std::size_t>(coordinate(held, "mu.A"))) == 3.0);
  CHECK(x.at(0).at(static_cast<std::size_t>(coordinate(held, "mu.xm"))) == 5.0);
  CHECK(x.at(0).at(static_cast<std::size_t>(coordinate(held, "mu.A", "w"))) != 0.0);
  CHECK(x.at(0).at(static_cast<std::size_t>(coordinate(held, "mu.s"))) != 0.0);

  // a held slope in an additive part is a change of the response
  const auto decay = [&](const char* response, const lm::term_sum& a) {
    lm::model_description f;
    f.response(response, lm::named_distrib("gaussian1"));
    f.parameter("mu") = lm::formula_term("a + b * exp(-r * t)", {{"a", a}, {"b", one}, {"r", one, lm::log_map()}});
    return f;
  };
  lm::data_table with_change = data;
  numbers changed = column(data, "y");
  const numbers w = column(data, "w");
  for (std::size_t i = 0; i < w.size(); ++i) changed[i] -= 1.5 * w[i];
  with_change.add_column("changed", std::move(changed));
  const auto slope_held = decay("y", one + lm::linear_term("w").hold(1.5));
  const auto h_low = lowered(slope_held, with_change);
  const auto found = starts_of(slope_held, with_change).at(0), wanted = starts_of(decay("changed", one), with_change).at(0);
  const char* const equations[] = {"mu.a", "mu.b", "mu.r"};
  for (int j = 0; j < 3; ++j)
    CHECK(found.at(static_cast<std::size_t>(coordinate(h_low, equations[j]))) ==
          doctest::Approx(wanted.at(static_cast<std::size_t>(j))).epsilon(1e-9));
  CHECK(found.at(static_cast<std::size_t>(coordinate(h_low, "mu.a", "w"))) == 1.5);
}

TEST_CASE("starts: those of the description") {
  const auto data = curve_table();
  // of a curve, on the natural scale whatever the link
  const nl::nl_case c = nl::make_case(le::nonlinear_model_kind::hill, nl::nl_response_law::gaussian_noise);
  lm::data_table t;
  t.add_column("y", c.spec.y), t.add_column("t", c.spec.data_column.at(0));
  auto starts = starts_of(gaussian(lm::curve_term("hill", "t", {{"K", one, {}, 2.0}})), t);
  check_equal(starts.at(0), engine_starts(c.spec, c.curve, {searched, searched, 2.0, searched}).at(0).x, 0, 4);
  CHECK(starts[0][2] == placed(std::log(2.0)));

  // of a formula
  const char* text = "a + b * exp(-r * t)";
  const auto spec = curve_spec(data, text, {"a", "b", "r"}, {0, 0, 1}, {"t"});
  const auto formula = [&](std::optional<double> r, std::optional<double> b = {}, std::optional<double> a = {}) {
    return gaussian(lm::formula_term(text, {{"a", one, {}, a}, {"b", one, {}, b}, {"r", one, lm::log_map(), r}}));
  };
  check_equal(starts_of(formula({}), data).at(0), engine_starts(spec, spec.param_value[0]).at(0).x, 0, 3);
  check_equal(starts_of(formula(0.3), data).at(0), engine_starts(spec, spec.param_value[0], {searched, searched, 0.3}).at(0).x, 0, 3);
  // all of them: no search
  starts = starts_of(formula(0.3, -4.0, 7.0), data);
  REQUIRE(starts.size() == 1);
  CHECK(starts[0].at(0) == placed(7.0));
  CHECK(starts[0].at(1) == placed(-4.0));
  CHECK(starts[0].at(2) == placed(std::log(0.3)));
}

TEST_CASE("starts: refused by name") {
  const auto data = curve_table();
  const auto formula = [&](lm::nonlinear_parameter a, lm::nonlinear_parameter b = {"b", one}) {
    return gaussian(lm::formula_term("a * exp(b * t)", {std::move(a), std::move(b)}));
  };
  const std::string where = "equation of `mu`, term `formula(a * exp(b * t))`: ";
  check_start_refused(formula({"a", one, lm::log_map(), -1.0}), data, code::invalid_number,
                      where + "the start of `a` is -1, outside the domain of its link");
  check_start_refused(formula({"a", lm::random_term("g"), {}, 1.0}), data, code::contradictory_statement,
                      where + "the start of `a` has no coefficient to go to, because every coefficient of its equation is held or has a law");
  check_start_refused(formula({"a", one + lm::formula_term("c * w", {{"c", one}}), {}, 1.0}), data, code::contradictory_statement,
                      where + "the start of `a` has no coefficient to go to, because its equation is a formula, a curve, a parameter "
                              "of the law or a sum with one of them");
  lm::model_description two = gaussian(one);
  const auto shared = two.value("shared", one);
  two.parameter("mu") = lm::formula_term("a * exp(b * t)", {{"a", shared, {}, 1.0}, {"b", shared, {}, 2.0}});
  check_start_refused(two, data, code::contradictory_statement,
                      where + "the start of `b` differs from that of another parameter with the same equation");
  // components, also when the formula has all its starts
  const auto poisson = [] { return lm::named_distrib("poisson"); };
  for (const lm::distrib_description& law : {poisson().mixture(2), poisson().latent_classes(2, {.by = "g"}),
                                             poisson().hidden_states(2, {.order = "t"})}) {
    lm::model_description d;
    d.response("dose", law);
    d.parameter("mu").component(1).link(lm::log_map()) = lm::formula_term("a * exp(b * t)", {{"a", one, {}, 1.0}, {"b", one, {}, 0.1}});
    d.parameter("mu").component(2) = one;
    check_start_refused(d, data, code::missing_statement,
                        "the data give no starting values for the components of a law. Give the starts of the coefficients in the "
                        "options of the fit");
  }
  // a formula that the law reads only through a smooth
  const lm::smooth_of_term_options options{.dimension = 5, .range = lm::value_range{0.0, 20.0}};
  const auto inside = [&](std::optional<double> a, std::optional<double> b) {
    return gaussian(lm::smooth_of_term(lm::formula_term("a * t^b", {{"a", one, {}, a}, {"b", one, {}, b}}), options));
  };
  check_start_refused(inside(1.0, {}), data, code::missing_statement,
                      "equation of `mu.argument`, term `formula(a * t^b)`: the data give no starting value for `b` (no parameter of the "
                      "law reads it, except inside a smooth of a value). Give the `start` of each of these parameters");
  const auto starts = starts_of(inside(1.0, 2.0), data);
  CHECK(starts.at(0).at(0) == placed(1.0));
  CHECK(starts.at(0).at(1) == placed(2.0));
}

#endif
