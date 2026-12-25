// lower_plain_model() on formulas, sums that contain them, values read by several of them, and what is refused.
#include <doctest/doctest.h>

#include "../engine/formula_nested_models.hpp"
#include "description_models.hpp"
#include "lower_common.hpp"

#include <array>
#include <cmath>
#include <string>
#include <vector>

using namespace lower_test;

namespace {

// the data of formula_nested_test::nested_spec(), and their table
struct nested_data {
  std::vector<std::array<double, 4>> e;
  numbers t, y;
  lm::data_table table;
  nested_data() {
    for (int i = 0; i < 12; ++i) {
      e.push_back({0.1 * i, std::sin(1.0 * i), std::cos(2.0 * i), 0.3 - 0.02 * i});
      t.push_back(0.5 + 0.25 * i), y.push_back(1.0 + 0.5 * std::sin(3.0 * i));
    }
    for (std::size_t r = 0; r < 4; ++r) {
      numbers column;
      for (const auto& row : e) column.push_back(row[r]);
      table.add_column("e" + std::to_string(r), std::move(column));
    }
    table.add_column("t", numbers(t));
    table.add_column("y", numbers(y));
  }
};

lm::model_description nested(const char* law, const char* scale, const std::string& mean) {
  lm::model_description m;
  const auto A = m.value("log_A", lm::linear_term("e0"));
  const auto c = m.value("c", lm::formula_term("A * plogis((t - e1) / s)",
                                               {{"A", A, lm::log_map()},
                                                {"e1", lm::linear_term("e1")},
                                                {"s", lm::formula_term("exp(b / 2) + 0.1", {{"b", lm::linear_term("e2")}})}}));
  m.response("y", lm::named_distrib(law));
  // the names of the parameters hide the columns
  m.parameter("mu").link(lm::identity_map()) = lm::formula_term(mean, {{"c", c}, {"A", A, lm::log_map()}});
  m.parameter(scale) = lm::linear_term("e3");
  return m;
}

using feeds = std::vector<std::vector<int>>;
feeds fed(const lm::lowered_model& m) {
  feeds f;
  for (const auto& c : m.coordinates) f.push_back(c.parameters);
  return f;
}

}  // namespace

#ifdef LAPLACE_TEST_HAS_FORMULA

TEST_CASE("lowering: the engine's models with formulas that read formulas") {
  const nested_data d;
  const auto gauss = lowered(nested("gaussian1", "sigma", "c + A / (1 + c * c)"), d.table);
  le::row_model_spec s = formula_nested_test::nested_spec("nested_gaussian", d.e, d.t, d.y);
  check_same_spec(gauss.spec, s);
  CHECK_NOTHROW(le::build_row_model(gauss.spec, 2));
  s = formula_nested_test::nested_spec("nested_gamma", d.e, d.t, d.y);
  check_same_spec(lowered(nested("gamma1", "phi", "c + 0.2 * A"), d.table).spec, s);

  check_coordinates(gauss, {"log_A | linear(e0) | e0", "c.e1 | linear(e1) | e1", "c.s.b | linear(e2) | e2",
                            "sigma | linear(e3) | e3"});
  CHECK(fed(gauss) == feeds{{0}, {0}, {0}, {1}});
}

TEST_CASE("lowering: the growth curve with an effect on the asymptote") {
  lm::data_table t;
  t.add_column("circumference", numbers{30, 58, 33, 69});
  t.add_column("age", numbers{118, 484, 118, 484});
  t.add_factor("Tree", codes{0, 0, 1, 1}, labels{"1", "2"});
  lm::model_description d;
  d.response("circumference", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::formula_term("Asym / (1 + exp((xmid - age) / scal))",
                                       {{"Asym", lm::intercept_term() + lm::random_term("Tree"), {}, 190.0},
                                        {"xmid", lm::intercept_term()},
                                        {"scal", lm::intercept_term(), lm::log_map()}});
  const auto m = lowered(d, t);
  check_coordinates(m, {"mu.Asym | intercept | intercept", "mu.xmid | intercept | intercept",
                        "mu.scal | intercept | intercept", "sigma | intercept | intercept",
                        "mu.Asym | random(Tree) | Tree[1]", "mu.Asym | random(Tree) | Tree[2]"});
  CHECK(fed(m) == feeds{{0}, {0}, {0}, {1}, {0}, {0}});
  // predictors Asym, xmid, scal, sigma; nodes exp(scal), the formula, exp(sigma)
  CHECK(m.spec.n_predictors == 4);
  REQUIRE(m.spec.nodes.size() == 3);
  CHECK(m.spec.param_value == std::vector<int>{5, 6});
  CHECK(m.spec.formulas.at(0).input == std::vector<int>{0, 1, 4});
  CHECK(m.spec.data_column == std::vector<numbers>{{118, 484, 118, 484}});
  REQUIRE(m.nonlinear_terms.size() == 1);
  CHECK(m.nonlinear_terms[0] ==
        lm::lowered_nonlinear_term{"mu", "formula(Asym / (1 + exp((xmid - age) / scal)))", 5,
                                   {{"Asym", lm::identity_map(), 0, 190.0},
                                    {"xmid", lm::identity_map(), 1, {}},
                                    {"scal", lm::log_map(), 2, {}}}});
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));
}

TEST_CASE("lowering: sums that contain a formula, and values read in several places") {
  // the predictor of `eta` is that of `mu`, whichever equation reads it first
  lm::model_description d;
  const auto eta = d.value("eta", lm::intercept_term() + lm::linear_term("x"));
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = eta;
  d.parameter("sigma") = lm::linear_term("z") + lm::formula_term("a * e", {{"a", lm::intercept_term()}, {"e", eta}});
  auto m = lowered(d);
  CHECK(m.spec.n_predictors == 3);
  CHECK(m.spec.formulas.at(0).input == std::vector<int>{2, 0});
  CHECK(m.spec.formulas.at(1).text == "part1 + part2");
  CHECK(m.spec.formulas.at(1).input == std::vector<int>{1, 3});
  CHECK(m.spec.param_value == std::vector<int>{0, 5});
  check_coordinates(m, {"eta | intercept | intercept", "eta | linear(x) | x", "sigma | linear(z) | z",
                        "sigma.a | intercept | intercept"});
  CHECK(fed(m) == feeds{{0, 1}, {0, 1}, {1}, {1}});
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));

  // two parameters with one equation keep a predictor each, as without formulas
  lm::model_description two;
  const auto v = two.value("v", lm::intercept_term());
  two.response("y", lm::named_distrib("gaussian1"));
  two.parameter("mu") = v, two.parameter("sigma") = v;
  CHECK(lowered(two).spec.n_predictors == 2);

  // two formulas with a parameter of the same name have two equations
  m = lowered(gaussian(lm::formula_term("a * x", {{"a", lm::intercept_term()}}) +
                       lm::formula_term("exp(a * z)", {{"a", lm::linear_term("one")}})));
  check_coordinates(m, {"mu.a | intercept | intercept", "mu.a (2) | linear(one) | one", "sigma | intercept | intercept"});
}

TEST_CASE("lowering: the value of another parameter") {
  // read before its own equation is met, after its link
  lm::model_description d;
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::linear_term("x") + d.parameter("sigma").value();
  d.parameter("sigma") = lm::linear_term("z");
  auto m = lowered(d);
  CHECK(m.spec.n_predictors == 2);
  CHECK(m.spec.formulas.at(0).input == std::vector<int>{0, 2});
  CHECK(m.spec.param_value == std::vector<int>{3, 2});
  CHECK(fed(m) == feeds{{0}, {0, 1}});

  // held at a value: an offset, and no link
  lm::model_description h;
  h.response("y", lm::named_distrib("gaussian1").hold("sigma", 2.0));
  h.parameter("mu") = lm::linear_term("x") + h.parameter("sigma").value();
  m = lowered(h);
  CHECK(m.spec.nodes.size() == 1);
  CHECK(m.spec.offset == std::vector<numbers>{{}, numbers(6, 2.0)});
  CHECK(m.spec.param_value == std::vector<int>{2, 1});

  // the law reads the mass on the scale of the logit, the equation reads the probability
  lm::model_description a;
  a.response("count", lm::named_distrib("poisson").inflated_at(0.0));
  a.parameter("mu") = lm::intercept_term() + a.parameter("mass_at_0").value();
  m = lowered(a);
  REQUIRE(m.parameters.at(1).name == "mass_at_0");
  CHECK(m.spec.param_value.at(1) == 1);
  CHECK(static_cast<int>(m.spec.nodes.at(0).link.map) == static_cast<int>(laplace::bijector::scalar_bijector_map::logit));
  CHECK(m.spec.nodes.at(0).input[0] == 1);
}

TEST_CASE("lowering: formulas with a Box-Cox response, whose nodes come last") {
  lm::model_description d = gaussian(lm::formula_term("a * x", {{"a", lm::intercept_term()}}));
  d.response(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
  auto m = lowered(d);
  // predictors a, sigma, exponent; nodes the formula, the link, the transform and its derivative
  CHECK(m.spec.param_value == std::vector<int>{3, 4});
  REQUIRE(m.spec.nodes.size() == 4);
  CHECK(m.spec.nodes[2].input[0] == 2);
  CHECK(m.spec.nodes[3].input[0] == 2);
  CHECK(m.spec.data_column.size() == 2);
  CHECK(m.spec.nodes[2].data_column == 1);
  CHECK(m.spec.response_value == 5);
  CHECK(m.spec.contribution_value == 6);
  CHECK(fed(m) == feeds{{0}, {1}, {2}});
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));

  // the exponent has a formula too
  d.parameter("exponent") = lm::formula_term("exp(b * x)", {{"b", lm::intercept_term()}});
  m = lowered(d);
  CHECK(m.spec.nodes[3].input[0] == 5);
  CHECK(m.spec.response_value == 6);
  CHECK(fed(m) == feeds{{0}, {1}, {2}});
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));

  // the two nodes of the transform count
  lm::term_sum many = lm::linear_term("x");
  for (int k = 0; k < 5; ++k)
    many = many + lm::formula_term("a * x^" + std::to_string(k + 2), {{"a", lm::intercept_term()}});
  d = gaussian(many);
  d.response(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
  check_refused(d, code::capacity_exceeded,
                "the model needs 9 nodes and the engine holds 8: 1 for links, 6 for formulas, curves and sums that contain "
                "them, 0 for smooths of a value, 2 for the Box-Cox transform. Write a formula that is read by another inside "
                "it, or give a parameter the link `identity_map()`");
}

TEST_CASE("lowering: a formula of eight parameters that another one of eight reads") {
  const auto eight = [](const std::string& name, lm::term_sum last) {
    std::vector<lm::nonlinear_parameter> parameters;
    std::string text = "x";
    for (int k = 1; k <= 8; ++k) {
      parameters.push_back({name + std::to_string(k), k < 8 ? lm::term_sum(lm::intercept_term()) : last});
      text += " + " + parameters.back().name;
    }
    return lm::formula_term(text, parameters);
  };
  const auto low = lowered(gaussian(eight("p", eight("q", lm::intercept_term()))));
  REQUIRE(low.spec.formulas.size() == 2);
  for (const auto& f : low.spec.formulas) CHECK(f.input.size() == 8);
  CHECK(low.spec.n_predictors == 16);  // 7 and 8 of the formulas, and that of sigma
  CHECK_NOTHROW(le::build_row_model(low.spec, 2));
}

TEST_CASE("lowering: the default link applies to a formula and to a curve that is a whole equation") {
  const lm::term_sum a = lm::intercept_term() + lm::random_term("g"), one = lm::intercept_term();
  const lm::term_sum formula = lm::formula_term("a * exp(-b * x)", {{"a", a}, {"b", one}});
  const lm::term_sum curve = lm::curve_term("logistic3", "x", {{"A", a}});
  for (const auto& [law, written] : {std::pair("gamma1", lm::log_map()), std::pair("bernoulli", lm::logit_map())})
    for (const lm::term_sum& whole : {formula, curve}) {
      CAPTURE(law);
      lm::data_table data = small_table();
      data.add_column("event", numbers{1, 0, 1, 1, 0, 1});
      const auto model = [&](const std::optional<lm::map_description>& link, bool named) {
        lm::model_description d;
        d.response(std::string(law) == "gamma1" ? "y" : "event", lm::named_distrib(law));
        if (link) d.parameter("mu").link(*link);
        d.parameter("mu") = named ? lm::term_sum(d.value("eta", whole)) : whole;
        return d;
      };
      const auto low = lowered(model(std::nullopt, false), data);
      check_same_spec(low.spec, lowered(model(written, false), data).spec);
      check_same_spec(lowered(model(std::nullopt, true), data).spec, lowered(model(written, true), data).spec);
      const auto& link = low.spec.nodes.at(static_cast<std::size_t>(low.spec.param_value.at(0) - low.spec.n_predictors));
      CHECK(static_cast<int>(link.kind) == static_cast<int>(le::pointwise_node_kind::link));
      CHECK(static_cast<int>(low.spec.nodes.at(static_cast<std::size_t>(link.input[0] - low.spec.n_predictors)).kind) ==
            static_cast<int>(le::pointwise_node_kind::formula));
      CHECK(lowered(model(lm::identity_map(), false), data).spec.nodes.size() == low.spec.nodes.size() - 1);
    }
}

TEST_CASE("lowering: formulas that are refused") {
  check_refused(gaussian(lm::formula_term("a * x +", {{"a", lm::intercept_term()}})), code::invalid_formula,
                [] {
                  try {
                    laplace::formula::compile_formula("a * x +", {"a"}, {"x"}, 0);
                  } catch (const std::invalid_argument& e) {
                    return "equation of `mu`, term `formula(a * x +)`: " + std::string(e.what());
                  }
                  return std::string();
                }());

  lm::term_sum many = lm::linear_term("x");
  for (int k = 0; k < 8; ++k)
    many = many + lm::formula_term("a * x^" + std::to_string(k + 2), {{"a", lm::intercept_term()}});
  // eight formulas and the link of sigma pass validate() only without it
  lm::model_description d;
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = many;
  d.parameter("sigma").link(lm::identity_map()) = lm::intercept_term();
  check_refused(d, code::capacity_exceeded,
                "equation of `mu`, term `formula(a * x^2)`: the sum has 9 parts that are not linear in the coefficients, "
                "the linear ones together counting as one, and the engine holds 8");

  lm::term_sum seven = lm::linear_term("x");
  for (int k = 0; k < 7; ++k)
    seven = seven + lm::formula_term("a * x^" + std::to_string(k + 2), {{"a", lm::intercept_term()}});
  check_refused(gaussian(seven), code::capacity_exceeded,
                "the model needs 9 nodes and the engine holds 8: 1 for links, 8 for formulas, curves and sums that contain "
                "them, 0 for smooths of a value. Write a formula that is read by another inside it, or give a parameter the "
                "link `identity_map()`");
}

#else

TEST_CASE("lowering: a formula needs the component for formulas") {
  check_refused(gaussian(lm::formula_term("a * x", {{"a", lm::intercept_term()}})), code::unsupported_combination,
                "equation of `mu`, term `formula(a * x)`: it needs the component for formulas, and this library was built "
                "without it. Build the library with SymEngine");
}

#endif
