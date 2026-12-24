// The recursions driven by scores that the engine's tests write by hand (recursion_models.hpp), rebuilt from a description
// and a table of their data; every model is then given to build_row_model().
#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include <doctest/doctest.h>

#include "../engine/recursion_models.hpp"
#include "recursion_lowering_common.hpp"

#include <string>
#include <utility>
#include <vector>

using namespace lower_test;
namespace et = engine_test;

namespace {

// a column of the design, in the hand-written models a numeric column or a constant
const numbers& column(const le::row_model_spec& s, int coefficient) {
  for (const le::design_entries& d : s.design)
    if (d.width == 1 && d.coefficient.front() == coefficient) return d.value;
  throw std::invalid_argument("the design has no such column");
}

lm::data_table series_table(const le::row_model_spec& s) {
  lm::data_table t;
  t.add_column("y", s.y);
  t.add_factor("asset", s.reduction.recursion.series, labels{"a", "b"});
  t.add_column("day", s.reduction.recursion.order);
  return t;
}

lm::model_description model(lm::distrib_description law, const std::string& second, lm::term_sum first_terms,
                            lm::term_sum second_terms) {
  lm::model_description m;
  m.response("y", std::move(law));
  m.parameter("mu") = std::move(first_terms);
  m.parameter(second) = std::move(second_terms);
  return m;
}

lm::distrib_description student() { return lm::named_distrib("student_t1").hold("nu", 5.0); }

lm::recursion_start one_per_series() {
  return lm::free_start(lm::linear_term("asset", {.coding = lm::factor_coding::full}));
}

void check(const lm::lowered_model& m, le::row_model_spec& expected, const std::vector<std::vector<int>>& charts) {
  expected.charts.assign(charts.size(), {});
  check_same_spec(m.spec, expected);
  check_same_recursion(m.spec, expected);
  CHECK(chart_slots(m.spec) == charts);
  CHECK_NOTHROW(le::build_row_model(m.spec, static_cast<int>(m.spec.param_value.size())));
}

}  // namespace

TEST_CASE("lowering: recursions of several lags, one start per series") {
  const auto run = [](const std::string& name, int p, int q, double d) {
    CAPTURE(name);
    le::row_model_spec s = et::gaspq_reference_spec(name, d);
    lm::data_table t = series_table(s);
    t.add_column("z", column(s, 1));
    t.add_column("w", column(s, 3));
    const auto m = lowered(model(student(), "sigma",
                                 lm::intercept_term() + lm::linear_term("z") +
                                     lm::score_driven_term({.order = "day", .series = "asset", .score_lags = p,
                                                            .state_lags = q, .scaling = d, .start = one_per_series()}),
                                 lm::intercept_term() + lm::linear_term("w")),
                           t);
    add_held_parameter(s, 5.0);
    move_constant_inside(s, 0);
    std::vector<int> xi;
    for (int j = 0; j < q; ++j) xi.push_back(4 + p + j);
    check(m, s, {xi});
  };
  run("p2q1_free", 2, 1, 0.0);
  run("p4q4_free", 4, 4, 0.5);
  run("p1q1_free", 1, 1, 1.0);
}

TEST_CASE("lowering: recursions of several lags, the other starts") {
  const auto terms = [](int p, int q, std::optional<lm::recursion_start> start) {
    return lm::score_driven_term({.order = "day", .series = "asset", .score_lags = p, .state_lags = q,
                                  .scaling = 0.5, .start = std::move(start)});
  };
  {
    le::row_model_spec s = et::gaspq_reference_spec("p3q2_stationary", 0.5);
    lm::data_table t = series_table(s);
    t.add_column("z", column(s, 1));
    t.add_column("w", column(s, 3));
    const auto m = lowered(model(student(), "sigma", lm::intercept_term() + lm::linear_term("z") + terms(3, 2, {}),
                                 lm::intercept_term() + lm::linear_term("w")),
                           t);
    add_held_parameter(s, 5.0);
    check(m, s, {{7, 8}});
  }
  for (const bool given : {true, false}) {
    CAPTURE(given);
    le::row_model_spec s = et::gaspq_reference_spec(given ? "p1q2_given_level" : "p2q2_shared_level", 0.5);
    lm::data_table t = series_table(s);
    t.add_column("z", column(s, 0));
    t.add_column("w", column(s, 2));
    numbers first;
    for (const int k : s.reduction.recursion.series) first.push_back(k == 0 ? 0.3 : -0.2);
    t.add_column("first", first);
    // the equation has its constant after z, where the hand-written models have it after the coefficients
    const auto m = lowered(model(student(), "sigma",
                                 lm::linear_term("z") + lm::intercept_term() +
                                     (given ? terms(1, 2, lm::given_start("first"))
                                            : terms(2, 2, lm::free_start(lm::intercept_term()))),
                                 lm::intercept_term() + lm::linear_term("w")),
                           t);
    add_held_parameter(s, 5.0);
    renumber(s, given ? std::vector<int>{0, 2, 3, 4, 5, 6, 1} : std::vector<int>{0, 2, 3, 4, 5, 6, 7, 1, 8});
    check(m, s, {given ? std::vector<int>{5, 6} : std::vector<int>{6, 7}});
  }
}

TEST_CASE("lowering: a series that crosses the first grouping") {
  le::row_model_spec s = et::gas_crossed_reference_spec();
  lm::data_table t;
  t.add_column("y", s.y);
  t.add_column("z", column(s, 1));
  t.add_column("w", column(s, 3));
  t.add_factor("firm", s.reduction.recursion.series, labels{"a", "b", "c"});
  t.add_factor("year", s.group, labels{"1", "2", "3", "4", "5"});
  t.add_column("time", s.reduction.recursion.order);
  const auto m = lowered(model(student(), "sigma",
                               lm::intercept_term() + lm::linear_term("z") + lm::random_term("year") + lm::random_term("firm") +
                                   lm::score_driven_term({.order = "time", .series = "firm"}),
                               lm::intercept_term() + lm::linear_term("w")),
                         t);
  // the same model with constant coefficients, which need no predictor: coordinates 4 and 5
  s.design.erase(s.design.begin() + 4, s.design.begin() + 6);
  s.n_predictors = 2;
  s.param_value = {0, 2};
  s.reduction.recursion.step = 1;
  s.reduction.recursion.step_value.clear();
  s.reduction.recursion.step_slot = {4, 5};
  add_held_parameter(s, 5.0);
  check(m, s, {{5}});
}

TEST_CASE("lowering: a coefficient with an equation takes a predictor") {
  const auto run = [](const std::string& name, const std::string& law) {
    CAPTURE(name);
    std::vector<double> unused;
    le::row_model_spec s = et::score_simulated_spec(name, 2, 6, 0.5, 17, &unused, true);
    lm::data_table t = series_table(s);
    t.add_column("z", column(s, 1));
    numbers w = column(s, 1);
    for (double& v : w) v = 0.5 * v * v;
    t.add_column("w", w);
    lm::model_description m;
    m.response("y", lm::named_distrib(law));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("z") +
                        lm::score_driven_term({.order = "day", .series = "asset", .scaling = 0.5})
                            .coefficient("kappa[1]", lm::intercept_term() + lm::linear_term("w"));
    // the hand-written model has the constant of kappa and then xi; the column of kappa comes between them
    const int kappa = s.n_predictors - 2, coordinate = s.n_global - 1;
    if (name == "gamma") {
      t.add_column("v", column(s, 3));
      m.parameter("phi") = lm::intercept_term() + lm::linear_term("v");
    }
    s.design.back().coefficient.assign(s.y.size(), coordinate + 1);
    s.design.insert(s.design.end() - 1, le::design_column(kappa, w, coordinate));
    ++s.n_global;
    s.distrib_instance = {};
    const auto low = lowered(m, t);
    check(low, s, {});
    REQUIRE(low.recursion);
    CHECK(low.recursion->levels == std::vector<lm::lowered_recursion_level>{{0, -1, true}});
    CHECK(low.recursion->coefficients ==
          std::vector<lm::lowered_recursion_coefficient>{{"kappa[1]", "mu.kappa[1]", 0, 0, false, 1, -1, kappa},
                                                         {"xi[1]", "mu.xi[1]", 0, 0, true, 1, -1, kappa + 1}});
    CHECK(low.coordinates.back() == lm::lowered_coordinate{"mu.xi[1]", "intercept", "intercept", {0}});
    CHECK(low.coordinates[static_cast<std::size_t>(coordinate)] == lm::lowered_coordinate{"mu.kappa[1]", "linear(w)", "w", {0}});
  };
  run("gamma", "gamma1");
  run("poisson", "poisson");
}

TEST_CASE("lowering: recursions with levels in several parameters") {
  using handle = lm::recursion_handle;
  const auto run = [](const std::string& name, const auto& declare, bool constant_first, const std::vector<int>& place,
                      const std::vector<std::size_t>& moved, const std::vector<std::vector<int>>& charts) {
    CAPTURE(name);
    le::row_model_spec s = et::joint_reference_spec(name);
    const bool negbin = name == "j6_negbin2", driver = name == "j3_driver_given";
    lm::data_table t = series_table(s);
    t.add_column("z", column(s, constant_first ? 1 : 0));
    t.add_column("w", column(s, constant_first ? 3 : 1));
    numbers first, x0, x1;
    for (const int k : s.reduction.recursion.series) first.push_back(k == 0 ? 0.3 : -0.2);
    const numbers& exog = s.reduction.recursion.exog;
    for (std::size_t i = 0; i < exog.size(); i += 2) x0.push_back(exog[i]), x1.push_back(exog[i + 1]);
    t.add_column("first", first);
    if (!exog.empty()) t.add_column("x0", x0), t.add_column("x1", x1);

    lm::model_description m;
    m.response("y", negbin ? lm::named_distrib("negbin2") : student());
    auto g = m.score_driven("f", {.order = "day", .series = "asset"});
    declare(g);
    const auto equation = [&](const std::string& x) {
      return constant_first ? lm::intercept_term() + lm::linear_term(x) : lm::linear_term(x) + lm::intercept_term();
    };
    const std::string second = negbin ? "theta" : "sigma";
    m.parameter("mu") = equation("z") + g["mu"];
    m.parameter(second) = driver ? equation("w") : equation("w") + g[second];
    const auto low = lowered(m, t);
    if (!negbin) add_held_parameter(s, 5.0);
    s.distrib_instance = {};
    for (const std::size_t k : moved) move_constant_inside(s, k);
    if (!place.empty()) renumber(s, place);
    check(low, s, charts);
  };
  const auto both = [](handle& g) {
    g.level("mu").score_of("sigma", {1});
    g.level("sigma").score_of("mu", {1});
  };
  run("j1_cross_stationary", both, true, {}, {}, {{5}, {7}});
  run("j2_lags_free_level",
      [](handle& g) {
        g.level("mu").score_of("mu", {2, 1}).score_of("sigma", {3});
        g.level("sigma").level_of("sigma", {1, 2});
        g.start(one_per_series());
      },
      false, {0, 2, 4, 5, 6, 7, 8, 9, 10, 1, 3}, {}, {{6}, {8, 9}});
  run("j3_driver_given",
      [](handle& g) {
        g.level("mu").score_of("sigma", {1, 2});
        g.start(lm::given_start("first"));
      },
      true, {}, {0}, {{5}});
  run("j4_exog_free",
      [&](handle& g) {
        both(g);
        g.level("mu").inside(lm::linear_term({"x0", "x1"}));
        g.level("sigma").inside(lm::linear_term("x0"));
        g.start(one_per_series());
      },
      true, {}, {0, 1}, {{5}, {7}});
  run("j5_cross_persistence",
      [&](handle& g) {
        both(g);
        g.level("mu").level_of("sigma", {1});
      },
      true, {}, {}, {{5}, {7}});
  run("j6_negbin2",
      [](handle& g) {
        g.level("mu").score_of("theta", {1});
        g.level("theta");
      },
      true, {}, {}, {{5}, {7}});
}
