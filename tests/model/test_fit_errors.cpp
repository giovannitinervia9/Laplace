// What fit() refuses, the exceptions of the engine in the terms of the user, and the roles of the coordinates.
#include "../../src/model/fit_setup.hpp"
#include "description_models.hpp"
#include "fit_common.hpp"
#include "model_tables.hpp"

#include <laplace/model/start_values.hpp>
#include <laplace/model/validate.hpp>

using namespace fit_test;
namespace df = laplace::model::detail_fit;

TEST_CASE("fit: the number of threads is that of the program, and what check() refuses passes unchanged") {
  const linear_data d(40);
  const auto m = model_description_test::linear_regression();
  const int running = Kokkos::DefaultHostExecutionSpace().concurrency();
  CHECK_NOTHROW(lm::fit(m, d.table, {.threads = running}));
  CHECK(error_of([&] { lm::fit(m, d.table, {.threads = running + 1}); }).code() == code::not_applicable);
  lm::model_description wrong;
  wrong.response("y", lm::named_distrib("gaussian1"));
  wrong.parameter("mu") = lm::linear_term("missing");
  CHECK_THROWS_AS(lm::fit(wrong, d.table), lm::model_validation_error);
}

TEST_CASE("fit: an equation of a hyperparameter is refused by name") {
  numbers y, z, x;
  std::vector<int> g;
  for (int i = 0; i < 24; ++i) y.push_back(std::sin(1.0 * i)), g.push_back(i / 4), z.push_back(i / 4), x.push_back(std::cos(1.0 * i));
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("z", z);
  t.add_column("x", x);
  t.add_factor("g", g, labels{"a", "b", "c", "d", "e", "f"});
  lm::model_description m;
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("level", lm::named_distrib("gaussian1"));
  u.coordinate("slope", lm::named_distrib("gaussian1"));
  u.hyper("level.sigma") = lm::intercept_term() + lm::linear_term("z");
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + u["level"] + u["slope"] * lm::column("x");
  const auto e = error_of([&] { lm::fit(m, t); });
  CHECK(e.code() == code::unsupported_combination);
  CHECK(std::string(e.what()).find("has an equation, which the fit does not take") != std::string::npos);
}

TEST_CASE("fit: a refusal of the engine names the coefficient and the row of the user") {
  lm::lowered_model low;
  low.coordinates = {{"mu", "intercept", "intercept"}, {"mu", "linear(x)", "x"}};
  const auto refused = [&](const std::string& text) {
    return error_of([&] { df::throw_engine_refusal(text, &low, {2, 5}); });
  };
  const auto a = refused("engine: coordinate 1 is wrong");
  CHECK(a.code() == code::internal_error);
  CHECK(a.place().parameter == "mu");
  CHECK(a.place().term == "linear(x)");
  CHECK(std::string(a.what()).find("engine: coordinate 1 is wrong") != std::string::npos);
  CHECK(refused("engine: unit 1 has no value").place().row == 6);
  CHECK(refused("engine: something else").place().term.empty());
  CHECK(refused("engine: coordinate 7").place().term.empty());
}

TEST_CASE("fit: what only the rows show is refused by the lowering, before any step") {
  // the columns of B are the levels of a factor: their sum is the constant, which the differences leave free
  lm::data_table t;
  t.add_column("y", numbers{1.0, 2.0, 0.5, 1.5, 0.7, 1.1});
  numbers b(18, 0.0);
  for (std::size_t i = 0; i < 6; ++i) b[3 * i + i / 2] = 1.0;
  t.add_matrix("B", b, 6, 3, lm::matrix_order::row_major);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("B", lm::ridge_law(), {.difference_order = 1});
  CHECK_NOTHROW(lm::check(m, t));
  int steps = 0;
  const auto e = error_of([&] {
    lm::fit(m, t, {}, [&](const lm::fit_progress&) {
      ++steps;
      return lm::fit_request::proceed;
    });
  });
  const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  const auto own = error_of([&] { lm::lower_penalties(m, t, low); });
  CHECK(e.code() == code::not_identified);
  CHECK(std::string(e.what()) == own.what());
  CHECK(steps == 0);

  // nor are starts computed to find the interval of a smooth of a value
  const auto eta = m.value("eta", lm::intercept_term() + lm::penalized_term("B", lm::ridge_law(), {.difference_order = 1}));
  m.parameter("mu") = eta;
  m.parameter("sigma") = lm::smooth_of_term(eta, {.dimension = 5});
  int built = 0;
  const auto early = error_of([&] {
    lm::lower_model_with_ranges(m, t, lm::validate(m, t, lm::missing_rule::refuse), [&](lm::lowered_model&) {
      ++built;
      return laplace::engine::row_model{};
    });
  });
  CHECK(early.code() == code::not_identified);
  CHECK(built == 0);
}

TEST_CASE("fit: the first level of a random walk beside a constant is shown as held") {
  numbers y, day;
  std::vector<int> g;
  for (int i = 0; i < 30; ++i) y.push_back(std::sin(1.0 * i) + 0.1 * (i / 5)), g.push_back(i / 5), day.push_back(i / 5);
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("day", day);
  t.add_factor("g", g, labels{"a", "b", "c", "d", "e", "f"});
  lm::model_description m;
  auto u = m.effects("u", {.by = "g", .size = 1});
  u.across_levels(lm::random_walk_structure(1), {.order = "day"});
  u.hyper("sd") = lm::hold_value(0.5);
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + u[1];
  const auto f = lm::fit(m, t, {.method = lm::fit_method::penalized_likelihood});
  const lm::result_table& table = f.coefficient_table();
  labels held;
  std::vector<int> row;
  for (std::size_t i = 0; i < table.text("state").size(); ++i)
    if (table.text("state")[i] == "held") {
      held.push_back(table.text("term")[i] + " " + table.text("label")[i]), row.push_back(static_cast<int>(i));
      CHECK(table.numbers("estimate")[i] == 0.0);
      CHECK(table.text("held_because")[i].find("the effect of the level `a` is held at 0.") != std::string::npos);
    } else {
      CHECK(table.text("held_because")[i].empty());
    }
  REQUIRE(held.size() == 1);
  CHECK(std::ranges::count(f.lowering_decisions(), row, &lm::lowering_decision::held) == 1);
  CHECK(held.front().find("u") != std::string::npos);
  CHECK(held.front().find("a") != std::string::npos);
}

TEST_CASE("fit: the role of each coordinate") {
  const auto roles = [](const std::string& name, const lm::model_description& m, bool likelihood = false) {
    const lm::data_table t = model_tables::table_of(name);
    const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
    std::string text;
    for (const auto& r : df::coordinate_roles(m, low, lm::lower_penalties(m, t, low), likelihood))
      text += !r ? 'h' : r == lm::integrated ? 'i' : 'c';
    return text;
  };
  CHECK(roles("linear_regression", model_description_test::linear_regression()) == "iiic");
  CHECK(roles("linear_regression", model_description_test::linear_regression(), true) == "iiii");
  // the smooth of the dispersion is integrated, its constant is on the criterion
  CHECK(roles("additive", model_description_test::additive()) == std::string(20, 'i') + 'c' + std::string(9, 'i'));
  // the constant and the dynamics of a scale are on the criterion
  const std::string dynamics = roles("score_driven_scale", model_description_test::score_driven_scale());
  CHECK(dynamics.front() == 'i');
  CHECK(dynamics.substr(1) == std::string(dynamics.size() - 1, 'c'));
}
