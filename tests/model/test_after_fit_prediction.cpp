// predict() and fitted_value_table(): on the rows of the fit, on new ones, with effects at zero, with rows left out.
#include "after_fit_common.hpp"
#include "description_models.hpp"

#include <limits>

using namespace after_fit_test;

namespace {

const std::vector<lm::predicted_quantity> both{lm::predicted_parameters(), lm::predicted_link_values()};

labels column_names(const lm::result_table& t) {
  labels names;
  for (const auto& c : t.columns()) names.push_back(c.name);
  return names;
}

// y on x and on the levels of g; the rows are given by the caller
struct level_data {
  numbers y, x;
  std::vector<int> g;
  lm::data_table table;
  level_data() {
    et::rng r(8);
    numbers effect;
    for (int k = 0; k < 8; ++k) effect.push_back(1.2 * r.norm());
    for (int i = 0; i < 48; ++i) {
      g.push_back(i % 8), x.push_back(r.unif());
      y.push_back(2.0 + x.back() + effect[static_cast<std::size_t>(g.back())] + 0.4 * r.norm());
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("g", g, {"a", "b", "c", "d", "e", "f", "h", "i"});
  }
};
lm::model_description with_levels() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g");
  return m;
}

}  // namespace

TEST_CASE("prediction: on the data of the fit it is the fitted values, to the last bit") {
  et::rng r(16);
  numbers y, x;
  for (int i = 0; i < 100; ++i) {
    x.push_back(10.0 * r.unif());
    y.push_back(std::exp(0.5 + std::sin(x.back()) + 0.3 * r.norm()));
  }
  lm::data_table t;
  t.add_column("accel", y);
  t.add_column("times", x);
  const lm::fitted_model f = lm::fit(model_description_test::additive(), t);
  const lm::result_table fitted = f.fitted_value_table(both);
  CHECK(column_names(fitted) == labels{"mu", "phi", "link(mu)", "link(phi)"});
  CHECK(fitted.row_count() == 100);
  CHECK(fitted.numbers("mu") == f.row_table().numbers("mu"));
  for (const char* p : {"mu", "phi"})
    for (std::size_t i = 0; i < 100; ++i)
      CHECK(relative(fitted.numbers("link(" + std::string(p) + ")")[i], std::log(fitted.numbers(p)[i])) < 1e-14);
  CHECK(f.predict(t, {.quantities = both}).columns() == fitted.columns());
  CHECK(column_names(f.predict(t)) == labels{"mu", "phi"});
  CHECK(column_names(f.fitted_value_table()) == labels{"mu", "phi"});

  // two of the rows, in another order and without the response
  lm::data_table two;
  two.add_column("times", numbers{x[7], x[3]});
  const lm::result_table p = f.predict(two);
  CHECK(p.numbers("mu") == numbers{fitted.numbers("mu")[7], fitted.numbers("mu")[3]});
  CHECK(p.numbers("phi") == numbers{fitted.numbers("phi")[7], fitted.numbers("phi")[3]});
}

TEST_CASE("prediction: a linear model on new values") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table);
  const numbers x1{3.0, -2.0, 0.0}, x2{0.0, 1.0, 10.0};
  lm::data_table t;
  t.add_column("x1", x1);
  t.add_column("x2", x2);
  const lm::result_table p = f.predict(t, {.quantities = both});
  for (std::size_t i = 0; i < 3; ++i) {
    check_close("mu", p.numbers("mu")[i],
                coefficient(f, "mu", "intercept") + coefficient(f, "mu", "x1") * x1[i] + coefficient(f, "mu", "x2") * x2[i], 1e-14);
    CHECK(p.numbers("sigma")[i] == constant(f, "sigma"));
    CHECK(p.numbers("link(mu)")[i] == p.numbers("mu")[i]);
    CHECK(p.numbers("link(sigma)")[i] == coefficient(f, "sigma", "intercept"));
  }
}

TEST_CASE("prediction: effects at their estimates, at zero, and of a level that the fit does not have") {
  const level_data d;
  const lm::fitted_model f = lm::fit(with_levels(), d.table);
  lm::data_table t;
  t.add_column("x", numbers{0.5, 0.5, 0.5});
  t.add_factor("g", std::vector<int>{1, 0, 2}, labels{"new", "c", "a"});
  const double centre = coefficient(f, "mu", "intercept") + 0.5 * coefficient(f, "mu", "x");

  const auto refused = error_of([&] { (void)f.predict(t); });
  CHECK(refused.code() == code::unknown_label);
  CHECK(refused.place().level == "new");
  CHECK(refused.place().row == 2);

  const lm::result_table known = f.predict(t, {.new_levels = lm::new_level_rule::at_zero});
  check_close("level c", known.numbers("mu")[0], centre + coefficient(f, "mu", "g[c]"), 1e-14);
  check_close("a new level", known.numbers("mu")[1], centre, 1e-14);
  check_close("level a", known.numbers("mu")[2], centre + coefficient(f, "mu", "g[a]"), 1e-14);

  const lm::result_table zero = f.predict(t, {.effects = lm::effect_reading::at_zero});
  for (std::size_t i = 0; i < 3; ++i) check_close("effects at zero", zero.numbers("mu")[i], centre, 1e-14);
}

TEST_CASE("prediction: rows with a missing value stay in their place") {
  const double none = std::numeric_limits<double>::quiet_NaN();
  linear_data d(40);
  numbers holes = d.x1;
  holes[4] = holes[20] = none;
  lm::data_table t;
  t.add_column("y", d.y);
  t.add_column("x1", holes);
  t.add_column("x2", d.x2);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), t, {.missing = lm::missing_rule::drop_rows});
  const lm::result_table fitted = f.fitted_value_table(both);
  REQUIRE(fitted.row_count() == 40);
  const lm::result_table p = f.predict(t, {.quantities = both, .missing = lm::missing_rule::drop_rows});
  REQUIRE(p.row_count() == 40);
  for (const auto& c : fitted.columns())
    for (std::size_t i = 0; i < 40; ++i) {
      const bool hole = i == 4 || i == 20;
      CHECK(std::isnan(fitted.numbers(c.name)[i]) == hole);
      if (hole)
        CHECK(std::isnan(p.numbers(c.name)[i]));
      else
        CHECK(p.numbers(c.name)[i] == fitted.numbers(c.name)[i]);
    }
  const auto refused = error_of([&] { (void)f.predict(t); });
  CHECK(refused.code() == code::missing_value);
  CHECK(refused.place().column == "x1");
  CHECK(refused.place().row == 5);

  lm::data_table all;  // no complete row, then no row at all
  all.add_column("x1", numbers{none, none});
  all.add_column("x2", numbers{0.0, 1.0});
  const lm::result_table empty = f.predict(all, {.missing = lm::missing_rule::drop_rows});
  REQUIRE(empty.row_count() == 2);
  CHECK(std::isnan(empty.numbers("mu")[1]));
  lm::data_table nothing;
  nothing.add_column("x1", numbers{});
  nothing.add_column("x2", numbers{});
  CHECK(f.predict(nothing).row_count() == 0);
  lm::data_table short_of_one;
  short_of_one.add_column("x1", numbers{1.0});
  CHECK(error_of([&] { (void)f.predict(short_of_one); }).code() == code::unknown_name);
}
