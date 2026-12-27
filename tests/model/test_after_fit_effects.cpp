// effect_table(): random terms with several columns and tricky level names, named block coordinates, and a model
// without groupings.
#include "after_fit_common.hpp"
#include "description_models.hpp"

using namespace after_fit_test;

namespace {

struct site_day_data {
  numbers y, x;
  std::vector<int> site, day;
  labels site_names, day_names;
  lm::data_table table;

  site_day_data() {
    et::rng r(71);
    for (int s = 0; s < 12; ++s) site_names.push_back("s" + std::to_string(s));
    day_names = {"d0", "d1", "a], x", "d3", "d4"};
    numbers b0(12), b1(12), d(5);
    for (int s = 0; s < 12; ++s) b0[static_cast<std::size_t>(s)] = 0.8 * r.norm(), b1[static_cast<std::size_t>(s)] = 0.5 * r.norm();
    for (int k = 0; k < 5; ++k) d[static_cast<std::size_t>(k)] = 0.6 * r.norm();
    for (int i = 0; i < 240; ++i) {
      const int s = i % 12, k = (i / 12) % 5;
      const double xi = r.norm();
      site.push_back(s);
      day.push_back(k);
      x.push_back(xi);
      y.push_back(1.0 + 0.5 * xi + b0[static_cast<std::size_t>(s)] + b1[static_cast<std::size_t>(s)] * xi +
                  d[static_cast<std::size_t>(k)] + 0.4 * r.norm());
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("site", site, site_names);
    table.add_factor("day", day, day_names);
  }
};

void check_against_coefficients(const lm::fitted_model& f, const lm::result_table& e) {
  const lm::result_table& c = f.coefficient_table();
  for (std::size_t i = 0; i < e.row_count(); ++i) {
    const std::string& g = e.text("grouping")[i];
    const std::string& lv = e.text("level")[i];
    const std::string& col = e.text("column")[i];
    const std::string label = g + "[" + lv + "]" + (col == "1" ? "" : ", " + col);
    const std::size_t r = row_of(c, {{"equation", e.text("equation")[i]}, {"term", e.text("term")[i]}, {"label", label}});
    CHECK(e.numbers("estimate")[i] == c.numbers("estimate")[r]);
    CHECK(e.numbers("standard_error")[i] == c.numbers("standard_error")[r]);
    CHECK(e.text("state")[i] == c.text("state")[r]);
  }
}

}  // namespace

TEST_CASE("effect_table: two groupings, multiple columns, and a level with brackets and a comma") {
  const site_day_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("site", {"1", "x"}) + lm::random_term("day");
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table e = f.effect_table();
  REQUIRE(e.row_count() == 12 * 2 + 5);
  for (std::size_t i = 0; i < 24; ++i) CHECK(e.text("grouping")[i] == "site");
  for (std::size_t i = 24; i < 29; ++i) CHECK(e.text("grouping")[i] == "day");
  const std::size_t tricky = row_of(e, {{"grouping", "day"}, {"level", "a], x"}});
  CHECK(e.text("column")[tricky] == "1");
  check_against_coefficients(f, e);
}

TEST_CASE("effect_table: declared block with named coordinates") {
  const site_day_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "site"}).coordinate("level").coordinate("slope");
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u["level"] + u["slope"] * lm::column("x");
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table e = f.effect_table();
  REQUIRE(e.row_count() == 12 * 2);
  for (std::size_t i = 0; i < e.row_count(); ++i) {
    CHECK(e.text("grouping")[i] == "site");
    CHECK(e.text("equation")[i].empty());
    CHECK(e.text("term")[i] == "u");
    CHECK(e.text("column")[i] == (i % 2 == 0 ? "level" : "slope"));
  }
  check_against_coefficients(f, e);
}

TEST_CASE("effect_table: a linear regression has zero rows and the nine columns") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table);
  const lm::result_table e = f.effect_table();
  CHECK(e.row_count() == 0);
  labels names;
  for (const auto& col : e.columns()) names.push_back(col.name);
  CHECK(names == labels{"grouping", "level", "equation", "term", "column", "estimate", "standard_error", "covariance",
                        "state"});
}
