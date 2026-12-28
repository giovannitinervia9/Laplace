// simulate(): the moments of many draws against those of the law, new effects of the levels, the window of a row.
#include "after_fit_common.hpp"

using namespace after_fit_test;

namespace {

using lm::simulated_effects;

double mean_of(const numbers& v) {
  double s = 0.0;
  for (const double x : v) s += x;
  return s / static_cast<double>(v.size());
}
double variance_of(const numbers& v) {
  const double m = mean_of(v);
  double s = 0.0;
  for (const double x : v) s += (x - m) * (x - m);
  return s / static_cast<double>(v.size() - 1);
}
// the draws of a row
numbers draws_of(const lm::result_table& t, std::size_t row) {
  numbers out;
  for (const auto& c : t.columns()) out.push_back(t.numbers(c.name)[row]);
  return out;
}

struct level_data {
  lm::data_table table;
  explicit level_data(std::uint64_t seed) {
    et::rng r(seed);
    numbers y, x;
    std::vector<int> g;
    labels names;
    for (int k = 0; k < 30; ++k) {
      names.push_back("g" + std::to_string(k));
      const double a = 1.2 * r.norm(), b = 0.5 * a + 0.4 * r.norm();
      for (int i = 0; i < 6; ++i) {
        g.push_back(k), x.push_back(i / 5.0);
        y.push_back(2.0 + a + (1.0 + b) * x.back() + 0.5 * r.norm());
      }
    }
    table.add_column("y", std::move(y)), table.add_column("x", std::move(x)), table.add_factor("g", std::move(g), names);
  }
};

lm::model_description with_levels(lm::random_term_options options = {}) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1", "x"}, options);
  return m;
}

}  // namespace

TEST_CASE("simulation: with the effects of the fit the moments of a row are those of its law") {
  const level_data d(3);
  const lm::fitted_model f = lm::fit(with_levels(), d.table);
  constexpr int draws = 4000;
  const lm::result_table t = f.simulate(d.table, draws, 7, {.effects = simulated_effects::fitted});
  REQUIRE(t.columns().size() == draws);
  const lm::result_table law = f.fitted_value_table();
  for (const std::size_t row : {0u, 95u, 179u}) {
    const numbers y = draws_of(t, row);
    const double sigma = law.numbers("sigma")[row];
    CHECK(std::fabs(mean_of(y) - law.numbers("mu")[row]) < 5.0 * sigma / std::sqrt(draws));
    CHECK(std::fabs(variance_of(y) / (sigma * sigma) - 1.0) < 5.0 * std::sqrt(2.0 / draws));
  }
  // the first draws do not depend on their number
  const lm::result_table few = f.simulate(d.table, 3, 7, {.effects = simulated_effects::fitted});
  for (const auto& c : few.columns()) CHECK(few.numbers(c.name) == t.numbers(c.name));
  CHECK(few.numbers("draw[1]") != f.simulate(d.table, 1, 8, {.effects = simulated_effects::fitted}).numbers("draw[1]"));
}

TEST_CASE("simulation: new effects have the covariance of their law, and the rows of a level share them") {
  const level_data d(5);
  const lm::fitted_model f = lm::fit(with_levels(), d.table);
  constexpr int draws = 4000;
  const lm::result_table t = f.simulate(d.table, draws, 11);
  const lm::result_table& h = f.hyper_table();
  numbers sd;
  double rho = 0.0;
  for (std::size_t i = 0; i < h.row_count(); ++i)
    if (h.text("name")[i].starts_with("sd")) sd.push_back(h.numbers("estimate")[i]);
  rho = f.correlation_table().numbers("estimate").at(0);
  REQUIRE(sd.size() == 2);
  const double sigma = f.row_table().numbers("sigma")[0];
  const double a = coefficient(f, "mu", "intercept"), b = coefficient(f, "mu", "x");
  // rows 0 and 5 of the first level, at x = 0 and x = 1; row 6 is the first of the second level
  const numbers at_0 = draws_of(t, 0), at_1 = draws_of(t, 5), other = draws_of(t, 6);
  const double v0 = sd[0] * sd[0] + sigma * sigma, c = sd[0] * sd[0] + rho * sd[0] * sd[1];
  const double v1 = sd[0] * sd[0] + sd[1] * sd[1] + 2.0 * rho * sd[0] * sd[1] + sigma * sigma;
  CHECK(std::fabs(mean_of(at_0) - a) < 5.0 * std::sqrt(v0 / draws));
  CHECK(std::fabs(mean_of(at_1) - a - b) < 5.0 * std::sqrt(v1 / draws));
  CHECK(std::fabs(variance_of(at_0) / v0 - 1.0) < 5.0 * std::sqrt(2.0 / draws));
  CHECK(std::fabs(variance_of(at_1) / v1 - 1.0) < 5.0 * std::sqrt(2.0 / draws));
  const auto covariance = [&](const numbers& p, const numbers& q) {
    double s = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) s += (p[i] - mean_of(p)) * (q[i] - mean_of(q));
    return s / static_cast<double>(p.size() - 1);
  };
  CHECK(std::fabs(covariance(at_0, at_1) - c) < 5.0 * std::sqrt((v0 * v1 + c * c) / draws));
  CHECK(std::fabs(covariance(at_0, other)) < 5.0 * v0 / std::sqrt(draws));

  // levels that the fit does not have
  lm::data_table more;
  more.add_column("x", numbers{0.0, 1.0, 0.0});
  more.add_factor("g", std::vector<int>{0, 0, 1}, {"new", "g3"});
  const lm::result_table n = f.simulate(more, draws, 11);
  CHECK(std::fabs(variance_of(draws_of(n, 0)) / v0 - 1.0) < 5.0 * std::sqrt(2.0 / draws));
  CHECK(std::fabs(covariance(draws_of(n, 0), draws_of(n, 1)) - c) < 5.0 * std::sqrt((v0 * v1 + c * c) / draws));
  CHECK_THROWS_AS(f.simulate(more, 1, 1, {.effects = simulated_effects::fitted}), lm::model_error);
  CHECK_THROWS_AS(f.simulate(more, 0, 1), lm::model_error);
}

TEST_CASE("simulation: the draws of a row stay in its window, and a class is one for all the rows of a level") {
  et::rng r(9);
  numbers y, entry;
  for (int i = 0; i < 80; ++i) y.push_back(1.0 + r.norm()), entry.push_back(y.back() - 0.2 - r.unif());
  lm::data_table t;
  t.add_column("y", y), t.add_column("entry", entry);
  lm::model_description m;
  m.response(lm::column_response("y").entry("entry"), lm::named_distrib("gaussian1"));
  const lm::fitted_model f = lm::fit(m, t);
  const lm::result_table inside = f.simulate(t, 50, 3);
  for (const auto& c : inside.columns())
    for (std::size_t i = 0; i < y.size(); ++i) CHECK(inside.numbers(c.name)[i] > entry[i]);
  lm::data_table free;  // without the column of the limits there is no window
  free.add_column("z", y);
  double lowest = 1e9;
  for (const double v : f.simulate(free, 5, 3).numbers("draw[1]")) lowest = std::fmin(lowest, v);
  CHECK(lowest < *std::ranges::max_element(entry));

  numbers count;
  std::vector<int> level;
  labels names;
  for (int k = 0; k < 40; ++k) {
    names.push_back("k" + std::to_string(k));
    for (int i = 0; i < 5; ++i) level.push_back(k), count.push_back(std::floor((k % 4 == 0 ? 60.0 : 2.0) + 3.0 * r.unif()));
  }
  lm::data_table c;
  c.add_column("y", count), c.add_factor("g", level, names);
  lm::model_description classes;
  classes.response("y", lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
  classes.parameter("mu").per_component() = lm::intercept_term();
  const lm::fitted_model two = lm::fit(classes, c, {.starts = {{"mu[1]", "intercept", "intercept", 1.0}, {"mu[2]", "intercept", "intercept", 4.1}}});
  const lm::result_table drawn = two.simulate(c, 100, 5);
  int high = 0;
  for (const auto& one : drawn.columns()) {
    const numbers& v = drawn.numbers(one.name);
    for (std::size_t k = 0; k < 40; ++k) {
      int above = 0;  // of a mean near 61 or near 3
      for (std::size_t i = 0; i < 5; ++i) above += v[5 * k + i] > 25.0;
      CHECK((above == 0 || above == 5));
      high += above == 5;
    }
  }
  CHECK(std::fabs(high / 4000.0 - 0.25) < 5.0 * std::sqrt(0.25 * 0.75 / 4000.0));
}
