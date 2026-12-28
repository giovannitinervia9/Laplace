// simulate() without a fit: agreement with fitted_model::simulate(), moments from given numbers, and refusals.
#include "fit_common.hpp"

#include <laplace/model/simulation.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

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

double covariance_of(const numbers& p, const numbers& q) {
  const double mp = mean_of(p), mq = mean_of(q);
  double s = 0.0;
  for (std::size_t i = 0; i < p.size(); ++i) s += (p[i] - mp) * (q[i] - mq);
  return s / static_cast<double>(p.size() - 1);
}

numbers draws_of(const lm::result_table& t, std::size_t row) {
  numbers out;
  for (const auto& c : t.columns()) out.push_back(t.numbers(c.name)[row]);
  return out;
}

void same(const lm::result_table& a, const lm::result_table& b, double bound) {
  REQUIRE(a.columns().size() == b.columns().size());
  for (std::size_t k = 0; k < a.columns().size(); ++k) {
    const std::string& name = a.columns()[k].name;
    CHECK(name == b.columns()[k].name);
    const numbers &va = a.numbers(name), &vb = b.numbers(name);
    REQUIRE(va.size() == vb.size());
    for (std::size_t i = 0; i < va.size(); ++i) CHECK(relative(va[i], vb[i]) <= bound);
  }
}

void as_the_fit(const lm::fitted_model& f, const lm::data_table& t, double bound) {
  const std::vector<lm::start_value> values = lm::start_from(f);
  same(lm::simulate(f.description(), t, values, 3, 7), f.simulate(t, 3, 7), bound);
  const lm::simulation_request fitted{.effects = lm::simulated_effects::fitted};
  same(lm::simulate(f.description(), t, values, 3, 7, fitted), f.simulate(t, 3, 7, fitted), bound);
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
    table.add_column("y", std::move(y));
    table.add_column("x", std::move(x));
    table.add_factor("g", std::move(g), std::move(names));
  }
};

lm::model_description with_levels(lm::random_term_options options = {}) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1", "x"}, options);
  return m;
}

lm::model_description random_intercept_model() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g");
  return m;
}

lm::data_table six_levels_table() {
  numbers x;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 6; ++k) {
    names.push_back("g" + std::to_string(k));
    for (int i = 0; i < 4; ++i) g.push_back(k), x.push_back(static_cast<double>(i));
  }
  lm::data_table t;
  t.add_column("x", std::move(x));
  t.add_factor("g", std::move(g), std::move(names));
  return t;
}

}  // namespace

TEST_CASE("simulate without a fit: the numbers of a fit give its draws") {
  {
    const level_data d(3);
    as_the_fit(lm::fit(with_levels(), d.table), d.table, 1e-9);
  }
  {
    et::rng r(13);
    numbers x, y;
    for (int i = 0; i < 100; ++i) {
      x.push_back(i / 99.0);
      y.push_back(1.0 + std::sin(3.0 * x.back()) + 0.3 * r.norm());
    }
    lm::data_table t;
    t.add_column("y", std::move(y));
    t.add_column("x", std::move(x));
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::smooth_term("x", {.dimension = 8});
    as_the_fit(lm::fit(m, t), t, 1e-9);
  }
  {
    et::rng r(9);
    numbers y, entry;
    for (int i = 0; i < 80; ++i) y.push_back(1.0 + r.norm()), entry.push_back(y.back() - 0.2 - r.unif());
    lm::data_table t;
    t.add_column("y", std::move(y));
    t.add_column("entry", std::move(entry));
    lm::model_description m;
    m.response(lm::column_response("y").entry("entry"), lm::named_distrib("gaussian1"));
    as_the_fit(lm::fit(m, t), t, 1e-9);
  }
  {
    et::rng r(17);
    numbers count;
    std::vector<int> level;
    labels names;
    for (int k = 0; k < 40; ++k) {
      names.push_back("k" + std::to_string(k));
      for (int i = 0; i < 5; ++i)
        level.push_back(k), count.push_back(std::floor((k % 4 == 0 ? 60.0 : 2.0) + 3.0 * r.unif()));
    }
    lm::data_table t;
    t.add_column("y", std::move(count));
    t.add_factor("g", std::move(level), std::move(names));
    lm::model_description classes;
    classes.response("y", lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
    classes.parameter("mu").per_component() = lm::intercept_term();
    const lm::fitted_model two = lm::fit(
        classes, t, {.starts = {{"mu[1]", "intercept", "intercept", 1.0}, {"mu[2]", "intercept", "intercept", 4.1}}});
    as_the_fit(two, t, 0.0);
  }
  {
    et::rng r(23);
    numbers x, y1, y2;
    for (int i = 0; i < 80; ++i) {
      x.push_back(2.0 * r.unif() - 1.0);
      const double e1 = r.norm(), e2 = 0.6 * e1 + 0.8 * r.norm();
      y1.push_back(1.0 + 0.5 * x.back() + 0.7 * e1);
      y2.push_back(-0.5 + 1.2 * x.back() + 0.9 * e2);
    }
    lm::data_table t;
    t.add_column("x", std::move(x));
    t.add_column("y1", std::move(y1));
    t.add_column("y2", std::move(y2));
    lm::model_description mv;
    mv.response({"y1", "y2"}, lm::mvgaussian_distrib());
    mv.parameter("y1.mu") = lm::intercept_term() + lm::linear_term("x");
    mv.parameter("y2.mu") = lm::intercept_term() + lm::linear_term("x");
    as_the_fit(lm::fit(mv, t), t, 1e-9);
  }
}

TEST_CASE("simulate without a fit: the numbers of a smooth whose free part is on the criterion") {
  et::rng r(29);
  numbers x, y;
  std::vector<int> level;
  for (int i = 0; i < 160; ++i) {
    x.push_back(r.unif()), level.push_back(i % 2);
    y.push_back((level.back() ? 1.0 : -1.0) + std::sin(3.0 * x.back()) + std::exp(-1.0 + x.back()) * r.norm());
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("x", std::move(x));
  t.add_factor("h", std::move(level), {"a", "b"});
  const auto free_values = [](const lm::fitted_model& f) {
    int n = 0;
    for (const lm::start_value& v : lm::start_from(f)) n += v.label.find("free[") != std::string::npos;
    return n;
  };
  const auto model = [](lm::term_sum mean, lm::term_sum log_sigma) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = std::move(mean);
    m.parameter("sigma") = std::move(log_sigma);
    return m;
  };
  const auto one = [] { return lm::intercept_term(); };
  {  // maximum likelihood, in the location
    const lm::fitted_model f =
        lm::fit(model(one().role(lm::on_criterion) + lm::smooth_term("x", {.dimension = 6}).role(lm::on_criterion), one()), t);
    CHECK(free_values(f) == 1);
    as_the_fit(f, t, 1e-9);
  }
  {  // the same with a curve for each level
    const lm::fitted_model f = lm::fit(
        model(one().role(lm::on_criterion) + lm::linear_term("h").role(lm::on_criterion) +
                  lm::smooth_term("x", {.dimension = 5, .by = "h"}).role(lm::on_criterion), one()), t);
    CHECK(free_values(f) == 2);
    as_the_fit(f, t, 1e-9);
  }
  {  // restricted likelihood, in the scale
    const lm::fitted_model f = lm::fit(model(one() + lm::linear_term("h"), one() + lm::smooth_term("x", {.dimension = 6})), t);
    CHECK(free_values(f) == 1);
    as_the_fit(f, t, 1e-9);
  }
  {  // a method that keeps the free part with the rest, which the description does not say
    const lm::fitted_model f = lm::fit(
        model(one() + lm::linear_term("h"), one() + lm::smooth_term("x", {.dimension = 6, .hyper = {{"lambda", lm::hold_value(1.0)}}})), t,
        {.method = lm::fit_method::penalized_likelihood});
    CHECK(free_values(f) == 0);
    as_the_fit(f, t, 1e-9);
  }
}

TEST_CASE("simulate without a fit: moments from numbers given by hand") {
  const lm::model_description m = random_intercept_model();
  const lm::data_table t = six_levels_table();
  const std::vector<lm::start_value> values = {
      {"mu", "intercept", "intercept", 1.0},
      {"mu", "linear(x)", "x", 0.5},
      {"mu", "random(g)", "sd[1]", 0.8},
      {"sigma", "intercept", "intercept", std::log(0.5)}};
  constexpr int draws = 4000;
  const lm::result_table out = lm::simulate(m, t, values, draws, 3);
  constexpr double v = 0.64 + 0.25;
  for (const std::size_t row : {0u, 3u, 21u}) {
    const numbers y = draws_of(out, row);
    const double x = static_cast<double>(row % 4);
    CHECK(std::fabs(mean_of(y) - (1.0 + 0.5 * x)) < 5.0 * std::sqrt(v / draws));
    CHECK(std::fabs(variance_of(y) / v - 1.0) < 5.0 * std::sqrt(2.0 / draws));
  }
  const numbers at_0 = draws_of(out, 0), at_3 = draws_of(out, 3), at_4 = draws_of(out, 4);
  CHECK(std::fabs(covariance_of(at_0, at_3) - 0.64) < 5.0 * std::sqrt((v * v + 0.64 * 0.64) / draws));
  CHECK(std::fabs(covariance_of(at_0, at_4)) < 5.0 * v / std::sqrt(draws));

  const lm::result_table two = lm::simulate(m, t, values, 2, 3);
  for (const auto& c : two.columns()) CHECK(two.numbers(c.name) == out.numbers(c.name));
}

TEST_CASE("simulate without a fit: categories and trials") {
  {
    constexpr std::size_t n = 12;
    numbers x(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = static_cast<double>(i) / 12.0;
    const labels cats{"none", "mild", "severe"};
    lm::data_table t;
    t.add_column("x", std::move(x));
    t.add_factor("pain", std::vector<int>(n, 0), cats);

    lm::model_description m;
    m.response("pain", lm::ordinal_distrib());
    const auto common = m.value("common", lm::linear_term("x"));
    m.parameter("mu") = lm::intercept_term() + common;
    const std::vector<lm::start_value> values = {
        {"mu[1]", "intercept", "intercept", -0.5},
        {"mu[2]", "intercept", "intercept", 0.5},
        {"common", "linear(x)", "x", 0.4}};
    const lm::result_table out = lm::simulate(m, t, values, 2, 5);
    REQUIRE(out.columns().size() == 6);
    for (int s = 1; s <= 2; ++s) {
      for (std::size_t c = 0; c < cats.size(); ++c) {
        const std::string expected = "draw[" + std::to_string(s) + "](" + cats[c] + ")";
        CHECK(out.columns()[static_cast<std::size_t>(s - 1) * 3 + c].name == expected);
      }
      for (std::size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (const std::string& cat : cats) {
          const double v = out.numbers("draw[" + std::to_string(s) + "](" + cat + ")")[i];
          CHECK((v == 0.0 || v == 1.0));
          sum += v;
        }
        CHECK(sum == 1.0);
      }
    }
  }
  {
    constexpr std::size_t n = 12;
    numbers trials(n);
    for (std::size_t i = 0; i < n; ++i) trials[i] = static_cast<double>(i);
    lm::data_table t;
    t.add_column("n", numbers(trials));
    lm::model_description m;
    m.response(lm::column_response("y").field("size", "n"), lm::named_distrib("binomial"));
    const lm::result_table out = lm::simulate(m, t, {{"mu", "intercept", "intercept", 0.2}}, 5, 11);
    for (const auto& c : out.columns()) {
      const numbers& y = out.numbers(c.name);
      for (std::size_t i = 0; i < n; ++i) {
        CHECK(y[i] >= 0.0);
        CHECK(y[i] <= trials[i]);
        CHECK(y[i] == std::floor(y[i]));
      }
    }
  }
}

TEST_CASE("simulate without a fit: what has no value is named") {
  const lm::model_description m = random_intercept_model();
  const lm::data_table t = six_levels_table();

  {
    const lm::model_error e = error_of([&] { (void)lm::simulate(m, t, {{"mu", "linear(x)", "x", 0.5}}, 2, 1); });
    CHECK(e.code() == code::missing_statement);
    const std::string text = e.what();
    CHECK(text.find("intercept") != std::string::npos);
    CHECK(text.find("random(g)") != std::string::npos);
    CHECK(text.find("sigma") != std::string::npos);
  }
  {
    const std::vector<lm::start_value> without_effects = {
        {"mu", "intercept", "intercept", 1.0},
        {"mu", "linear(x)", "x", 0.5},
        {"mu", "random(g)", "sd[1]", 0.8},
        {"sigma", "intercept", "intercept", std::log(0.5)}};
    const lm::model_error e = error_of([&] {
      (void)lm::simulate(m, t, without_effects, 2, 1, {.effects = lm::simulated_effects::fitted});
    });
    CHECK(e.code() == code::missing_statement);
    CHECK(std::string(e.what()).find("g[") != std::string::npos);
  }
  {
    const lm::model_error e = error_of([&] { (void)lm::simulate(m, t, {{"mu", "linear(x)", "nope", 0.5}}, 2, 1); });
    CHECK(e.code() == code::unknown_name);
  }
  {
    lm::model_description held;
    held.response("y", lm::named_distrib("gaussian1"));
    held.parameter("mu") = lm::intercept_term().hold(1.0) + lm::linear_term("x");
    const lm::model_error e = error_of([&] {
      (void)lm::simulate(held, t,
                         {{"mu", "intercept", "intercept", 1.0},
                          {"mu", "linear(x)", "x", 0.5},
                          {"sigma", "intercept", "intercept", 0.0}},
                         2, 1);
    });
    CHECK(e.code() == code::contradictory_statement);
  }
}

TEST_CASE("simulate without a fit: refusals") {
  lm::data_table t;
  t.add_column("x", numbers{0.0, 0.2, 0.4, 0.6, 0.8, 1.0});
  lm::model_description plain;
  plain.response("y", lm::named_distrib("gaussian1"));
  plain.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const std::vector<lm::start_value> values = {
      {"mu", "intercept", "intercept", 1.0},
      {"mu", "linear(x)", "x", 0.5},
      {"sigma", "intercept", "intercept", 0.0}};

  {
    lm::model_description m;
    m.response(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
    CHECK(error_of([&] { (void)lm::simulate(m, t, {}, 2, 1); }).code() == code::not_applicable);
  }
  CHECK(error_of([&] { (void)lm::simulate(plain, t, values, 0, 1); }).code() == code::invalid_number);
  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") =
        lm::intercept_term() + lm::penalized_term("x", lm::lasso_law({.lambda = lm::candidate_values({0.5, 1.0})}));
    CHECK(error_of([&] { (void)lm::simulate(m, t, {}, 2, 1); }).code() == code::missing_statement);
  }
  CHECK(error_of([&] {
          (void)lm::simulate(plain, t, values, 2, 1, {.missing = lm::missing_rule::keep_observed});
        }).code() == code::not_applicable);
  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::break_point_term("x");
    CHECK_THROWS_AS(lm::simulate(m, t, {}, 2, 1), lm::model_error);
  }
  {
    lm::data_table ht;
    ht.add_column("t", numbers{1.0, 2.0, 3.0, 1.0, 2.0, 3.0});
    ht.add_factor("g", std::vector<int>{0, 0, 0, 1, 1, 1}, {"s0", "s1"});
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson").hidden_states(2, {.order = "t", .series = "g"}));
    m.parameter("mu").per_component() = lm::intercept_term();
    CHECK_THROWS_AS(lm::simulate(m, ht, {}, 2, 1), lm::model_error);
  }
}

TEST_CASE("simulate without a fit: a row with a missing value") {
  numbers x{0.0, 0.2, std::numeric_limits<double>::quiet_NaN(), 0.6, 0.8, 1.0};
  lm::data_table t;
  t.add_column("x", std::move(x));
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const std::vector<lm::start_value> values = {
      {"mu", "intercept", "intercept", 1.0},
      {"mu", "linear(x)", "x", 0.5},
      {"sigma", "intercept", "intercept", std::log(0.5)}};

  const lm::result_table out = lm::simulate(m, t, values, 4, 9, {.missing = lm::missing_rule::drop_rows});
  for (const auto& c : out.columns()) {
    const numbers& y = out.numbers(c.name);
    REQUIRE(y.size() == 6);
    CHECK(std::isnan(y[2]));
    for (std::size_t i = 0; i < 6; ++i)
      if (i != 2) CHECK(std::isfinite(y[i]));
  }
  CHECK_THROWS_AS(lm::simulate(m, t, values, 4, 9), lm::model_error);
}
