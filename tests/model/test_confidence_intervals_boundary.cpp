// confidence_intervals() of a fit with a number at a boundary: every number asked by name has its row, and the ends of the
// others are those of the model without the term that vanished.
#include "description_models.hpp"
#include "fit_common.hpp"

#include <laplace/model/confidence_intervals.hpp>

#include <limits>

using namespace fit_test;

namespace {

constexpr double quantile_95 = 3.841458820694124;
const lm::fit_options tight{.inner_tolerance = 1e-12};

struct boundary_case {
  const char* name;
  lm::fitted_quantity vanished;
  int direction;  // to which the free number goes
  double end;     // of its domain, on that side
  lm::data_table table;
  lm::model_description with, without;
};

lm::model_description gaussian_model() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  return m;
}

// a smooth whose curve is its straight line: the strength goes to infinity
boundary_case strength() {
  numbers y, x, z;
  for (int i = 0; i < 40; ++i) {
    x.push_back(std::cos(1.7 * i)), z.push_back(i / 39.0);
    y.push_back(1.0 + 0.5 * x.back() + z.back() + (i % 2 ? 0.4 : -0.4));
  }
  boundary_case c{"strength", {"mu", "smooth(z)", "lambda"}, 1, std::numeric_limits<double>::infinity(), {}, gaussian_model(), gaussian_model()};
  c.table.add_column("y", std::move(y)), c.table.add_column("x", std::move(x)), c.table.add_column("z", std::move(z));
  const auto base = [] { return lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion); };
  c.with.parameter("mu") = base() + lm::smooth_term("z");
  c.without.parameter("mu") = base() + lm::linear_term("z");
  return c;
}

// groups whose means are on the line: the standard deviation goes to 0
boundary_case standard_deviation(double spread) {
  const double away[6] = {1.0, -1.0, 0.5, -0.5, -1.0, 1.0};
  numbers y, x;
  std::vector<int> g;
  for (int i = 0; i < 30; ++i) {
    const int k = i / 5;
    x.push_back(k - 2.5), g.push_back(k);
    y.push_back(2.0 + x.back() + spread * away[k] + 0.5 * (i % 5 - 2));
  }
  boundary_case c{"standard deviation", {"mu", "random(g)", "sd[1]"}, -1, 0.0, {}, gaussian_model(), gaussian_model()};
  c.table.add_column("y", std::move(y)), c.table.add_column("x", std::move(x));
  c.table.add_factor("g", std::move(g), {"a", "b", "c", "d", "e", "f"});
  const auto base = [] { return lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion); };
  c.with.parameter("mu") = base() + lm::random_term("g");
  c.without.parameter("mu") = base();
  return c;
}

}  // namespace

namespace {

const lm::interval_statistic statistics[] = {lm::wald_statistic{}, lm::lrt_statistic{}, lm::score_statistic{}, lm::gradient_statistic{}};
const char* const statistic_names[] = {"wald", "likelihood ratio", "score", "gradient"};

}  // namespace

TEST_CASE("confidence_intervals boundary: all the numbers in one request, each statistic") {
  for (const boundary_case& c : {strength(), standard_deviation(0.05)}) {
    CAPTURE(c.name);
    const lm::fitted_model f = lm::fit(c.with, c.table, tight), without = lm::fit(c.without, c.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::boundary);
    REQUIRE(without.certificate().state == lm::certificate_state::converged);
    REQUIRE(f.certificate().boundary.size() == 1);
    CHECK(f.certificate().boundary[0].direction == c.direction);
    const std::vector<lm::fitted_quantity> inside{{"sigma"}, {"mu", "linear(x)", "x"}};
    for (const lm::interval_statistic& s : statistics) {
      const std::string statistic = statistic_names[s.index()];
      CAPTURE(statistic);
      const lm::result_table t = lm::confidence_intervals(f, c.table, {inside[0], c.vanished, inside[1]}, {.statistic = s});
      const lm::result_table of_rest = lm::confidence_intervals(without, c.table, inside, {.statistic = s});
      REQUIRE(t.row_count() == 3);

      // the number at the boundary: no distance from the estimate, but the function can be followed to the other side
      const bool by_distance = s.index() == 0 || s.index() == 3;
      const char *const out = c.direction > 0 ? "upper" : "lower", *const back = c.direction > 0 ? "lower" : "upper";
      if (by_distance) {
        for (const char* side : {"lower", "upper"}) {
          CHECK(std::isnan(t.numbers(side)[1]));
          CHECK(t.text(std::string(side) + "_state")[1] == "no_estimate");
        }
      } else {
        CHECK(t.text(std::string(out) + "_state")[1] == "domain_end");
        CHECK(t.numbers(out)[1] == c.end);
        CHECK(t.text(std::string(back) + "_state")[1] == "found");
        CHECK(std::isfinite(t.numbers(back)[1]));
      }

      // the others: the model without the term, up to what is left of it at the last step of the search
      for (const std::size_t i : {0, 1}) {
        const std::size_t row = 2 * i;
        for (const char* side : {"lower", "upper"}) {
          CHECK(t.text(std::string(side) + "_state")[row] == "found");
          check_close(statistic + " " + (i ? "x " : "sigma ") + side, t.numbers(side)[row], of_rest.numbers(side)[i], by_distance ? 3e-4 : 1e-6);
        }
      }
    }
  }
}

TEST_CASE("confidence_intervals boundary: a standard deviation leaves 0 along the profile of another number") {
  const boundary_case c = standard_deviation(0.3);
  const lm::fitted_model f = lm::fit(c.with, c.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  const lm::result_table t = lm::confidence_intervals(f, c.table, {{"mu", "linear(x)", "x"}}, {.statistic = lm::lrt_statistic{}});
  for (const char* side : {"lower", "upper"}) {
    REQUIRE(t.text(std::string(side) + "_state")[0] == "found");
    numbers held;
    std::vector<int> g;
    for (int i = 0; i < 30; ++i) held.push_back(t.numbers(side)[0] * (i / 5 - 2.5)), g.push_back(i / 5);
    lm::data_table table = c.table;
    table.add_column("held", std::move(held));
    lm::model_description m = gaussian_model();
    m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::offset_term("held") + lm::random_term("g");
    const lm::fitted_model at = lm::fit(m, table, tight);
    REQUIRE(at.certificate().state == lm::certificate_state::converged);  // the standard deviation is inside there
    check_close(std::string("likelihood ratio of the refit, ") + side, 2.0 * (at.criterion().value - f.criterion().value), quantile_95, 1e-5);
  }
}

TEST_CASE("confidence_intervals boundary: beside a break-point common to all the rows") {
  numbers y, z, noise, mean(6, 0.0);
  std::vector<int> g;
  for (int i = 0; i < 90; ++i) noise.push_back(0.3 * std::sin(2.3 * i + 0.4 * i * i)), mean[static_cast<std::size_t>(i % 6)] += noise.back() / 15.0;
  for (int i = 0; i < 90; ++i) {  // no noise between the groups, so that the standard deviation stays at 0 for every sigma
    z.push_back(i / 9.0), g.push_back(i % 6);
    y.push_back(1.0 + 0.8 * std::max(z.back() - 4.0, 0.0) + noise[static_cast<std::size_t>(i)] - mean[static_cast<std::size_t>(i % 6)]);
  }
  lm::data_table table;
  table.add_column("y", std::move(y)), table.add_column("z", std::move(z));
  table.add_factor("g", std::move(g), {"a", "b", "c", "d", "e", "f"});
  const auto base = [] { return lm::intercept_term() + lm::break_point_term("z", {.kind = lm::slope_change}); };
  lm::model_description with = gaussian_model(), none = gaussian_model();
  with.parameter("mu") = base() + lm::random_term("g");
  none.parameter("mu") = base();
  const lm::fitted_model f = lm::fit(with, table), without = lm::fit(none, table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  const lm::fitted_quantity sd{"mu", "random(g)", "sd[1]"};
  for (const lm::interval_statistic& s : statistics) {
    const std::string statistic = statistic_names[s.index()];
    CAPTURE(statistic);
    const lm::result_table t = lm::confidence_intervals(f, table, {sd, {"sigma"}}, {.statistic = s});
    const lm::result_table of_rest = lm::confidence_intervals(without, table, {{"sigma"}}, {.statistic = s});
    REQUIRE(t.row_count() == 2);
    const bool by_distance = s.index() == 0 || s.index() == 3;
    CHECK(t.text("lower_state")[0] == (by_distance ? "no_estimate" : "domain_end"));
    CHECK(t.text("upper_state")[0] == (by_distance ? "no_estimate" : "found"));
    for (const char* side : {"lower", "upper"}) {
      CHECK(t.text(std::string(side) + "_state")[1] == "found");
      check_close(statistic + " sigma " + side, t.numbers(side)[1], of_rest.numbers(side)[0], by_distance ? 3e-4 : 1e-5);
    }
  }
}

TEST_CASE("confidence_intervals boundary: break-points of each subject whose positions are all equal") {
  numbers y, z;
  std::vector<int> id;
  for (int i = 0; i < 120; ++i) {
    z.push_back(i % 10 + 0.05 * (i / 10)), id.push_back(i / 10);
    y.push_back(1.0 + (z.back() > 4.7 ? 1.5 : 0.0) + 0.3 * std::sin(2.3 * i + 0.4 * i * i));
  }
  lm::data_table table;
  table.add_column("y", std::move(y)), table.add_column("z", std::move(z));
  table.add_factor("id", std::move(id), {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"});
  lm::model_description m = gaussian_model();
  m.parameter("mu") = lm::intercept_term() +
                      lm::break_point_term("z", {.kind = lm::jump_change}).position(lm::intercept_term() + lm::random_term("id"));
  const lm::fitted_model f = lm::fit(m, table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  const lm::result_table& h = f.hyper_table();
  const lm::fitted_quantity sd{h.text("equation")[0], h.text("term")[0], h.text("name")[0]};
  const lm::result_table t = lm::confidence_intervals(f, table, {sd, {"sigma"}}, {.statistic = lm::gradient_statistic{}});
  REQUIRE(t.row_count() == 2);
  CHECK(t.text("lower_state")[0] == "no_estimate");
  CHECK(t.text("upper_state")[0] == "no_estimate");
  const lm::result_table only = lm::confidence_intervals(f, table, {sd}, {.statistic = lm::gradient_statistic{}});
  REQUIRE(only.row_count() == 1);
  CHECK(only.text("lower_state")[0] == "no_estimate");
  CHECK(only.text("upper_state")[0] == "no_estimate");
  const lm::result_table alone = lm::confidence_intervals(f, table, {{"sigma"}}, {.statistic = lm::gradient_statistic{}});
  for (const char* side : {"lower", "upper"}) {
    CHECK(t.text(std::string(side) + "_state")[1] == "found");
    CHECK(t.numbers(side)[1] == alone.numbers(side)[0]);
  }
}

// The smooth of z has no effect, and its strength has no finite estimate. Far out the derivatives along it are rounding: they
// exchanged the sides of its interval, and stopped the restricted fits of the other numbers, with a state and no error.
namespace {

struct flat_strength {
  lm::data_table table;
  lm::model_description model;
};
flat_strength two_curves_and_groups(const std::string& law, int seed) {
  et::rng r(seed);
  numbers x, z, y;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 15; ++k) names.push_back("g" + std::to_string(k));
  for (int i = 0; i < 300; ++i) {
    x.push_back(r.unif()), z.push_back(r.unif()), g.push_back(i % 15);
    const double eta = 0.5 + std::sin(6.0 * x.back());
    if (law == "gaussian1") {
      y.push_back(eta + 0.5 * r.norm());
    } else {
      double count = 0.0;
      for (double t = -std::log(r.unif()); t < std::exp(eta); t -= std::log(r.unif())) ++count;
      y.push_back(count);
    }
  }
  flat_strength out;
  out.table.add_column("x", std::move(x)), out.table.add_column("z", std::move(z)), out.table.add_column("y", std::move(y));
  out.table.add_factor("g", std::move(g), std::move(names));
  out.model.response("y", lm::named_distrib(law));
  out.model.parameter("mu") = lm::intercept_term() + lm::smooth_term("x", {.dimension = 8}) + lm::smooth_term("z", {.dimension = 8}) +
                              lm::random_term("g");
  return out;
}

}  // namespace

TEST_CASE("confidence_intervals boundary: the sides of a strength that has no finite estimate, from two starts") {
  for (const int seed : {2, 12}) {
    CAPTURE(seed);
    const flat_strength d = two_curves_and_groups("gaussian1", seed);
    const lm::fitted_model near = lm::fit(d.model, d.table);
    const lm::fitted_model far = lm::fit(d.model, d.table, {.starts = {{"mu", "smooth(z)", "lambda", std::exp(20.0)}}});
    REQUIRE(near.certificate().state == lm::certificate_state::boundary);
    REQUIRE(far.certificate().state == lm::certificate_state::boundary);
    for (const lm::interval_statistic& s : {lm::interval_statistic{lm::lrt_statistic{}}, lm::interval_statistic{lm::score_statistic{}}}) {
      const std::string statistic = statistic_names[s.index()];
      CAPTURE(statistic);
      double lower[2];
      for (const auto* f : {&near, &far}) {
        const lm::result_table t = lm::confidence_intervals(*f, d.table, {{"mu", "smooth(z)", "lambda"}}, {.statistic = s});
        CHECK(t.text("lower_state")[0] == "found");
        CHECK(t.text("upper_state")[0] == "domain_end");
        CHECK(t.numbers("upper")[0] == std::numeric_limits<double>::infinity());
        lower[f == &far] = t.numbers("lower")[0];
      }
      check_close(statistic + " lower end from two starts", lower[1], lower[0], 1e-4);
    }
  }
}

TEST_CASE("confidence_intervals boundary: the interval of a number keeps both ends beside such a strength") {
  const flat_strength d = two_curves_and_groups("poisson", 2);
  lm::model_description none = d.model;
  none.parameter("mu") = lm::intercept_term() + lm::smooth_term("x", {.dimension = 8}) + lm::linear_term("z").role(lm::integrated) + lm::random_term("g");
  const lm::fitted_model f = lm::fit(d.model, d.table), without = lm::fit(none, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  const std::vector<lm::fitted_quantity> strength{{"mu", "smooth(x)", "lambda"}};
  for (const lm::interval_statistic& s : {lm::interval_statistic{lm::lrt_statistic{}}, lm::interval_statistic{lm::score_statistic{}}}) {
    const std::string statistic = statistic_names[s.index()];
    CAPTURE(statistic);
    const lm::result_table t = lm::confidence_intervals(f, d.table, strength, {.statistic = s});
    const lm::result_table of_rest = lm::confidence_intervals(without, d.table, strength, {.statistic = s});
    for (const char* side : {"lower", "upper"}) {
      CHECK(t.text(std::string(side) + "_state")[0] == "found");
      check_close(statistic + " x " + side + " beside a line", t.numbers(side)[0], of_rest.numbers(side)[0], 1e-4);
    }
  }
}
