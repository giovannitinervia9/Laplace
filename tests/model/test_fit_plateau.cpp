// A smooth whose curve is a straight line leaves the marginal criterion flat in log lambda. A search that lands far out
// stalls there, and fit() ends it from a point nearer to its start: the end does not depend on where the search began.
#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace fit_test;

namespace {

lm::data_table straight_curve_sample(int seed, double less = 0.0) {
  et::rng r(seed);
  numbers y, x, z;
  std::vector<int> id;
  labels names;
  for (int g = 0; g < 10 + 5 * (seed % 3); ++g) {
    names.push_back(std::to_string(g + 1));
    const double b0 = 0.6 * r.norm();
    const double b1 = 0.3 * r.norm();
    for (int i = 0; i < 10; ++i) {
      id.push_back(g);
      x.push_back(r.norm());
      z.push_back(r.unif());
      y.push_back(1.0 + b0 + (0.5 + b1) * x.back() + 0.8 * z.back() + 0.5 * r.norm() - less);
    }
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("x", std::move(x));
  t.add_column("z", std::move(z));
  t.add_factor("id", std::move(id), std::move(names));
  return t;
}

lm::model_description random_slope_model() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      lm::smooth_term("z") + lm::random_term("id", {"1", "x"});
  return m;
}

// 150 rows, z in the unit given, w without effect
lm::data_table two_column_sample(int seed, double unit, bool z_matters) {
  et::rng r(seed);
  numbers y, z, w;
  for (int i = 0; i < 150; ++i) {
    const double a = r.unif();
    w.push_back(r.unif());
    z.push_back(a * unit);
    y.push_back((z_matters ? std::sin(6.0 * a) : 0.0) + r.norm());
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("z", std::move(z));
  t.add_column("w", std::move(w));
  return t;
}

lm::model_description two_smooth_model() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::smooth_term("z") + lm::smooth_term("w");
  return m;
}

long moved_back(const lm::fitted_model& f) {
  return std::ranges::count(f.certificate().events, "search_moved_back", &lm::certificate_event::name);
}

}  // namespace

TEST_CASE("fit: a flat smooth ends at the same boundary from every start") {
  const lm::start_value slope{"mu", "linear(x)", "x", 0.4}, sd{"mu", "random(id: 1, x)", "sd[x]", 0.3},
      lambda{"mu", "smooth(z)", "lambda", 2.0};
  const std::vector<std::vector<lm::start_value>> ways = {{}, {slope}, {sd}, {lambda}, {slope, sd, lambda}};
  long moved = 0;
  for (const int seed : {24, 42, 90, 150}) {
    CAPTURE(seed);
    const lm::data_table t = straight_curve_sample(seed);
    double value = 0.0;
    numbers errors;
    for (std::size_t way = 0; way < ways.size(); ++way) {
      CAPTURE(way);
      const auto f = lm::fit(random_slope_model(), t, {.starts = ways[way]});
      const auto& c = f.certificate();
      REQUIRE(c.state == lm::certificate_state::boundary);
      REQUIRE(c.boundary.size() == 1);
      const numbers e = f.coefficient_table().numbers("standard_error");
      if (way == 0) value = f.criterion().value, errors = e;
      CHECK(c.boundary[0].name == "lambda");
      CHECK(c.boundary[0].direction == 1);  // also where the sign of the slope is rounding
      // tolerance 1e-6: an end is up to 2 of them above the plateau, and one after a stall up to 10 above the stall
      CHECK(std::abs(f.criterion().value - value) < 2e-5);
      REQUIRE(e.size() == errors.size());
      double worst = 0.0;  // of the difference over what is allowed; a value that is not finite counts as infinite
      for (std::size_t j = 0; j < e.size(); ++j) {
        const double d = std::abs(e[j] - errors[j]) / (2e-3 * errors[j] + 1e-4);
        worst = std::isfinite(d) ? std::max(worst, d) : HUGE_VAL;
      }
      CHECK(worst < 1.0);
      moved += moved_back(f);
    }
  }
  CHECK(moved > 0);  // the samples are chosen so that one of these searches at least stalls
}

// At the end of these searches, with one thread or four, the steps of the intercept are rounding, and lambda goes on. In the
// samples of the second part the intercept of the search, which has the smooth centred, is between 1e-6 and 2e-4, so that such a
// step is a sizable part of it. Its standard error is about 0.15.
TEST_CASE("fit: a finite intercept beside a flat smooth keeps its standard error") {
  struct sample { int seed; double less; };
  for (const auto& [seed, less] : std::vector<sample>{{26, 0.0}, {100, 0.0}, {142, 0.0}, {324, 0.0}, {345, 0.0}, {190, 0.0}, {211, 0.0},
                                                     {23, 1.845}, {142, 1.862}, {153, 1.671}, {190, 1.749}, {345, 1.617}}) {
    CAPTURE(seed);
    CAPTURE(less);
    const auto f = lm::fit(random_slope_model(), straight_curve_sample(seed, less));
    CHECK(f.certificate().state == lm::certificate_state::boundary);
    CHECK(std::ranges::all_of(f.coefficient_table().text("state"), [](const std::string& s) { return s == "estimated"; }));
    CHECK(std::ranges::all_of(f.coefficient_table().numbers("standard_error"), [](double e) { return std::isfinite(e); }));
  }
}

// In these samples the first search ends where the value of the criterion itself is rounding (8 and 41), or one smooth goes
// too far while the other is on its way (57).
TEST_CASE("fit: two smooths without effect end at the boundary") {
  long moved = 0;
  for (const int seed : {8, 41, 57}) {
    CAPTURE(seed);
    const auto f = lm::fit(two_smooth_model(), two_column_sample(seed, 1.0, false));
    const auto& c = f.certificate();
    REQUIRE(c.state == lm::certificate_state::boundary);
    REQUIRE(c.boundary.size() == 2);
    CHECK((c.boundary[0].direction == 1 && c.boundary[1].direction == 1));
    CHECK(std::ranges::all_of(f.coefficient_table().numbers("standard_error"), [](double e) { return std::isfinite(e); }));
    moved += moved_back(f);
  }
  CHECK(moved > 0);
}

// The search begins beyond the point where it ends, so that it comes to the boundary from the wrong side.
TEST_CASE("fit: the direction of a boundary does not depend on the side from which the search comes") {
  int boundaries = 0;
  for (const int seed : {5, 11, 15, 18})
    for (const double u : {20.0, 22.0}) {
      CAPTURE(seed);
      CAPTURE(u);
      const auto f = lm::fit(two_smooth_model(), two_column_sample(seed, 1.0, false),
                             {.starts = {{"mu", "smooth(z)", "lambda", std::exp(u)}, {"mu", "smooth(w)", "lambda", std::exp(u)}}});
      for (const auto& b : f.certificate().boundary) {
        CHECK(b.direction == 1);
        ++boundaries;
      }
    }
  CHECK(boundaries >= 8);  // 16 when written: so far out rounding decides whether a search converges
}

TEST_CASE("fit: a standard deviation that is zero has its boundary below, from a start above or below its end") {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::random_term("id");
  for (const int seed : {4, 5, 6, 7}) {
    CAPTURE(seed);
    et::rng r(seed);
    numbers y;
    std::vector<int> id;
    labels names;
    for (int g = 0; g < 15; ++g) {
      names.push_back(std::to_string(g + 1));
      for (int i = 0; i < 8; ++i) id.push_back(g), y.push_back(r.norm());
    }
    lm::data_table t;
    t.add_column("y", std::move(y));
    t.add_factor("id", std::move(id), std::move(names));
    for (const double sd : {1.0, 1e-3, 1e-5}) {
      CAPTURE(sd);
      const auto f = lm::fit(m, t, {.starts = {{"mu", "random(id)", "sd[1]", sd}}});
      REQUIRE(f.certificate().boundary.size() == 1);
      CHECK(f.certificate().boundary[0].direction == -1);
    }
  }
}

TEST_CASE("fit: a start where the criterion is flat is said, and one where it is not is not") {
  const auto t = two_column_sample(1, 1.0, true);
  const auto flat = [&](std::vector<lm::start_value> starts) {
    const auto f = lm::fit(two_smooth_model(), t, {.starts = std::move(starts)});
    std::vector<std::string> texts;
    for (const auto& e : f.certificate().events)
      if (e.kind == lm::certificate_event_kind::flat_start) texts.push_back(e.text);
    return texts;
  };
  CHECK(flat({}).empty());
  CHECK(flat({{"mu", "smooth(z)", "lambda", 1e-2}}).empty());
  const auto far = flat({{"mu", "smooth(z)", "lambda", std::exp(20.0)}});
  REQUIRE(far.size() == 1);
  CHECK(far[0].starts_with("The start given to `lambda` of the equation of `mu`, term `smooth(z)` is where the criterion is flat"));
}

// With z in thousandths the lambda of its smooth is above that of the smooth without effect, and has an estimate.
TEST_CASE("fit: a large lambda that has an estimate is not a boundary") {
  const auto f = lm::fit(two_smooth_model(), two_column_sample(1, 1000.0, true));
  const auto& c = f.certificate();
  REQUIRE(c.state == lm::certificate_state::boundary);
  REQUIRE(c.boundary.size() == 1);
  CHECK(c.boundary[0].owner.find("smooth(w)") != std::string::npos);
}

// The tolerance is below what rounding lets the criterion show: no point of the plateau ends the search.
TEST_CASE("fit: a search that no nearer point can end stays not converged") {
  const auto f = lm::fit(random_slope_model(), straight_curve_sample(24), {.outer_tolerance = 1e-14});
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
  CHECK(f.certificate().boundary.empty());
  CHECK(moved_back(f) == 0);
  CHECK(std::ranges::all_of(f.coefficient_table().numbers("standard_error"), [](double e) { return std::isnan(e); }));
}

// The curve of one group and a curve times a number, of the differences of its coefficients. In these samples the derivatives are
// rounding before the tolerance is reached, and the last search of a trust region from a nearer point ends with ten times the
// tolerance. Newton's method reads these ends from the gradient and reaches the tolerance.
TEST_CASE("fit: a plateau whose derivatives are rounding above the tolerance ends with ten times the tolerance") {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("sex") + lm::smooth_term("age", {.dimension = 10, .by = "sex"}) +
                      lm::smooth_term("age", {.dimension = 10, .penalty = lm::difference_penalty(2), .by = "bmi"});
  long wider = 0;
  for (const int seed : {58, 367, 526, 532, 545, 563}) {
    CAPTURE(seed);
    et::rng r(seed);
    numbers age, bmi, y;
    std::vector<int> sex;
    for (int i = 0; i < 150; ++i) {
      age.push_back(18.0 + 62.0 * r.unif()), bmi.push_back(25.0 + 4.0 * r.norm()), sex.push_back(i % 2);
      y.push_back(0.8 * sex.back() + 0.05 * age.back() + 0.03 * bmi.back() * std::sin(age.back() / 12.0) + r.norm());
    }
    lm::data_table t;
    t.add_column("age", age), t.add_column("bmi", bmi), t.add_column("y", y), t.add_factor("sex", sex, {"F", "M"});
    const auto f = lm::fit(m, t, {.outer_optimizer = laplace::optimizers::trust_region_settings{}, .outer_tolerance = 3e-7});
    const auto& c = f.certificate();
    CHECK(c.state == lm::certificate_state::boundary);
    CHECK(c.boundary.size() == 2);
    CHECK(std::ranges::all_of(f.coefficient_table().numbers("standard_error"), [](double e) { return std::isfinite(e); }));
    CHECK(c.criterion_search->decrement <= c.criterion_search->tolerance);
    if (c.criterion_search->tolerance > 1.5e-6) {
      ++wider;
      CHECK(moved_back(f) == 1);
    }
  }
  CHECK(wider > 0);
}
