// What the caller of fit_break_points() can ask and read: progress and stop, held entries, and what a result or a
// refusal is about.
#include "break_point_slopes.hpp"

#include <algorithm>
#include <set>
#include <type_traits>

using namespace break_point_slopes_test;

namespace {
namespace lo = laplace::optimizers;

// a callback answers a request, or returns nothing, as the trace of an optimizer; a bool is refused when it is compiled
using progress_callback = decltype(le::break_point_fit_options::progress);
struct answers_request { lo::optimizer_request operator()(const le::break_point_progress&) const { return lo::optimizer_request::stop; } };
struct answers_bool { bool operator()(const le::break_point_progress&) const { return false; } };
struct answers_nothing { void operator()(const le::break_point_progress&) const {} };
static_assert(std::is_constructible_v<progress_callback, answers_request>);
static_assert(!std::is_constructible_v<progress_callback, answers_bool>);
static_assert(std::is_constructible_v<progress_callback, answers_nothing>);

le::break_point_fit_options without_intervals() {
  le::break_point_fit_options o = by_likelihood();
  o.level_intervals = false;
  return o;
}
}  // namespace

TEST_CASE("fit_break_points: progress, and a stop at any stage" * doctest::skip(on_device)) {
  const problem p = slopes(1002, 20, 1.0);
  const fitted plain(p, histories);
  REQUIRE(plain.r.converged);
  CHECK(plain.r.settled);
  CHECK_FALSE(plain.r.stopped);
  std::vector<le::break_point_stage> stages;
  le::break_point_fit_options o = by_likelihood();
  o.progress = [&](const le::break_point_progress& q) {
    CHECK(q.rounds > 0);
    CHECK(q.n_points > 0);
    stages.push_back(q.stage);
    return lo::optimizer_request::proceed;
  };
  const fitted followed(p, histories, o);
  CHECK(followed.r.estimate == plain.r.estimate);
  CHECK(followed.r.message == plain.r.message);
  REQUIRE(followed.r.levels.size() == 1);
  CHECK(followed.r.levels[0].upper.value == plain.r.levels[0].upper.value);
  const std::set<le::break_point_stage> seen(stages.begin(), stages.end());
  for (const auto stage : {le::break_point_stage::starts, le::break_point_stage::finish, le::break_point_stage::limits, le::break_point_stage::intervals})
    CHECK(seen.count(stage) == 1);
  for (const auto stage : seen) {
    CAPTURE(static_cast<int>(stage));
    int after = 0;
    le::break_point_fit_options q = by_likelihood();
    q.progress = [&](const le::break_point_progress& now) {
      if (now.stage == stage) after = 1;
      else if (after > 0) ++after;
      return now.stage == stage ? lo::optimizer_request::stop : lo::optimizer_request::proceed;
    };
    fitted f(p, histories, q);
    CHECK(after == 1);  // nothing runs once the caller has said stop
    CHECK(f.r.stopped);
    CHECK(says(f.r.message, "on request"));
    CHECK(f.r.levels.empty());
    CHECK(std::isfinite(f.r.log_likelihood));
    CHECK(f.r.converged == (stage == le::break_point_stage::intervals));
    if (f.r.converged) {
      CHECK(f.r.estimate == plain.r.estimate);
      CHECK(-f.c.value(search::view(f.r.estimate)) == doctest::Approx(plain.r.log_likelihood).epsilon(1e-9));
    }
  }
}

TEST_CASE("fit_break_points: a stop inside a round keeps the last accepted point" * doctest::skip(on_device)) {
  const problem p = slopes(1002, 20, 1.0);
  std::vector<double> told;
  le::break_point_fit_options o = by_likelihood();
  o.progress = [&](const le::break_point_progress& q) {
    CHECK(q.rounds == 1);  // still the first choice of the points
    told.push_back(q.log_likelihood);
    return told.size() == 3 ? lo::optimizer_request::stop : lo::optimizer_request::proceed;
  };
  fitted f(p, histories, o);
  REQUIRE(told.size() == 3);  // not called again
  CHECK(told[1] > told[0]);
  CHECK(told[2] > told[1]);
  CHECK(f.r.stopped);
  CHECK_FALSE(f.r.converged);
  CHECK(f.r.rounds == 1);
  CHECK(f.r.estimate != p.start);
  MESSAGE("MEASURE log-likelihood at the stop less the one told: " << f.r.log_likelihood - told[2]);
  // While the fit searches from the starts it tells the value by the coarse panels; measured 1.8e-5.
  CHECK(std::abs(f.r.log_likelihood - told[2]) < 1e-4);
}

TEST_CASE("fit_break_points: after the starts the value told is the one of the fit" * doctest::skip(on_device)) {
  const problem p = slopes(1002, 20, 1.0);
  for (const auto stage : {le::break_point_stage::finish, le::break_point_stage::limits}) {
    CAPTURE(static_cast<int>(stage));
    double told = 0.0;
    le::break_point_fit_options o = by_likelihood();
    o.progress = [&](const le::break_point_progress& q) {
      told = q.log_likelihood;
      return q.stage == stage ? lo::optimizer_request::stop : lo::optimizer_request::proceed;
    };
    const fitted f(p, histories, o);
    CHECK(f.r.stopped);
    MESSAGE("MEASURE log-likelihood at the stop less the one told: " << f.r.log_likelihood - told);
    CHECK(f.r.log_likelihood == doctest::Approx(told).epsilon(1e-9));
  }
}

TEST_CASE("fit_break_points: entries held at a value" * doctest::skip(on_device)) {
  // Entries: 0 to 3 the logarithms of the standard deviations, 4 and 5 level and slope, 6 the coefficient of the
  // explanatory variable of the position, 7 the change, 8 the level of the position, 9 that of the units.
  const problem p = slopes(1002, 20, 1.0);
  const fitted free(p, histories, without_intervals());
  REQUIRE(free.r.converged);
  CHECK(free.r.held.empty());
  auto o = without_intervals();
  for (const int e : {6, 8}) o.held.push_back({e, free.r.estimate[static_cast<std::size_t>(e)]});
  const fitted same(p, histories, o);
  REQUIRE(same.r.converged);
  CHECK(std::abs(same.r.log_likelihood - free.r.log_likelihood) < 1e-9);
  CHECK(same.r.held == std::vector<int>{6, 8});
  CHECK(says(same.r.message, "The entries 6, 8 were held at the values given."));
  const std::size_t A = free.r.estimate.size();
  for (const int e : {6, 8}) {
    const std::size_t a = static_cast<std::size_t>(e);
    CHECK(same.r.estimate[a] == free.r.estimate[a]);
    CHECK(std::isnan(same.r.standard_error[a]));
    CHECK(std::count(same.r.at_limit.begin(), same.r.at_limit.end(), e) == 0);
    CHECK(std::count(same.r.undetermined.begin(), same.r.undetermined.end(), e) == 0);
    for (std::size_t b = 0; b < A; ++b) CHECK(same.r.covariance_root[a * A + b] == 0.0);
  }

  // The interval of the level with a coefficient and a standard deviation held; a level held whole has none.
  le::break_point_fit_options q = by_likelihood();
  q.held = {{6, 0.0}, {3, std::log(0.7)}};
  const fitted some(p, histories, q);
  REQUIRE(some.r.converged);
  CHECK(some.r.estimate[6] == 0.0);
  CHECK(some.r.estimate[3] == std::log(0.7));
  REQUIRE(some.r.levels.size() == 1);
  const auto& l = some.r.levels[0];
  CHECK(l.lower.state == le::break_point_limit_state::found);
  CHECK(l.upper.state == le::break_point_limit_state::found);
  // The limit by its definition: a fit with the level held there loses 1.92.
  auto at = without_intervals();
  at.held = {{6, 0.0}, {3, std::log(0.7)}, {8, l.upper.value}};
  const fitted edge(p, histories, at);
  CHECK(std::abs(some.r.log_likelihood - edge.r.log_likelihood - 1.9207) < 0.005);
  // Other confidence levels, from the definition too: half the square of the normal quantile.
  for (const auto& [level, loss] : {std::pair{0.8, 0.8212}, {0.2, 0.03209}, {0.999, 5.4138}}) {
    CAPTURE(level);
    q.interval.level = level;
    const fitted other(p, histories, q);
    REQUIRE(other.r.levels.size() == 1);
    CHECK(other.r.levels[0].request.level == level);
    CHECK(says(other.r.message, level == 0.8 ? "80 per cent profile interval" : level == 0.2 ? "20 per cent" : "99.9 per cent"));
    REQUIRE(other.r.levels[0].upper.state == le::break_point_limit_state::found);
    at.held[2].value = other.r.levels[0].upper.value;
    const fitted there(p, histories, at);
    CHECK(std::abs(other.r.log_likelihood - there.r.log_likelihood - loss) < 0.005 * loss);
  }
  for (const double level : {1.0, 0.0, std::numeric_limits<double>::quiet_NaN()}) {
    q.interval.level = level;
    CHECK_THROWS_AS(fitted(p, histories, q), std::invalid_argument);
  }
  q.interval.level = 0.95;
  q.held = {{6, 0.0}, {8, 5.0}};
  CHECK(fitted(p, histories, q).r.levels.empty());

  // Two starts that differ in a held entry only are one start.
  le::break_point_fit_options two = without_intervals();
  two.held = {{8, 5.0}};
  fitted f(p, histories, two);
  auto other = p.start;
  other[8] = 7.0;
  const auto r = le::fit_break_points(f.c, {p.start, other}, two);
  CHECK(r.estimate == f.r.estimate);
  REQUIRE(r.maxima.size() == 2);
  CHECK(r.maxima[0] == r.maxima[1]);

  two.held = {{10, 0.0}};
  CHECK_THROWS_AS(le::fit_break_points(f.c, {p.start}, two), std::invalid_argument);
  two.held.clear();
  for (int a = 0; a < 10; ++a) two.held.push_back({a, 0.0});
  CHECK_THROWS_AS(le::fit_break_points(f.c, {p.start}, two), std::invalid_argument);
}

TEST_CASE("fit_break_points: what a result or a refusal is about" * doctest::skip(on_device)) {
  problem p = slopes(1002, 12, 1.0);
  p.spec.y[18 * 7 + 3] = 1e200;
  const fitted f(p, histories);
  CHECK_FALSE(f.r.converged);
  CHECK_FALSE(f.r.settled);
  CHECK(f.r.not_finite == 7);
  CHECK(f.r.sent_on == 0);

  const problem good = slopes(1002, 12, 1.0);
  const auto refusal = [&](auto change) {
    problem q = good;
    change(q);
    const le::row_model m = le::build_row_model(q.spec, 2, 4);
    try {
      le::break_point_subjects<distribs>(m, q.terms, q.laws, std::vector<le::penalty_hyperparameter>(4));
    } catch (const le::break_point_refusal& e) {
      return std::vector<int>{e.term, e.subject, e.penalty};
    }
    return std::vector<int>{};
  };
  CHECK(refusal([](problem&) {}).empty());
  CHECK(refusal([](problem& q) { q.terms.push_back(q.terms[0]), q.terms[1].predictor = 9; }) == std::vector<int>{1, -1, -1});
  CHECK(refusal([](problem& q) { q.laws[0].replicates.pop_back(); }) == std::vector<int>{-1, 11, -1});
  CHECK(refusal([](problem& q) { q.laws[0].replicates[2][0] = 0; }) == std::vector<int>{-1, -1, 0});
}
