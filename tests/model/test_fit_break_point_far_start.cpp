// fit() with a random break-point of each subject: starting coefficients fitted at the held places of each start.
#include "../../src/model/fit_setup.hpp"
#include "fit_common.hpp"

#include <laplace/model/break_point_laws.hpp>
#include <laplace/model/model_plan.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

double draw_poisson(et::rng& r, double mean) {
  int y = 0;
  while (mean > 0.0) {
    const double piece = std::min(mean, 10.0);
    const double limit = std::exp(-piece);
    for (double p = r.unif(); p > limit; p *= r.unif()) ++y;
    mean -= piece;
  }
  return static_cast<double>(y);
}

lm::data_table counts(double constant = 2.0) {
  et::rng r(4);
  numbers t_col, y;
  std::vector<int> subject;
  labels names;
  for (int g = 0; g < 15; ++g) {
    names.push_back("s" + std::to_string(g));
    const double pos = 0.5 + 0.08 * r.norm();
    for (int j = 0; j < 25; ++j) {
      const double t = static_cast<double>(j) / 24.0;
      const double eta = constant + 0.5 * t + 4.0 * std::max(t - pos, 0.0);
      t_col.push_back(t);
      y.push_back(draw_poisson(r, std::exp(eta)));
      subject.push_back(g);
    }
  }
  lm::data_table table;
  table.add_column("t", std::move(t_col));
  table.add_column("y", std::move(y));
  table.add_factor("id", std::move(subject), std::move(names));
  return table;
}

lm::model_description slope_model(int count = 1) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("t") +
                      lm::break_point_term("t", {.kind = lm::slope_change, .count = count})
                          .position(lm::intercept_term() + lm::random_term("id"));
  return m;
}

numbers start_u(const lm::detail_fit::fit_setup& s) {
  const auto C = static_cast<std::size_t>(s.lowered.spec.n_global);
  numbers u = s.hyper_start;
  u.insert(u.end(), s.starts.front().begin(), s.starts.front().begin() + static_cast<std::ptrdiff_t>(C));
  return u;
}

std::size_t coord_index(const lm::detail_fit::fit_setup& s, const std::string& equation, const std::string& term,
                        const std::string& label) {
  const auto& coords = s.lowered.coordinates;
  for (std::size_t c = 0; c < coords.size(); ++c)
    if (coords[c].equation == equation && coords[c].term == term && coords[c].label == label) return c;
  FAIL("no such coordinate");
  return 0;
}

}  // namespace

TEST_CASE("fit: a break-point of each subject with large counts" * doctest::test_suite("slow")) {
  if (!lm::find_break_point_solver("poisson")) return;
  const lm::data_table t = counts();
  const lm::model_description m = slope_model();
  lm::fit_options o;
  o.break_points = lm::break_point_fit_settings{.points = 1024, .places = 2, .intervals = false};
  int calls = 0;
  int max_iteration = 0;
  const lm::fitted_model f = lm::fit(m, t, o, [&](const lm::fit_progress& p) {
    ++calls;
    max_iteration = std::max(max_iteration, p.iteration);
    return lm::fit_request::proceed;
  });
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  CHECK(calls > 0);
  CHECK(f.certificate().starts_tried == 2);
  CHECK(max_iteration <= 40);
  const double pos = coefficient(f, "mu.position[1]", "intercept");
  const double pos_se = coefficient(f, "mu.position[1]", "intercept", "standard_error");
  const double chg = coefficient(f, "mu.change[1]", "intercept");
  const double chg_se = coefficient(f, "mu.change[1]", "intercept", "standard_error");
  CHECK(std::abs(pos - 0.5) <= 4.0 * pos_se);
  CHECK(std::abs(chg - 4.0) <= 4.0 * chg_se);
}

TEST_CASE("fit: the starts at held places") {
  if (!lm::find_break_point_solver("poisson")) return;
  const lm::data_table t = counts();
  const lm::model_description m = slope_model();

  {
    const lm::fit_options o;
    const lm::model_plan plan = lm::check(m, t, o);
    const lm::detail_fit::fit_setup s = lm::detail_fit::prepare_fit(m, t, plan, o);
    const std::size_t H = s.penalties.coordinates.size();
    const std::size_t pos_c = coord_index(s, "mu.position[1]", "intercept", "intercept");
    const std::size_t chg_c = coord_index(s, "mu.change[1]", "intercept", "intercept");

    numbers u = start_u(s);
    u[H + pos_c] = 0.5;
    const numbers before = u;
    REQUIRE(lm::detail_fit::start_at_held_places(s, {}, true, {}, u));
    for (std::size_t a = 0; a < H; ++a) CHECK(u[a] == before[a]);
    CHECK(u[H + pos_c] == before[H + pos_c]);
    CHECK(u[H + chg_c] > 3.0);
    CHECK(u[H + chg_c] < 5.0);
  }

  {
    lm::fit_options o;
    o.starts = {{"mu", "linear(t)", "t", 0.25}};
    const lm::model_plan plan = lm::check(m, t, o);
    const lm::detail_fit::fit_setup s = lm::detail_fit::prepare_fit(m, t, plan, o);
    const std::size_t H = s.penalties.coordinates.size();
    const std::size_t lin_c = coord_index(s, "mu", "linear(t)", "t");
    const std::size_t pos_c = coord_index(s, "mu.position[1]", "intercept", "intercept");

    numbers u = start_u(s);
    u[H + pos_c] = 0.5;
    REQUIRE(u[H + lin_c] == 0.25);
    REQUIRE(lm::detail_fit::start_at_held_places(s, o.starts, true, {}, u));
    CHECK(u[H + lin_c] == 0.25);
  }
}

TEST_CASE("fit: a start near the data stays as it is") {
  if (!lm::find_break_point_solver("poisson")) return;
  const lm::data_table t = counts(-4.0);
  const lm::model_description m = slope_model();
  const lm::fit_options o;
  const lm::model_plan plan = lm::check(m, t, o);
  const lm::detail_fit::fit_setup s = lm::detail_fit::prepare_fit(m, t, plan, o);
  numbers u = start_u(s);
  u[s.penalties.coordinates.size() + coord_index(s, "mu.position[1]", "intercept", "intercept")] = 0.5;
  const numbers before = u;
  CHECK_FALSE(lm::detail_fit::start_at_held_places(s, {}, true, {}, u));
  CHECK(u == before);
}

TEST_CASE("fit: a place without rows after it keeps its start") {
  if (!lm::find_break_point_solver("poisson")) return;
  const lm::data_table t = counts();

  {
    const lm::model_description m = slope_model();
    const lm::fit_options o;
    const lm::model_plan plan = lm::check(m, t, o);
    const lm::detail_fit::fit_setup s = lm::detail_fit::prepare_fit(m, t, plan, o);
    const std::size_t H = s.penalties.coordinates.size();
    const std::size_t pos_c = coord_index(s, "mu.position[1]", "intercept", "intercept");

    numbers u = start_u(s);
    u[H + pos_c] = 1.0;
    const numbers before = u;
    CHECK_FALSE(lm::detail_fit::start_at_held_places(s, {}, true, {}, u));
    CHECK(u == before);
  }

  {
    const lm::model_description m = slope_model(2);
    const lm::fit_options o;
    const lm::model_plan plan = lm::check(m, t, o);
    const lm::detail_fit::fit_setup s = lm::detail_fit::prepare_fit(m, t, plan, o);
    const std::size_t H = s.penalties.coordinates.size();
    const std::size_t pos1 = coord_index(s, "mu.position[1]", "intercept", "intercept");
    const std::size_t pos2 = coord_index(s, "mu.position[2]", "intercept", "intercept");

    numbers u = start_u(s);
    u[H + pos1] = 0.5;
    u[H + pos2] = 0.5;
    const numbers before = u;
    CHECK_FALSE(lm::detail_fit::start_at_held_places(s, {}, true, {}, u));
    CHECK(u == before);
  }
}

TEST_CASE("fit: zeros and ones that a place separates") {
  if (!lm::find_break_point_solver("bernoulli")) return;
  numbers t_col, y;
  std::vector<int> subject;
  labels names;
  for (int g = 0; g < 15; ++g) {
    names.push_back("s" + std::to_string(g));
    for (int j = 0; j < 25; ++j) {
      const double t = static_cast<double>(j) / 24.0;
      t_col.push_back(t);
      y.push_back(t > 0.5 ? 1.0 : 0.0);
      subject.push_back(g);
    }
  }
  lm::data_table table;
  table.add_column("t", std::move(t_col));
  table.add_column("y", std::move(y));
  table.add_factor("id", std::move(subject), std::move(names));

  lm::model_description m;
  m.response("y", lm::named_distrib("bernoulli"));
  m.parameter("mu") = lm::intercept_term() +
                      lm::break_point_term("t", {.kind = lm::jump_change})
                          .position(lm::intercept_term() + lm::random_term("id"));
  const lm::fit_options o;
  const lm::model_plan plan = lm::check(m, table, o);
  const lm::detail_fit::fit_setup s = lm::detail_fit::prepare_fit(m, table, plan, o);
  const std::size_t H = s.penalties.coordinates.size();
  const std::size_t pos_c = coord_index(s, "mu.position[1]", "intercept", "intercept");

  numbers u = start_u(s);
  u[H + pos_c] = 0.5;
  const numbers before = u;
  CHECK_FALSE(lm::detail_fit::start_at_held_places(s, {}, true, {}, u));
  CHECK(u == before);
}

TEST_CASE("fit: a stop request in the first fits") {
  if (!lm::find_break_point_solver("poisson")) return;
  const lm::data_table t = counts();
  const lm::model_description m = slope_model();
  lm::fit_options o;
  o.break_points = lm::break_point_fit_settings{.intervals = false};
  int calls = 0;
  lm::fit_phase phase = lm::fit_phase::criterion_search;
  const lm::fitted_model f = lm::fit(m, t, o, [&](const lm::fit_progress& p) {
    ++calls;
    phase = p.phase;
    return lm::fit_request::stop;
  });
  CHECK(calls == 1);
  CHECK(phase == lm::fit_phase::break_point_starts);
  CHECK(f.certificate().stopped_by_request);
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
}
