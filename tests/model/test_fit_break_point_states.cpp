// fit() with a break-point term: progress, stopping, non-convergence, boundary, held coefficients, and option refusals.
#include "on_device.hpp"
#include "../../src/model/fit_setup.hpp"
#include "break_point_exact.hpp"
#include "fit_common.hpp"

#include <laplace/model/break_point_laws.hpp>
#include <laplace/model/model_plan.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;
using namespace break_point_exact;

namespace {

struct data {
  jump_data jumps;
  lm::data_table table;
  lm::model_description model;
};

const data& small() {
  static const data d = [] {
    jump_data j = simulate_jumps(
        24, 10, 201, [](et::rng& r, double eta) { return eta + 0.6 * r.norm(); }, 1.0, 1.5, 5.0, 1.0);
    lm::data_table t = table_of(j);
    return data{std::move(j), std::move(t), jump_model(lm::named_distrib("gaussian1"))};
  }();
  return d;
}

jump_data counts() {
  const auto draw = [](et::rng& r, double eta) {
    const double limit = std::exp(-std::exp(eta));
    int y = 0;
    for (double p = r.unif(); p > limit; p *= r.unif()) ++y;
    return static_cast<double>(y);
  };
  return simulate_jumps(12, 10, 202, draw, 0.5, 1.0, 5.0, 1.0);
}

void check_option_refused(const lm::model_description& m, const lm::data_table& t, const lm::fit_options& o,
                          code expected) {
  try {
    (void)lm::check(m, t, o);
    FAIL("nothing was refused");
  } catch (const lm::model_validation_error& e) {
    REQUIRE(!e.errors().empty());
    CHECK(e.errors()[0].code() == expected);
  }
}

}  // namespace

TEST_CASE("fit: break-point progress callback can stop the fit or throw" * doctest::skip(on_device)) {
  const data& d = small();

  int calls = 0;
  const lm::fitted_model f = lm::fit(d.model, d.table, {}, [&](const lm::fit_progress&) {
    return ++calls == 3 ? lm::fit_request::stop : lm::fit_request::proceed;
  });
  CHECK(calls == 3);
  CHECK(f.certificate().stopped_by_request);
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
  CHECK(f.certificate().reason.starts_with("The progress function asked to stop the fit."));
  for (const double se : f.coefficient_table().numbers("standard_error")) CHECK(std::isnan(se));
  for (const double se : f.hyper_table().numbers("standard_error")) CHECK(std::isnan(se));
  REQUIRE(f.certificate().criterion_search.has_value());
  CHECK(f.certificate().criterion_search->status == "stopped_by_request");

  const lm::fitted_model g = lm::fit(d.model, d.table, {}, [](const lm::fit_progress& p) {
    return p.phase == lm::fit_phase::break_point_intervals ? lm::fit_request::stop : lm::fit_request::proceed;
  });
  CHECK(g.certificate().stopped_by_request);
  CHECK(g.certificate().state == lm::certificate_state::converged);
  const lm::result_table& bp = g.break_point_table();
  CHECK((bp.text("lower_state")[0] == "not_computed" || bp.text("upper_state")[0] == "not_computed"));

  CHECK_THROWS_WITH_AS(
      lm::fit(d.model, d.table, {},
              [](const lm::fit_progress&) -> lm::fit_request { throw std::invalid_argument("mine"); }),
      "mine", std::invalid_argument);
}

TEST_CASE("fit: break-point progress phases and bit-identical estimates" * doctest::skip(on_device)) {
  const data& d = small();
  std::vector<lm::fit_progress> seen;
  const lm::fitted_model f = lm::fit(d.model, d.table, {}, [&](const lm::fit_progress& p) {
    seen.push_back(p);
    return lm::fit_request::proceed;
  });
  const lm::fitted_model g = lm::fit(d.model, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const auto saw = [&](lm::fit_phase phase) {
    return std::ranges::any_of(seen, [&](const lm::fit_progress& p) { return p.phase == phase; });
  };
  CHECK(saw(lm::fit_phase::break_point_starts));
  CHECK(saw(lm::fit_phase::break_point_search));
  CHECK(saw(lm::fit_phase::break_point_intervals));
  for (const lm::fit_progress& p : seen)
    if (p.phase != lm::fit_phase::break_point_intervals) CHECK(p.iteration >= 1);

  CHECK(f.log_likelihood().value == g.log_likelihood().value);
  CHECK(f.coefficient_table().numbers("estimate") == g.coefficient_table().numbers("estimate"));
  CHECK(f.hyper_table().numbers("estimate") == g.hyper_table().numbers("estimate"));
}

TEST_CASE("fit: break-point weighted points not converged when too few points are allowed" * doctest::skip(on_device)) {
  if (!lm::find_break_point_solver("poisson")) return;
  const jump_data d = counts();
  lm::fit_options o;
  o.break_points = lm::break_point_fit_settings{.points = 32, .max_points = 32, .tolerance = 1e-9, .places = 2, .intervals = false};
  o.iteration_budget = 4;
  const lm::fitted_model f = lm::fit(jump_model(lm::named_distrib("poisson")), table_of(d), o);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
  const std::string& reason = f.certificate().reason;
  CHECK(reason.find("above the limit of") != std::string::npos);
  CHECK(reason.find("32 for each subject") != std::string::npos);
  CHECK(reason.find("standard errors") != std::string::npos);
  CHECK(reason.find("`id`") != std::string::npos);
  CHECK(reason.find("did not settle either") != std::string::npos);
  CHECK(reason.find("fewer effects by subject") != std::string::npos);
  CHECK(std::ranges::any_of(f.certificate().events,
                            [](const auto& e) { return e.name == "standard_errors_depend_on_points"; }));
  REQUIRE(f.certificate().criterion_search.has_value());
  CHECK(f.certificate().criterion_search->status == "not_settled");
  for (const double se : f.coefficient_table().numbers("standard_error")) CHECK(std::isnan(se));
  for (const double se : f.hyper_table().numbers("standard_error")) CHECK(std::isnan(se));
  CHECK(f.break_point_table().text("lower_state")[0] == "not_computed");
  CHECK(f.break_point_table().text("upper_state")[0] == "not_computed");
  CHECK(std::isnan(f.break_point_table().numbers("standard_error")[0]));
  for (const double sd : f.subject_break_points().numbers("position_standard_deviation")) CHECK(std::isnan(sd));

  o.iteration_budget = 1;
  const lm::fitted_model one = lm::fit(jump_model(lm::named_distrib("poisson")), table_of(d), o);
  CHECK(one.certificate().state == lm::certificate_state::not_converged);
  CHECK(one.certificate().criterion_search->iterations < f.certificate().criterion_search->iterations);
}

TEST_CASE("fit: break-point variance at the boundary" * doctest::skip(on_device)) {
  // a change of slope at the same place in every subject: a jump would leave the average position free between two rows
  et::rng r(204);
  jump_data bd{24, 10, {}, {}, {}};
  for (int g = 0; g < 24; ++g) {
    for (int j = 0; j < 10; ++j) {
      const double z = static_cast<double>(j) + r.unif();
      const double eta = 1.0 + 0.2 * z + std::max(z - 5.0, 0.0);
      bd.z.push_back(z);
      bd.y.push_back(eta + 0.6 * r.norm());
      bd.subject.push_back(g);
    }
  }
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("z") +
                      lm::break_point_term("z").position(lm::intercept_term() + lm::random_term("id"));
  const lm::fitted_model f = lm::fit(m, table_of(bd));
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::boundary);
  REQUIRE(f.certificate().boundary.size() == 1);
  CHECK(f.certificate().boundary[0].name == f.hyper_table().text("name")[0]);
  CHECK(f.hyper_table().text("state")[0] == "boundary");
  CHECK(std::isnan(f.hyper_table().numbers("standard_error")[0]));
  CHECK(std::isnan(f.hyper_table().numbers("free_standard_error")[0]));
  for (const double se : f.coefficient_table().numbers("standard_error")) CHECK(std::isfinite(se));
}

TEST_CASE("fit: break-point fit with a held change coefficient" * doctest::skip(on_device)) {
  const data& d = small();
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() +
                      lm::break_point_term("z", {.kind = lm::jump_change})
                          .position(lm::intercept_term() + lm::random_term("id"))
                          .change(lm::intercept_term().hold(1.5));

  const lm::fitted_model f_free = lm::fit(d.model, d.table);
  const lm::fitted_model f_held = lm::fit(m, d.table);
  CAPTURE(f_held.certificate().reason);
  REQUIRE(f_held.certificate().state == lm::certificate_state::converged);

  const lm::result_table& coefs = f_held.coefficient_table();
  const std::size_t row = row_of(coefs, {{"equation", "mu.change[1]"}, {"label", "intercept"}});
  CHECK(coefs.numbers("estimate")[row] == 1.5);
  CHECK(coefs.text("role")[row] == "held");
  CHECK(std::isnan(coefs.numbers("standard_error")[row]));
  CHECK(f_held.log_likelihood().value <= f_free.log_likelihood().value + 1e-6);
  CHECK(f_held.information_criterion_table().numbers("degrees_of_freedom") == numbers{4.0, 4.0});
}

TEST_CASE("fit: a break-point without a start begins at the middle of its variable when another has one") {
  const data& d = small();
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() +
                      lm::break_point_term("z", {.count = 2}).position(lm::intercept_term() + lm::random_term("id"));
  lm::fit_options o;
  o.starts = {{"mu.position[1]", "intercept", "intercept", 2.0}};
  const lm::model_plan plan = lm::check(m, d.table, o);
  CHECK(std::ranges::find(plan.counts, "starts", &lm::planned_count::what)->count == 1);
  const lm::detail_fit::fit_setup s = lm::detail_fit::prepare_fit(m, d.table, plan, o);
  const auto [lo, hi] = std::ranges::minmax_element(d.jumps.z);
  int positions = 0;
  for (const auto& k : s.lowered.break_points.at(0).constants) {  // each break-point has a change, then a position
    if (k.effect % 2 == 0) continue;
    ++positions;
    CHECK(s.starts.front()[static_cast<std::size_t>(k.coordinate)] == (k.effect == 1 ? 2.0 : 0.5 * (*lo + *hi)));
  }
  CHECK(positions == 2);
}

TEST_CASE("fit: break-point places and memory" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model three =
      lm::fit(d.model, d.table, {.break_points = lm::break_point_fit_settings{.places = 3, .intervals = false}});
  CHECK(three.certificate().starts_tried == 3);

  if (!lm::find_break_point_solver("poisson")) return;
  // enough for the block of the coefficients, which the plan counts, and too little for the points
  const lm::model_error e = error_of(
      [&] { (void)lm::fit(jump_model(lm::named_distrib("poisson")), table_of(counts()), {.memory_limit = 300000}); });
  CAPTURE(e.what());
  CHECK(e.code() == code::capacity_exceeded);
  CHECK(std::string(e.what()).find("the points of the subjects take more than the option `memory_limit` allows") !=
        std::string::npos);
}

TEST_CASE("fit: break-point option refusals from check()") {
  const data& d = small();
  check_option_refused(d.model, d.table, {.outer_tolerance = 1e-6}, code::not_applicable);
  check_option_refused(d.model, d.table, {.seed = 1}, code::not_applicable);
  check_option_refused(
      d.model, d.table,
      {.break_points = lm::break_point_fit_settings{
           .interval = {le::wald_statistic{.reference = le::wald_reference::satterthwaite}, 0.95, 30}}},
      code::not_applicable);
  check_option_refused(d.model, d.table, {.break_points = lm::break_point_fit_settings{.points = 8}},
                       code::invalid_number);

  lm::model_description linear;
  linear.response("y", lm::named_distrib("gaussian1"));
  linear.parameter("mu") = lm::intercept_term() + lm::linear_term("z");
  check_option_refused(linear, d.table, {.break_points = lm::break_point_fit_settings{}}, code::not_applicable);
}
