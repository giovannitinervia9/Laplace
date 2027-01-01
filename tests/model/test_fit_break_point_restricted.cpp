// fit() of a model with one break-point of each subject by restricted likelihood, against the closed form of a jump at a
// random position: the log-likelihood is a sum of normal probabilities, and the Laplace approximation needs only its
// maximum and its second derivatives in the coefficients of the mean.
#include "on_device.hpp"
#include "break_point_exact.hpp"
#include "fit_common.hpp"
#include "save_common.hpp"

#include <laplace/model/fit_comparison.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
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

double gaussian_log_density(double y, double eta, double other) {
  const double sigma = std::exp(other);
  const double z = (y - eta) / sigma;
  return -other - 0.5 * std::log(2.0 * std::numbers::pi) - 0.5 * z * z;
}

lm::fit_options restricted() { return {.method = lm::fit_method::marginal_laplace}; }

// minus the second derivatives of f, by differences of step h
template <class F>
numbers minus_hessian(const F& f, const numbers& at, double h) {
  const std::size_t n = at.size();
  numbers out(n * n);
  const auto moved = [&](std::size_t a, double da, std::size_t b, double db) {
    numbers q = at;
    q[a] += da, q[b] += db;
    return f(q);
  };
  const double centre = f(at);
  for (std::size_t a = 0; a < n; ++a) {
    out[a * n + a] = -(moved(a, h, a, 0.0) - 2.0 * centre + moved(a, -h, a, 0.0)) / (h * h);
    for (std::size_t b = 0; b < a; ++b)
      out[a * n + b] = out[b * n + a] =
          -(moved(a, h, b, h) - moved(a, h, b, -h) - moved(a, -h, b, h) + moved(a, -h, b, -h)) / (4.0 * h * h);
  }
  return out;
}

// The order of the numbers is that of exact_subject(): log s, base, change, position, log sigma. The first and the last are
// given; the other three are integrated.
struct restricted_value {
  double value;
  numbers b;           // where the log-likelihood has its maximum, given the two
  numbers covariance;  // of b, given the two
};

restricted_value exact_restricted(const jump_data& d, const numbers& p) {
  const exact_maximum m = maximize_exact(d, p, {0, 4}, gaussian_log_density);
  const auto of_b = [&](const numbers& b) {
    return exact_log_likelihood(d, {p[0], b[0], b[1], b[2], p[4]}, gaussian_log_density);
  };
  restricted_value out{0.0, {m.p[1], m.p[2], m.p[3]}, {}};
  const numbers H = minus_hessian(of_b, out.b, 1e-4);
  REQUIRE(break_point_exact::detail::invert_matrix(H, 3, out.covariance));
  const double det = H[0] * (H[4] * H[8] - H[5] * H[7]) - H[1] * (H[3] * H[8] - H[5] * H[6]) + H[2] * (H[3] * H[7] - H[4] * H[6]);
  out.value = m.log_likelihood + 1.5 * std::log(2.0 * std::numbers::pi) - 0.5 * std::log(det);
  return out;
}

std::string role_of(const lm::fitted_model& f, const std::string& equation) {
  const auto& t = f.coefficient_table();
  return t.text("role")[row_of(t, {{"equation", equation}, {"label", "intercept"}})];
}

}  // namespace

TEST_CASE("fit: one jump of each subject by restricted likelihood against its closed form" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table, restricted());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.certificate().reason == "The restricted likelihood has a maximum at the estimate.");
  CHECK(f.criterion().kind == lm::criterion_kind::restricted_likelihood);
  CHECK(f.log_likelihood().kind == lm::likelihood_kind::marginal_numerical);
  CHECK(f.criterion().value == -f.log_likelihood().value);

  const std::array<std::string, 3> equations{"mu", "mu.change[1]", "mu.position[1]"};
  numbers p{f.hyper_table().numbers("free_estimate")[0]};
  for (const std::string& e : equations) p.push_back(coefficient(f, e, "intercept"));
  p.push_back(coefficient(f, "sigma", "intercept"));
  const restricted_value exact = exact_restricted(d.jumps, p);
  check_close("restricted log-likelihood", f.log_likelihood().value, exact.value, 1e-7);
  for (std::size_t i = 0; i < 3; ++i) check_close("coefficient of " + equations[i], p[i + 1], exact.b[i], 1e-6);

  // the two numbers on the criterion are at its maximum, and the standard errors are those of its second derivatives
  constexpr double k = 0.02;
  const auto at = [&](const numbers& u) { return exact_restricted(d.jumps, {u[0], p[1], p[2], p[3], u[1]}); };
  const numbers u{p[0], p[4]};
  numbers V;
  REQUIRE(break_point_exact::detail::invert_matrix(minus_hessian([&](const numbers& v) { return at(v).value; }, u, k), 2, V));
  const std::array<restricted_value, 2> up{at({u[0] + k, u[1]}), at({u[0], u[1] + k})};
  const std::array<restricted_value, 2> down{at({u[0] - k, u[1]}), at({u[0], u[1] - k})};
  const auto slope = [&](std::size_t a) { return (up[a].value - down[a].value) / (2.0 * k); };
  for (std::size_t a = 0; a < 2; ++a)
    check_close("step to the maximum, in standard errors", (V[a * 2] * slope(0) + V[a * 2 + 1] * slope(1)) / std::sqrt(V[a * 3]), 0.0, 0.01);
  for (std::size_t i = 0; i < 3; ++i) {
    const auto move = [&](std::size_t a) { return (up[a].b[i] - down[a].b[i]) / (2.0 * k); };
    double v = exact.covariance[i * 4];
    for (std::size_t a = 0; a < 2; ++a)
      for (std::size_t b = 0; b < 2; ++b) v += move(a) * V[a * 2 + b] * move(b);
    check_close("standard error of " + equations[i], coefficient(f, equations[i], "intercept", "standard_error") / std::sqrt(v), 1.0, 1e-4);
  }
  check_close("standard error of log s", f.hyper_table().numbers("free_standard_error")[0] / std::sqrt(V[0]), 1.0, 1e-3);
  check_close("standard error of log sigma", coefficient(f, "sigma", "intercept", "standard_error") / std::sqrt(V[3]), 1.0, 1e-3);

  for (const std::string& e : equations) CHECK(role_of(f, e) == "integrated");
  CHECK(role_of(f, "sigma") == "on_criterion");
  CHECK(f.criterion_covariance().names.row_count() == 5);

  REQUIRE(f.certificate().break_points.has_value());
  const lm::break_point_integration& i = *f.certificate().break_points;
  MESSAGE("error of the Laplace approximation " << i.laplace_error << " (" << i.laplace_error_deviation << "), share "
                                                << i.laplace_effective_share);
  CHECK(i.merged_histories);
  CHECK(std::fabs(i.laplace_error) <= 0.5);
  CHECK(i.laplace_error_deviation > 0.0);
  CHECK(i.laplace_effective_share > 0.0);
  CHECK(i.laplace_effective_share <= 1.0);
  const bool reported = std::ranges::any_of(f.certificate().events, [](const lm::certificate_event& e) {
    return e.name == "restricted_likelihood_inexact";
  });
  CHECK(reported == (std::fabs(i.laplace_error) > 0.1 || i.laplace_effective_share < 0.1));

  const lm::result_table ic = f.information_criterion_table();
  CHECK(ic.text("criterion") == labels{"marginal_aic", "marginal_bic"});
  CHECK(ic.numbers("degrees_of_freedom") == numbers{5.0, 5.0});
  CHECK(ic.numbers("value")[0] == 10.0 - 2.0 * f.log_likelihood().value);

  const lm::result_table& bp = f.break_point_table();
  CHECK(bp.numbers("position")[0] == p[3]);
  check_close("standard error of the position", bp.numbers("standard_error")[0],
              coefficient(f, "mu.position[1]", "intercept", "standard_error"), 1e-12);
  CHECK(bp.text("note")[0].find("The interval is by maximum likelihood") != std::string::npos);

  // the curve of the average subject: nothing before the position, the jump and its error after it
  lm::data_table grid;
  grid.add_column("z", numbers{p[3] - 1.0, p[3] + 1.0});
  const lm::result_table curve = f.term_table("mu", "break_point(z)", grid);
  CHECK(curve.numbers("estimate") == numbers{0.0, p[2]});
  check_close("error of a jump", curve.numbers("standard_error")[1], coefficient(f, "mu.change[1]", "intercept", "standard_error"),
              1e-12);
}

TEST_CASE("fit: the restricted likelihood of a break-point: a change on the criterion, Wald intervals, saved" * doctest::skip(on_device)) {
  const data& d = small();
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::break_point_term("z", {.kind = lm::jump_change})
                                                 .change(lm::intercept_term().role(lm::coordinate_role::on_criterion))
                                                 .position(lm::intercept_term() + lm::random_term("id"));
  lm::fit_options o = restricted();
  o.break_points = lm::break_point_fit_settings{.interval = {le::wald_statistic{}, 0.9, 30}};
  const lm::fitted_model f = lm::fit(m, d.table, o), all = lm::fit(d.model, d.table, o);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  CHECK(role_of(f, "mu.change[1]") == "on_criterion");
  CHECK(role_of(f, "mu") == "integrated");
  CHECK(std::fabs(f.criterion().value - all.criterion().value) > 1e-3);

  const lm::result_table& bp = f.break_point_table();
  const double position = bp.numbers("position")[0], error = bp.numbers("standard_error")[0];
  CHECK(std::fabs(bp.numbers("lower")[0] - (position - 1.6448536269514722 * error)) <= 1e-9);
  CHECK(std::fabs(bp.numbers("upper")[0] - (position + 1.6448536269514722 * error)) <= 1e-9);
  CHECK(bp.text("note")[0].empty());

  save_test::check_saved(f, &d.table);
  const lm::fitted_model back = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  CHECK(back.criterion().kind == lm::criterion_kind::restricted_likelihood);
  const lm::break_point_integration &a = *f.certificate().break_points, &b = *back.certificate().break_points;
  CHECK(a.laplace_error == b.laplace_error);
  CHECK(a.laplace_error_deviation == b.laplace_error_deviation);
  CHECK(a.laplace_effective_share == b.laplace_effective_share);

  // fits by the two criteria, or that integrate other coefficients, have no marginal criteria in common
  const lm::fitted_model ml = lm::fit(d.model, d.table);
  const lm::result_table t = lm::information_criterion_comparison({{"all", all}, {"change", f}, {"ml", ml}});
  CHECK(!std::isnan(t.numbers("marginal_aic")[0]));
  CHECK(t.text("no_marginal_because")[1].find("only one of the two fits integrates") != std::string::npos);
  CHECK(t.text("no_marginal_because")[2] == "the fits do not minimize the same kind of criterion");

  // by default the criterion is the likelihood
  CHECK(ml.criterion().kind == lm::criterion_kind::marginal_likelihood);
  CHECK(std::isnan(ml.certificate().break_points->laplace_error));
  CHECK(role_of(ml, "mu") == "on_criterion");
  CHECK(ml.break_point_table().text("note")[0].empty());
}

TEST_CASE("fit: the restricted likelihood where the position hardly varies or the change is small" * doctest::skip(on_device)) {
  const auto fit_of = [](int subjects, int rows, std::uint64_t seed, double change) {
    const jump_data d = simulate_jumps(
        subjects, rows, seed, [](et::rng& r, double eta) { return eta + 0.6 * r.norm(); }, 1.0, change, 5.0, 1.0);
    return lm::fit(jump_model(lm::named_distrib("gaussian1")), table_of(d), restricted());
  };
  const auto has = [](const lm::fitted_model& f, const std::string& event) {
    return std::ranges::any_of(f.certificate().events, [&](const lm::certificate_event& e) { return e.name == event; });
  };
  {  // an error between 0.1 and 0.5 is reported, and the fit converged
    const lm::fitted_model f = fit_of(8, 8, 1011, 1.0);
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    CHECK(f.certificate().break_points->laplace_error > 0.1);
    CHECK(has(f, "restricted_likelihood_inexact"));
  }
  {  // above 0.5 the end of the search is not used, and the reason gives the error
    const lm::fitted_model f = fit_of(8, 8, 1003, 1.0);
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().state == lm::certificate_state::not_converged);
    CHECK(f.certificate().reason.find("has an end that is not used") != std::string::npos);
    CHECK(f.certificate().reason.find("off by -0.5") != std::string::npos);
    CHECK(f.certificate().reason.find("above the limit of 0.5") != std::string::npos);
    CHECK(f.criterion().kind == lm::criterion_kind::marginal_likelihood);
    CHECK(has(f, "restricted_likelihood_not_computed"));
    CHECK(std::isnan(f.certificate().break_points->laplace_error));
    const jump_data d = simulate_jumps(
        8, 8, 1003, [](et::rng& r, double eta) { return eta + 0.6 * r.norm(); }, 1.0, 1.0, 5.0, 1.0);
    const lm::fitted_model ml = lm::fit(jump_model(lm::named_distrib("gaussian1")), table_of(d));
    CHECK(coefficient(f, "mu", "intercept", "estimate") == coefficient(ml, "mu", "intercept", "estimate"));
    CHECK(f.criterion().value == ml.criterion().value);
  }
  {  // trials refused by the nodes of a round: the next one starts from the lowest value found, and the search ends
    const lm::fitted_model f = fit_of(8, 8, 1016, 1.0);
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    CHECK(f.criterion().kind == lm::criterion_kind::restricted_likelihood);
  }
  {  // where it cannot be computed at the start of its search, the estimates are those of maximum likelihood
    const lm::fitted_model f = fit_of(8, 8, 1048, 1.0);
    CHECK(f.certificate().state == lm::certificate_state::not_converged);
    CHECK(f.criterion().kind == lm::criterion_kind::marginal_likelihood);
    CHECK(has(f, "restricted_likelihood_not_computed"));
    CHECK(std::isnan(f.certificate().break_points->laplace_error));
  }
}

TEST_CASE("fit: the restricted likelihood of a break-point by weighted points, and a stop" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const data& d = small();
  const auto by_points = [&](const lm::random_term_options& effects, bool in_sigma) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::break_point_term("z", {.kind = lm::jump_change})
                                                   .position(lm::intercept_term() + lm::random_term("id", effects));
    if (in_sigma) m.parameter("sigma") = lm::intercept_term() + lm::random_term("id");
    lm::fit_options o = restricted();
    o.break_points = lm::break_point_fit_settings{.points = 512, .max_points = 512, .intervals = false};
    const lm::fitted_model f = lm::fit(m, d.table, o);
    MESSAGE("MEASURE by points: " << f.certificate().reason_code << " | " << f.certificate().reason << " | "
                                  << f.certificate().break_points->laplace_error << " " << f.certificate().break_points->numerical_error);
    CHECK_FALSE(f.certificate().break_points->merged_histories);
    CHECK(f.criterion().kind == lm::criterion_kind::restricted_likelihood);
    CHECK(std::isfinite(f.log_likelihood().value));
    CHECK(std::abs(f.certificate().break_points->laplace_error) < 0.1);
    CHECK(f.certificate().break_points->numerical_error <= 0.1);
    return f;
  };
  const lm::fitted_model student = by_points({.law = lm::named_distrib("student_t1").hold("mu", 0.0).hold("nu", 5.0)}, false);
  CHECK(student.certificate().state == lm::certificate_state::converged);
  // the units of a subject vary as those of the others here: the standard deviation of the effect in sigma goes to zero
  // (its logarithm is flat below -3). The certificate is not checked: with so few points it can miss that limit.
  CHECK(by_points({}, true).hyper_table().numbers("free_estimate")[0] < -3.0);

  // a stop during the second search, which comes after the intervals by maximum likelihood
  bool intervals = false;
  const lm::fitted_model f = lm::fit(d.model, d.table, restricted(), [&](const lm::fit_progress& p) {
    intervals = intervals || p.phase == lm::fit_phase::break_point_intervals;
    return intervals && p.phase == lm::fit_phase::break_point_search ? lm::fit_request::stop : lm::fit_request::proceed;
  });
  CHECK(intervals);
  CHECK(f.certificate().stopped_by_request);
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
  CHECK(std::isnan(f.certificate().break_points->laplace_error));
}
