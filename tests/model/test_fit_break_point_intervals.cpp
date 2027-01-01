// confidence_intervals() of models with break-points of each subject, against the likelihood in closed form of a jump at a
// random position.
#include "on_device.hpp"
#include "break_point_exact.hpp"
#include "fit_common.hpp"

#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/save_fit.hpp>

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

numbers p_of(const lm::fitted_model& f) {
  return {f.hyper_table().numbers("free_estimate")[0],
          coefficient(f, "mu", "intercept"),
          coefficient(f, "mu.change[1]", "intercept"),
          coefficient(f, "mu.position[1]", "intercept"),
          coefficient(f, "sigma", "intercept")};
}

double exact_loss(const numbers& best, int place, double t) {
  const data& d = small();
  numbers at = best;
  at[static_cast<std::size_t>(place)] = t;
  return 2.0 * (maximize_exact(d.jumps, best, {}, gaussian_log_density).log_likelihood -
                maximize_exact(d.jumps, at, {place}, gaussian_log_density).log_likelihood);
}

lm::fitted_quantity hyper_quantity(const lm::fitted_model& f) {
  const lm::result_table& ht = f.hyper_table();
  return {ht.text("equation")[0], ht.text("term")[0], ht.text("name")[0]};
}

lm::fitted_quantity coef_quantity(const lm::fitted_model& f, const std::string& equation) {
  const lm::result_table& ct = f.coefficient_table();
  const std::size_t row = row_of(ct, {{"equation", equation}, {"label", "intercept"}});
  return {ct.text("equation")[row], ct.text("term")[row], ct.text("label")[row]};
}

}  // namespace

TEST_CASE("confidence intervals of break-points of each subject: Wald" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::vector<lm::fitted_quantity> quantities{
      coef_quantity(f, "mu"),
      coef_quantity(f, "mu.change[1]"),
      coef_quantity(f, "mu.position[1]"),
      coef_quantity(f, "sigma"),
      hyper_quantity(f),
      lm::fitted_quantity{"sigma"}};
  const lm::interval_request request{lm::wald_statistic{}, 0.9};
  const lm::result_table t = lm::confidence_intervals(f, d.table, quantities, request);
  const lm::result_table all = lm::confidence_intervals(f, request);
  REQUIRE(t.row_count() == quantities.size());

  constexpr double z = 1.6448536269514722;
  const std::array<std::string, 4> equations{"mu", "mu.change[1]", "mu.position[1]", "sigma"};
  for (std::size_t i = 0; i < 4; ++i) {
    const double est = coefficient(f, equations[i], "intercept");
    const double se = coefficient(f, equations[i], "intercept", "standard_error");
    check_close(equations[i] + " lower", t.numbers("lower")[i], est - z * se, 1e-12);
    check_close(equations[i] + " upper", t.numbers("upper")[i], est + z * se, 1e-12);
    CHECK(t.text("covariance")[i] == "conditional");
  }

  const lm::result_table& ht = f.hyper_table();
  const double h_free = ht.numbers("free_estimate")[0];
  const double h_se = ht.numbers("free_standard_error")[0];
  check_close("hyper lower", t.numbers("lower")[4], std::exp(h_free - z * h_se), 1e-12);
  check_close("hyper upper", t.numbers("upper")[4], std::exp(h_free + z * h_se), 1e-12);
  CHECK(t.text("covariance")[4] == "conditional");

  const double s_free = coefficient(f, "sigma", "intercept");
  const double s_se = coefficient(f, "sigma", "intercept", "standard_error");
  check_close("sigma lower", t.numbers("lower")[5], std::exp(s_free - z * s_se), 1e-12);
  check_close("sigma upper", t.numbers("upper")[5], std::exp(s_free + z * s_se), 1e-12);
  CHECK(t.text("covariance")[5] == "conditional");

  for (std::size_t i = 0; i < quantities.size(); ++i) {
    const lm::fitted_quantity& q = quantities[i];
    const std::size_t row = row_of(all, {{"equation", q.equation}, {"term", q.term}, {"name", q.name}});
    check_close("without data lower " + std::to_string(i), all.numbers("lower")[row], t.numbers("lower")[i], 1e-12);
    check_close("without data upper " + std::to_string(i), all.numbers("upper")[row], t.numbers("upper")[i], 1e-12);
    CHECK(all.text("covariance")[row] == "conditional");
  }
}

TEST_CASE("confidence intervals of break-points of each subject: likelihood ratio" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::vector<lm::fitted_quantity> quantities{
      hyper_quantity(f),
      coef_quantity(f, "mu"),
      coef_quantity(f, "mu.change[1]"),
      coef_quantity(f, "mu.position[1]"),
      coef_quantity(f, "sigma")};
  const lm::result_table t = lm::confidence_intervals(f, d.table, quantities, {lm::lrt_statistic{}, 0.95});
  REQUIRE(t.row_count() == 5);

  const numbers best = p_of(f);
  constexpr double target = 3.841458820694124;
  for (int place = 0; place < 5; ++place) {
    const auto i = static_cast<std::size_t>(place);
    for (const bool is_upper : {false, true}) {
      const std::string& state = t.text(is_upper ? "upper_state" : "lower_state")[i];
      if (state != "found") continue;
      const double raw = t.numbers(is_upper ? "upper" : "lower")[i];
      const double free_end = place == 0 ? std::log(raw) : raw;
      const double loss = exact_loss(best, place, free_end);
      MESSAGE("place " << place << std::string(is_upper ? " upper" : " lower") << " loss = " << loss);
      CHECK(std::fabs(loss - target) <= 0.02);
    }
  }
}

TEST_CASE("confidence intervals of break-points of each subject: gradient and score" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::vector<lm::fitted_quantity> change{coef_quantity(f, "mu.change[1]")};
  const lm::result_table grad = lm::confidence_intervals(f, d.table, change, {lm::gradient_statistic{}, 0.95});
  const lm::result_table scor = lm::confidence_intervals(f, d.table, change, {lm::score_statistic{}, 0.95});

  const numbers best = p_of(f);
  const double estimate = best[2];
  constexpr double h = 1e-3;
  constexpr double target = 3.841458820694124;
  const auto profile_max = [&](double t) {
    numbers at = best;
    at[2] = t;
    return maximize_exact(d.jumps, at, {2}, gaussian_log_density).log_likelihood;
  };
  const auto check_end = [&](const lm::result_table& tbl, bool is_score) {
    for (const bool is_upper : {false, true}) {
      const std::string& state = tbl.text(is_upper ? "upper_state" : "lower_state")[0];
      if (state != "found") continue;
      const double t = tbl.numbers(is_upper ? "upper" : "lower")[0];
      const double p_mid = profile_max(t);
      const double p_up = profile_max(t + h);
      const double p_dn = profile_max(t - h);
      const double slope = -(p_up - p_dn) / (2.0 * h);
      const double curvature = -(p_up - 2.0 * p_mid + p_dn) / (h * h);
      const double stat = is_score ? (slope * slope) / curvature : slope * (t - estimate);
      MESSAGE(std::string(is_score ? "score" : "gradient") << std::string(is_upper ? " upper" : " lower")
                                                           << " stat = " << stat);
      CHECK(std::fabs(stat - target) <= 0.02);
    }
  };
  check_end(grad, false);
  check_end(scor, true);
}

TEST_CASE("confidence intervals of break-points of each subject: usual statistics" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::fitted_quantity pos = coef_quantity(f, "mu.position[1]");
  const lm::fitted_quantity chg = coef_quantity(f, "mu.change[1]");
  const lm::result_table t = lm::confidence_intervals(f, d.table, {pos, chg}, lm::usual_statistics{0.95});
  const lm::result_table w = lm::confidence_intervals(f, d.table, {chg}, {lm::wald_statistic{}, 0.95});
  REQUIRE(t.row_count() == 2);

  const lm::result_table& bp = f.break_point_table();
  const double width = bp.numbers("upper")[0] - bp.numbers("lower")[0];
  CHECK(std::fabs(t.numbers("lower")[0] - bp.numbers("lower")[0]) <= 1e-2 * width);
  CHECK(std::fabs(t.numbers("upper")[0] - bp.numbers("upper")[0]) <= 1e-2 * width);

  CHECK(t.numbers("lower")[1] == w.numbers("lower")[0]);
  CHECK(t.numbers("upper")[1] == w.numbers("upper")[0]);
}

TEST_CASE("confidence intervals of break-points of each subject: after a fit by the restricted likelihood" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table, {.method = lm::fit_method::marginal_laplace});
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table t =
      lm::confidence_intervals(f, d.table, {coef_quantity(f, "mu.change[1]")}, {lm::lrt_statistic{}, 0.95});
  REQUIRE(t.row_count() == 1);
  CHECK(!t.text("note")[0].empty());

  const lm::model_error hyper_err =
      error_of([&] { (void)lm::confidence_intervals(f, d.table, {hyper_quantity(f)}, {lm::lrt_statistic{}, 0.95}); });
  CHECK(hyper_err.code() == code::not_applicable);

  const lm::result_table eff = f.effect_table();
  const lm::result_table& ct = f.coefficient_table();
  const std::size_t row = row_of(ct, {{"equation", eff.text("equation")[0]}, {"term", eff.text("term")[0]}});
  const lm::fitted_quantity subject_effect{ct.text("equation")[row], ct.text("term")[row], ct.text("label")[row]};
  const lm::model_error eff_err =
      error_of([&] { (void)lm::confidence_intervals(f, d.table, {subject_effect}, {lm::lrt_statistic{}, 0.95}); });
  CHECK(eff_err.code() == code::not_applicable);
}

TEST_CASE("confidence intervals of break-points of each subject: other data and a request to stop" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  jump_data altered_jumps = d.jumps;
  altered_jumps.y[0] += 1.0;
  const lm::data_table other = table_of(altered_jumps);
  const lm::model_error e = error_of([&] {
    (void)lm::confidence_intervals(f, other, {coef_quantity(f, "mu.change[1]")}, {lm::lrt_statistic{}, 0.95});
  });
  CHECK(e.code() == code::not_applicable);
  CHECK(e.sentence().find("these are not the data of the fit") != std::string::npos);

  const lm::result_table stopped = lm::confidence_intervals(
      f, d.table, {coef_quantity(f, "mu.change[1]")}, {lm::lrt_statistic{}, 0.95},
      [](const lm::fit_progress&) { return lm::fit_request::stop; });
  REQUIRE(stopped.row_count() == 1);
  CHECK(stopped.text("lower_state")[0] == "stopped");
  CHECK(stopped.text("upper_state")[0] == "stopped");
}

TEST_CASE("confidence intervals of break-points of each subject: a fit that leaves them out" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model with = lm::fit(d.model, d.table);
  CAPTURE(with.certificate().reason);
  REQUIRE(with.certificate().state == lm::certificate_state::converged);
  const lm::fitted_model without =
      lm::fit(d.model, d.table, lm::fit_options_from_text(R"json({"format": 1, "break_points": {"intervals": false}})json"));
  CAPTURE(without.certificate().reason);
  REQUIRE(without.certificate().state == lm::certificate_state::converged);

  const lm::result_table& t = without.break_point_table();
  CHECK(t.text("lower_state")[0] == "not_computed");
  CHECK(t.text("upper_state")[0] == "not_computed");
  CHECK(std::isnan(t.numbers("lower")[0]));
  CHECK(std::isnan(t.numbers("upper")[0]));
  CHECK(t.text("note")[0] == "The option `intervals` left the interval out; the confidence intervals of the fit give it.");
  const lm::result_table& bp = with.break_point_table();
  CHECK(bp.text("note")[0].empty());

  const lm::fitted_model loaded = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(without));
  const lm::fitted_quantity position = coef_quantity(without, "mu.position[1]");
  const lm::result_table r_without = lm::confidence_intervals(without, d.table, {position}, {lm::lrt_statistic{}, 0.95});
  const lm::result_table r_loaded = lm::confidence_intervals(loaded, d.table, {position}, {lm::lrt_statistic{}, 0.95});
  CHECK(r_without.text("lower_state")[0] == "found");
  CHECK(r_without.text("upper_state")[0] == "found");
  check_close("without lower", r_without.numbers("lower")[0], bp.numbers("lower")[0], 1e-6);
  check_close("without upper", r_without.numbers("upper")[0], bp.numbers("upper")[0], 1e-6);
  CHECK(r_loaded.text("lower_state")[0] == "found");
  CHECK(r_loaded.text("upper_state")[0] == "found");
  check_close("loaded lower", r_loaded.numbers("lower")[0], bp.numbers("lower")[0], 1e-6);
  check_close("loaded upper", r_loaded.numbers("upper")[0], bp.numbers("upper")[0], 1e-6);
  CHECK(r_loaded.numbers("lower")[0] == r_without.numbers("lower")[0]);
  CHECK(r_loaded.numbers("upper")[0] == r_without.numbers("upper")[0]);
}
