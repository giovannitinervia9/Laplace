// fit() with a break-point term: the tables, the intervals, the information criteria, starting from a fit, and the
// functions refused after the fit.
#include "on_device.hpp"
#include "break_point_exact.hpp"
#include "fit_common.hpp"

#include <laplace/model/profile.hpp>

#include <cmath>
#include <cstddef>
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
  return -other - 0.5 * std::log(2.0 * std::acos(-1.0)) - 0.5 * z * z;
}

labels column_names(const lm::result_table& t) {
  labels names;
  for (const lm::result_column& c : t.columns()) names.push_back(c.name);
  return names;
}

}  // namespace

TEST_CASE("fit: break-point tables, row predictors, likelihood and criterion covariance" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table& sb = f.subject_break_points();
  const lm::result_table& bp = f.break_point_table();
  CHECK(column_names(sb) == labels{"equation", "term", "break_point", "subject", "position", "position_standard_deviation",
                                   "change", "change_standard_deviation", "jump", "jump_standard_deviation",
                                   "effective_share"});
  CHECK(column_names(bp) == labels{"equation", "term", "break_point", "position", "standard_error", "lower", "upper",
                                   "lower_state", "upper_state", "between_lower", "between_upper", "note"});
  REQUIRE(sb.row_count() == 24);
  REQUIRE(bp.row_count() == 1);

  const double base = coefficient(f, "mu", "intercept");
  const double change = coefficient(f, "mu.change[1]", "intercept");
  const double pos_const = coefficient(f, "mu.position[1]", "intercept");
  const lm::result_table eff = f.effect_table();
  REQUIRE(eff.row_count() == 24);

  for (std::size_t g = 0; g < 24; ++g) {
    CHECK(sb.text("subject")[g] == "s" + std::to_string(g + 1));
    CHECK(sb.numbers("change")[g] == change);
    CHECK(sb.numbers("change_standard_deviation")[g] == 0.0);
    CHECK(std::isnan(sb.numbers("jump")[g]));
    CHECK(std::isnan(sb.numbers("jump_standard_deviation")[g]));
    CHECK(std::fabs((sb.numbers("position")[g] - pos_const) - eff.numbers("estimate")[g]) <= 1e-12);
  }

  CHECK(std::fabs(bp.numbers("position")[0] - pos_const) <= 1e-12);
  CHECK(bp.text("lower_state")[0] == "found");
  CHECK(bp.text("upper_state")[0] == "found");
  CHECK(bp.numbers("lower")[0] < bp.numbers("position")[0]);
  CHECK(bp.numbers("position")[0] < bp.numbers("upper")[0]);
  CHECK(bp.text("note")[0].empty());

  const lm::result_table& rows = f.row_table();
  REQUIRE(rows.row_count() == d.jumps.y.size());
  for (std::size_t i = 0; i < d.jumps.y.size(); ++i) {
    const auto g = static_cast<std::size_t>(d.jumps.subject[i]);
    const double expected_mu = base + (d.jumps.z[i] > sb.numbers("position")[g] ? change : 0.0);
    CHECK(std::fabs(rows.numbers("mu")[i] - expected_mu) <= 1e-12);
  }

  const lm::result_table fitted = f.fitted_value_table({lm::predicted_parameters(), lm::predicted_link_values()});
  CHECK(fitted.numbers("mu") == rows.numbers("mu"));
  for (std::size_t i = 0; i < d.jumps.y.size(); ++i)
    CHECK(std::fabs(fitted.numbers("link(mu)")[i] - rows.numbers("mu")[i]) <= 1e-12);

  CHECK(f.log_likelihood().kind == lm::likelihood_kind::marginal_numerical);
  CHECK(f.criterion().kind == lm::criterion_kind::marginal_likelihood);
  CHECK(f.criterion().value == -f.log_likelihood().value);

  const lm::named_covariance cov = f.criterion_covariance();
  const lm::result_table& coefs = f.coefficient_table();
  const std::size_t n = cov.names.row_count();
  REQUIRE(n == 1 + 4);  // the coefficients that the subjects share: the effects by subject follow them in the table
  REQUIRE(coefs.row_count() == 4 + 24);
  CHECK(std::fabs(std::sqrt(cov.values[0]) - f.hyper_table().numbers("free_standard_error")[0]) <= 1e-12);
  for (std::size_t c = 0; c < coefs.row_count(); ++c) {
    CHECK(coefs.text("role")[c] == (c < 4 ? "on_criterion" : "integrated"));
    if (c >= 4) continue;
    const std::size_t k = c + 1;
    CHECK(std::fabs(std::sqrt(cov.values[k * n + k]) - coefs.numbers("standard_error")[c]) <= 1e-12);
  }

  // the curve of a jump for the average subject: nothing before the position, the jump and its error after it
  lm::data_table grid;
  grid.add_column("z", numbers{pos_const - 1.0, pos_const + 1.0});
  const lm::result_table curve = f.term_table("mu", "break_point(z)", grid);
  CHECK(curve.numbers("estimate") == numbers{0.0, change});
  CHECK(curve.numbers("standard_error")[0] == 0.0);
  check_close("error of a jump", curve.numbers("standard_error")[1],
              coefficient(f, "mu.change[1]", "intercept", "standard_error"), 1e-14);
}

TEST_CASE("fit: break-point intervals by Wald, by likelihood ratio, and omitted" * doctest::skip(on_device)) {
  const data& d = small();

  lm::fit_options wald_opt;
  wald_opt.break_points = lm::break_point_fit_settings{.interval = {le::wald_statistic{}, 0.9, 30}};
  const lm::fitted_model fw = lm::fit(d.model, d.table, wald_opt);
  REQUIRE(fw.certificate().state == lm::certificate_state::converged);
  const lm::result_table& bpw = fw.break_point_table();
  const double avg = bpw.numbers("position")[0];
  const double se = bpw.numbers("standard_error")[0];
  CHECK(std::fabs(bpw.numbers("lower")[0] - (avg - 1.6448536269514722 * se)) <= 1e-9);
  CHECK(std::fabs(bpw.numbers("upper")[0] - (avg + 1.6448536269514722 * se)) <= 1e-9);

  const lm::fitted_model f = lm::fit(d.model, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table& bp = f.break_point_table();
  const numbers p = {std::log(f.hyper_table().numbers("estimate")[0]),
                     coefficient(f, "mu", "intercept"),
                     coefficient(f, "mu.change[1]", "intercept"),
                     coefficient(f, "mu.position[1]", "intercept"),
                     coefficient(f, "sigma", "intercept")};
  const exact_maximum exact = maximize_exact(d.jumps, p, {}, gaussian_log_density);
  for (const double end : {bp.numbers("lower")[0], bp.numbers("upper")[0]}) {
    numbers p_end = exact.p;
    p_end[3] = end;
    const exact_maximum held = maximize_exact(d.jumps, p_end, {3}, gaussian_log_density);
    const double twice_loss = 2.0 * (exact.log_likelihood - held.log_likelihood);
    CHECK(std::fabs(twice_loss - 3.841458820694124) <= 0.05);
  }

  lm::fit_options no_iv;
  no_iv.break_points = lm::break_point_fit_settings{.intervals = false};
  const lm::fitted_model fn = lm::fit(d.model, d.table, no_iv);
  REQUIRE(fn.certificate().state == lm::certificate_state::converged);
  const lm::result_table& bpn = fn.break_point_table();
  CHECK(bpn.text("lower_state")[0] == "not_computed");
  CHECK(bpn.text("upper_state")[0] == "not_computed");
  CHECK(std::isnan(bpn.numbers("lower")[0]));
  CHECK(std::isnan(bpn.numbers("upper")[0]));
  CHECK(fn.coefficient_table().numbers("estimate") == f.coefficient_table().numbers("estimate"));
  CHECK(fn.hyper_table().numbers("estimate") == f.hyper_table().numbers("estimate"));
}

TEST_CASE("fit: break-point information criteria" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const double ll = f.log_likelihood().value;

  const lm::result_table ic = f.information_criterion_table();
  REQUIRE(ic.row_count() == 2);
  CHECK(ic.text("criterion") == labels{"marginal_aic", "marginal_bic"});
  CHECK(ic.numbers("degrees_of_freedom") == numbers{5.0, 5.0});
  CHECK(std::fabs(ic.numbers("value")[0] - (2.0 * 5.0 - 2.0 * ll)) <= 1e-12);
  CHECK(std::fabs(ic.numbers("value")[1] - (std::log(240.0) * 5.0 - 2.0 * ll)) <= 1e-12);

  const lm::result_table ic24 = f.information_criterion_table(24.0);
  REQUIRE(ic24.row_count() == 2);
  CHECK(std::fabs(ic24.numbers("value")[1] - (std::log(24.0) * 5.0 - 2.0 * ll)) <= 1e-12);
}

TEST_CASE("fit: break-point fit started from a previous fit" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.certificate().starts_tried == 5);

  const lm::fitted_model g = lm::fit(d.model, d.table, {.starts = lm::start_from(f)});
  REQUIRE(g.certificate().state == lm::certificate_state::converged);
  CHECK(g.certificate().starts_tried == 1);

  const numbers& f_est = f.coefficient_table().numbers("estimate");
  const numbers& f_se = f.coefficient_table().numbers("standard_error");
  const numbers& g_est = g.coefficient_table().numbers("estimate");
  REQUIRE(f_est.size() == g_est.size());
  for (std::size_t i = 0; i < f_est.size(); ++i) CHECK(std::fabs(g_est[i] - f_est[i]) <= 0.05 * f_se[i]);
  CHECK(std::fabs(g.hyper_table().numbers("free_estimate")[0] - f.hyper_table().numbers("free_estimate")[0]) <=
        0.05 * f.hyper_table().numbers("free_standard_error")[0]);
}

TEST_CASE("fit: after-fit functions refused for a model with a break-point term" * doctest::skip(on_device)) {
  const data& d = small();
  const lm::fitted_model f = lm::fit(d.model, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const auto refused = [](auto&& call) {
    const lm::model_error e = error_of(std::forward<decltype(call)>(call));
    CHECK(e.code() == code::not_applicable);
    CHECK(std::string(e.what()).find("break-point term") != std::string::npos);
  };
  refused([&] { (void)f.covariance(); });
  refused([&] { (void)f.coefficient_table(lm::covariance_kind::with_criterion_uncertainty); });
  refused([&] { (void)f.constant_parameter_table(lm::covariance_kind::with_criterion_uncertainty); });
  refused([&] { (void)f.effect_table(lm::covariance_kind::with_criterion_uncertainty); });
  for (const std::string& kind : f.coefficient_table().text("covariance")) CHECK(kind == "conditional");
  const lm::result_table known = f.coefficient_table(lm::covariance_kind::conditional);
  for (std::size_t j = 0; j < known.row_count(); ++j) {
    const double a = known.numbers("standard_error")[j], b = f.coefficient_table().numbers("standard_error")[j];
    CHECK((a == b || (std::isnan(a) && std::isnan(b))));
  }
  refused([&] { (void)f.degrees_of_freedom_table(); });
  refused([&] { (void)lm::profile(f, d.table, {"sigma"}); });
}

TEST_CASE("fit: the limits of a position lie on their sides where the log-likelihood is almost flat between the rows" * doctest::skip(on_device)) {
  // The standard deviation of the position goes to 0, so the profile of its average is nearly a step function.
  const jump_data d = simulate_jumps(
      8, 8, 1007, [](et::rng& r, double eta) { return eta + 0.6 * r.norm(); }, 1.0, 1.0, 5.0, 1.0);
  const lm::fitted_model f = lm::fit(jump_model(lm::named_distrib("gaussian1")), table_of(d));
  const lm::result_table& t = f.break_point_table();
  const auto value = [&](const char* name) { return t.numbers(name)[0]; };
  MESSAGE("MEASURE flat profile: " << value("lower") << " " << value("position") << " " << value("upper"));
  CHECK(value("position") == doctest::Approx(5.49).epsilon(0.01));
  CHECK((value("lower") < value("position") || std::isnan(value("lower"))));
  CHECK((value("upper") > value("position") || std::isnan(value("upper"))));
  CHECK((value("lower") >= 0.0 || std::isinf(value("lower")) || std::isnan(value("lower"))));
  CHECK((value("upper") <= 10.0 || std::isinf(value("upper")) || std::isnan(value("upper"))));
}
