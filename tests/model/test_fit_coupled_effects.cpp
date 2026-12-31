// fit() with random effects joined by a Gaussian coupling: against the bivariate normal, at zero correlation, under
// reordering of the coordinates, and against the Laplace criterion computed by hand.
#include "coupled_effects_common.hpp"

#include <laplace/math/normal.hpp>

#include <cmath>
#include <cstddef>
#include <string>

using namespace coupled_effects_test;

namespace {

lm::fitted_model at_values(const lm::data_table& data, bool joined, lm::distrib_description law_a,
                           lm::distrib_description law_b,
                           const std::vector<std::pair<std::string, double>>& held) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", std::move(law_a));
  u.coordinate("b", std::move(law_b));
  if (joined) {
    u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
    u.hyper("correlation") = lm::hold_value(0.0);
  }
  for (const auto& [name, value] : held) u.hyper(name) = lm::hold_value(value);
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      u["a"] + u["b"] * lm::column("x");
  return lm::fit(m, data, tight);
}

lm::model_description three_joined(lm::distrib_description law_a, lm::distrib_description law_b,
                                   lm::distrib_description law_s,
                                   lm::structure_description correlation = lm::unstructured_correlation()) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", std::move(law_a));
  u.coordinate("b", std::move(law_b));
  u.coordinate("s", std::move(law_s));
  u.joined_by(lm::gaussian_coupling(std::move(correlation)));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u["a"] + u["b"] * lm::column("x");
  m.parameter("sigma") = lm::intercept_term() + u["s"];
  return m;
}

}  // namespace

TEST_CASE("fit: two Gaussian effects joined are a bivariate normal") {
  const student_data d;
  const lm::fitted_model f_c =
      lm::fit(coupled(lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1")), d.table, tight);

  lm::model_description m_mv;
  m_mv.response("y", lm::named_distrib("gaussian1"));
  m_mv.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                         lm::random_term("g", {"1", "x"}, {.law = lm::mvgaussian_distrib()});
  const lm::fitted_model f_mv = lm::fit(m_mv, d.table, tight);

  REQUIRE(f_c.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_mv.certificate().state == lm::certificate_state::converged);

  check_close("criterion", f_c.criterion().value, f_mv.criterion().value, 1e-10);
  check_close("a.sigma", hyper(f_c, "a.sigma"), hyper(f_mv, "sd[1]"), 1e-5);
  check_close("b.sigma", hyper(f_c, "b.sigma"), hyper(f_mv, "sd[x]"), 1e-5);
  check_close("correlation", hyper(f_c, "correlation"), hyper(f_mv, "correlation"), 1e-5);

  for (const std::string& label : {"intercept", "x"}) {
    check_close(label + " estimate", coefficient(f_c, "mu", label), coefficient(f_mv, "mu", label), 1e-5);
    check_close(label + " standard_error", coefficient(f_c, "mu", label, "standard_error"),
                coefficient(f_mv, "mu", label, "standard_error"), 1e-5);
  }

  const lm::result_table eff_c = f_c.effect_table();
  const lm::result_table eff_mv = f_mv.effect_table();
  REQUIRE(eff_c.row_count() == eff_mv.row_count());
  for (std::size_t i = 0; i < eff_c.row_count(); ++i) {
    check_close("effect estimate", eff_c.numbers("estimate")[i], eff_mv.numbers("estimate")[i], 1e-5);
    check_close("effect standard_error", eff_c.numbers("standard_error")[i], eff_mv.numbers("standard_error")[i], 1e-5);
  }

  const lm::result_table corr_c = f_c.correlation_table();
  const lm::result_table corr_mv = f_mv.correlation_table();
  REQUIRE(corr_c.row_count() == 1);
  REQUIRE(corr_mv.row_count() == 1);
  check_close("correlation_table estimate", corr_c.numbers("estimate")[0], corr_mv.numbers("estimate")[0], 1e-5);
  check_close("correlation_table standard_error", corr_c.numbers("standard_error")[0],
              corr_mv.numbers("standard_error")[0], 1e-4);
}

TEST_CASE("fit: the correlation held at 0 gives separate laws") {
  const student_data d;

  lm::model_description m_held;
  m_held.response("y", lm::named_distrib("gaussian1"));
  auto u_held = m_held.effects("u", {.by = "g"});
  u_held.coordinate("a", lm::named_distrib("student_t1"));
  u_held.coordinate("b", lm::named_distrib("gaussian1"));
  u_held.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  u_held.hyper("correlation") = lm::hold_value(0.0);
  m_held.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                           u_held["a"] + u_held["b"] * lm::column("x");

  lm::model_description m_sep;
  m_sep.response("y", lm::named_distrib("gaussian1"));
  auto u_sep = m_sep.effects("u", {.by = "g"});
  u_sep.coordinate("a", lm::named_distrib("student_t1"));
  u_sep.coordinate("b", lm::named_distrib("gaussian1"));
  m_sep.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                          u_sep["a"] + u_sep["b"] * lm::column("x");

  const lm::fitted_model f_held = lm::fit(m_held, d.table, tight);
  const lm::fitted_model f_sep = lm::fit(m_sep, d.table, tight);

  REQUIRE(f_held.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_sep.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f_held.criterion().value, f_sep.criterion().value, 1e-10);
  for (const std::string& name : {"a.sigma", "a.nu", "b.sigma"})
    check_close(name, hyper(f_held, name), hyper(f_sep, name), 1e-5);
}

TEST_CASE("fit: the order of the coordinates does not matter") {
  const student_data d;
  const lm::fitted_model f_ab =
      lm::fit(coupled(lm::named_distrib("student_t1"), lm::named_distrib("gaussian1")), d.table, tight);

  lm::model_description m_ba;
  m_ba.response("y", lm::named_distrib("gaussian1"));
  auto u = m_ba.effects("u", {.by = "g"});
  u.coordinate("b", lm::named_distrib("gaussian1"));
  u.coordinate("a", lm::named_distrib("student_t1"));
  u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  m_ba.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                         u["a"] + u["b"] * lm::column("x");
  const lm::fitted_model f_ba = lm::fit(m_ba, d.table, tight);

  REQUIRE(f_ab.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_ba.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f_ab.criterion().value, f_ba.criterion().value, 1e-10);
  for (const std::string& name : {"a.sigma", "a.nu", "b.sigma", "correlation"})
    check_close(name, hyper(f_ab, name), hyper(f_ba, name), 1e-5);
}

TEST_CASE("fit: the Laplace criterion of two joined Student t effects, by hand") {
  const student_data d;
  const lm::fitted_model f =
      lm::fit(coupled(lm::named_distrib("student_t1").hold("nu", 2.0), lm::named_distrib("student_t1").hold("nu", 2.0)),
              d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double intercept = coefficient(f, "mu", "intercept");
  const double slope = coefficient(f, "mu", "x");
  const double sigma = constant(f, "sigma");
  const double s1 = hyper(f, "a.sigma");
  const double s2 = hyper(f, "b.sigma");
  const double r = hyper(f, "correlation");

  const double pi = std::acos(-1.0);
  const double inv_s2 = 1.0 / (sigma * sigma);
  const double obs_const = std::log(sigma) + 0.5 * std::log(2.0 * pi);
  const double one_minus_r2 = 1.0 - r * r;
  const double half_log_one_minus_r2 = 0.5 * std::log(one_minus_r2);
  const double fd_step = 1e-3;

  // Negative log joint density of two Student t(nu = 2) effects joined by a Gaussian coupling.
  const auto neg_log_prior = [&](double b1, double b2) {
    const double t1 = b1 / s1;
    const double t2 = b2 / s2;
    const double q1 = 2.0 + t1 * t1;
    const double q2 = 2.0 + t2 * t2;
    const double F1 = 0.5 + t1 / (2.0 * std::sqrt(q1));
    const double F2 = 0.5 + t2 / (2.0 * std::sqrt(q2));
    const double log_f1 = -1.5 * std::log(q1) - std::log(s1);
    const double log_f2 = -1.5 * std::log(q2) - std::log(s2);
    const double z1 = laplace::math::Phi_inv(F1);
    const double z2 = laplace::math::Phi_inv(F2);
    const double coupling =
        half_log_one_minus_r2 + (r * r * (z1 * z1 + z2 * z2) - 2.0 * r * z1 * z2) / (2.0 * one_minus_r2);
    return coupling - log_f1 - log_f2;
  };

  double criterion_by_hand = 0.0;
  for (int k = 0; k < 40; ++k) {
    const std::size_t begin = static_cast<std::size_t>(k) * 6;
    const std::size_t end = begin + 6;

    const auto h_at = [&](double b1, double b2) {
      double h = neg_log_prior(b1, b2);
      for (std::size_t i = begin; i < end; ++i) {
        const double e = d.y[i] - (intercept + slope * d.x[i]) - b1 - b2 * d.x[i];
        h += 0.5 * e * e * inv_s2 + obs_const;
      }
      return h;
    };

    const auto eval = [&](double b1, double b2, double& g1, double& g2, double& h11, double& h12, double& h22) {
      const double e = fd_step;
      const double h0 = h_at(b1, b2);
      const double hp1 = h_at(b1 + e, b2), hm1 = h_at(b1 - e, b2);
      const double hp2 = h_at(b1 + 2.0 * e, b2), hm2 = h_at(b1 - 2.0 * e, b2);
      const double vp1 = h_at(b1, b2 + e), vm1 = h_at(b1, b2 - e);
      const double vp2 = h_at(b1, b2 + 2.0 * e), vm2 = h_at(b1, b2 - 2.0 * e);
      g1 = (-hp2 + 8.0 * hp1 - 8.0 * hm1 + hm2) / (12.0 * e);
      g2 = (-vp2 + 8.0 * vp1 - 8.0 * vm1 + vm2) / (12.0 * e);
      h11 = (-hp2 + 16.0 * hp1 - 30.0 * h0 + 16.0 * hm1 - hm2) / (12.0 * e * e);
      h22 = (-vp2 + 16.0 * vp1 - 30.0 * h0 + 16.0 * vm1 - vm2) / (12.0 * e * e);
      const auto mixed = [&](double step) {
        return (h_at(b1 + step, b2 + step) - h_at(b1 + step, b2 - step) - h_at(b1 - step, b2 + step) +
                h_at(b1 - step, b2 - step)) /
               (4.0 * step * step);
      };
      h12 = (4.0 * mixed(e) - mixed(2.0 * e)) / 3.0;
      return h0;
    };

    double b1 = 0.0, b2 = 0.0;
    double g1 = 0.0, g2 = 0.0, h11 = 0.0, h12 = 0.0, h22 = 0.0;
    double h = eval(b1, b2, g1, g2, h11, h12, h22);
    for (int iter = 0; iter < 50; ++iter) {
      if (std::hypot(g1, g2) <= 1e-11) break;
      const double det = h11 * h22 - h12 * h12;
      double d1 = g1, d2 = g2;
      if (h11 > 0.0 && det > 0.0) {
        d1 = (h22 * g1 - h12 * g2) / det;
        d2 = (-h12 * g1 + h11 * g2) / det;
      }
      if (g1 * d1 + g2 * d2 <= 0.0) {
        d1 = g1;
        d2 = g2;
      }
      double step = 1.0;
      for (int ls = 0; ls < 40; ++ls) {
        const double next_h = h_at(b1 - step * d1, b2 - step * d2);
        if (next_h <= h + 1e-13 * std::fabs(h)) break;
        step *= 0.5;
      }
      b1 -= step * d1;
      b2 -= step * d2;
      h = eval(b1, b2, g1, g2, h11, h12, h22);
      if (std::hypot(step * d1, step * d2) <= 1e-12 && std::hypot(g1, g2) <= 1e-9) break;
    }
    const double det_h = h11 * h22 - h12 * h12;
    REQUIRE(std::hypot(g1, g2) <= 1e-9);
    REQUIRE(det_h > 0.0);
    criterion_by_hand += h + 0.5 * std::log(det_h) - std::log(2.0 * pi);
  }

  check_close("Laplace criterion", criterion_by_hand, f.criterion().value, 1e-7);
}

TEST_CASE("fit: at correlation 0 the criterion is that of separate laws") {
  const student_data d;
  {
    const std::vector<std::pair<std::string, double>> held = {{"a.sigma", 0.6}, {"a.nu", 4.5}, {"b.sigma", 0.9}};
    const lm::fitted_model f_joined =
        at_values(d.table, true, lm::named_distrib("student_t1"), lm::named_distrib("gaussian1"), held);
    const lm::fitted_model f_sep =
        at_values(d.table, false, lm::named_distrib("student_t1"), lm::named_distrib("gaussian1"), held);
    REQUIRE(f_joined.certificate().state == lm::certificate_state::converged);
    REQUIRE(f_sep.certificate().state == lm::certificate_state::converged);
    check_close("criterion", f_joined.criterion().value, f_sep.criterion().value, 1e-12);
  }
  {
    const std::vector<std::pair<std::string, double>> held = {{"a.sigma", 0.8}, {"a.gamma", 0.4}, {"b.sigma", 0.5}};
    const lm::fitted_model f_joined =
        at_values(d.table, true, lm::named_distrib("skewnormal"), lm::named_distrib("logistic"), held);
    const lm::fitted_model f_sep =
        at_values(d.table, false, lm::named_distrib("skewnormal"), lm::named_distrib("logistic"), held);
    REQUIRE(f_joined.certificate().state == lm::certificate_state::converged);
    REQUIRE(f_sep.certificate().state == lm::certificate_state::converged);
    check_close("criterion", f_joined.criterion().value, f_sep.criterion().value, 1e-12);
  }
}

TEST_CASE("fit: three effects, one on another parameter") {
  const student_data d;
  numbers y = d.y;
  et::rng r(9);
  for (int g = 0; g < 40; ++g) {
    const double e = std::exp(0.6 * r.norm());
    for (int m = 0; m < 6; ++m) {
      const std::size_t row = static_cast<std::size_t>(g) * 6 + static_cast<std::size_t>(m);
      y[row] += 0.5 * e * r.norm();
    }
  }
  lm::data_table table;
  table.add_column("y", y);
  table.add_column("x", d.x);
  table.add_factor("g", d.g, d.groups);

  lm::model_description m_mv;
  m_mv.response("y", lm::named_distrib("gaussian1"));
  auto u_mv = m_mv.effects("u", {.by = "g"});
  u_mv.coordinate("a");
  u_mv.coordinate("b");
  u_mv.coordinate("s");
  u_mv.law(lm::mvgaussian_distrib());
  m_mv.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u_mv["a"] + u_mv["b"] * lm::column("x");
  m_mv.parameter("sigma") = lm::intercept_term() + u_mv["s"];

  const lm::fitted_model f_mv = lm::fit(m_mv, table, tight);
  const lm::fitted_model f_g = lm::fit(
      three_joined(lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1")),
      table, tight);
  const lm::fitted_model f_mix = lm::fit(
      three_joined(lm::named_distrib("student_t1"), lm::named_distrib("gaussian1"), lm::named_distrib("logistic")),
      table, tight);

  REQUIRE(f_mv.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_g.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_mix.certificate().state == lm::certificate_state::converged);

  check_close("criterion", f_g.criterion().value, f_mv.criterion().value, 1e-9);
  const lm::result_table corr_mv = f_mv.correlation_table();
  const lm::result_table corr_g = f_g.correlation_table();
  REQUIRE(corr_mv.row_count() == 3);
  REQUIRE(corr_g.row_count() == 3);
  for (std::size_t i = 0; i < 3; ++i)
    check_close("correlation " + std::to_string(i), corr_g.numbers("estimate")[i], corr_mv.numbers("estimate")[i],
                1e-5);

  const lm::result_table corr_mix = f_mix.correlation_table();
  REQUIRE(corr_mix.row_count() == 3);
  for (std::size_t i = 0; i < 3; ++i) CHECK(std::isfinite(corr_mix.numbers("standard_error")[i]));
}

TEST_CASE("fit: a joined effect whose scale goes to 0 leaves the fit without it") {
  const student_data d;
  const lm::fitted_model f = lm::fit(
      three_joined(lm::named_distrib("student_t1"), lm::named_distrib("gaussian1"), lm::named_distrib("logistic")), d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  CHECK(f.certificate().reason.find("`s.sigma`") != std::string::npos);
  CHECK(f.certificate().reason.find("left at 0") != std::string::npos);
  CHECK(f.certificate().criterion_search->iterations < 200);
  CHECK(hyper(f, "s.sigma") < 1e-3);

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", lm::named_distrib("student_t1"));
  u.coordinate("b", lm::named_distrib("gaussian1"));
  u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u["a"] + u["b"] * lm::column("x");
  m.parameter("sigma") = lm::intercept_term();
  const lm::fitted_model without = lm::fit(m, d.table);
  REQUIRE(without.certificate().state == lm::certificate_state::converged);
  // the approximation of a logistic law alone has an error, the same for each of the 40 groups when its scale goes to 0
  const double error = std::log(4.0) - 0.5 * std::log(2.0 * std::acos(-1.0)) - 0.5 * std::log(2.0);
  check_close("criterion", f.criterion().value, without.criterion().value + 40.0 * error, 1e-7);
  for (const std::string& name : {"a.sigma", "a.nu", "b.sigma"}) {
    CHECK(std::fabs(hyper(f, name) / hyper(without, name) - 1.0) < 1e-3);
    CHECK(std::fabs(hyper(f, name, "standard_error") / hyper(without, name, "standard_error") - 1.0) < 1e-2);
  }

  const lm::result_table c = f.correlation_table(), alone = without.correlation_table();
  REQUIRE(c.row_count() == 3);
  CHECK(c.text("state") == std::vector<std::string>{"estimated", "boundary", "boundary"});
  CHECK(std::fabs(c.numbers("estimate")[0] - alone.numbers("estimate")[0]) < 1e-3);
  CHECK(std::fabs(c.numbers("standard_error")[0] - alone.numbers("standard_error")[0]) < 1e-3);
  for (const std::size_t i : {1, 2}) {
    CHECK(c.numbers("estimate")[i] == 0.0);
    CHECK(std::isnan(c.numbers("standard_error")[i]));
  }
}

TEST_CASE("fit: a joined gamma effect goes to 0 under a correlation that all pairs share") {
  const student_data d;
  const lm::model_description m =
      three_joined(lm::named_distrib("student_t1"), lm::named_distrib("gaussian1"),
                   lm::named_distrib("gamma1").hold("mu", 1.0).transformed(lm::log_map()), lm::compound_symmetry_correlation());
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  CHECK(f.certificate().reason.find("`s.phi`") != std::string::npos);
  CHECK(hyper(f, "s.phi") < 1e-6);
  const lm::result_table c = f.correlation_table();
  CHECK(c.text("state") == std::vector<std::string>{"estimated", "boundary", "boundary"});
  CHECK(std::isfinite(c.numbers("standard_error")[0]));
  CHECK(std::isnan(c.numbers("standard_error")[1]));

  // a search that stops on its way names the scale
  const lm::fitted_model stopped = lm::fit(m, d.table, lm::fit_options{.iteration_budget = 12});
  CHECK(stopped.certificate().state == lm::certificate_state::not_converged);
  CHECK(stopped.certificate().reason.find("`s.phi` of the") != std::string::npos);
  CHECK(stopped.certificate().reason.find("go to 0") != std::string::npos);
}
