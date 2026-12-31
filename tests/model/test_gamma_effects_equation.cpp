// fit() with an equation on phi of gamma random effects: against the negative binomial, two blocks and the kinds apart,
// alone and joined with a Gaussian effect.
#include "coupled_effects_common.hpp"

#include <laplace/distrib/log_gamma1.hpp>
#include <laplace/math/normal.hpp>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace coupled_effects_test;

namespace {

// The exponential of the effect is a gamma variable of mean 1.
lm::distrib_description gamma_effect() { return lm::named_distrib("gamma1").hold("mu", 1.0).transformed(lm::log_map()); }

// 80 groups of 5 Poisson counts: 40 of kind A with dispersion 0.5, and 40 of kind B with dispersion 1.
struct counts_of_kinds {
  static constexpr int n_groups = 80;
  static constexpr int per_group = 5;
  static constexpr int groups_per_kind = 40;
  numbers y, x, in_A, in_B;
  std::vector<int> g, kind;
  labels groups;
  lm::data_table table;

  counts_of_kinds() {
    et::rng r(707);
    for (int k = 0; k < n_groups; ++k) {
      groups.push_back("g" + std::to_string(k));
      const int kd = k < groups_per_kind ? 0 : 1;
      const double u1 = r.unif(), u2 = r.unif();
      const double u = kd == 0 ? -0.5 * (std::log(u1) + std::log(u2)) : -std::log(u1);
      for (int m = 0; m < per_group; ++m) {
        const double xi = 2.0 * r.unif() - 1.0;
        const double mean = std::exp(0.9 + 0.5 * xi) * u;
        double count = 0.0;
        for (double t = -std::log(r.unif()); t < mean; t -= std::log(r.unif())) ++count;
        y.push_back(count);
        x.push_back(xi);
        in_A.push_back(kd == 0 ? 1.0 : 0.0);
        in_B.push_back(kd == 1 ? 1.0 : 0.0);
        g.push_back(k);
        kind.push_back(kd);
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_column("in_A", in_A);
    table.add_column("in_B", in_B);
    table.add_factor("g", g, groups);
  }

  counts_of_kinds(const counts_of_kinds&) = delete;
  counts_of_kinds& operator=(const counts_of_kinds&) = delete;

  lm::data_table of_kind(int k) const {
    numbers yk, xk;
    std::vector<int> gk;
    labels lk;
    const int offset = k * groups_per_kind;
    for (int j = 0; j < groups_per_kind; ++j) lk.push_back(groups[static_cast<std::size_t>(offset + j)]);
    for (std::size_t i = 0; i < y.size(); ++i) {
      if (kind[i] != k) continue;
      yk.push_back(y[i]);
      xk.push_back(x[i]);
      gk.push_back(g[i] - offset);
    }
    lm::data_table t;
    t.add_column("y", std::move(yk));
    t.add_column("x", std::move(xk));
    t.add_factor("g", std::move(gk), std::move(lk));
    return t;
  }
};

double stirling_error(double a) {
  return std::lgamma(a) - (a - 0.5) * std::log(a) + a - 0.5 * std::log(2.0 * std::numbers::pi);
}

// Minus the logarithm of the Laplace-approximated marginal likelihood with one dispersion per kind.
double by_hand(const counts_of_kinds& d, double b0, double b1, double phi_a, double phi_b) {
  double total = 0.0;
  for (int k = 0; k < counts_of_kinds::n_groups; ++k) {
    const double s = 1.0 / (k < counts_of_kinds::groups_per_kind ? phi_a : phi_b);
    const std::size_t begin = static_cast<std::size_t>(k * counts_of_kinds::per_group);
    const std::size_t end = begin + static_cast<std::size_t>(counts_of_kinds::per_group);
    double sum_obs = 0.0, Y = 0.0, M = 0.0;
    for (std::size_t i = begin; i < end; ++i) {
      const double eta = b0 + b1 * d.x[i];
      sum_obs += d.y[i] * eta - std::lgamma(d.y[i] + 1.0);
      Y += d.y[i];
      M += std::exp(eta);
    }
    const double a = s + Y;
    total -= sum_obs + std::lgamma(a) - std::lgamma(s) + s * std::log(s) - a * std::log(s + M) - stirling_error(a);
  }
  return total;
}

lm::model_description by_equation() {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  auto u = m.effects("u", {.by = "g", .size = 1});
  u.law(gamma_effect());
  u.hyper("phi") = lm::linear_term("in_A") + lm::linear_term("in_B");
  m.parameter("mu") =
      lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) + u[1];
  return m;
}

std::size_t hyper_row(const lm::fitted_model& f, const std::string& label) {
  const auto& t = f.hyper_table();
  const auto& col = t.text("label");
  for (std::size_t i = 0; i < t.row_count(); ++i)
    if (col[i] == label) return i;
  REQUIRE_MESSAGE(false, (std::string("no hyper_table row with label ") + label));
  return 0;
}

double phi_of(const lm::fitted_model& f, const std::string& label) {
  return std::exp(f.hyper_table().numbers("free_estimate")[hyper_row(f, label)]);
}

}  // namespace

TEST_CASE("fit: phi of gamma effects by kind, against the negative binomial") {
  const counts_of_kinds d;
  const lm::fitted_model f = lm::fit(by_equation(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const double phi_a = phi_of(f, "in_A");
  const double phi_b = phi_of(f, "in_B");
  check_close("criterion against negative binomial", f.criterion().value, by_hand(d, b0, b1, phi_a, phi_b), 1e-10);

  const double step = 1e-5;
  const double g_b0 = (by_hand(d, b0 + step, b1, phi_a, phi_b) - by_hand(d, b0 - step, b1, phi_a, phi_b)) / (2.0 * step);
  const double g_b1 = (by_hand(d, b0, b1 + step, phi_a, phi_b) - by_hand(d, b0, b1 - step, phi_a, phi_b)) / (2.0 * step);
  const double log_phi_a = std::log(phi_a);
  const double log_phi_b = std::log(phi_b);
  const double g_log_phi_a =
      (by_hand(d, b0, b1, std::exp(log_phi_a + step), phi_b) - by_hand(d, b0, b1, std::exp(log_phi_a - step), phi_b)) /
      (2.0 * step);
  const double g_log_phi_b =
      (by_hand(d, b0, b1, phi_a, std::exp(log_phi_b + step)) - by_hand(d, b0, b1, phi_a, std::exp(log_phi_b - step))) /
      (2.0 * step);
  check_close("central difference in b0", g_b0, 0.0, 3e-4);
  check_close("central difference in b1", g_b1, 0.0, 3e-4);
  check_close("central difference in log(phi_a)", g_log_phi_a, 0.0, 3e-4);
  check_close("central difference in log(phi_b)", g_log_phi_b, 0.0, 3e-4);
}

TEST_CASE("fit: phi of gamma effects by kind, against a block of effects for each kind") {
  const counts_of_kinds d;
  const lm::fitted_model f = lm::fit(by_equation(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double phi_a = phi_of(f, "in_A");
  const double phi_b = phi_of(f, "in_B");

  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  auto a = m.effects("a", {.by = "g", .size = 1});
  a.law(gamma_effect().hold("phi", phi_a));
  auto b = m.effects("b", {.by = "g", .size = 1});
  b.law(gamma_effect().hold("phi", phi_b));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      a[1] * lm::column("in_A") + b[1] * lm::column("in_B");

  const lm::fitted_model f_blocks = lm::fit(m, d.table, tight);
  REQUIRE(f_blocks.certificate().state == lm::certificate_state::converged);

  // In each block the 40 groups of the other kind have no rows, and the Laplace approximation of the integral of their
  // effect density is exp(-stirling_error(1 / phi)) rather than 1, adding stirling_error(1 / phi) per empty group.
  const double adjusted = f_blocks.criterion().value -
                          counts_of_kinds::groups_per_kind * stirling_error(1.0 / phi_a) -
                          counts_of_kinds::groups_per_kind * stirling_error(1.0 / phi_b);
  check_close("two-block criterion against equation", adjusted, f.criterion().value, 1e-9);
  check_close("two-block intercept", coefficient(f_blocks, "mu", "intercept"), coefficient(f, "mu", "intercept"), 1e-6);
  check_close("two-block slope", coefficient(f_blocks, "mu", "x"), coefficient(f, "mu", "x"), 1e-6);
}

TEST_CASE("fit: phi of gamma effects by kind, against the two kinds apart") {
  const counts_of_kinds d;

  lm::model_description joint_model;
  joint_model.response("y", lm::named_distrib("poisson"));
  const lm::term_sum kinds = lm::linear_term("in_A") + lm::linear_term("in_B");
  auto u = joint_model.effects("u", {.by = "g", .size = 1});
  u.law(gamma_effect());
  u.hyper("phi") = kinds;
  joint_model.parameter("mu") = kinds + u[1];

  lm::model_description single_model;
  single_model.response("y", lm::named_distrib("poisson"));
  single_model.parameter("mu") = lm::intercept_term() + lm::random_term("g", {.law = gamma_effect()});

  const lm::fitted_model f_joint = lm::fit(joint_model, d.table, tight);
  const lm::fitted_model f_a = lm::fit(single_model, d.of_kind(0), tight);
  const lm::fitted_model f_b = lm::fit(single_model, d.of_kind(1), tight);
  REQUIRE(f_joint.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_a.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_b.certificate().state == lm::certificate_state::converged);

  check_close("joint criterion against sum of kinds", f_joint.criterion().value,
              f_a.criterion().value + f_b.criterion().value, 1e-9);
  check_close("phi of kind A", phi_of(f_joint, "in_A"), hyper(f_a, "phi"), 1e-5);
  check_close("phi of kind B", phi_of(f_joint, "in_B"), hyper(f_b, "phi"), 1e-5);
  check_close("free standard error of kind A",
              f_joint.hyper_table().numbers("free_standard_error")[hyper_row(f_joint, "in_A")],
              hyper(f_a, "phi", "free_standard_error"), 1e-5);
  check_close("free standard error of kind B",
              f_joint.hyper_table().numbers("free_standard_error")[hyper_row(f_joint, "in_B")],
              hyper(f_b, "phi", "free_standard_error"), 1e-5);
}

TEST_CASE("averaged gamma effects with an equation: each row has its own law") {
  const counts_of_kinds d;
  const lm::fitted_model f = lm::fit(by_equation(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const double phi_a = phi_of(f, "in_A");
  const double phi_b = phi_of(f, "in_B");

  const numbers xs{-0.5, 0.8, -0.5, 0.8};
  const numbers in_a{1.0, 1.0, 0.0, 0.0};
  const numbers in_b{0.0, 0.0, 1.0, 1.0};
  lm::data_table more;
  more.add_column("x", numbers(xs));
  more.add_column("in_A", numbers(in_a));
  more.add_column("in_B", numbers(in_b));
  more.add_factor("g", std::vector<int>{0, 0, 0, 0}, labels{"new"});

  const lm::result_table p = f.predict(more, {.quantities = {lm::predicted_parameters()},
                                              .effects = lm::effect_reading::averaged_over_law,
                                              .standard_errors = true});
  numbers ratio_to_exact(xs.size());
  for (std::size_t i = 0; i < xs.size(); ++i) {
    const double exact = std::exp(b0 + b1 * xs[i]);
    const double mu = p.numbers("mu")[i];
    const double se = p.numbers("mu.simulation_error")[i];
    const double phi = in_a[i] > 0.5 ? phi_a : phi_b;
    const double se_exact = exact * std::sqrt(phi / 4000.0);
    CHECK(std::isfinite(se));
    CHECK(se > 0.0);
    check_close("averaged mu row " + std::to_string(i), (mu - exact) / se, 0.0, 4.5);
    const double ratio = se / se_exact;
    CAPTURE(ratio);
    CHECK(ratio >= 0.8);
    CHECK(ratio <= 1.25);
    ratio_to_exact[i] = mu / exact;
  }
  check_close("same draws for kind A", ratio_to_exact[1], ratio_to_exact[0], 1e-12);
  check_close("same draws for kind B", ratio_to_exact[3], ratio_to_exact[2], 1e-12);
}

TEST_CASE("new gamma effects with an equation: the variation of each kind") {
  const counts_of_kinds d;
  const lm::fitted_model f = lm::fit(by_equation(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const double phi_a = phi_of(f, "in_A");
  const double phi_b = phi_of(f, "in_B");

  constexpr int draws = 400;
  const lm::result_table sim = f.simulate(d.table, draws, 123, {.effects = lm::simulated_effects::drawn});

  numbers group_mean(counts_of_kinds::n_groups, 0.0);
  for (int k = 0; k < counts_of_kinds::n_groups; ++k) {
    const std::size_t begin = static_cast<std::size_t>(k * counts_of_kinds::per_group);
    const std::size_t end = begin + static_cast<std::size_t>(counts_of_kinds::per_group);
    for (std::size_t i = begin; i < end; ++i) group_mean[static_cast<std::size_t>(k)] += std::exp(b0 + b1 * d.x[i]);
  }

  double sum_a = 0.0, sum_b = 0.0;
  for (int s = 1; s <= draws; ++s) {
    const auto& col = sim.numbers("draw[" + std::to_string(s) + "]");
    for (int k = 0; k < counts_of_kinds::n_groups; ++k) {
      const std::size_t begin = static_cast<std::size_t>(k * counts_of_kinds::per_group);
      const std::size_t end = begin + static_cast<std::size_t>(counts_of_kinds::per_group);
      double Y = 0.0;
      for (std::size_t i = begin; i < end; ++i) Y += col[i];
      const double M = group_mean[static_cast<std::size_t>(k)];
      const double ratio = Y / M - 1.0;
      const double stat = ratio * ratio - 1.0 / M;
      if (k < counts_of_kinds::groups_per_kind)
        sum_a += stat;
      else
        sum_b += stat;
    }
  }

  const double denom = static_cast<double>(draws * counts_of_kinds::groups_per_kind);
  check_close("simulated dispersion of kind A", sum_a / denom - phi_a, 0.0, 0.12 * phi_a);
  check_close("simulated dispersion of kind B", sum_b / denom - phi_b, 0.0, 0.12 * phi_b);
}

TEST_CASE("fit: a gamma effect joined with a Gaussian one, every hyperparameter by kind, against the two kinds apart") {
  // 60 groups of 10 gamma rows for each kind; the normal scores of the two effects have correlation 0.6 or -0.4
  constexpr int groups = 60, rows = 10;
  et::rng r(911);
  numbers y[3], in_a, in_b;  // of kind A, of kind B, of both
  std::vector<int> g[3];
  labels names[3];
  for (int k = 0; k < 2 * groups; ++k) {
    const int kind = k < groups ? 0 : 1;
    const double rho = kind == 0 ? 0.6 : -0.4, phi_u = kind == 0 ? 0.3 : 0.5, sigma = kind == 0 ? 0.5 : 0.6;
    const double z1 = r.norm(), z2 = rho * z1 + std::sqrt(1.0 - rho * rho) * r.norm();
    const double a = laplace::distrib::log_gamma1_distrib{0.0, phi_u}.quantile(laplace::math::Phi(z1));
    const double phi = std::exp(-1.2 + sigma * z2);
    names[2].push_back("g" + std::to_string(k)), names[kind].push_back(names[2].back());
    for (int m = 0; m < rows; ++m) {
      const double value = std::exp(laplace::distrib::log_gamma1_distrib{1.0 + a, phi}.quantile(r.unif()));
      y[2].push_back(value), y[kind].push_back(value);
      g[2].push_back(k), g[kind].push_back(k - kind * groups);
      in_a.push_back(1.0 - kind), in_b.push_back(kind);
    }
  }
  const auto table_of = [&](int k) {
    lm::data_table t;
    t.add_column("y", y[k]);
    t.add_factor("g", g[k], names[k]);
    if (k == 2) t.add_column("in_A", in_a), t.add_column("in_B", in_b);
    return t;
  };
  const auto model = [](const lm::term_sum& equation, bool by_kind) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gamma1"));
    auto u = m.effects("u", {.by = "g"});
    u.coordinate("mean", gamma_effect());
    u.coordinate("dispersion", lm::named_distrib("gaussian1"));
    u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
    if (by_kind)
      for (const std::string& name : {"mean.phi", "dispersion.sigma", "correlation"}) u.hyper(name) = equation;
    m.parameter("mu") = equation + u["mean"];
    m.parameter("phi") = equation + u["dispersion"];
    return m;
  };
  const lm::data_table both = table_of(2), of_a = table_of(0), of_b = table_of(1);
  const lm::fitted_model f = lm::fit(model(lm::linear_term("in_A") + lm::linear_term("in_B"), true), both, tight);
  const lm::fitted_model apart[2] = {lm::fit(model(lm::intercept_term(), false), of_a, tight),
                                     lm::fit(model(lm::intercept_term(), false), of_b, tight)};
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  for (const lm::fitted_model& one : apart) REQUIRE(one.certificate().state == lm::certificate_state::converged);
  check_close("joined, criterion against the sum of kinds", f.criterion().value,
              apart[0].criterion().value + apart[1].criterion().value, 1e-9);
  const lm::result_table& h = f.hyper_table();
  for (const std::string& of : {"mean.phi", "dispersion.sigma", "correlation"})
    for (int k = 0; k < 2; ++k) {
      const std::string label = k == 0 ? "in_A" : "in_B", row = of + ": " + label;
      const std::size_t i = row_of(h, {{"name", of}, {"label", label}});
      check_close(row, h.numbers("free_estimate")[i], hyper(apart[k], of, "free_estimate"), 1e-5);
      check_close(row + " error", h.numbers("free_standard_error")[i], hyper(apart[k], of, "free_standard_error"), 1e-5);
    }
}
