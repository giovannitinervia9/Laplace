// The restricted likelihood of two jumps of each subject against its definition: the positions are far apart, so the likelihood
// of a subject is a sum over the pairs of intervals between its rows, and the probability that the positions are in the other
// order is below 1e-9.
#include "on_device.hpp"
#include "break_point_exact.hpp"
#include "fit_common.hpp"
#include "save_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;
using namespace break_point_exact;

namespace {

struct two_jumps {
  int subjects = 12, rows = 12;
  numbers y, z;
  std::vector<int> subject;
  lm::data_table table() const {
    lm::data_table t;
    numbers y_copy = y, z_copy = z;
    std::vector<int> subject_copy = subject;
    labels names;
    names.reserve(static_cast<std::size_t>(subjects));
    for (int g = 1; g <= subjects; ++g) names.push_back("s" + std::to_string(g));
    t.add_column("y", std::move(y_copy));
    t.add_column("z", std::move(z_copy));
    t.add_factor("id", std::move(subject_copy), std::move(names));
    return t;
  }
};

two_jumps simulate_two_jumps() {
  et::rng r(409);
  two_jumps d;
  const auto total = static_cast<std::size_t>(d.subjects) * static_cast<std::size_t>(d.rows);
  d.y.reserve(total), d.z.reserve(total), d.subject.reserve(total);
  for (int g = 0; g < d.subjects; ++g) {
    const double psi1 = 3.0 + 0.5 * r.norm();
    const double psi2 = 7.5 + 0.5 * r.norm();
    for (int j = 0; j < d.rows; ++j) {
      const double z = 10.0 * (static_cast<double>(j) + r.unif()) / static_cast<double>(d.rows);
      const double y = 1.0 + 1.5 * (z > psi1 ? 1.0 : 0.0) + 1.2 * (z > psi2 ? 1.0 : 0.0) + 0.5 * r.norm();
      d.z.push_back(z);
      d.y.push_back(y);
      d.subject.push_back(g);
    }
  }
  return d;
}

double gaussian_log_density(double y, double eta, double log_sigma) {
  const double sigma = std::exp(log_sigma);
  const double z = (y - eta) / sigma;
  return -log_sigma - 0.5 * std::log(2.0 * std::numbers::pi) - 0.5 * z * z;
}

// p = (log s1, log s2, base, change1, change2, position1, position2, log sigma)
double log_likelihood(const two_jumps& d, const numbers& p) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  const double s1 = std::exp(p[0]), s2 = std::exp(p[1]);
  const double base = p[2], change1 = p[3], change2 = p[4], pos1 = p[5], pos2 = p[6], log_sigma = p[7];
  const int J = d.rows;
  const auto n = static_cast<std::size_t>(J);
  numbers c0(n + 1, 0.0), c1(n + 1, 0.0), c2(n + 1, 0.0);
  numbers lp1(n + 1, -inf), lp2(n + 1, -inf);
  numbers lw;
  lw.reserve((n + 1) * (n + 2) / 2);

  double total = 0.0;
  for (int g = 0; g < d.subjects; ++g) {
    const std::size_t offset = static_cast<std::size_t>(g) * n;
    for (std::size_t j = 0; j < n; ++j) {
      const double y = d.y[offset + j];
      c0[j + 1] = c0[j] + gaussian_log_density(y, base, log_sigma);
      c1[j + 1] = c1[j] + gaussian_log_density(y, base + change1, log_sigma);
      c2[j + 1] = c2[j] + gaussian_log_density(y, base + change1 + change2, log_sigma);
    }
    for (std::size_t m = 0; m <= n; ++m) {
      const double a1 = m == 0 ? -inf : (d.z[offset + m - 1] - pos1) / s1;
      const double b1 = m == n ? inf : (d.z[offset + m] - pos1) / s1;
      const double p1 = normal_probability(a1, b1);
      lp1[m] = p1 > 0.0 ? std::log(p1) : -inf;
      const double a2 = m == 0 ? -inf : (d.z[offset + m - 1] - pos2) / s2;
      const double b2 = m == n ? inf : (d.z[offset + m] - pos2) / s2;
      const double p2 = normal_probability(a2, b2);
      lp2[m] = p2 > 0.0 ? std::log(p2) : -inf;
    }
    lw.clear();
    double max_lw = -inf;
    for (std::size_t m1 = 0; m1 <= n; ++m1) {
      if (!std::isfinite(lp1[m1])) continue;
      for (std::size_t m2 = m1; m2 <= n; ++m2) {
        if (!std::isfinite(lp2[m2])) continue;
        const double l = c0[m1] + (c1[m2] - c1[m1]) + (c2[n] - c2[m2]);
        const double v = lp1[m1] + lp2[m2] + l;
        lw.push_back(v);
        if (v > max_lw) max_lw = v;
      }
    }
    if (!std::isfinite(max_lw)) return -inf;
    double sum = 0.0;
    for (const double v : lw) sum += std::exp(v - max_lw);
    total += max_lw + std::log(sum);
  }
  return total;
}

double log_determinant(const numbers& a, std::size_t n) {
  numbers l(n * n, 0.0);
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double s = a[i * n + j];
      for (std::size_t k = 0; k < j; ++k) s -= l[i * n + k] * l[j * n + k];
      if (i == j) {
        REQUIRE(s > 0.0);
        l[i * n + i] = std::sqrt(s);
        sum += 2.0 * std::log(l[i * n + i]);
      } else {
        l[i * n + j] = s / l[j * n + j];
      }
    }
  }
  return sum;
}

struct restricted_value {
  double value;
  numbers b;           // where the log-likelihood has its maximum, given the other numbers
  numbers covariance;  // of b, given the other numbers
};

restricted_value restricted_at(const two_jumps& d, numbers p) {
  constexpr double h = 1e-4;
  constexpr std::size_t first = 2, k = 5;
  const auto eval = [&](const numbers& q) { return log_likelihood(d, q); };
  const auto derivatives = [&](const numbers& at, double center, numbers& g, numbers& neg_h) {
    g.assign(k, 0.0);
    neg_h.assign(k * k, 0.0);
    for (std::size_t a = 0; a < k; ++a) {
      const std::size_t ia = first + a;
      numbers q = at;
      q[ia] = at[ia] + h;
      const double fp = eval(q);
      q[ia] = at[ia] - h;
      const double fm = eval(q);
      g[a] = (fp - fm) / (2.0 * h);
      neg_h[a * k + a] = -(fp - 2.0 * center + fm) / (h * h);
      for (std::size_t b = a + 1; b < k; ++b) {
        const std::size_t ib = first + b;
        q = at;
        q[ia] = at[ia] + h, q[ib] = at[ib] + h;
        const double fpp = eval(q);
        q[ib] = at[ib] - h;
        const double fpm = eval(q);
        q[ia] = at[ia] - h;
        const double fmm = eval(q);
        q[ib] = at[ib] + h;
        const double fmp = eval(q);
        neg_h[a * k + b] = neg_h[b * k + a] = -(fpp - fpm - fmp + fmm) / (4.0 * h * h);
      }
    }
  };

  double val = eval(p);
  numbers g, neg_h, inv;
  bool stopped = false;
  for (int iter = 0; iter < 30; ++iter) {
    derivatives(p, val, g, neg_h);
    REQUIRE(break_point_exact::detail::invert_matrix(neg_h, k, inv));
    numbers step(k, 0.0);
    double max_step = 0.0, dot = 0.0;
    for (std::size_t a = 0; a < k; ++a) {
      for (std::size_t b = 0; b < k; ++b) step[a] += inv[a * k + b] * g[b];
      max_step = std::max(max_step, std::fabs(step[a]));
      dot += g[a] * step[a];
    }
    if (max_step < 1e-8) {
      stopped = true;
      break;
    }
    if (dot < 0.0) {
      step = g;
      max_step = 0.0;
      for (std::size_t a = 0; a < k; ++a) max_step = std::max(max_step, std::fabs(step[a]));
    }
    double alpha = 1.0;
    bool accepted = false;
    for (int halve = 0; halve <= 20; ++halve, alpha *= 0.5) {
      numbers q = p;
      for (std::size_t a = 0; a < k; ++a) q[first + a] += alpha * step[a];
      const double next = eval(q);
      if (std::isfinite(next) && next >= val) {
        p = std::move(q);
        val = next;
        accepted = true;
        break;
      }
    }
    if (max_step * alpha < 1e-8) {
      stopped = true;
      break;
    }
    if (!accepted) break;
  }
  REQUIRE(stopped);

  derivatives(p, val, g, neg_h);
  const double value = val + 2.5 * std::log(2.0 * std::numbers::pi) - 0.5 * log_determinant(neg_h, k);
  REQUIRE(break_point_exact::detail::invert_matrix(neg_h, k, inv));
  return {value, {p[2], p[3], p[4], p[5], p[6]}, inv};
}

}  // namespace

TEST_CASE("fit: two jumps of each subject by restricted likelihood against its definition" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const two_jumps d = simulate_two_jumps();
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") =
      lm::intercept_term() +
      lm::break_point_term("z", {.kind = lm::jump_change, .count = 2}).position(lm::intercept_term() + lm::random_term("id"));

  lm::fit_options o{.method = lm::fit_method::marginal_laplace};
  o.break_points = lm::break_point_fit_settings{.intervals = false};  // they and the choice of the starting places take time
  o.starts = {{"mu.position[1]", "intercept", "intercept", 3.0}, {"mu.position[2]", "intercept", "intercept", 7.5}};
  const lm::fitted_model f = lm::fit(m, d.table(), o);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.criterion().kind == lm::criterion_kind::restricted_likelihood);

  const lm::result_table& h = f.hyper_table();
  const std::array<std::string, 5> equations{"mu", "mu.change[1]", "mu.change[2]", "mu.position[1]", "mu.position[2]"};
  numbers p{h.numbers("free_estimate")[row_of(h, {{"equation", "mu.position[1]"}})],
            h.numbers("free_estimate")[row_of(h, {{"equation", "mu.position[2]"}})]};
  for (const std::string& e : equations) p.push_back(coefficient(f, e, "intercept"));
  p.push_back(coefficient(f, "sigma", "intercept"));

  const restricted_value exact = restricted_at(d, p);
  check_close("restricted log-likelihood", f.log_likelihood().value, exact.value, 1e-6);
  for (std::size_t i = 0; i < 5; ++i) check_close("coefficient of " + equations[i], p[i + 2], exact.b[i], 1e-5);

  // the three numbers on the criterion are at its maximum, and the standard errors are those of its second derivatives
  constexpr double step = 0.02;
  constexpr std::array<std::size_t, 3> outer{0, 1, 7};
  const auto at = [&](std::size_t a, double da, std::size_t b, double db) {
    numbers q = p;
    q[outer[a]] += da, q[outer[b]] += db;
    return restricted_at(d, q);
  };
  std::vector<restricted_value> up, down;
  for (std::size_t a = 0; a < 3; ++a) up.push_back(at(a, step, a, 0.0)), down.push_back(at(a, -step, a, 0.0));
  numbers H(9), V;
  for (std::size_t a = 0; a < 3; ++a) {
    H[a * 4] = -(up[a].value - 2.0 * exact.value + down[a].value) / (step * step);
    for (std::size_t b = 0; b < a; ++b)
      H[a * 3 + b] = H[b * 3 + a] = -(at(a, step, b, step).value - at(a, step, b, -step).value - at(a, -step, b, step).value +
                                      at(a, -step, b, -step).value) / (4.0 * step * step);
  }
  REQUIRE(break_point_exact::detail::invert_matrix(H, 3, V));
  const numbers outer_errors{h.numbers("free_standard_error")[row_of(h, {{"equation", "mu.position[1]"}})],
                             h.numbers("free_standard_error")[row_of(h, {{"equation", "mu.position[2]"}})],
                             coefficient(f, "sigma", "intercept", "standard_error")};
  for (std::size_t a = 0; a < 3; ++a) {
    CAPTURE(a);
    double newton = 0.0;
    for (std::size_t b = 0; b < 3; ++b) newton += V[a * 3 + b] * (up[b].value - down[b].value) / (2.0 * step);
    check_close("step to the maximum, in standard errors", newton / std::sqrt(V[a * 4]), 0.0, 0.01);
    check_close("standard error of a number on the criterion", outer_errors[a] / std::sqrt(V[a * 4]), 1.0, 1e-3);
  }
  for (std::size_t i = 0; i < 5; ++i) {
    const auto move = [&](std::size_t a) { return (up[a].b[i] - down[a].b[i]) / (2.0 * step); };
    double v = exact.covariance[i * 6];
    for (std::size_t a = 0; a < 3; ++a)
      for (std::size_t b = 0; b < 3; ++b) v += move(a) * V[a * 3 + b] * move(b);
    check_close("standard error of " + equations[i], coefficient(f, equations[i], "intercept", "standard_error") / std::sqrt(v), 1.0, 1e-3);
  }

  // the certificate has the error of the Laplace approximation, and reports it above 0.1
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

  // what comes after the fit
  CHECK(f.criterion_covariance().names.row_count() == 8);
  const lm::result_table ic = f.information_criterion_table();
  CHECK(ic.text("criterion") == labels{"marginal_aic", "marginal_bic"});
  CHECK(ic.numbers("degrees_of_freedom") == numbers{8.0, 8.0});

  const lm::result_table& bp = f.break_point_table();
  REQUIRE(bp.row_count() == 2);
  for (std::size_t b = 0; b < 2; ++b) {
    CHECK(bp.numbers("position")[b] == p[5 + b]);
    check_close("standard error of a position", bp.numbers("standard_error")[b],
                coefficient(f, equations[3 + b], "intercept", "standard_error"), 1e-12);
    CHECK(bp.text("lower_state")[b] == "not_computed");
  }

  // the curve of the average subject: nothing, the first jump, then both
  lm::data_table grid;
  grid.add_column("z", numbers{p[5] - 1.0, 0.5 * (p[5] + p[6]), p[6] + 1.0});
  const lm::result_table curve = f.term_table("mu", "break_point(z)", grid);
  CHECK(curve.numbers("estimate")[0] == 0.0);
  check_close("curve after one jump", curve.numbers("estimate")[1], p[3], 1e-12);
  check_close("curve after two jumps", curve.numbers("estimate")[2], p[3] + p[4], 1e-12);
  check_close("its error after one jump", curve.numbers("standard_error")[1],
              coefficient(f, "mu.change[1]", "intercept", "standard_error"), 1e-12);

  const lm::data_table rows = d.table();
  save_test::check_saved(f, &rows);
}
