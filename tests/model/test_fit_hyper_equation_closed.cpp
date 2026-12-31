// Closed-form restricted and marginal likelihoods for Gaussian responses with Gaussian effects and hyperparameter equations.
#include "hyper_equation_fit_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <vector>

using namespace hyper_equation_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

constexpr double bound_criterion = 1e-6;
constexpr double bound_gradient = 1e-5;
constexpr double bound_hessian_inverse = 1e-3;

// Lower-triangular Cholesky factor L of a symmetric positive definite m by m matrix A (row-major).
numbers cholesky(const numbers& a, std::size_t m) {
  numbers l(m * m, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double sum = a[i * m + j];
      for (std::size_t k = 0; k < j; ++k) sum -= l[i * m + k] * l[j * m + k];
      if (i == j) {
        REQUIRE(sum > 0.0);
        l[i * m + j] = std::sqrt(sum);
      } else {
        l[i * m + j] = sum / l[j * m + j];
      }
    }
  }
  return l;
}

double log_det_from_cholesky(const numbers& l, std::size_t m) {
  double s = 0.0;
  for (std::size_t i = 0; i < m; ++i) s += std::log(l[i * m + i]);
  return 2.0 * s;
}

// Solves L w = rhs for lower-triangular L (m by m, row-major).
numbers forward_solve(const numbers& l, std::size_t m, const numbers& rhs) {
  numbers w(m, 0.0);
  for (std::size_t i = 0; i < m; ++i) {
    double sum = rhs[i];
    for (std::size_t k = 0; k < i; ++k) sum -= l[i * m + k] * w[k];
    w[i] = sum / l[i * m + i];
  }
  return w;
}

// Solves L L' w = rhs.
numbers cholesky_solve(const numbers& l, std::size_t m, const numbers& rhs) {
  numbers w = forward_solve(l, m, rhs);
  for (std::size_t i = m; i-- > 0;) {
    double sum = w[i];
    for (std::size_t k = i + 1; k < m; ++k) sum -= l[k * m + i] * w[k];
    w[i] = sum / l[i * m + i];
  }
  return w;
}

// Rows of each subject, grouped by subject index 0 .. n_subjects - 1.
std::vector<std::vector<std::size_t>> subject_rows(const std::vector<int>& g, int n_subjects) {
  std::vector<std::vector<std::size_t>> rows(static_cast<std::size_t>(n_subjects));
  for (std::size_t i = 0; i < g.size(); ++i) rows[static_cast<std::size_t>(g[i])].push_back(i);
  return rows;
}

// V_i = s^2 I + Z_i D_i Z_i', where Z_i has q = 1 (column 1) or q = 2 (columns 1 and x).
numbers build_v(const numbers& x, const std::vector<std::size_t>& rows, std::size_t q, double s, const numbers& d) {
  const std::size_t ni = rows.size();
  numbers v(ni * ni, 0.0);
  for (std::size_t a = 0; a < ni; ++a) {
    const double za[2] = {1.0, x[rows[a]]};
    for (std::size_t b = 0; b <= a; ++b) {
      const double zb[2] = {1.0, x[rows[b]]};
      double val = a == b ? s * s : 0.0;
      for (std::size_t c = 0; c < q; ++c)
        for (std::size_t e = 0; e < q; ++e) val += za[c] * d[c * q + e] * zb[e];
      v[a * ni + b] = val;
      v[b * ni + a] = val;
    }
  }
  return v;
}

// Restricted negative log-likelihood: 1/2 [sum log|V_i| + log|sum X_i' V_i^-1 X_i| + sum r_i' V_i^-1 r_i] + (n - 2)/2 log(2 pi).
double restricted_likelihood(const numbers& y, const numbers& x, const std::vector<int>& g, int n_subjects,
                             std::size_t q, double s, const std::function<numbers(int)>& cov_of_subject) {
  const auto by_subject = subject_rows(g, n_subjects);
  const double pi = std::acos(-1.0);
  std::vector<numbers> factors(static_cast<std::size_t>(n_subjects));
  double sum_log_det_v = 0.0;
  numbers xvx(4, 0.0);
  numbers xvy(2, 0.0);
  for (int subj = 0; subj < n_subjects; ++subj) {
    const auto& rows = by_subject[static_cast<std::size_t>(subj)];
    const std::size_t ni = rows.size();
    const numbers v = build_v(x, rows, q, s, cov_of_subject(subj));
    numbers l = cholesky(v, ni);
    sum_log_det_v += log_det_from_cholesky(l, ni);

    numbers x0(ni, 1.0), x1(ni), yi(ni);
    for (std::size_t a = 0; a < ni; ++a) {
      x1[a] = x[rows[a]];
      yi[a] = y[rows[a]];
    }
    const numbers w0 = forward_solve(l, ni, x0);
    const numbers w1 = forward_solve(l, ni, x1);
    const numbers wy = forward_solve(l, ni, yi);
    for (std::size_t a = 0; a < ni; ++a) {
      xvx[0] += w0[a] * w0[a];
      xvx[1] += w0[a] * w1[a];
      xvx[3] += w1[a] * w1[a];
      xvy[0] += w0[a] * wy[a];
      xvy[1] += w1[a] * wy[a];
    }
    factors[static_cast<std::size_t>(subj)] = std::move(l);
  }
  xvx[2] = xvx[1];
  const numbers lm_mat = cholesky(xvx, 2);
  const double log_det_xvx = log_det_from_cholesky(lm_mat, 2);
  const numbers beta = cholesky_solve(lm_mat, 2, xvy);

  double sum_quad = 0.0;
  for (int subj = 0; subj < n_subjects; ++subj) {
    const auto& rows = by_subject[static_cast<std::size_t>(subj)];
    const std::size_t ni = rows.size();
    numbers ri(ni);
    for (std::size_t a = 0; a < ni; ++a) ri[a] = y[rows[a]] - beta[0] - beta[1] * x[rows[a]];
    const numbers wr = forward_solve(factors[static_cast<std::size_t>(subj)], ni, ri);
    for (double val : wr) sum_quad += val * val;
  }
  const double n = static_cast<double>(y.size());
  return 0.5 * (sum_log_det_v + log_det_xvx + sum_quad) + 0.5 * (n - 2.0) * std::log(2.0 * pi);
}

// Marginal negative log-likelihood with beta given: 1/2 [sum log|V_i| + sum r_i' V_i^-1 r_i] + n/2 log(2 pi).
double marginal_likelihood(const numbers& y, const numbers& x, const std::vector<int>& g, int n_subjects, std::size_t q,
                           double s, double beta0, double beta1, const std::function<numbers(int)>& cov_of_subject) {
  const auto by_subject = subject_rows(g, n_subjects);
  const double pi = std::acos(-1.0);
  double sum_log_det_v = 0.0;
  double sum_quad = 0.0;
  for (int subj = 0; subj < n_subjects; ++subj) {
    const auto& rows = by_subject[static_cast<std::size_t>(subj)];
    const std::size_t ni = rows.size();
    const numbers v = build_v(x, rows, q, s, cov_of_subject(subj));
    const numbers l = cholesky(v, ni);
    sum_log_det_v += log_det_from_cholesky(l, ni);
    numbers ri(ni);
    for (std::size_t a = 0; a < ni; ++a) ri[a] = y[rows[a]] - beta0 - beta1 * x[rows[a]];
    const numbers wr = forward_solve(l, ni, ri);
    for (double val : wr) sum_quad += val * val;
  }
  const double n = static_cast<double>(y.size());
  return 0.5 * (sum_log_det_v + sum_quad) + 0.5 * n * std::log(2.0 * pi);
}

numbers make_z_grid(int n_subjects) {
  numbers z(static_cast<std::size_t>(n_subjects));
  for (int k = 0; k < n_subjects; ++k) z[static_cast<std::size_t>(k)] = static_cast<double>(k) / (n_subjects - 1);
  return z;
}

// Two groups of subjects with correlated random intercept and slope.
struct correlated_subjects {
  numbers y, x, in_A, in_B;
  std::vector<int> g, subject_group;
  labels subject_names;
  lm::data_table table;

  correlated_subjects(std::uint64_t seed, int subjects_of_group, int rows_of_subject, double sd1, double sd2,
                      double rho_A, double rho_B, double noise) {
    et::rng r(seed);
    const double rhos[2] = {rho_A, rho_B};
    int s = 0;
    for (int grp = 0; grp < 2; ++grp) {
      const double rho = rhos[grp];
      const double root = std::sqrt(1.0 - rho * rho);
      for (int k = 0; k < subjects_of_group; ++k, ++s) {
        subject_names.push_back("s" + std::to_string(s));
        subject_group.push_back(grp);
        const double z1 = r.norm(), z2 = r.norm();
        const double b0 = sd1 * z1;
        const double b1 = sd2 * (rho * z1 + root * z2);
        for (int m = 0; m < rows_of_subject; ++m) {
          const double xi = r.norm();
          g.push_back(s);
          x.push_back(xi);
          y.push_back(0.5 + 0.3 * xi + b0 + b1 * xi + noise * r.norm());
          in_A.push_back(grp == 0 ? 1.0 : 0.0);
          in_B.push_back(grp == 1 ? 1.0 : 0.0);
        }
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_column("in_A", in_A);
    table.add_column("in_B", in_B);
    table.add_factor("g", g, subject_names);
  }

  correlated_subjects(const correlated_subjects&) = delete;
  correlated_subjects& operator=(const correlated_subjects&) = delete;
};

}  // namespace

TEST_CASE("equation of a hyperparameter: closed-form restricted likelihood and derivatives") {
  const numbers z_of_subject = make_z_grid(60);
  const grouped_subjects d(21, z_of_subject, [](double zv) { return std::exp(-1.0 + 1.2 * zv); }, 6, 0.5);

  lm::model_description m = model_with_sd(lm::intercept_term() + lm::linear_term("z"));
  m.parameter("sigma") = lm::intercept_term().role(lm::on_criterion);
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  print_fit("closed reml", f);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::named_covariance cc = f.criterion_covariance();
  REQUIRE(f.data().u.size() == 3);
  REQUIRE(cc.names.row_count() == 3);
  CHECK(cc.names.text("equation")[0] == "");
  CHECK(cc.names.text("term")[0] == "u");
  CHECK(cc.names.text("name")[0] == "sd[1]: intercept");
  CHECK(cc.names.text("equation")[1] == "");
  CHECK(cc.names.text("term")[1] == "u");
  CHECK(cc.names.text("name")[1] == "sd[1]: z");
  CHECK(cc.names.text("equation")[2] == "sigma");
  CHECK(cc.names.text("term")[2] == "intercept");
  CHECK(cc.names.text("name")[2] == "intercept");

  const auto eval_reml = [&](const numbers& u) {
    const double s = std::exp(u[2]);
    return restricted_likelihood(d.y, d.x, d.g, 60, 1, s, [&](int subj) {
      const double sd = std::exp(u[0] + u[1] * z_of_subject[static_cast<std::size_t>(subj)]);
      return numbers{sd * sd};
    });
  };

  const numbers& u_hat = f.data().u;
  const double f0 = eval_reml(u_hat);
  check_close("restricted likelihood", f.criterion().value, f0, bound_criterion);

  const double hg = 1e-4;
  for (std::size_t a = 0; a < 3; ++a) {
    numbers up = u_hat, um = u_hat;
    up[a] += hg;
    um[a] -= hg;
    const double grad = (eval_reml(up) - eval_reml(um)) / (2.0 * hg);
    check_close("gradient[" + std::to_string(a) + "]", grad, 0.0, bound_gradient);
  }

  const double hh = 1e-3;
  numbers hess(9, 0.0);
  for (std::size_t a = 0; a < 3; ++a) {
    numbers up = u_hat, um = u_hat;
    up[a] += hh;
    um[a] -= hh;
    hess[a * 3 + a] = (eval_reml(up) - 2.0 * f0 + eval_reml(um)) / (hh * hh);
    for (std::size_t b = a + 1; b < 3; ++b) {
      numbers upp = u_hat, upm = u_hat, ump = u_hat, umm = u_hat;
      upp[a] += hh;
      upp[b] += hh;
      upm[a] += hh;
      upm[b] -= hh;
      ump[a] -= hh;
      ump[b] += hh;
      umm[a] -= hh;
      umm[b] -= hh;
      const double hij = (eval_reml(upp) - eval_reml(upm) - eval_reml(ump) + eval_reml(umm)) / (4.0 * hh * hh);
      hess[a * 3 + b] = hij;
      hess[b * 3 + a] = hij;
    }
  }
  check_close("hessian times criterion_covariance", distance_from_inverse(hess, cc.values, 3), 0.0,
              bound_hessian_inverse);
}

TEST_CASE("equation of a hyperparameter: closed-form marginal likelihood and quadrature") {
  const numbers z_of_subject = make_z_grid(60);
  const grouped_subjects d(21, z_of_subject, [](double zv) { return std::exp(-1.0 + 1.2 * zv); }, 6, 0.5);

  lm::model_description m;
  auto u = m.effects("u", {.by = "g", .size = 1});
  u.hyper("sd") = lm::intercept_term() + lm::linear_term("z");
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") =
      lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) + u[1];
  m.parameter("sigma") = lm::intercept_term().role(lm::on_criterion);

  const lm::fitted_model f = lm::fit(m, d.table, tight);
  print_fit("closed ml", f);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::named_covariance cc = f.criterion_covariance();
  const std::size_t i_sd0 = row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", "sd[1]: intercept"}});
  const std::size_t i_sd1 = row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", "sd[1]: z"}});
  const std::size_t i_b0 = row_of(cc.names, {{"equation", "mu"}, {"name", "intercept"}});
  const std::size_t i_b1 = row_of(cc.names, {{"equation", "mu"}, {"name", "x"}});
  const std::size_t i_sig = row_of(cc.names, {{"equation", "sigma"}, {"name", "intercept"}});

  const numbers& u_hat = f.data().u;
  const double sd0 = u_hat[i_sd0];
  const double sd1 = u_hat[i_sd1];
  const double beta0 = u_hat[i_b0];
  const double beta1 = u_hat[i_b1];
  const double s = std::exp(u_hat[i_sig]);

  const double ml = marginal_likelihood(d.y, d.x, d.g, 60, 1, s, beta0, beta1, [&](int subj) {
    const double sd = std::exp(sd0 + sd1 * z_of_subject[static_cast<std::size_t>(subj)]);
    return numbers{sd * sd};
  });
  check_close("marginal likelihood", f.criterion().value, ml, bound_criterion);

  const auto by_subject = subject_rows(d.g, 60);
  const double pi = std::acos(-1.0);
  const double inv_s2 = 1.0 / (s * s);
  const double obs_const = std::log(s) + 0.5 * std::log(2.0 * pi);
  constexpr int n_pts = 401;
  double quad_criterion = 0.0;
  for (int subj = 0; subj < 60; ++subj) {
    const auto& rows = by_subject[static_cast<std::size_t>(subj)];
    const double sd = std::exp(sd0 + sd1 * z_of_subject[static_cast<std::size_t>(subj)]);
    const double inv_sd2 = 1.0 / (sd * sd);
    const double prior_const = std::log(sd) + 0.5 * std::log(2.0 * pi);
    double sum_resid = 0.0;
    for (const std::size_t row : rows) sum_resid += d.y[row] - (beta0 + beta1 * d.x[row]);
    const double cond_var = 1.0 / (static_cast<double>(rows.size()) * inv_s2 + inv_sd2);
    const double cond_mean = cond_var * sum_resid * inv_s2;
    const double cond_sd = std::sqrt(cond_var);
    const double lo = cond_mean - 12.0 * cond_sd;
    const double step = 24.0 * cond_sd / static_cast<double>(n_pts - 1);

    numbers log_f(n_pts);
    double max_log = -std::numeric_limits<double>::infinity();
    for (int p = 0; p < n_pts; ++p) {
      const double b = lo + static_cast<double>(p) * step;
      double lv = -0.5 * b * b * inv_sd2 - prior_const;
      for (const std::size_t row : rows) {
        const double e = d.y[row] - (beta0 + beta1 * d.x[row]) - b;
        lv -= 0.5 * e * e * inv_s2 + obs_const;
      }
      log_f[static_cast<std::size_t>(p)] = lv;
      if (lv > max_log) max_log = lv;
    }
    double sum_w = 0.0;
    for (int p = 0; p < n_pts; ++p) {
      const double w = (p == 0 || p == n_pts - 1) ? 0.5 : 1.0;
      sum_w += w * std::exp(log_f[static_cast<std::size_t>(p)] - max_log);
    }
    quad_criterion -= max_log + std::log(sum_w * step);
  }
  check_close("quadrature marginal likelihood", f.criterion().value, quad_criterion, bound_criterion);
}

TEST_CASE("equation of a hyperparameter: two effects with equation on correlation and on sd[1]") {
  const correlated_subjects d(23, 60, 8, 0.8, 0.6, 0.6, -0.4, 0.4);

  {
    lm::model_description m;
    auto u = m.effects("u", {.by = "g", .size = 2});
    u.hyper("correlation") = lm::intercept_term() + lm::linear_term("in_B");
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u[1] + u[2] * lm::column("x");
    m.parameter("sigma") = lm::intercept_term().role(lm::on_criterion);

    const lm::fitted_model f = lm::fit(m, d.table, tight);
    print_fit("closed two effects correlation", f);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const lm::named_covariance cc = f.criterion_covariance();
    const numbers& u_hat = f.data().u;
    const double s1 = std::exp(u_hat[row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", "sd[1]"}})]);
    const double s2 = std::exp(u_hat[row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", "sd[2]"}})]);
    const double c0 = u_hat[row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", "correlation: intercept"}})];
    const double c1 = u_hat[row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", "correlation: in_B"}})];
    const double s = std::exp(u_hat[row_of(cc.names, {{"equation", "sigma"}, {"name", "intercept"}})]);
    const double rho_A = std::tanh(c0);
    const double rho_B = std::tanh(c0 + c1);
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
      std::printf("  two effects tanh(u): rho_A = %.6g, rho_B = %.6g\n", rho_A, rho_B);

    const double reml = restricted_likelihood(d.y, d.x, d.g, 120, 2, s, [&](int subj) {
      const double rho = d.subject_group[static_cast<std::size_t>(subj)] == 0 ? rho_A : rho_B;
      return numbers{s1 * s1, rho * s1 * s2, rho * s1 * s2, s2 * s2};
    });
    check_close("two effects correlation reml", f.criterion().value, reml, bound_criterion);
  }

  {
    lm::model_description m;
    auto u = m.effects("u", {.by = "g", .size = 2});
    u.hyper("sd[1]") = lm::intercept_term() + lm::linear_term("in_B");
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u[1] + u[2] * lm::column("x");
    m.parameter("sigma") = lm::intercept_term().role(lm::on_criterion);

    const lm::fitted_model f = lm::fit(m, d.table, tight);
    print_fit("closed two effects sd[1]", f);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const lm::named_covariance cc = f.criterion_covariance();
    const numbers& u_hat = f.data().u;
    const double a0 = u_hat[row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", "sd[1]: intercept"}})];
    const double a1 = u_hat[row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", "sd[1]: in_B"}})];
    const double s2 = std::exp(u_hat[row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", "sd[2]"}})]);
    const double rho = std::tanh(u_hat[row_of(cc.names, {{"equation", ""}, {"term", "u"}, {"name", "correlation"}})]);
    const double s = std::exp(u_hat[row_of(cc.names, {{"equation", "sigma"}, {"name", "intercept"}})]);

    const double reml = restricted_likelihood(d.y, d.x, d.g, 120, 2, s, [&](int subj) {
      const double in_b = static_cast<double>(d.subject_group[static_cast<std::size_t>(subj)]);
      const double s1 = std::exp(a0 + a1 * in_b);
      return numbers{s1 * s1, rho * s1 * s2, rho * s1 * s2, s2 * s2};
    });
    check_close("two effects sd[1] reml", f.criterion().value, reml, bound_criterion);
  }
}
