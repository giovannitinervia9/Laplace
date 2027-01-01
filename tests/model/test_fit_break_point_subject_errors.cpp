// The standard error of the curve of one known subject with a random break-point, against direct quadrature of the
// conditional moments of its effects and their derivatives in the outer parameters.
#include "on_device.hpp"
#include "break_point_exact.hpp"
#include "fit_common.hpp"
#include "save_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;
using namespace break_point_exact;

namespace {

constexpr int n_subjects = 20, n_rows = 10;

struct data {
  numbers y, z;
  std::vector<int> subject;
  labels names;

  lm::data_table table() const {
    lm::data_table t;
    numbers yc = y, zc = z;
    std::vector<int> sc = subject;
    labels nc = names;
    t.add_column("y", std::move(yc));
    t.add_column("z", std::move(zc));
    t.add_factor("id", std::move(sc), std::move(nc));
    return t;
  }
};

data simulated() {
  et::rng r(417);
  data d;
  for (int g = 0; g < n_subjects; ++g) d.names.push_back("s" + std::to_string(g + 1));
  for (int g = 0; g < n_subjects; ++g) {
    const double level = 1.0 + 0.5 * r.norm();
    const double psi = 5.0 + 0.7 * r.norm();
    for (int j = 0; j < n_rows; ++j) {
      const double z = static_cast<double>(j) + r.unif();
      const double y = level + 0.2 * z + 1.0 * std::max(z - psi, 0.0) + 0.4 * r.norm();
      d.y.push_back(y);
      d.z.push_back(z);
      d.subject.push_back(g);
    }
  }
  return d;
}

lm::model_description subject_model() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("z") + lm::random_term("id") +
                      lm::break_point_term("z", {.kind = lm::slope_change})
                          .position(lm::intercept_term() + lm::random_term("id"));
  return m;
}

struct fitted_pair {
  data d = simulated();
  lm::fitted_model ml;
  lm::fitted_model reml;

  fitted_pair()
      : ml(lm::fit(subject_model(), d.table())),
        reml(lm::fit(subject_model(), d.table(), {.method = lm::fit_method::marginal_laplace})) {}
};

const fitted_pair& fits() {
  static const fitted_pair pair;
  return pair;
}

struct subject_moments {
  double level, position, v11, v12, v22;
};

// Moments of (level deviation, position deviation) given the response of subject g, by composite Simpson quadrature over
// [p - 10 s2, p + 10 s2] split at the z values of the subject inside that range.
subject_moments moments_of(const data& d, int g, const std::array<double, 7>& t) {
  const double s1 = std::exp(t[0]), s2 = std::exp(t[1]);
  const double a = t[2], b = t[3], c = t[4], p = t[5], sigma = std::exp(t[6]);
  const double inv_s1_sq = 1.0 / (s1 * s1), inv_sig_sq = 1.0 / (sigma * sigma);
  const double v = 1.0 / (static_cast<double>(n_rows) * inv_sig_sq + inv_s1_sq);
  const std::size_t off = static_cast<std::size_t>(g) * static_cast<std::size_t>(n_rows);

  const double lo = p - 10.0 * s2, hi = p + 10.0 * s2;
  numbers knots{lo, hi};
  for (int j = 0; j < n_rows; ++j) {
    const double zj = d.z[off + static_cast<std::size_t>(j)];
    if (zj > lo && zj < hi) knots.push_back(zj);
  }
  std::ranges::sort(knots);

  constexpr int intervals = 400;
  struct point {
    double sw, log_w, m, dp;
  };
  std::vector<point> pts;
  pts.reserve((knots.size() - 1) * (intervals + 1));
  double max_lw = -std::numeric_limits<double>::infinity();

  for (std::size_t s = 0; s + 1 < knots.size(); ++s) {
    const double left = knots[s], right = knots[s + 1];
    if (!(right > left)) continue;
    const double h = (right - left) / static_cast<double>(intervals);
    for (int i = 0; i <= intervals; ++i) {
      const double psi = i == intervals ? right : left + static_cast<double>(i) * h;
      const double factor = (i == 0 || i == intervals) ? 1.0 : (i % 2 == 1 ? 4.0 : 2.0);
      double sum_r = 0.0, sum_r2 = 0.0;
      for (int j = 0; j < n_rows; ++j) {
        const double zj = d.z[off + static_cast<std::size_t>(j)];
        const double yj = d.y[off + static_cast<std::size_t>(j)];
        const double r = yj - a - b * zj - c * std::max(zj - psi, 0.0);
        sum_r += r;
        sum_r2 += r * r;
      }
      const double m = v * sum_r * inv_sig_sq;
      const double dp = psi - p;
      const double lw = -0.5 * (sum_r2 * inv_sig_sq - m * m / v) - 0.5 * (dp / s2) * (dp / s2);
      if (lw > max_lw) max_lw = lw;
      pts.push_back({factor * h / 3.0, lw, m, dp});
    }
  }

  double sum_w = 0.0, sum_m = 0.0, sum_dp = 0.0, sum_m2 = 0.0, sum_dp2 = 0.0, sum_mdp = 0.0;
  for (const point& pt : pts) {
    const double w = pt.sw * std::exp(pt.log_w - max_lw);
    sum_w += w;
    sum_m += w * pt.m;
    sum_dp += w * pt.dp;
    sum_m2 += w * pt.m * pt.m;
    sum_dp2 += w * pt.dp * pt.dp;
    sum_mdp += w * pt.m * pt.dp;
  }
  const double e1 = sum_m / sum_w;
  const double e2 = sum_dp / sum_w;
  const double v11 = v + sum_m2 / sum_w - e1 * e1;
  const double v22 = sum_dp2 / sum_w - e2 * e2;
  const double v12 = sum_mdp / sum_w - e1 * e2;
  return {e1, e2, v11, v12, v22};
}

struct outer_parameters {
  std::array<double, 7> t{};
  std::array<std::array<double, 7>, 7> W{};
};

outer_parameters read_outer(const lm::fitted_model& f) {
  outer_parameters out;
  const lm::result_table ht = f.hyper_table();
  const lm::named_covariance cov = f.criterion_covariance();
  const std::size_t n = cov.names.row_count();

  const std::size_t h1 = row_of(ht, {{"equation", "mu"}});
  const std::size_t h2 = row_of(ht, {{"equation", "mu.position[1]"}});
  out.t = {ht.numbers("free_estimate")[h1],
           ht.numbers("free_estimate")[h2],
           coefficient(f, "mu", "intercept"),
           coefficient(f, "mu", "z"),
           coefficient(f, "mu.change[1]", "intercept"),
           coefficient(f, "mu.position[1]", "intercept"),
           coefficient(f, "sigma", "intercept")};

  const std::array<std::size_t, 7> idx{
      row_of(cov.names, {{"equation", "mu"}, {"term", ht.text("term")[h1]}, {"name", ht.text("name")[h1]}}),
      row_of(cov.names, {{"equation", "mu.position[1]"}, {"term", ht.text("term")[h2]}, {"name", ht.text("name")[h2]}}),
      row_of(cov.names, {{"equation", "mu"}, {"name", "intercept"}}),
      row_of(cov.names, {{"equation", "mu"}, {"name", "z"}}),
      row_of(cov.names, {{"equation", "mu.change[1]"}, {"name", "intercept"}}),
      row_of(cov.names, {{"equation", "mu.position[1]"}, {"name", "intercept"}}),
      row_of(cov.names, {{"equation", "sigma"}, {"name", "intercept"}})};
  for (std::size_t k = 0; k < 7; ++k)
    for (std::size_t l = 0; l < 7; ++l) out.W[k][l] = cov.values[idx[k] * n + idx[l]];
  return out;
}

struct subject_reference {
  subject_moments m0;
  std::array<double, 7> d_level{};
  std::array<double, 7> d_position{};
};

subject_reference reference_of_subject(const data& d, int g, const std::array<double, 7>& t) {
  subject_reference ref;
  ref.m0 = moments_of(d, g, t);
  constexpr double h = 1e-4;
  for (std::size_t k = 0; k < 7; ++k) {
    std::array<double, 7> up = t, dn = t;
    up[k] += h;
    dn[k] -= h;
    const subject_moments mu = moments_of(d, g, up);
    const subject_moments md = moments_of(d, g, dn);
    ref.d_level[k] = (mu.level - md.level) / (2.0 * h);
    ref.d_position[k] = (mu.position - md.position) / (2.0 * h);
  }
  return ref;
}

struct error_parts {
  double conditional_variance;
  double total_error;
};

error_parts reference_error(const outer_parameters& o, const subject_reference& ref, double z, bool whole_mu) {
  const double c = o.t[4], p = o.t[5];
  const double psi = p + ref.m0.position;
  const bool past = z > psi;
  const double g1 = whole_mu ? 1.0 : 0.0;
  const double g2 = past ? -c : 0.0;

  std::array<double, 7> q{};
  for (std::size_t k = 0; k < 7; ++k) q[k] = g1 * ref.d_level[k] + g2 * ref.d_position[k];
  if (whole_mu) {
    q[2] += 1.0;
    q[3] += z;
  }
  if (past) {
    q[4] += z - psi;
    q[5] += -c;
  }

  const double cond = g1 * g1 * ref.m0.v11 + 2.0 * g1 * g2 * ref.m0.v12 + g2 * g2 * ref.m0.v22;
  double outer = 0.0;
  for (std::size_t k = 0; k < 7; ++k)
    for (std::size_t l = 0; l < 7; ++l) outer += q[k] * o.W[k][l] * q[l];
  return {cond, std::sqrt(std::max(cond + outer, 0.0))};
}

lm::data_table query_rows(const std::string& subject_name, const numbers& zs) {
  lm::data_table t;
  numbers zc = zs;
  std::vector<int> ids(zs.size(), 0);
  labels names{subject_name};
  t.add_column("z", std::move(zc));
  t.add_factor("id", std::move(ids), std::move(names));
  return t;
}

}  // namespace

TEST_CASE("break-points of each subject: the standard error of the curve of a subject against quadrature" * doctest::skip(on_device)) {
  const fitted_pair& pair = fits();
  const std::array<std::pair<std::string, const lm::fitted_model*>, 2> methods{
      {{"maximum likelihood", &pair.ml}, {"restricted likelihood", &pair.reml}}};
  const numbers zs{0.5, 3.0, 4.5, 5.5, 7.0, 9.5};

  for (const auto& [method_name, fp] : methods) {
    const lm::fitted_model& f = *fp;
    CAPTURE(method_name);
    CAPTURE(f.certificate().reason);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const outer_parameters outer = read_outer(f);
    const lm::result_table eff = f.effect_table();

    for (const int g : {3, 7, 12}) {
      const std::string& name = pair.d.names[static_cast<std::size_t>(g)];
      const subject_reference ref = reference_of_subject(pair.d, g, outer.t);

      const double est_level = eff.numbers("estimate")[row_of(eff, {{"equation", "mu"}, {"level", name}})];
      const double est_pos = eff.numbers("estimate")[row_of(eff, {{"equation", "mu.position[1]"}, {"level", name}})];
      check_close(method_name + " level deviation " + name, est_level, ref.m0.level, 1e-5);
      check_close(method_name + " position deviation " + name, est_pos, ref.m0.position, 1e-5);

      const lm::data_table rows = query_rows(name, zs);
      const lm::result_table pred = f.predict(rows, {.standard_errors = true});
      const lm::result_table term = f.term_table("mu", "break_point(z)", rows);

      for (std::size_t i = 0; i < zs.size(); ++i) {
        CHECK(pred.text("no_error_because")[i].empty());
        CHECK(term.text("no_error_because")[i].empty());

        const double mu_ref = reference_error(outer, ref, zs[i], true).total_error;
        const double mu_val = pred.numbers("mu.standard_error")[i];
        check_close(method_name + " mu se " + name, mu_val / mu_ref, 1.0, 1e-5);

        const double bp_ref = reference_error(outer, ref, zs[i], false).total_error;
        const double bp_val = term.numbers("standard_error")[i];
        if (bp_ref == 0.0) {
          CHECK(bp_val == 0.0);
        } else {
          check_close(method_name + " break_point se " + name, bp_val / bp_ref, 1.0, 1e-5);
        }
      }
    }
  }
}

TEST_CASE("break-points of each subject: the two parts" * doctest::skip(on_device)) {
  const fitted_pair& pair = fits();
  const std::array<std::pair<std::string, const lm::fitted_model*>, 2> methods{
      {{"maximum likelihood", &pair.ml}, {"restricted likelihood", &pair.reml}}};

  for (const auto& [method_name, fp] : methods) {
    const lm::fitted_model& f = *fp;
    CAPTURE(method_name);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const outer_parameters outer = read_outer(f);

    for (const int g : {3, 7, 12}) {
      const std::string& name = pair.d.names[static_cast<std::size_t>(g)];
      const subject_reference ref = reference_of_subject(pair.d, g, outer.t);
      const error_parts parts = reference_error(outer, ref, 9.5, true);
      const lm::result_table pred = f.predict(query_rows(name, {9.5}), {.standard_errors = true});
      const double se = pred.numbers("mu.standard_error")[0];
      CHECK(parts.conditional_variance > 0.0);
      CHECK(se * se > parts.conditional_variance);
    }
  }
}

TEST_CASE("break-points of each subject: saved" * doctest::skip(on_device)) {
  const fitted_pair& pair = fits();
  const std::array<std::pair<std::string, const lm::fitted_model*>, 2> methods{
      {{"maximum likelihood", &pair.ml}, {"restricted likelihood", &pair.reml}}};
  const lm::data_table rows = query_rows(pair.d.names[3], {0.5, 3.0, 4.5, 5.5, 7.0, 9.5});

  for (const auto& [method_name, fp] : methods) {
    const lm::fitted_model& f = *fp;
    CAPTURE(method_name);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::fitted_model back = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
    const numbers se_before = f.predict(rows, {.standard_errors = true}).numbers("mu.standard_error");
    const numbers se_after = back.predict(rows, {.standard_errors = true}).numbers("mu.standard_error");
    CHECK(save_test::same_bits(se_before, se_after));
  }
}

TEST_CASE("break-points of each subject: a variance that ends at zero" * doctest::skip(on_device)) {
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
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);

  const lm::data_table rows = query_rows("s1", {2.0, 8.0});
  const lm::result_table own = f.predict(rows, {.standard_errors = true});
  const lm::result_table avg = f.predict(rows, {.effects = lm::effect_reading::at_zero, .standard_errors = true});
  for (std::size_t i = 0; i < 2; ++i) {
    const double se_own = own.numbers("mu.standard_error")[i];
    const double se_avg = avg.numbers("mu.standard_error")[i];
    CHECK(std::isfinite(se_own));
    // The standard deviation stays where the search left it, small but not zero, and at z = 8 the deviation of the
    // position adds the square of the change of slope times it.
    const double left = i == 0 ? 0.0 : coefficient(f, "mu.change[1]", "intercept") * f.hyper_table().numbers("estimate")[0];
    check_close("boundary subject error", se_own / std::hypot(se_avg, left), 1.0, 5e-3);
  }
}
