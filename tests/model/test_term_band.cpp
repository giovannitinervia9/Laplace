// Tests of term_band(): standard errors, both levels for a jump, likelihood ratio for a slope, beside another variable,
// two places, and refusals.
#include "common_break_point_data.hpp"

#include <laplace/math/normal.hpp>
#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/term_band.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace common_break_point_test;

namespace {

double quad_form(const numbers& g, const numbers& v) {
  const std::size_t p = g.size();
  double s = 0.0;
  for (std::size_t r = 0; r < p; ++r)
    for (std::size_t c = 0; c < p; ++c) s += g[r] * v[r * p + c] * g[c];
  return s;
}

lm::fit_options dropping_rows() {
  lm::fit_options o = likelihood_options();
  o.missing = lm::missing_rule::drop_rows;
  return o;
}

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

void check_same_band(const char* name, const lm::result_table& a, const lm::result_table& b) {
  REQUIRE(a.row_count() == b.row_count());
  for (std::size_t i = 0; i < a.row_count(); ++i) {
    for (const char* column : {"estimate", "lower", "upper"}) check_close(name, a.numbers(column)[i], b.numbers(column)[i], 1e-9);
    CHECK(a.text("note")[i].empty());
    CHECK(b.text("note")[i].empty());
  }
}

struct jump_sample {
  numbers y, z;
  lm::data_table table;
  explicit jump_sample(unsigned seed) {
    et::rng r(seed);
    constexpr int n = 60;
    for (int i = 0; i < n; ++i) {
      z.push_back(10.0 * (i + r.unif()) / n);
      y.push_back((z.back() > 4.0 ? 1.1 : 0.0) + 0.8 * r.norm());
    }
    table.add_column("y", y), table.add_column("z", z);
  }
};

}  // namespace

TEST_CASE("band of a curve: standard errors") {
  const slope_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double p = f.break_point_table().numbers("position")[0];
  const double n = static_cast<double>(d.y.size());
  const numbers unit(d.y.size(), 1.0);
  const least_squares at = regress({unit, d.z, beyond(d.z, p)}, d.y);
  const double s2 = at.rss / n;
  numbers working = after(d.z, p);
  for (double& v : working) v *= -at.beta[2];
  const least_squares lin = regress({unit, d.z, beyond(d.z, p), working}, d.y);

  double m = 0.0;
  for (const double zi : d.z) m += at.beta[1] * zi + at.beta[2] * std::max(zi - p, 0.0);
  m /= n;

  const numbers gx{1.0, 2.5, 4.0, 5.0, 8.0, 10.5, 13.0, 16.0, 19.0};
  lm::data_table grid;
  grid.add_column("z", gx);
  const lm::result_table band =
      lm::term_band(f, d.table, grid, {"mu", {"linear(z)", "break_point(z)"}, lm::band_kind::standard_errors, 0.95});
  REQUIRE(band.row_count() == gx.size());

  const double zq = laplace::math::Phi_inv(0.5 * (1.0 + 0.95));
  for (std::size_t i = 0; i < gx.size(); ++i) {
    const double x = gx[i];
    const double est = at.beta[1] * x + at.beta[2] * std::max(x - p, 0.0) - m;
    const numbers g{1.0, x, std::max(x - p, 0.0), x > p ? -at.beta[2] : 0.0};
    const double half = zq * std::sqrt(s2 * quad_form(g, lin.inverse));
    check_close("standard errors: estimate", band.numbers("estimate")[i], est, 1e-8);
    check_close("standard errors: lower", band.numbers("lower")[i], est - half, 1e-8);
    check_close("standard errors: upper", band.numbers("upper")[i], est + half, 1e-8);
    CHECK(band.text("note")[i].empty());
  }
}

TEST_CASE("band of a curve: both levels") {
  const jump_sample d(91);
  const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change)), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double p = f.break_point_table().numbers("position")[0];
  double sum1 = 0.0, sum2 = 0.0, sum_y = 0.0;
  int n1 = 0, n2 = 0;
  for (std::size_t i = 0; i < d.y.size(); ++i) {
    sum_y += d.y[i];
    if (d.z[i] <= p) sum1 += d.y[i], ++n1;
    else sum2 += d.y[i], ++n2;
  }
  const double n = static_cast<double>(d.y.size());
  const double y_bar = sum_y / n, L1 = sum1 / static_cast<double>(n1), L2 = sum2 / static_cast<double>(n2);
  double rss = 0.0;
  for (std::size_t i = 0; i < d.y.size(); ++i) {
    const double e = d.y[i] - (d.z[i] <= p ? L1 : L2);
    rss += e * e;
  }
  const double s2 = rss / n;

  const lm::result_table ci = lm::confidence_intervals(
      f, d.table, {{"mu.position[1]", "intercept", "intercept"}}, {.statistic = le::lrt_statistic{}, .level = 0.95});
  REQUIRE(ci.row_count() >= 1);
  double hull_lo = ci.numbers("lower")[0], hull_hi = ci.numbers("upper")[0];
  for (std::size_t r = 1; r < ci.row_count(); ++r) {
    hull_lo = std::min(hull_lo, ci.numbers("lower")[r]);
    hull_hi = std::max(hull_hi, ci.numbers("upper")[r]);
  }

  const numbers gx{0.5, hull_lo - 0.1, 0.5 * (hull_lo + p), 0.5 * (p + hull_hi), hull_hi + 0.1, 9.5};
  lm::data_table grid;
  grid.add_column("z", gx);
  const lm::result_table band =
      lm::term_band(f, d.table, grid, {"mu", {"break_point(z)"}, lm::band_kind::both_sides, 0.95});
  REQUIRE(band.row_count() == gx.size());

  const double zq = laplace::math::Phi_inv(0.5 * (1.0 + 0.95));
  const double lo1 = L1 - zq * std::sqrt(s2 / static_cast<double>(n1)) - y_bar;
  const double hi1 = L1 + zq * std::sqrt(s2 / static_cast<double>(n1)) - y_bar;
  const double lo2 = L2 - zq * std::sqrt(s2 / static_cast<double>(n2)) - y_bar;
  const double hi2 = L2 + zq * std::sqrt(s2 / static_cast<double>(n2)) - y_bar;

  for (std::size_t i = 0; i < gx.size(); ++i) {
    const double x = gx[i];
    const double est = (x > p ? L2 : L1) - y_bar;
    const bool inside = hull_lo < x && x <= hull_hi;
    const double lo_ref = inside ? std::min(lo1, lo2) : (x > p ? lo2 : lo1);
    const double hi_ref = inside ? std::max(hi1, hi2) : (x > p ? hi2 : hi1);
    check_close("both levels: estimate", band.numbers("estimate")[i], est, 1e-8);
    check_close("both levels: lower", band.numbers("lower")[i], lo_ref, 1e-8);
    check_close("both levels: upper", band.numbers("upper")[i], hi_ref, 1e-8);
    CHECK(band.text("note")[i].empty());
  }
}

TEST_CASE("band of a curve: likelihood ratio") {
  const slope_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double p_hat = f.break_point_table().numbers("position")[0];
  const lm::result_table ci = lm::confidence_intervals(
      f, d.table, {{"mu.position[1]", "intercept", "intercept"}}, {.statistic = le::lrt_statistic{}, .level = 0.95});
  REQUIRE(ci.row_count() >= 1);

  constexpr int places_per_piece = 15;
  numbers places;
  for (std::size_t r = 0; r < ci.row_count(); ++r) {
    const double lo = ci.numbers("lower")[r], hi = ci.numbers("upper")[r];
    for (int j = 0; j < places_per_piece; ++j) {
      const double p = j == 0 ? lo
                     : j == places_per_piece - 1
                         ? hi
                         : lo + (hi - lo) * (static_cast<double>(j) / static_cast<double>(places_per_piece - 1));
      places.push_back(p);
    }
    if (p_hat >= lo && p_hat <= hi) places.push_back(p_hat);
  }
  places.push_back(p_hat);
  std::ranges::sort(places);
  places.erase(std::ranges::unique(places).begin(), places.end());

  const numbers unit(d.y.size(), 1.0);
  const double n = static_cast<double>(d.y.size());
  std::vector<least_squares> fits;
  fits.reserve(places.size());
  double rss_best = std::numeric_limits<double>::infinity();
  for (const double p : places) {
    fits.push_back(regress({unit, d.z, beyond(d.z, p)}, d.y));
    rss_best = std::min(rss_best, fits.back().rss);
  }

  const least_squares at_hat = regress({unit, d.z, beyond(d.z, p_hat)}, d.y);
  double m = 0.0;
  for (const double zi : d.z) m += at_hat.beta[1] * zi + at_hat.beta[2] * std::max(zi - p_hat, 0.0);
  m /= n;
  const double shift = at_hat.beta[0] + m;

  const numbers gx{1.0, 3.5, 5.5, 6.2, 7.0, 10.0, 14.0, 18.0};
  lm::data_table grid;
  grid.add_column("z", gx);
  const lm::result_table band =
      lm::term_band(f, d.table, grid, {"mu", {"linear(z)", "break_point(z)"}, lm::band_kind::likelihood_ratio, 0.95});
  REQUIRE(band.row_count() == gx.size());

  const double zq = laplace::math::Phi_inv(0.5 * (1.0 + 0.95));
  const double limit = zq * zq;
  for (std::size_t i = 0; i < gx.size(); ++i) {
    const double x = gx[i];
    const double est = at_hat.beta[1] * x + at_hat.beta[2] * std::max(x - p_hat, 0.0) - m;
    double lo_ref = est, hi_ref = est;
    for (std::size_t k = 0; k < places.size(); ++k) {
      const double D = n * std::log(fits[k].rss / rss_best);
      if (!(D < limit)) continue;
      const double p = places[k];
      const double q = fits[k].beta[0] + fits[k].beta[1] * x + fits[k].beta[2] * std::max(x - p, 0.0) - shift;
      const numbers g{1.0, x, std::max(x - p, 0.0)};
      const double h = std::sqrt((fits[k].rss / n) * quad_form(g, fits[k].inverse) * (limit - D));
      lo_ref = std::min(lo_ref, q - h);
      hi_ref = std::max(hi_ref, q + h);
    }
    check_close("likelihood ratio: estimate", band.numbers("estimate")[i], est, 1e-6);
    check_close("likelihood ratio: lower", band.numbers("lower")[i], lo_ref, 1e-6);
    check_close("likelihood ratio: upper", band.numbers("upper")[i], hi_ref, 1e-6);
    CHECK(band.text("note")[i].empty());
  }
}

TEST_CASE("band of a curve: beside another variable") {
  const slope_data base;
  et::rng r(109);
  numbers w(base.y.size()), y = base.y;
  double w_bar = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    w[i] = r.norm();
    w_bar += w[i];
    y[i] += 0.7 * w[i];
  }
  const double n = static_cast<double>(y.size());
  w_bar /= n;

  lm::data_table table;
  table.add_column("y", y), table.add_column("z", base.z), table.add_column("w", w);

  const lm::fitted_model f =
      lm::fit(model_of(one() + lm::linear_term("z") + breaks() + lm::linear_term("w")), table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double p = f.break_point_table().numbers("position")[0];
  const numbers unit(y.size(), 1.0);
  const least_squares at = regress({unit, base.z, beyond(base.z, p), w}, y);
  const double s2 = at.rss / n;
  numbers working = after(base.z, p);
  for (double& v : working) v *= -at.beta[2];
  const least_squares lin = regress({unit, base.z, beyond(base.z, p), working, w}, y);

  double m = 0.0;
  for (const double zi : base.z) m += at.beta[1] * zi + at.beta[2] * std::max(zi - p, 0.0);
  m /= n;

  const numbers gx{1.0, 3.0, 5.0, 8.5, 12.0, 16.0, 19.0};
  lm::data_table grid;
  grid.add_column("z", gx);
  const lm::result_table band =
      lm::term_band(f, table, grid, {"mu", {"linear(z)", "break_point(z)"}, lm::band_kind::standard_errors, 0.95});
  REQUIRE(band.row_count() == gx.size());

  const double zq = laplace::math::Phi_inv(0.5 * (1.0 + 0.95));
  for (std::size_t i = 0; i < gx.size(); ++i) {
    const double x = gx[i];
    const double est = at.beta[1] * x + at.beta[2] * std::max(x - p, 0.0) - m;
    const numbers g{1.0, x, std::max(x - p, 0.0), x > p ? -at.beta[2] : 0.0, w_bar};
    const double half = zq * std::sqrt(s2 * quad_form(g, lin.inverse));
    check_close("beside another variable: estimate", band.numbers("estimate")[i], est, 1e-8);
    check_close("beside another variable: lower", band.numbers("lower")[i], est - half, 1e-8);
    check_close("beside another variable: upper", band.numbers("upper")[i], est + half, 1e-8);
    CHECK(band.text("note")[i].empty());
  }
}

TEST_CASE("band of a curve: two places") {
  const slope_data d(80, true, 0.35, 80);  // both places are between two values of the column
  const lm::fitted_model f =
      lm::fit(model_of(one() + lm::linear_term("z") + breaks(lm::slope_change, 2)), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const numbers pos = f.break_point_table().numbers("position");
  REQUIRE(pos.size() == 2);
  const double p1 = pos[0], p2 = pos[1];
  const double n = static_cast<double>(d.y.size());
  const numbers unit(d.y.size(), 1.0);
  const least_squares at = regress({unit, d.z, beyond(d.z, p1), beyond(d.z, p2)}, d.y);
  const double s2 = at.rss / n;

  numbers w1 = after(d.z, p1), w2 = after(d.z, p2);
  for (double& v : w1) v *= -at.beta[2];
  for (double& v : w2) v *= -at.beta[3];
  const least_squares both_free = regress({unit, d.z, beyond(d.z, p1), w1, beyond(d.z, p2), w2}, d.y);
  const least_squares p1_held = regress({unit, d.z, beyond(d.z, p1), beyond(d.z, p2), w2}, d.y);
  const least_squares p2_held = regress({unit, d.z, beyond(d.z, p1), w1, beyond(d.z, p2)}, d.y);

  double m = 0.0;
  for (const double zi : d.z)
    m += at.beta[1] * zi + at.beta[2] * std::max(zi - p1, 0.0) + at.beta[3] * std::max(zi - p2, 0.0);
  m /= n;

  const numbers gx{1.5, 4.0, 8.0, 10.5, 15.5, 18.5};
  lm::data_table grid;
  grid.add_column("z", gx);

  const lm::result_table se_band =
      lm::term_band(f, d.table, grid, {"mu", {"linear(z)", "break_point(z)"}, lm::band_kind::standard_errors, 0.95});
  const lm::result_table lr_band =
      lm::term_band(f, d.table, grid, {"mu", {"linear(z)", "break_point(z)"}, lm::band_kind::likelihood_ratio, 0.95});
  REQUIRE(se_band.row_count() == gx.size());
  REQUIRE(lr_band.row_count() == gx.size());

  const double zq = laplace::math::Phi_inv(0.5 * (1.0 + 0.95));
  for (std::size_t i = 0; i < gx.size(); ++i) {
    const double x = gx[i];
    const double b1 = std::max(x - p1, 0.0), b2 = std::max(x - p2, 0.0);
    const double d1 = x > p1 ? -at.beta[2] : 0.0, d2 = x > p2 ? -at.beta[3] : 0.0;
    const double est = at.beta[1] * x + at.beta[2] * b1 + at.beta[3] * b2 - m;

    const numbers g_all{1.0, x, b1, d1, b2, d2};
    const double half_all = zq * std::sqrt(s2 * quad_form(g_all, both_free.inverse));
    check_close("two places, standard errors: estimate", se_band.numbers("estimate")[i], est, 1e-8);
    check_close("two places, standard errors: lower", se_band.numbers("lower")[i], est - half_all, 1e-8);
    check_close("two places, standard errors: upper", se_band.numbers("upper")[i], est + half_all, 1e-8);
    CHECK(se_band.text("note")[i].empty());

    const double lr_est = lr_band.numbers("estimate")[i];
    const double lr_lo = lr_band.numbers("lower")[i];
    const double lr_hi = lr_band.numbers("upper")[i];
    check_close("two places, likelihood ratio: estimate", lr_est, est, 1e-8);
    CHECK(lr_lo < lr_est);
    CHECK(lr_est < lr_hi);
    CHECK(lr_band.text("note")[i].empty());

    const numbers g_p1_held{1.0, x, b1, b2, d2};
    const double h_p1_held = zq * std::sqrt(s2 * quad_form(g_p1_held, p1_held.inverse));
    const numbers g_p2_held{1.0, x, b1, d1, b2};
    const double h_p2_held = zq * std::sqrt(s2 * quad_form(g_p2_held, p2_held.inverse));
    CHECK(lr_lo <= est - h_p1_held + 1e-7);
    CHECK(lr_hi >= est + h_p1_held - 1e-7);
    CHECK(lr_lo <= est - h_p2_held + 1e-7);
    CHECK(lr_hi >= est + h_p2_held - 1e-7);
  }
}

// A fit drops the rows with a missing value: the band is that of the fit of the other rows.
TEST_CASE("band of a curve: rows with missing values, a slope") {
  const slope_data base;
  et::rng r(109);
  numbers y = base.y, z = base.z, w, clean_y, clean_z, clean_w;
  for (double& v : y) w.push_back(r.norm()), v += 0.7 * w.back();
  for (std::size_t i = 0; i < y.size(); ++i)
    if (i != 5 && i != 20 && i != 33 && i != 60) clean_y.push_back(y[i]), clean_z.push_back(z[i]), clean_w.push_back(w[i]);
  y[5] = z[20] = w[33] = z[60] = missing;
  lm::data_table full, clean, grid;
  full.add_column("y", y), full.add_column("z", z), full.add_column("w", w);
  clean.add_column("y", clean_y), clean.add_column("z", clean_z), clean.add_column("w", clean_w);
  grid.add_column("z", numbers{1.0, 5.0, 6.0, 7.0, 12.0, 19.0});

  const lm::model_description m = model_of(one() + lm::linear_term("z") + breaks() + lm::linear_term("w"));
  const lm::fitted_model a = lm::fit(m, full, dropping_rows()), b = lm::fit(m, clean, likelihood_options());
  REQUIRE(a.certificate().state == lm::certificate_state::converged);
  REQUIRE(b.certificate().state == lm::certificate_state::converged);
  for (const lm::band_kind kind : {lm::band_kind::standard_errors, lm::band_kind::likelihood_ratio}) {
    const lm::term_band_request ask{"mu", {"linear(z)", "break_point(z)"}, kind, 0.95};
    check_same_band("missing values, slope", lm::term_band(a, full, grid, ask), lm::term_band(b, clean, grid, ask));
  }
}

TEST_CASE("band of a curve: rows with missing values, a jump beside a factor and matrices") {
  constexpr int n = 90;
  et::rng r(127);
  numbers y, z, dense, sparse;
  std::vector<int> code;
  for (int i = 0; i < n; ++i) {
    z.push_back(10.0 * (i + r.unif()) / n);
    code.push_back(i % 3);
    dense.push_back(r.norm()), dense.push_back(r.norm());
    sparse.push_back(r.norm());
    y.push_back((z.back() > 4.0 ? 1.3 : 0.0) + (code.back() == 1 ? 0.5 : 0.0) + 0.3 * dense[2 * i] - 0.2 * dense[2 * i + 1] +
                0.4 * sparse.back() + 0.5 * r.norm());
  }
  const auto table_of = [](numbers y_, numbers z_, std::vector<int> g, numbers m, numbers s) {
    const auto rows = static_cast<std::int64_t>(z_.size());
    std::vector<std::int64_t> offsets{0}, indices(z_.size(), 0);
    for (std::int64_t i = 1; i <= rows; ++i) offsets.push_back(i);
    lm::data_table t;
    if (!y_.empty()) t.add_column("y", std::move(y_));
    t.add_column("z", std::move(z_));
    t.add_factor("g", std::move(g), {"a", "b", "c"});
    t.add_matrix("M", lm::numeric_array(std::move(m)), rows, 2, lm::matrix_order::row_major);
    t.add_sparse_matrix("S", {lm::sparse_format::compressed_rows, rows, 1, std::move(offsets), std::move(indices), std::move(s)});
    return t;
  };
  numbers clean_y, clean_z, clean_dense, clean_sparse;
  std::vector<int> clean_code;
  for (std::size_t i = 0; i < n; ++i) {
    if (i == 10 || i == 31 || i == 52 || i == 71) continue;
    clean_y.push_back(y[i]), clean_z.push_back(z[i]), clean_code.push_back(code[i]), clean_sparse.push_back(sparse[i]);
    clean_dense.push_back(dense[2 * i]), clean_dense.push_back(dense[2 * i + 1]);
  }
  z[10] = dense[2 * 52 + 1] = sparse[71] = missing;
  code[31] = -1;
  const lm::data_table full = table_of(y, z, code, dense, sparse),
                       clean = table_of(clean_y, clean_z, clean_code, clean_dense, clean_sparse),
                       grid = table_of({}, {1.0, 3.9, 4.3, 9.0}, {0, 1, 2, 0}, {0.1, -0.4, 0.5, 0.2, -0.3, 0.6, 0.0, 0.7}, {0.2, -0.5, 0.9, 0.0});

  const lm::model_description m =
      model_of(one() + breaks(lm::jump_change) + lm::linear_term("g") + lm::linear_term("M") + lm::linear_term("S"));
  const lm::fitted_model a = lm::fit(m, full, dropping_rows()), b = lm::fit(m, clean, likelihood_options());
  REQUIRE(a.certificate().state == lm::certificate_state::converged);
  REQUIRE(b.certificate().state == lm::certificate_state::converged);
  for (const lm::band_kind kind : {lm::band_kind::standard_errors, lm::band_kind::both_sides}) {
    const lm::term_band_request ask{"mu", {"break_point(z)", "linear(g)", "linear(M)", "linear(S)"}, kind, 0.95};
    check_same_band("missing values, jump", lm::term_band(a, full, grid, ask), lm::term_band(b, clean, grid, ask));
  }
}

TEST_CASE("band of a curve: what is refused") {
  const slope_data d(60);
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  lm::data_table grid;
  grid.add_column("z", numbers{3.0, 12.0});

  // No terms, duplicate term
  CHECK(error_of([&] { (void)lm::term_band(f, d.table, grid, {"mu", {}}); }).code() == code::missing_statement);
  CHECK(error_of([&] { (void)lm::term_band(f, d.table, grid, {"mu", {"break_point(z)", "break_point(z)"}}); }).code() ==
        code::duplicate_name);

  // Level outside (0, 1)
  CHECK(error_of([&] {
          (void)lm::term_band(f, d.table, grid, {"mu", {"break_point(z)"}, lm::band_kind::standard_errors, 0.0});
        }).code() == code::invalid_number);
  CHECK(error_of([&] {
          (void)lm::term_band(f, d.table, grid, {"mu", {"break_point(z)"}, lm::band_kind::standard_errors, 1.0});
        }).code() == code::invalid_number);
  CHECK(error_of([&] {
          (void)lm::term_band(f, d.table, grid,
                              {"mu", {"break_point(z)"}, lm::band_kind::standard_errors, std::numeric_limits<double>::quiet_NaN()});
        }).code() == code::invalid_number);

  // A missing value in the grid
  {
    lm::data_table hole;
    hole.add_column("z", numbers{3.0, missing});
    CHECK(error_of([&] { (void)lm::term_band(f, d.table, hole, {"mu", {"break_point(z)"}}); }).code() == code::missing_value);
  }

  // No break-point term with common places among the terms
  CHECK(error_of([&] { (void)lm::term_band(f, d.table, grid, {"mu", {"linear(z)"}}); }).code() == code::not_applicable);

  // both_sides for a slope
  {
    const lm::model_error e = error_of(
        [&] { (void)lm::term_band(f, d.table, grid, {"mu", {"linear(z)", "break_point(z)"}, lm::band_kind::both_sides, 0.95}); });
    CHECK(e.code() == code::not_applicable);
    CHECK(std::string(e.what()).find("Use `likelihood_ratio`") != std::string::npos);
  }

  // likelihood_ratio for a jump
  {
    const jump_sample jd(91);
    const lm::fitted_model fj = lm::fit(model_of(one() + breaks(lm::jump_change)), jd.table, likelihood_options());
    REQUIRE(fj.certificate().state == lm::certificate_state::converged);
    const lm::model_error e = error_of(
        [&] { (void)lm::term_band(fj, jd.table, grid, {"mu", {"break_point(z)"}, lm::band_kind::likelihood_ratio, 0.95}); });
    CHECK(e.code() == code::not_applicable);
    CHECK(std::string(e.what()).find("Use `both_sides`") != std::string::npos);
  }

  // More than one common break-point term among the terms
  {
    et::rng r(113);
    numbers y, z, w;
    for (int i = 0; i < 60; ++i) {
      z.push_back(10.0 * (i + r.unif()) / 60.0);
      w.push_back(10.0 * ((i * 7) % 60 + r.unif()) / 60.0);
      y.push_back(1.0 + 0.4 * z.back() - 0.8 * std::max(z.back() - 4.5, 0.0) + 0.3 * w.back() -
                  0.7 * std::max(w.back() - 5.5, 0.0) + 0.3 * r.norm());
    }
    lm::data_table t2;
    t2.add_column("y", y), t2.add_column("z", z), t2.add_column("w", w);
    const lm::fitted_model f2 = lm::fit(
        model_of(one() + lm::linear_term("z") + lm::break_point_term("z") + lm::linear_term("w") + lm::break_point_term("w")),
        t2, likelihood_options());
    REQUIRE(f2.certificate().state == lm::certificate_state::converged);
    lm::data_table g2;
    g2.add_column("z", numbers{3.0, 7.0}), g2.add_column("w", numbers{3.0, 7.0});
    CHECK(error_of([&] {
            (void)lm::term_band(f2, t2, g2, {"mu", {"break_point(z)", "break_point(w)"}});
          }).code() == code::not_applicable);
  }

  // Certificate neither converged nor boundary
  {
    lm::fit_options bad = likelihood_options();
    bad.iteration_budget = 1;
    const lm::fitted_model fbad = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, bad);
    REQUIRE(fbad.certificate().state != lm::certificate_state::converged);
    REQUIRE(fbad.certificate().state != lm::certificate_state::boundary);
    CHECK(error_of([&] {
            (void)lm::term_band(fbad, d.table, grid, {"mu", {"linear(z)", "break_point(z)"}});
          }).code() == code::not_applicable);
  }
}
