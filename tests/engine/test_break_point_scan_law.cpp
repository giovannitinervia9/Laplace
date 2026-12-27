// Exactness on quadratic models, singular scans, known p-value distributions, and calibration of break_point_scan.hpp.
#include "engine_models.hpp"

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/break_point_scan.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lo = laplace::optimizers;

using scan_distribs = le::distrib_list<ld::gaussian1_distrib, ld::poisson_distrib>;
constexpr int kGauss = 0;
constexpr int kPoisson = 1;

constexpr double bound_identity = 1e-8;
constexpr double bound_singular_draws = 0.002;
constexpr double bound_pvalue_draws = 0.004;
constexpr double null_share_low = 0.02;
constexpr double null_share_high = 0.09;
constexpr double power_share_low = 0.7;

struct known_sigma_data {
  std::vector<double> z;
  std::vector<double> y;
  std::vector<int> group;
  int n_groups = 6;
  double sigma = 0.7;
  double tau = 0.5;
};

known_sigma_data make_known_sigma_data(int n, std::uint64_t seed, bool sort_z = false) {
  engine_test::rng r(seed);
  known_sigma_data d;
  d.z.resize(static_cast<std::size_t>(n));
  d.y.resize(static_cast<std::size_t>(n));
  d.group.resize(static_cast<std::size_t>(n));
  std::vector<double> u(static_cast<std::size_t>(d.n_groups));
  for (double& v : u) v = d.tau * r.norm();
  for (int i = 0; i < n; ++i) d.z[static_cast<std::size_t>(i)] = 10.0 * r.unif();
  if (sort_z) std::sort(d.z.begin(), d.z.end());
  for (int i = 0; i < n; ++i) {
    d.group[static_cast<std::size_t>(i)] = static_cast<int>(r.next() % static_cast<std::uint64_t>(d.n_groups));
    const double mu = 0.8 + 0.25 * d.z[static_cast<std::size_t>(i)] + u[static_cast<std::size_t>(d.group[static_cast<std::size_t>(i)])];
    d.y[static_cast<std::size_t>(i)] = mu + d.sigma * r.norm();
  }
  return d;
}

le::row_model_spec known_sigma_spec(const known_sigma_data& d, const std::vector<std::vector<double>>& extra_cols = {}) {
  const int n = static_cast<int>(d.z.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec spec;
  spec.n_predictors = 2;
  spec.distrib = kGauss;
  spec.y = d.y;
  spec.offset = {{}, std::vector<double>(static_cast<std::size_t>(n), std::log(d.sigma))};
  spec.n_global = 2 + static_cast<int>(extra_cols.size());
  spec.group = d.group;
  spec.n_groups = d.n_groups;
  spec.group_width = 1;
  spec.design = {le::design_column(0, one, 0), le::design_column(0, d.z, 1)};
  for (std::size_t k = 0; k < extra_cols.size(); ++k)
    spec.design.push_back(le::design_column(0, extra_cols[k], 2 + static_cast<int>(k)));
  spec.design.push_back(le::design_group_effect(spec, 0, one, 0));
  spec.nodes = {engine_test::link_node(1)};
  spec.param_value = {0, 2};
  return spec;
}

std::vector<std::vector<double>> place_columns(const std::vector<double>& z, le::break_point_kind kind, double c) {
  const std::size_t n = z.size();
  std::vector<std::vector<double>> cols;
  if (kind == le::break_point_kind::slope || kind == le::break_point_kind::slope_and_jump) {
    std::vector<double> col(n);
    for (std::size_t i = 0; i < n; ++i) col[i] = std::max(0.0, z[i] - c);
    cols.push_back(std::move(col));
  }
  if (kind == le::break_point_kind::jump || kind == le::break_point_kind::slope_and_jump) {
    std::vector<double> col(n);
    for (std::size_t i = 0; i < n; ++i) col[i] = z[i] > c ? 1.0 : 0.0;
    cols.push_back(std::move(col));
  }
  return cols;
}

double fit_known_sigma(const known_sigma_data& d, const std::vector<std::vector<double>>& extra_cols,
                       std::vector<double>* x_out = nullptr, le::symmetric_entries* pen_out = nullptr) {
  const le::row_model_spec spec = known_sigma_spec(d, extra_cols);
  const le::row_model model = le::build_row_model(spec, 2);
  const std::vector<le::penalty_term> penalties = {engine_test::group_gaussian_prior(spec, 0, -1, d.tau)};
  le::row_model_objective<scan_distribs, lo::sparse_curvature_matrix> obj(model, penalties);
  const int N = model.n_coordinates();
  lo::optimizer_vector x0("x0", static_cast<std::size_t>(N));
  for (int j = 0; j < N; ++j) x0(j) = 0.0;
  const le::inner_fit_report rep = le::fit_inner(obj, lo::optimizer_point(x0));
  REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));
  if (x_out != nullptr) {
    x_out->resize(static_cast<std::size_t>(N));
    for (int j = 0; j < N; ++j) (*x_out)[static_cast<std::size_t>(j)] = rep.optimizer.point(j);
  }
  if (pen_out != nullptr) *pen_out = le::penalty_curvature(obj.penalties(), rep.optimizer.point, N);
  return rep.optimizer.value;
}

double pair_fall_from_scan(const le::break_point_scan& scan, int c1, int c2) {
  const int p = scan.block;
  const int C = static_cast<int>(scan.place.size());
  const int M = C * p;
  const int d = 2 * p;
  std::vector<double> Jb(static_cast<std::size_t>(d) * d), Lb(static_cast<std::size_t>(d) * d);
  std::vector<double> Ub(static_cast<std::size_t>(d)), sc(static_cast<std::size_t>(d)), tmp(static_cast<std::size_t>(d));
  const int base[2] = {c1 * p, c2 * p};
  for (int a = 0; a < 2; ++a)
    for (int r = 0; r < p; ++r) {
      Ub[static_cast<std::size_t>(a * p + r)] = scan.score[static_cast<std::size_t>(base[a] + r)];
      for (int b = 0; b < 2; ++b)
        for (int k = 0; k < p; ++k)
          Jb[static_cast<std::size_t>(a * p + r) * d + (b * p + k)] =
              scan.covariance[static_cast<std::size_t>(base[a] + r) * M + (base[b] + k)];
    }
  for (int k = 0; k < d; ++k) sc[static_cast<std::size_t>(k)] = Jb[static_cast<std::size_t>(k) * d + k];
  REQUIRE(le::detail_break_point_scan::cholesky_factor(d, Jb.data(), d, Lb.data(), sc.data(), 1e-8));
  le::detail_break_point_scan::solve_lower(d, Lb.data(), Ub.data(), tmp.data());
  double s2 = 0.0;
  for (double v : tmp) s2 += v * v;
  return 0.5 * s2;
}

int draw_poisson(engine_test::rng& r, double mu) {
  const double L = std::exp(-mu);
  int k = 0;
  double p = 1.0;
  do {
    ++k;
    p *= r.unif();
  } while (p > L);
  return k - 1;
}

}  // namespace

TEST_CASE("break-point scan: the fall is that of the fits") {
  const known_sigma_data d = make_known_sigma_data(60, 12345ULL);
  std::vector<double> x_hat;
  le::symmetric_entries pen;
  const double f0 = fit_known_sigma(d, {}, &x_hat, &pen);

  const le::row_model_spec base_spec = known_sigma_spec(d);
  const le::row_model with_rows = le::build_row_model(le::with_row_effects(base_spec, 0), 2);
  const le::predictor_row_derivatives rows =
      le::row_derivatives_of_predictor<scan_distribs>(with_rows, x_hat, le::row_quantity::observed_information);
  const std::vector<double> places = le::evenly_spaced_places(d.z, 7);

  for (const le::break_point_kind kind :
       {le::break_point_kind::slope, le::break_point_kind::jump, le::break_point_kind::slope_and_jump}) {
    CAPTURE(static_cast<int>(kind));
    le::break_point_candidates cand;
    cand.kind = kind;
    cand.z = d.z;
    cand.place = places;
    const le::break_point_scan scan = le::scan_break_points(rows, pen, {}, cand);
    REQUIRE(scan.left_out == 0);
    const double scale = std::max(1e-12, 0.5 * scan.largest);

    for (int c = 0; c < static_cast<int>(places.size()); ++c) {
      const double f1 = fit_known_sigma(d, place_columns(d.z, kind, places[static_cast<std::size_t>(c)]));
      const double fall_fit = f0 - f1;
      const double fall_scan = 0.5 * scan.statistic[static_cast<std::size_t>(c)];
      CHECK(std::abs(fall_fit - fall_scan) <= bound_identity * scale);
    }

    const int pairs[3][2] = {{0, 3}, {1, 4}, {2, 6}};
    for (const auto& pr : pairs) {
      std::vector<std::vector<double>> cols = place_columns(d.z, kind, places[static_cast<std::size_t>(pr[0])]);
      auto cols2 = place_columns(d.z, kind, places[static_cast<std::size_t>(pr[1])]);
      cols.insert(cols.end(), cols2.begin(), cols2.end());
      const double f2 = fit_known_sigma(d, cols);
      const double fall_fit = f0 - f2;
      const double fall_scan = pair_fall_from_scan(scan, pr[0], pr[1]);
      CHECK(std::abs(fall_fit - fall_scan) <= bound_identity * std::max(scale, std::abs(fall_fit)));
    }
  }
}

TEST_CASE("break-point scan: two places with the same rows") {
  const known_sigma_data d = make_known_sigma_data(60, 54321ULL, true);
  std::vector<double> x_hat;
  le::symmetric_entries pen;
  (void)fit_known_sigma(d, {}, &x_hat, &pen);

  const le::row_model_spec base_spec = known_sigma_spec(d);
  const le::row_model with_rows = le::build_row_model(le::with_row_effects(base_spec, 0), 2);
  const le::predictor_row_derivatives rows =
      le::row_derivatives_of_predictor<scan_distribs>(with_rows, x_hat, le::row_quantity::observed_information);

  const double lo = d.z[20], hi = d.z[21];
  REQUIRE(lo < hi);
  const double a = lo + 0.25 * (hi - lo);
  const double a_prime = lo + 0.75 * (hi - lo);
  const double far_place = 0.5 * (d.z[45] + d.z[46]);

  {
    le::break_point_candidates cand_dup;
    cand_dup.kind = le::break_point_kind::jump;
    cand_dup.z = d.z;
    cand_dup.place = {a, a_prime, far_place};
    const le::break_point_scan scan_dup = le::scan_break_points(rows, pen, {}, cand_dup);
    CHECK(scan_dup.usable[0] == 1);
    CHECK(scan_dup.usable[1] == 1);
    CHECK(scan_dup.usable[2] == 1);

    le::break_point_candidates cand_one = cand_dup;
    cand_one.place = {a, far_place};
    const le::break_point_scan scan_one = le::scan_break_points(rows, pen, {}, cand_one);

    const double p_dup = le::largest_score_normal_draws(scan_dup, 10000, 42);
    const double p_one = le::largest_score_normal_draws(scan_one, 10000, 42);
    CHECK(std::isfinite(p_dup));
    CHECK(p_dup > 0.0);
    CHECK(p_dup <= 1.0);
    CHECK(std::abs(p_dup - p_one) <= bound_singular_draws);

    const auto pairs = le::best_break_point_pairs(scan_dup, d.z, 10, 1);
    for (const auto& pr : pairs) CHECK(!(pr.place[0] == 0 && pr.place[1] == 1));
  }

  {
    le::break_point_candidates cand_close;
    cand_close.kind = le::break_point_kind::slope;
    cand_close.z = d.z;
    cand_close.place = {a, a + 1e-9, far_place};
    const le::break_point_scan scan_close = le::scan_break_points(rows, pen, {}, cand_close);
    CHECK(scan_close.usable[0] == 1);
    CHECK(scan_close.usable[1] == 1);
    CHECK(scan_close.usable[2] == 1);

    le::break_point_candidates cand_one = cand_close;
    cand_one.place = {a, far_place};
    const le::break_point_scan scan_one = le::scan_break_points(rows, pen, {}, cand_one);

    const double p_close = le::largest_score_normal_draws(scan_close, 10000, 42);
    const double p_one = le::largest_score_normal_draws(scan_one, 10000, 42);
    CHECK(std::isfinite(p_close));
    CHECK(p_close > 0.0);
    CHECK(p_close <= 1.0);
    CHECK(std::abs(p_close - p_one) <= bound_singular_draws);

    const auto pairs = le::best_break_point_pairs(scan_close, d.z, 10, 1);
    for (const auto& pr : pairs) CHECK(!(pr.place[0] == 0 && pr.place[1] == 1));
  }
}

TEST_CASE("break-point scan: the p-value of one place, and of two") {
  constexpr double inv_sqrt2 = 0.707106781186547524400844362104849039;
  const double p1_exact = std::erfc(1.7 * inv_sqrt2);

  {
    le::break_point_scan scan;
    scan.kind = le::break_point_kind::slope;
    scan.block = 1;
    scan.place = {1.0};
    scan.score = {2.0 * 1.7};
    scan.covariance = {4.0};
    scan.statistic = {1.7 * 1.7};
    scan.usable = {1};
    scan.largest = 1.7 * 1.7;
    scan.best = 0;
    const double p = le::largest_score_normal_draws(scan, 200000, 1);
    CHECK(std::abs(p - p1_exact) <= bound_pvalue_draws);
  }
  {
    le::break_point_scan scan;
    scan.kind = le::break_point_kind::slope;
    scan.block = 1;
    scan.place = {1.0, 2.0};
    scan.score = {1.7, 0.0};
    scan.covariance = {1.0, 0.0, 0.0, 1.0};
    scan.statistic = {1.7 * 1.7, 0.0};
    scan.usable = {1, 1};
    scan.largest = 1.7 * 1.7;
    scan.best = 0;
    const double p = le::largest_score_normal_draws(scan, 200000, 1);
    const double exact = 1.0 - (1.0 - p1_exact) * (1.0 - p1_exact);
    CHECK(std::abs(p - exact) <= bound_pvalue_draws);
  }
  {
    le::break_point_scan scan;
    scan.kind = le::break_point_kind::slope_and_jump;
    scan.block = 2;
    scan.place = {1.0};
    scan.score = {std::sqrt(5.0), 0.0};
    scan.covariance = {1.0, 0.0, 0.0, 1.0};
    scan.statistic = {5.0};
    scan.usable = {1};
    scan.largest = 5.0;
    scan.best = 0;
    const double p = le::largest_score_normal_draws(scan, 200000, 1);
    CHECK(std::abs(p - std::exp(-2.5)) <= bound_pvalue_draws);
  }
}

TEST_CASE("break-point scan: the share of samples rejected without a change" * doctest::test_suite("slow")) {
  constexpr int n_samples = 500;
  constexpr int n = 100;
  constexpr int n_draws = 2000;
  constexpr double alpha = 0.05;

  engine_test::rng r(987654321ULL);
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);

  int rej_gauss_slope_curve = 0;
  int rej_gauss_slope_draws = 0;
  int rej_gauss_jump_draws = 0;
  int rej_gauss_alt_curve = 0;
  int rej_gauss_alt_draws = 0;
  int rej_pois_slope_draws = 0;
  int rej_pois_jump_draws = 0;

  le::symmetric_entries zero_pen_g;
  zero_pen_g.n = 3;
  le::symmetric_entries zero_pen_p;
  zero_pen_p.n = 2;

  for (int s = 0; s < n_samples; ++s) {
    std::vector<double> z(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) z[static_cast<std::size_t>(i)] = 10.0 * r.unif();
    std::vector<double> zs = z;
    std::sort(zs.begin(), zs.end());
    const std::vector<double> slope_places = le::evenly_spaced_places(z);
    le::break_point_place_options jump_opts;
    jump_opts.lower = zs[5];
    jump_opts.upper = zs[94];
    const auto jump_places = le::places_between_values(z, le::break_point_kind::jump, {}, jump_opts);

    // Gaussian null and alternative
    std::vector<double> y_null(static_cast<std::size_t>(n)), y_alt(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      const double eps = r.norm();
      const double mu = 0.5 + 0.05 * z[static_cast<std::size_t>(i)];
      y_null[static_cast<std::size_t>(i)] = mu + eps;
      y_alt[static_cast<std::size_t>(i)] = mu + 0.5 * std::max(0.0, z[static_cast<std::size_t>(i)] - 6.0) + eps;
    }

    auto run_gauss = [&](const std::vector<double>& y, bool do_jump, int& rej_curve, int& rej_draws, int& rej_jump) {
      le::row_model_spec spec;
      spec.n_predictors = 2;
      spec.distrib = kGauss;
      spec.y = y;
      spec.n_global = 3;
      spec.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2)};
      spec.nodes = {engine_test::link_node(1)};
      spec.param_value = {0, 2};
      const le::row_model model = le::build_row_model(spec, 2);
      le::row_model_objective<scan_distribs, lo::sparse_curvature_matrix> obj(model, {});
      const le::inner_fit_report rep = le::fit_inner(obj);
      REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));
      std::vector<double> x_hat(3);
      for (int j = 0; j < 3; ++j) x_hat[static_cast<std::size_t>(j)] = rep.optimizer.point(j);

      const le::row_model with_rows = le::build_row_model(le::with_row_effects(spec, 0), 2);
      const le::predictor_row_derivatives rows =
          le::row_derivatives_of_predictor<scan_distribs>(with_rows, x_hat, le::row_quantity::expected_information);

      le::break_point_candidates cand;
      cand.kind = le::break_point_kind::slope;
      cand.z = z;
      cand.place = slope_places;
      const le::break_point_scan scan_s = le::scan_break_points(rows, zero_pen_g, {}, cand);
      if (le::largest_score_curve_bound(scan_s) < alpha) ++rej_curve;
      if (le::largest_score_normal_draws(scan_s, n_draws, static_cast<std::uint64_t>(s + 1)) < alpha) ++rej_draws;

      if (do_jump) {
        le::break_point_candidates cand_j;
        cand_j.kind = le::break_point_kind::jump;
        cand_j.z = z;
        cand_j.place = jump_places.place;
        const le::break_point_scan scan_j = le::scan_break_points(rows, zero_pen_g, {}, cand_j);
        if (le::largest_score_normal_draws(scan_j, n_draws, static_cast<std::uint64_t>(s + 1001)) < alpha) ++rej_jump;
      }
    };

    int dummy = 0;
    run_gauss(y_null, true, rej_gauss_slope_curve, rej_gauss_slope_draws, rej_gauss_jump_draws);
    run_gauss(y_alt, false, rej_gauss_alt_curve, rej_gauss_alt_draws, dummy);

    // Poisson null
    std::vector<double> y_pois(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
      y_pois[static_cast<std::size_t>(i)] = static_cast<double>(draw_poisson(r, std::exp(0.5 + 0.05 * z[static_cast<std::size_t>(i)])));

    le::row_model_spec pspec;
    pspec.n_predictors = 1;
    pspec.distrib = kPoisson;
    pspec.y = y_pois;
    pspec.n_global = 2;
    pspec.design = {le::design_column(0, one, 0), le::design_column(0, z, 1)};
    pspec.nodes = {engine_test::link_node(0)};
    pspec.param_value = {1};
    const le::row_model pmodel = le::build_row_model(pspec, 1);
    le::row_model_objective<scan_distribs, lo::sparse_curvature_matrix> pobj(pmodel, {});
    const le::inner_fit_report prep = le::fit_inner(pobj);
    REQUIRE(lo::optimizer_succeeded(prep.optimizer.status));
    std::vector<double> px_hat = {prep.optimizer.point(0), prep.optimizer.point(1)};

    const le::row_model pwith_rows = le::build_row_model(le::with_row_effects(pspec, 0), 1);
    const le::predictor_row_derivatives prows =
        le::row_derivatives_of_predictor<scan_distribs>(pwith_rows, px_hat, le::row_quantity::expected_information);

    {
      le::break_point_candidates cand;
      cand.kind = le::break_point_kind::slope;
      cand.z = z;
      cand.place = slope_places;
      const le::break_point_scan scan_ps = le::scan_break_points(prows, zero_pen_p, {}, cand);
      if (le::largest_score_normal_draws(scan_ps, n_draws, static_cast<std::uint64_t>(s + 2001)) < alpha)
        ++rej_pois_slope_draws;
    }
    {
      le::break_point_candidates cand;
      cand.kind = le::break_point_kind::jump;
      cand.z = z;
      cand.place = jump_places.place;
      const le::break_point_scan scan_pj = le::scan_break_points(prows, zero_pen_p, {}, cand);
      if (le::largest_score_normal_draws(scan_pj, n_draws, static_cast<std::uint64_t>(s + 3001)) < alpha)
        ++rej_pois_jump_draws;
    }
  }

  const double s_gs_curve = static_cast<double>(rej_gauss_slope_curve) / n_samples;
  const double s_gs_draws = static_cast<double>(rej_gauss_slope_draws) / n_samples;
  const double s_gj_draws = static_cast<double>(rej_gauss_jump_draws) / n_samples;
  const double s_ga_curve = static_cast<double>(rej_gauss_alt_curve) / n_samples;
  const double s_ga_draws = static_cast<double>(rej_gauss_alt_draws) / n_samples;
  const double s_ps_draws = static_cast<double>(rej_pois_slope_draws) / n_samples;
  const double s_pj_draws = static_cast<double>(rej_pois_jump_draws) / n_samples;

  MESSAGE("rejection shares: gauss slope curve " << s_gs_curve << ", gauss slope draws " << s_gs_draws
                                                 << ", gauss jump draws " << s_gj_draws << ", poisson slope draws "
                                                 << s_ps_draws << ", poisson jump draws " << s_pj_draws
                                                 << ", gauss alt curve " << s_ga_curve << ", gauss alt draws "
                                                 << s_ga_draws);

  CHECK(s_gs_curve >= null_share_low);
  CHECK(s_gs_curve <= null_share_high);
  CHECK(s_gs_draws >= null_share_low);
  CHECK(s_gs_draws <= null_share_high);
  CHECK(s_gj_draws >= null_share_low);
  CHECK(s_gj_draws <= null_share_high);
  CHECK(s_ps_draws >= null_share_low);
  CHECK(s_ps_draws <= null_share_high);
  CHECK(s_pj_draws >= null_share_low);
  CHECK(s_pj_draws <= null_share_high);
  CHECK(s_ga_curve > power_share_low);
  CHECK(s_ga_draws > power_share_low);
}
