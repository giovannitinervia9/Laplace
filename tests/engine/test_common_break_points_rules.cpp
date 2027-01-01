// Algorithmic rules, boundary limits, large-n jump scan, not-located check, refusals, and composite model tests
// for find_common_break_points().

#include "common_break_point_models.hpp"

#include <laplace/basis/bspline.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace common_bp_test;

constexpr double bound_place = 1e-6;
constexpr double bound_side_eps = 1e-12;
constexpr double bound_grid_eps = 1e-9;
constexpr double bound_true_f = 1e-7;
constexpr double side_step = 1e-6;

double eval_held_f(const le::common_break_point_problem& problem, double psi, const std::vector<double>& x_start,
                   const le::common_break_point_options<bp_distribs>& opt) {
  const le::row_model_spec spec = le::with_break_point_columns(problem, {{psi}}, {{0.0}}, x_start);
  const le::row_model model = problem.build(spec);
  std::vector<int> held = problem.fixed;
  for (const auto& term : problem.terms)
    for (const auto& ch : term.change)
      if (ch.working_entry >= 0)
        held.push_back(problem.spec.design[static_cast<std::size_t>(ch.working_entry)].coefficient[0]);
  le::row_model_objective<bp_distribs, laplace::optimizers::sparse_curvature_matrix> obj(
      model, problem.penalties, {}, le::row_curvature::observed_else_expected, held);
  laplace::optimizers::optimizer_vector x0("common_bp_rules::x0", x_start.size());
  for (std::size_t j = 0; j < x_start.size(); ++j) x0(j) = x_start[j];
  for (int h : held) x0(h) = problem.start[static_cast<std::size_t>(h)];
  const le::inner_fit_report rep = le::fit_inner(obj, laplace::optimizers::optimizer_point(x0), opt.inner);
  REQUIRE(laplace::optimizers::optimizer_succeeded(rep.optimizer.status));
  return rep.optimizer.value;
}

// Direct Gaussian profile negative log-likelihood for linear predictor X * beta (dense p x p normal equations).
double gaussian_profile_nll(const std::vector<std::vector<double>>& cols, const std::vector<double>& y) {
  const int n = static_cast<int>(y.size());
  const int p = static_cast<int>(cols.size());
  std::vector<double> A(static_cast<std::size_t>(p) * p, 0.0);
  std::vector<double> b(static_cast<std::size_t>(p), 0.0);
  for (int j = 0; j < p; ++j) {
    double sy = 0.0;
    for (int i = 0; i < n; ++i) sy += cols[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] * y[static_cast<std::size_t>(i)];
    b[static_cast<std::size_t>(j)] = sy;
    for (int k = j; k < p; ++k) {
      double s = 0.0;
      for (int i = 0; i < n; ++i)
        s += cols[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] *
             cols[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)];
      A[static_cast<std::size_t>(j) * p + k] = s;
      A[static_cast<std::size_t>(k) * p + j] = s;
    }
  }
  // Gaussian elimination with partial pivoting.
  for (int col = 0; col < p; ++col) {
    int piv = col;
    for (int r = col + 1; r < p; ++r)
      if (std::abs(A[static_cast<std::size_t>(r) * p + col]) > std::abs(A[static_cast<std::size_t>(piv) * p + col]))
        piv = r;
    if (std::abs(A[static_cast<std::size_t>(piv) * p + col]) < 1e-15)
      return std::numeric_limits<double>::infinity();
    if (piv != col) {
      for (int k = col; k < p; ++k)
        std::swap(A[static_cast<std::size_t>(col) * p + k], A[static_cast<std::size_t>(piv) * p + k]);
      std::swap(b[static_cast<std::size_t>(col)], b[static_cast<std::size_t>(piv)]);
    }
    const double diag = A[static_cast<std::size_t>(col) * p + col];
    for (int r = col + 1; r < p; ++r) {
      const double f = A[static_cast<std::size_t>(r) * p + col] / diag;
      for (int k = col + 1; k < p; ++k)
        A[static_cast<std::size_t>(r) * p + k] -= f * A[static_cast<std::size_t>(col) * p + k];
      b[static_cast<std::size_t>(r)] -= f * b[static_cast<std::size_t>(col)];
    }
  }
  std::vector<double> beta(static_cast<std::size_t>(p), 0.0);
  for (int r = p - 1; r >= 0; --r) {
    double s = b[static_cast<std::size_t>(r)];
    for (int k = r + 1; k < p; ++k) s -= A[static_cast<std::size_t>(r) * p + k] * beta[static_cast<std::size_t>(k)];
    beta[static_cast<std::size_t>(r)] = s / A[static_cast<std::size_t>(r) * p + r];
  }
  double rss = 0.0;
  for (int i = 0; i < n; ++i) {
    double eta = 0.0;
    for (int j = 0; j < p; ++j)
      eta += cols[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] * beta[static_cast<std::size_t>(j)];
    const double d = y[static_cast<std::size_t>(i)] - eta;
    rss += d * d;
  }
  if (!(rss > 0.0)) return -std::numeric_limits<double>::infinity();
  const double sigma2 = rss / static_cast<double>(n);
  return 0.5 * static_cast<double>(n) * (std::log(sigma2) + 1.0 + std::log(2.0 * 3.14159265358979323846));
}

}  // namespace

TEST_CASE("common break-points rules: moving off values of z with same-sign one-sided slopes") {
  const ref_data d = load_data();
  const std::vector<ref_case> refs = load_reference();
  const auto cases = all_cases();
  const ref_case& rc0 = refs[0];

  std::vector<double> z_vals = d.z;
  std::sort(z_vals.begin(), z_vals.end());
  z_vals.erase(std::unique(z_vals.begin(), z_vals.end()), z_vals.end());
  const int V = static_cast<int>(z_vals.size());

  const le::common_break_point_options<bp_distribs> opt_base;
  const int m = opt_base.places.least_values;

  std::vector<double> same_sign_starts;
  for (int idx = m - 1; idx <= V - m - 1; ++idx) {
    const double z0 = z_vals[static_cast<std::size_t>(idx)];
    built_problem bp = make_reference_problem(d, cases[0]);
    const double f0 = eval_held_f(bp.problem, z0, bp.problem.start, opt_base);
    const double f_lo = eval_held_f(bp.problem, z0 - side_step, bp.problem.start, opt_base);
    const double f_hi = eval_held_f(bp.problem, z0 + side_step, bp.problem.start, opt_base);
    const double slope_left = (f0 - f_lo) / side_step;
    const double slope_right = (f_hi - f0) / side_step;
    if (slope_left * slope_right > 0.0) {
      same_sign_starts.push_back(z0);
      bp.problem.terms[0].start = {z0};
      le::common_break_point_options<bp_distribs> opt_no_trial = opt_base;
      opt_no_trial.trial = false;
      const le::common_break_points res = le::find_common_break_points<bp_distribs>(bp.problem, opt_no_trial);
      CHECK(std::abs(res.place[0][0] - z0) > bound_place);
      CHECK(res.objective < f0 - bound_side_eps);
    }
  }
  REQUIRE(same_sign_starts.size() >= 5);

  // With trial enabled, every such start reaches the reference place.
  for (double z0 : same_sign_starts) {
    CAPTURE(z0);
    built_problem bp = make_reference_problem(d, cases[0]);
    bp.problem.terms[0].start = {z0};
    const le::common_break_points res = le::find_common_break_points<bp_distribs>(bp.problem, opt_base);
    CHECK(res.status == le::common_break_point_status::converged);
    CHECK(std::abs(res.place[0][0] - rc0.place[0]) <= bound_place);
  }
}

TEST_CASE("common break-points rules: places at the limit") {
  // Part 1: data of one slope change (case 0), K = 2 starting at two neighbouring admissible places, trial = false.
  {
    const ref_data d = load_data();
    const int n = static_cast<int>(d.z.size());
    std::vector<double> z_vals = d.z;
    std::sort(z_vals.begin(), z_vals.end());
    z_vals.erase(std::unique(z_vals.begin(), z_vals.end()), z_vals.end());

    built_problem bp = make_problem(d.z, d.y0, true, le::break_point_kind::slope, 2);
    bp.problem.terms[0].start = {z_vals[3], z_vals[6]};
    le::common_break_point_options<bp_distribs> opt;
    opt.trial = false;
    const le::common_break_points res = le::find_common_break_points<bp_distribs>(bp.problem, opt);
    CHECK((res.status == le::common_break_point_status::at_limit ||
           res.status == le::common_break_point_status::converged));

    // Brute-force enumeration over a fine grid of admissible pairs.
    const auto grid = le::places_between_values(d.z, le::break_point_kind::slope, {}, opt.places);
    const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
    double best_grid = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < grid.place.size(); ++i) {
      const double p1 = grid.place[i];
      const int n1 = static_cast<int>(std::upper_bound(z_vals.begin(), z_vals.end(), p1) - z_vals.begin());
      std::vector<double> h1(static_cast<std::size_t>(n));
      for (int r = 0; r < n; ++r) h1[static_cast<std::size_t>(r)] = std::max(0.0, d.z[static_cast<std::size_t>(r)] - p1);
      for (std::size_t j = i + 1; j < grid.place.size(); ++j) {
        const double p2 = grid.place[j];
        const int n2 = static_cast<int>(std::upper_bound(z_vals.begin(), z_vals.end(), p2) - z_vals.begin());
        if (n2 - n1 < opt.places.least_values) continue;
        std::vector<double> h2(static_cast<std::size_t>(n));
        for (int r = 0; r < n; ++r)
          h2[static_cast<std::size_t>(r)] = std::max(0.0, d.z[static_cast<std::size_t>(r)] - p2);
        const double f = gaussian_profile_nll({one, d.z, h1, h2}, d.y0);
        if (f < best_grid) best_grid = f;
      }
    }
    CHECK(res.objective >= best_grid - bound_grid_eps);
  }

  // Part 2: hand-made data set with two changes 1 value of z apart and a small alternating error -> status at_limit.
  {
    const int n = 20;
    std::vector<double> z(static_cast<std::size_t>(n)), y(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      z[static_cast<std::size_t>(i)] = static_cast<double>(i);
      y[static_cast<std::size_t>(i)] =
          1.0 + 0.5 * z[static_cast<std::size_t>(i)] + 2.0 * std::max(0.0, z[static_cast<std::size_t>(i)] - 8.0) -
          2.0 * std::max(0.0, z[static_cast<std::size_t>(i)] - 9.0) + (i % 2 == 0 ? 0.05 : -0.05);
    }
    built_problem bp = make_problem(z, y, true, le::break_point_kind::slope, 2);
    bp.problem.terms[0].start = {7.0, 11.0};
    le::common_break_point_options<bp_distribs> opt;
    opt.trial = false;
    const le::common_break_points res = le::find_common_break_points<bp_distribs>(bp.problem, opt);
    CHECK(res.status == le::common_break_point_status::at_limit);
    CHECK(res.message.find("as close to each other") != std::string::npos);
  }
}

TEST_CASE("common break-points rules: 500 distinct values of z with a jump") {
  const int n = 500;
  engine_test::rng r(42);
  std::vector<double> z(static_cast<std::size_t>(n)), y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    z[static_cast<std::size_t>(i)] = static_cast<double>(i);
    y[static_cast<std::size_t>(i)] =
        1.0 + 0.01 * z[static_cast<std::size_t>(i)] + (i > 249 ? 2.0 : 0.0) + 0.4 * r.norm();
  }

  built_problem bp = make_problem(z, y, true, le::break_point_kind::jump, 1);
  const le::common_break_point_options<bp_distribs> opt;
  const le::common_break_points res = le::find_common_break_points<bp_distribs>(bp.problem, opt);

  CHECK(res.status == le::common_break_point_status::converged);
  REQUIRE(res.places_possible.size() == 1);
  REQUIRE(res.places_tried.size() == 1);
  CHECK(res.places_possible[0] > 200);
  CHECK(res.places_tried[0] < res.places_possible[0]);

  // Fit every admissible interval one by one and confirm the search found the best interval.
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  const int m = opt.places.least_values;
  int best_lo = -1;
  double best_f = std::numeric_limits<double>::infinity();
  for (int k = m - 1; k <= n - m - 1; ++k) {
    std::vector<double> ind(static_cast<std::size_t>(n), 0.0);
    for (int i = k + 1; i < n; ++i) ind[static_cast<std::size_t>(i)] = 1.0;
    const double f = gaussian_profile_nll({one, z, ind}, y);
    if (f < best_f) {
      best_f = f;
      best_lo = k;
    }
  }
  REQUIRE(best_lo >= 0);
  CHECK(res.lower[0][0] == doctest::Approx(static_cast<double>(best_lo)));
  CHECK(res.upper[0][0] == doctest::Approx(static_cast<double>(best_lo + 1)));
}

TEST_CASE("common break-points rules: not located when y is exactly linear") {
  const int n = 24;
  std::vector<double> z(static_cast<std::size_t>(n)), y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    z[static_cast<std::size_t>(i)] = static_cast<double>(i);
    y[static_cast<std::size_t>(i)] = 1.0 + 0.5 * z[static_cast<std::size_t>(i)];
  }
  built_problem bp = make_problem(z, y, true, le::break_point_kind::slope, 1);
  bp.problem.fixed = {bp.log_sd_coord};
  bp.problem.start[static_cast<std::size_t>(bp.log_sd_coord)] = 0.0;
  bp.problem.start[static_cast<std::size_t>(bp.effect_coords[0])] = 0.0;

  const le::common_break_point_options<bp_distribs> opt;
  const le::common_break_points res = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  CHECK(res.status == le::common_break_point_status::not_located);
  CHECK(!res.message.empty());
}

TEST_CASE("common break-points rules: refusals") {
  const ref_data d = load_data();
  const auto cases = all_cases();
  const built_problem base = make_reference_problem(d, cases[0]);
  const le::common_break_point_options<bp_distribs> opt;

  // No term.
  {
    auto p = base.problem;
    p.terms.clear();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("find_common_break_points:"),
                         std::invalid_argument);
  }
  // Empty build.
  {
    auto p = base.problem;
    p.build = {};
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("build"), std::invalid_argument);
  }
  // z wrong length and non-finite.
  {
    auto p = base.problem;
    p.terms[0].z.pop_back();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("z has the wrong length"),
                         std::invalid_argument);
  }
  {
    auto p = base.problem;
    p.terms[0].z[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("non-finite"), std::invalid_argument);
  }
  // K = 0 and K > 5.
  {
    auto p = base.problem;
    p.terms[0].change.clear();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("K must lie in [1, 5]"),
                         std::invalid_argument);
  }
  {
    auto p = base.problem;
    p.terms[0].change.resize(6, p.terms[0].change[0]);
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("K must lie in [1, 5]"),
                         std::invalid_argument);
  }
  // Entry index out of range and used twice.
  {
    auto p = base.problem;
    p.terms[0].change[0].slope_entries = {999};
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("out of range"), std::invalid_argument);
  }
  {
    auto p = base.problem;
    p.terms[0].change[0].working_entry = p.terms[0].change[0].slope_entries[0];
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("used twice"), std::invalid_argument);
  }
  // Entries of one term in different predictors.
  {
    auto p = base.problem;
    p.spec.design[static_cast<std::size_t>(p.terms[0].change[0].working_entry)].predictor = 1;
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("different predictors"),
                         std::invalid_argument);
  }
  // Slope without slope_entries, without working_entry, or with jump_entries.
  {
    auto p = base.problem;
    p.terms[0].change[0].slope_entries.clear();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("slope_entries"), std::invalid_argument);
  }
  {
    auto p = base.problem;
    p.terms[0].change[0].working_entry = -1;
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("working_entry"), std::invalid_argument);
  }
  {
    auto p = base.problem;
    p.terms[0].change[0].jump_entries = {0};
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("jump_entries"), std::invalid_argument);
  }
  // Jump with slope_entries.
  {
    built_problem jp = make_reference_problem(d, cases[3]);
    jp.problem.terms[0].change[0].slope_entries = {0};
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(jp.problem, opt), doctest::Contains("slope_entries"),
                         std::invalid_argument);
  }
  // slope_and_jump without slope_entries or without jump_entries.
  {
    built_problem sj = make_reference_problem(d, cases[6]);
    sj.problem.terms[0].change[0].slope_entries.clear();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(sj.problem, opt), doctest::Contains("slope_and_jump"),
                         std::invalid_argument);
  }
  {
    built_problem sj = make_reference_problem(d, cases[6]);
    sj.problem.terms[0].change[0].jump_entries.clear();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(sj.problem, opt), doctest::Contains("slope_and_jump"),
                         std::invalid_argument);
  }
  // Working entry with width != 1 or varying coefficient.
  {
    auto p = base.problem;
    auto& wd = p.spec.design[static_cast<std::size_t>(p.terms[0].change[0].working_entry)];
    wd.width = 2;
    wd.value.resize(wd.value.size() * 2, 1.0);
    wd.coefficient.resize(wd.coefficient.size() * 2, wd.coefficient[0]);
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("width 1"), std::invalid_argument);
  }
  {
    auto p = base.problem;
    auto& wd = p.spec.design[static_cast<std::size_t>(p.terms[0].change[0].working_entry)];
    wd.coefficient[0] = 0;
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("same coordinate"), std::invalid_argument);
  }
  // Problem start wrong length or non-finite.
  {
    auto p = base.problem;
    p.start.pop_back();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("start must have length N"),
                         std::invalid_argument);
  }
  {
    auto p = base.problem;
    p.start[0] = std::numeric_limits<double>::infinity();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("start contains a non-finite"),
                         std::invalid_argument);
  }
  // Term start wrong length, not increasing, not admissible.
  {
    auto p = base.problem;
    p.terms[0].start = {3.0, 6.0};
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("term start must have length K"),
                         std::invalid_argument);
  }
  {
    built_problem p2 = make_reference_problem(d, cases[1]);
    p2.problem.terms[0].start = {6.0, 3.0};
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p2.problem, opt), doctest::Contains("strictly increasing"),
                         std::invalid_argument);
  }
  {
    auto p = base.problem;
    p.terms[0].start = {0.0};
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("not admissible"), std::invalid_argument);
  }
  // Fewer different values of z than (K + 1) * least_values.
  {
    auto p = base.problem;
    p.terms[0].z.assign(d.z.size(), 1.0);
    p.terms[0].z[0] = 2.0;
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("fewer different values"),
                         std::invalid_argument);
  }
  // hyperparameter_start wrong length.
  {
    auto p = base.problem;
    p.hyperparameter_start = {0.0};
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("hyperparameter_start"),
                         std::invalid_argument);
  }
  // marginal false with on_criterion not empty.
  {
    auto p = base.problem;
    p.on_criterion = {0};
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p, opt), doctest::Contains("on_criterion must be empty"),
                         std::invalid_argument);
  }
  // marginal true: working coordinate on_criterion mismatch.
  {
    built_problem m7 = make_reference_problem(d, cases[7]);
    m7.problem.on_criterion.push_back(m7.working_coords[0]);
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(m7.problem, opt), doctest::Contains("working coordinate"),
                         std::invalid_argument);
  }
  {
    built_problem m7 = make_reference_problem(d, cases[7]);
    m7.problem.on_criterion.push_back(m7.effect_coords[0]);
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(m7.problem, opt), doctest::Contains("working coordinate"),
                         std::invalid_argument);
  }
  // marginal true: a jump whose coefficients are integrated, without a working column.
  {
    built_problem mj = make_problem(d.z, d.y4, true, le::break_point_kind::jump, 1, d.g, 4, true);
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(mj.problem, opt),
                         doctest::Contains("must have a working_entry"),
                         std::invalid_argument);
  }
  // same_equation with different coordinate counts.
  {
    built_problem p2 = make_reference_problem(d, cases[1]);
    const int extra_entry = static_cast<int>(p2.problem.spec.design.size());
    p2.problem.spec.design.push_back(le::design_column(0, std::vector<double>(d.z.size(), 1.0), 1));
    p2.problem.terms[0].change[0].slope_entries.push_back(extra_entry);
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(p2.problem, opt), doctest::Contains("same_equation"),
                         std::invalid_argument);
  }
}

// With 80 rows the lowest objective is singular: a place among the first four values of z, whose rows the mean fits
// exactly with a standard deviation that goes to zero.
TEST_CASE("common break-points rules: smooth, lasso, and break-point in log standard deviation") {
  const int n = 160;
  engine_test::rng r(12345);
  std::vector<double> z(static_cast<std::size_t>(n));
  std::vector<double> t(static_cast<std::size_t>(n));
  std::vector<double> x1(static_cast<std::size_t>(n));
  std::vector<double> x2(static_cast<std::size_t>(n));
  std::vector<double> y(static_cast<std::size_t>(n));
  const double psi_true = 4.0;
  for (int i = 0; i < n; ++i) {
    z[static_cast<std::size_t>(i)] = 8.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    t[static_cast<std::size_t>(i)] = 6.283185307179586 * r.unif();
    x1[static_cast<std::size_t>(i)] = r.norm();
    x2[static_cast<std::size_t>(i)] = r.norm();
    const double mu = 1.0 + 0.5 * std::sin(t[static_cast<std::size_t>(i)]) + 0.6 * x1[static_cast<std::size_t>(i)];
    const double log_sd = -0.6 + 0.05 * z[static_cast<std::size_t>(i)] +
                          0.35 * std::max(0.0, z[static_cast<std::size_t>(i)] - psi_true);
    y[static_cast<std::size_t>(i)] = mu + std::exp(log_sd) * r.norm();
  }

  // Cubic B-spline basis of 6 columns (last dropped -> 5 coordinates: 1..5) and second-derivative penalty S0.
  double lo = *std::min_element(t.begin(), t.end());
  double hi = *std::max_element(t.begin(), t.end());
  const double pad = (hi - lo) * 0.001 + 1e-12;
  lo -= pad;
  hi += pad;
  const auto owner = laplace::basis::bspline_basis_owner::uniform_clamped(lo, hi, 6, 3);
  const auto basis = owner.host();
  std::vector<double> S0(25, 0.0);
  const double gx[3] = {-std::sqrt(0.6), 0.0, std::sqrt(0.6)};
  const double gw[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
  for (int seg = 0; seg < 3; ++seg) {
    const double a = lo + (hi - lo) * seg / 3.0;
    const double b = lo + (hi - lo) * (seg + 1) / 3.0;
    for (int q = 0; q < 3; ++q) {
      const double xx = 0.5 * (a + b) + 0.5 * (b - a) * gx[q];
      const double wt = 0.5 * (b - a) * gw[q];
      double row[4];
      const int first = basis.row_d2(xx, row);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          if (first + i < 5 && first + j < 5) S0[(first + i) + 5 * (first + j)] += wt * row[i] * row[j];
    }
  }

  // Coordinates: 0 b0, 1..5 smooth, 6..7 lasso (x1, x2), 8 c0, 9 c1 (z), 10 delta, 11 g (all in predictor 1).
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::common_break_point_problem prob;
  prob.spec.n_predictors = 2;
  prob.spec.distrib = kGauss;
  prob.spec.y = y;
  prob.spec.n_global = 12;
  prob.spec.design = {
      le::design_column(0, one, 0),
      le::design_basis(0, basis, t, 1, {5}),
      le::design_column(0, x1, 6),
      le::design_column(0, x2, 7),
      le::design_column(1, one, 8),
      le::design_column(1, z, 9),
      le::design_column(1, one, 10),  // index 6: slope_entry in predictor 1
      le::design_column(1, one, 11),  // index 7: working_entry in predictor 1
  };
  prob.spec.nodes = {engine_test::link_node(1)};
  prob.spec.param_value = {0, 2};

  le::common_break_point_term term;
  term.kind = le::break_point_kind::slope;
  term.z = z;
  term.change = {{{6}, {}, 7}};
  prob.terms = {std::move(term)};
  prob.penalties = {
      engine_test::smooth_prior(1, 5, S0, -1, 0.0),
      engine_test::univariate_prior(ld::laplace1_distrib{}, 6, 2, 1, {-1}, {0.2}),
  };
  prob.start.assign(12, 0.0);
  prob.start[0] = 1.0;
  prob.start[8] = -0.3;
  prob.build = [](const le::row_model_spec& s) { return le::build_row_model(s, 2); };

  const le::common_break_point_options<bp_distribs> opt;
  const le::common_break_points res = le::find_common_break_points<bp_distribs>(prob, opt);
  CHECK(res.status == le::common_break_point_status::converged);

  // Evaluate F at the true place psi_true with working coordinate 11 held at 0.
  const le::row_model_spec spec_true = le::with_break_point_columns(prob, {{psi_true}}, {{0.0}}, prob.start);
  const le::row_model model_true = prob.build(spec_true);
  le::row_model_composite_objective<bp_distribs, laplace::optimizers::sparse_curvature_matrix> comp(
      model_true, prob.penalties, {}, le::row_curvature::observed_else_expected, {11});
  laplace::optimizers::proximal_newton_optimizer<> prox;
  prox.stop_rule = opt.inner.stop_rule;
  laplace::optimizers::optimizer_vector x0("common_bp_rules::comp_x0", 12);
  for (int j = 0; j < 12; ++j) x0(j) = prob.start[static_cast<std::size_t>(j)];
  const le::inner_fit_report rep_true = le::fit_inner(comp, laplace::optimizers::optimizer_point(x0), prox);
  REQUIRE(laplace::optimizers::optimizer_succeeded(rep_true.optimizer.status));

  CHECK(res.objective <= rep_true.optimizer.value + bound_true_f);
}

TEST_CASE("common break-points rules: a callback reads every fit and stops the search") {
  const ref_data d = load_data();
  const auto cases = all_cases();
  const built_problem bp = make_reference_problem(d, cases[0]);
  le::common_break_point_options<bp_distribs> opt;
  long calls = 0;
  opt.trace = [&](const le::common_break_point_progress& p) {
    ++calls;
    CHECK(p.fits + p.criterion_fits == calls);
    return laplace::optimizers::optimizer_request::proceed;
  };
  const le::common_break_points whole = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  CHECK(whole.status == le::common_break_point_status::converged);
  CHECK(whole.fits == calls);
  CHECK(whole.located[0][0] == 1);
  CHECK(whole.at_limit[0][0] == 0);
  // after three fits
  opt.trace = [](const le::common_break_point_progress& p) {
    return p.fits < 3 ? laplace::optimizers::optimizer_request::proceed : laplace::optimizers::optimizer_request::stop;
  };
  const le::common_break_points stopped = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  CHECK(stopped.status == le::common_break_point_status::stopped);
  CHECK(stopped.fits == 3);
  // through the trace of an inner fit
  opt.trace = {};
  opt.inner.trace = [](const laplace::optimizers::optimizer_trace_point&) { return laplace::optimizers::optimizer_request::stop; };
  const le::common_break_points inside = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  CHECK(inside.status == le::common_break_point_status::stopped);
  CHECK(inside.fits == 1);
}

TEST_CASE("common break-points rules: a held coefficient of a change is outside the rule on on_criterion") {
  const ref_data d = load_data();
  const le::common_break_point_options<bp_distribs> opt;

  // (a) Slope with a second slope entry whose coordinate is held at 0.
  {
    built_problem bp = make_problem(d.z, case_y(d, 0), true, le::break_point_kind::slope, 1);
    const int new_coord = bp.problem.spec.n_global;
    std::vector<double> z_scaled(d.z.size());
    for (std::size_t i = 0; i < d.z.size(); ++i) z_scaled[i] = d.z[i] / 10.0;
    const int extra_entry = static_cast<int>(bp.problem.spec.design.size());
    bp.problem.spec.design.push_back(le::design_column(0, z_scaled, new_coord));
    bp.problem.terms[0].change[0].slope_entries.push_back(extra_entry);
    bp.problem.spec.n_global += 1;
    bp.problem.start.push_back(0.0);
    bp.problem.marginal = true;
    bp.problem.on_criterion = {0, 1, bp.effect_coords[0], bp.working_coords[0], bp.log_sd_coord};
    bp.problem.fixed = {new_coord};

    le::common_break_points res;
    CHECK_NOTHROW(res = le::find_common_break_points<bp_distribs>(bp.problem, opt));
    CHECK(res.status == le::common_break_point_status::converged);
    CHECK(res.x[static_cast<std::size_t>(new_coord)] == 0.0);

    bp.problem.fixed.clear();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(bp.problem, opt), doctest::Contains("exactly when"),
                         std::invalid_argument);
  }

  // (b) Jump whose effect coordinate is held in fixed.
  {
    built_problem bp = make_problem(d.z, d.y4, true, le::break_point_kind::jump, 1);
    bp.problem.marginal = true;
    bp.problem.on_criterion = {0, 1, bp.log_sd_coord};
    bp.problem.fixed = {bp.effect_coords[0]};
    bp.problem.start[static_cast<std::size_t>(bp.effect_coords[0])] = 1.0;

    le::common_break_points res;
    CHECK_NOTHROW(res = le::find_common_break_points<bp_distribs>(bp.problem, opt));
    CHECK(res.x[static_cast<std::size_t>(bp.effect_coords[0])] == 1.0);
    CHECK_FALSE(res.trial_by_scan);

    bp.problem.fixed.clear();
    CHECK_THROWS_WITH_AS(le::find_common_break_points<bp_distribs>(bp.problem, opt),
                         doctest::Contains("a jump whose coefficients are integrated"), std::invalid_argument);
  }
}

TEST_CASE("common break-points rules: the curvature of the inner fits is an option") {
  const ref_data d = load_data();
  const auto cases = all_cases();
  const built_problem bp = make_reference_problem(d, cases[0]);

  const le::common_break_points def = le::find_common_break_points<bp_distribs>(bp.problem);
  REQUIRE(def.status == le::common_break_point_status::converged);

  for (le::row_curvature curv : {le::row_curvature::expected, le::row_curvature::observed}) {
    le::common_break_point_options<bp_distribs> opt;
    opt.inner_curvature = curv;
    const le::common_break_points res = le::find_common_break_points<bp_distribs>(bp.problem, opt);
    CHECK(res.status == le::common_break_point_status::converged);
    CHECK(std::abs(res.place[0][0] - def.place[0][0]) <= bound_place);
  }
}

TEST_CASE("common break-points rules: the status of a failed fit") {
  const ref_data d = load_data();
  const auto cases = all_cases();
  const built_problem bp = make_reference_problem(d, cases[0]);

  le::common_break_point_options<bp_distribs> opt;
  opt.inner.max_iterations = 1;
  const le::common_break_points failed = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  CHECK(failed.status == le::common_break_point_status::fit_failed);
  CHECK(failed.failure == laplace::optimizers::optimizer_status::iteration_budget);

  const le::common_break_points ok = le::find_common_break_points<bp_distribs>(bp.problem);
  CHECK(ok.status == le::common_break_point_status::converged);
  CHECK(ok.failure == laplace::optimizers::optimizer_status::converged);
  CHECK(ok.first_criterion_fit == laplace::optimizers::optimizer_status::converged);
}

TEST_CASE("common break-points rules: admissible places") {
  const std::vector<double> z = {7.0, 2.0, 10.0, 4.0, 1.0, 9.0, 5.0, 3.0, 8.0, 6.0,
                                 3.0, 10.0, 1.0, 6.0, 8.0, 2.0, 5.0, 9.0, 4.0, 7.0};

  CHECK(le::break_point_places_are_admissible(z, {3.5}, 3));
  CHECK_FALSE(le::break_point_places_are_admissible(z, {2.5}, 3));
  CHECK(le::break_point_places_are_admissible(z, {3.0}, 3));
  CHECK(le::break_point_places_are_admissible(z, {7.0}, 3));
  CHECK_FALSE(le::break_point_places_are_admissible(z, {8.0}, 3));
  CHECK(le::break_point_places_are_admissible(z, {4.0, 7.0}, 3));
  CHECK_FALSE(le::break_point_places_are_admissible(z, {4.0, 6.5}, 3));
  CHECK_FALSE(le::break_point_places_are_admissible(z, {7.0, 4.0}, 3));
  CHECK(le::break_point_places_are_admissible(z, {}, 3));
  CHECK_FALSE(le::break_point_places_are_admissible(z, {std::numeric_limits<double>::quiet_NaN()}, 3));

  std::vector<double> z_nan = z;
  z_nan[0] = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(le::break_point_places_are_admissible(z_nan, {5.0}, 3), std::invalid_argument);
  CHECK_THROWS_AS(le::break_point_places_are_admissible(z, {5.0}, 0), std::invalid_argument);
}
