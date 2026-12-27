// Marginal criterion tests for find_common_break_points(): reference case 7 and Poisson random-intercept ML.

#include "common_break_point_models.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using namespace common_bp_test;

constexpr double bound_place = 1e-7;
constexpr double bound_share = 1e-12;
constexpr double bound_log_sd = 1e-6;
constexpr double bound_log_tau = 4e-7;
constexpr double bound_criterion = 1e-8;
constexpr double bound_v_opt = 1e-6;

int draw_poisson(engine_test::rng& r, double lambda) {
  const double limit = std::exp(-lambda);
  int k = 0;
  double p = 1.0;
  do {
    ++k;
    p *= r.unif();
  } while (p > limit);
  return k - 1;
}

double eval_held_v(const le::common_break_point_problem& problem, double q, const std::vector<double>& x_start,
                   const std::vector<double>& hyper_start, const le::common_break_point_options<bp_distribs>& opt) {
  const le::row_model_spec spec_q = le::with_break_point_columns(problem, {{q}}, {{0.0}}, x_start);
  const le::row_model model_q = problem.build(spec_q);
  // b0, b1, delta on the criterion; working coordinate g (index 3) fixed at 0.
  std::vector<double> x0 = x_start;
  x0[3] = 0.0;
  const std::vector<int> outer_coords = {0, 1, 2};
  const std::vector<int> fixed_coords = {3};
  le::laplace_marginal_criterion<bp_distribs> crit(model_q, problem.penalties, problem.hyperparameters, outer_coords,
                                                   fixed_coords, x0, opt.inner);
  laplace::optimizers::optimizer_vector u0("common_bp_test::u0", 4);
  u0(0) = hyper_start[0];
  u0(1) = x0[0];
  u0(2) = x0[1];
  u0(3) = x0[2];
  const le::marginal_fit_report rep = le::fit_marginal(crit, laplace::optimizers::optimizer_point(u0), opt.outer);
  REQUIRE(laplace::optimizers::optimizer_succeeded(rep.optimizer.status));
  return rep.optimizer.value;
}

}  // namespace

TEST_CASE("common break-points marginal: reference case 7") {
  const ref_data d = load_data();
  const std::vector<ref_case> refs = load_reference();
  const auto cases = all_cases();
  const case_desc& cd = cases[7];
  const ref_case& rc = refs[7];

  const built_problem bp = make_reference_problem(d, cd);
  const le::common_break_point_options<bp_distribs> opt;
  const le::common_break_points res = le::find_common_break_points<bp_distribs>(bp.problem, opt);

  CHECK(res.status == le::common_break_point_status::converged);
  CHECK(res.message.empty());
  REQUIRE(res.place.size() == 1);
  REQUIRE(res.place[0].size() == 1);
  REQUIRE(res.hyperparameter.size() == 1);

  const double err_place = std::abs(res.place[0][0] - rc.place[0]);
  const double err_share = std::abs(res.share[0][0] - rc.share[0]);
  const double err_log_sd = std::abs(res.x[static_cast<std::size_t>(bp.log_sd_coord)] - rc.log_sd);
  const double err_log_tau = std::abs(res.hyperparameter[0] - rc.log_tau);
  const double err_crit = std::abs(res.criterion - rc.criterion);

  CHECK(err_place <= bound_place);
  CHECK(err_share <= bound_share);
  CHECK(static_cast<int>(res.on_value[0][0]) == rc.on_value[0]);
  CHECK(err_log_sd <= bound_log_sd);
  CHECK(err_log_tau <= bound_log_tau);
  CHECK(err_crit <= bound_criterion);

  MESSAGE("case 7 errors: place " << err_place << ", share " << err_share << ", log_sd " << err_log_sd << ", log_tau "
                                  << err_log_tau << ", criterion " << err_crit);
}

TEST_CASE("common break-points marginal: Poisson random intercept by maximum likelihood") {
  constexpr int n_groups = 10;
  constexpr int per_group = 6;
  constexpr int n = n_groups * per_group;
  constexpr std::uint64_t seeds[6] = {17, 29, 31, 37, 41, 43};
  constexpr double true_places[2] = {3.0, 2.75};

  std::vector<double> z(static_cast<std::size_t>(n));
  std::vector<int> group(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    z[static_cast<std::size_t>(i)] = 0.5 * static_cast<double>(i % 12);
    group[static_cast<std::size_t>(i)] = i / per_group;
  }
  std::vector<double> z_vals = z;
  std::sort(z_vals.begin(), z_vals.end());
  z_vals.erase(std::unique(z_vals.begin(), z_vals.end()), z_vals.end());
  const double range = z_vals.back() - z_vals.front();

  bool saw_on_value = false;
  bool saw_between = false;

  for (int s_idx = 0; s_idx < 6; ++s_idx) {
    const std::uint64_t seed = seeds[s_idx];
    CAPTURE(seed);
    engine_test::rng r(seed);
    std::vector<double> u(static_cast<std::size_t>(n_groups));
    for (int g = 0; g < n_groups; ++g) u[static_cast<std::size_t>(g)] = 0.3 * r.norm();

    std::vector<double> y(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      const double zi = z[static_cast<std::size_t>(i)];
      const double eta =
          0.4 + 0.05 * zi + 0.45 * std::max(0.0, zi - true_places[s_idx % 2]) + u[static_cast<std::size_t>(group[i])];
      y[static_cast<std::size_t>(i)] = static_cast<double>(draw_poisson(r, std::exp(eta)));
    }

    built_problem bp = make_problem(z, y, false, le::break_point_kind::slope, 1, group, n_groups, true);
    // b0 (0), b1 (1), delta (2), g (3) on the criterion.
    bp.problem.on_criterion = {0, 1, 2, 3};

    const le::common_break_point_options<bp_distribs> opt;
    const le::common_break_points res = le::find_common_break_points<bp_distribs>(bp.problem, opt);

    CHECK(res.status == le::common_break_point_status::converged);
    REQUIRE(res.place.size() == 1);
    REQUIRE(res.place[0].size() == 1);
    const double psi = res.place[0][0];
    const bool on_val = res.on_value[0][0] != 0;
    if (on_val) saw_on_value = true;
    else saw_between = true;
    MESSAGE("seed " << seed << ": place=" << psi << " on_value=" << (on_val ? 1 : 0) << " V=" << res.criterion);

    // Check that V is not lower at place +- 1e-3 * range(z) nor at neighbouring values of z.
    std::vector<double> probes = {psi - 1e-3 * range, psi + 1e-3 * range};
    const auto it_lo = std::lower_bound(z_vals.begin(), z_vals.end(), psi);
    if (it_lo != z_vals.begin()) probes.push_back(*(it_lo - 1));
    const auto it_hi = std::upper_bound(z_vals.begin(), z_vals.end(), psi);
    if (it_hi != z_vals.end()) probes.push_back(*it_hi);

    for (double q : probes) {
      const int nk = static_cast<int>(std::upper_bound(z_vals.begin(), z_vals.end(), q) - z_vals.begin());
      if (nk < opt.places.least_values || static_cast<int>(z_vals.size()) - nk < opt.places.least_values) continue;
      const double vq = eval_held_v(bp.problem, q, res.x, res.hyperparameter, opt);
      CHECK(vq >= res.criterion - bound_v_opt);
    }
  }

  CHECK(saw_on_value);
  CHECK(saw_between);
}
