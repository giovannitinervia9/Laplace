// Log-odds maps of scalar_bijector (include/laplace/bijector/detail/scalar_log_odds.hpp)
// against the mpmath references (bijector_<link>_log_odds.csv), evaluated in a
// Kokkos kernel on the default execution space, plus consistency with logit and
// the underlying links, round-trip, inversion, limits, NaN and domain checks.
// Set LAPLACE_PRINT_ERRORS=1 to print the per-(which, k) error table.
#include <doctest/doctest.h>

#include "measure.hpp"

#include <laplace/bijector/scalar.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

const std::string refdir = LAPLACE_REFERENCE_DIR;
namespace lb = laplace::bijector;
using bmap = lb::scalar_bijector_map;

KOKKOS_INLINE_FUNCTION double call_log_odds(lb::scalar_bijector b, int which, int k, double x) {
  switch (which * 8 + k) {
    case 0: return b.forward(x);
    case 1: return b.forward_d1(x);
    case 2: return b.forward_d2(x);
    case 3: return b.forward_d3(x);
    case 4: return b.forward_d4(x);
    case 5: return b.forward_d5(x);
    case 6: return b.forward_d6(x);
    case 8: return b.inverse(x);
    case 9: return b.inverse_d1(x);
    case 10: return b.inverse_d2(x);
    case 11: return b.inverse_d3(x);
    case 12: return b.inverse_d4(x);
    case 13: return b.inverse_d5(x);
    case 14: return b.inverse_d6(x);
    case 16: return b.forward_log_jacobian(x);
    case 17: return b.forward_log_jacobian_d1(x);
    case 18: return b.forward_log_jacobian_d2(x);
    case 19: return b.forward_log_jacobian_d3(x);
    case 20: return b.forward_log_jacobian_d4(x);
    case 21: return b.forward_log_jacobian_d5(x);
    case 22: return b.forward_log_jacobian_d6(x);
    case 24: return b.inverse_log_jacobian(x);
    case 25: return b.inverse_log_jacobian_d1(x);
    case 26: return b.inverse_log_jacobian_d2(x);
    case 27: return b.inverse_log_jacobian_d3(x);
    case 28: return b.inverse_log_jacobian_d4(x);
    case 29: return b.inverse_log_jacobian_d5(x);
    case 30: return b.inverse_log_jacobian_d6(x);
  }
  return laplace::math::detail::quiet_nan();
}

struct LogOddsEval {
  lb::scalar_bijector b;
  KOKKOS_INLINE_FUNCTION double operator()(double x, double which, double k) const {
    return call_log_odds(b, static_cast<int>(which), static_cast<int>(k), x);
  }
};

const char* which_name[] = {"forward", "inverse", "fwd log-jac", "inv log-jac"};
const char* link_name[4] = {"probit", "cauchit", "cloglog", "loglog"};
const bmap log_odds_map[4] = {bmap::probit_log_odds, bmap::cauchit_log_odds, bmap::cloglog_log_odds,
                              bmap::loglog_log_odds};

// Where the errors on the card are larger, 1.5 times those.
// Bounds by link (probit, cauchit, cloglog, loglog), by which (0..3) and by order (0..4, then 5 and 6), in units of
// 2^-52 on the scale of measure_link(): about 1.5 times the largest error measured with gcc.
constexpr double bound[4][4][2] = {
    {{4.0, 4.0}, {2.0, 2.0}, {4.0, 4.0}, {2.0, 2.0}},
    {{20.0, 85.0}, {8.0, 91.0}, {6.0, 10.0}, {7.0, 70.0}},
    {{2.0, 2.0}, {2.0, 6.0}, {2.0, 2.0}, {3.0, 23.0}},
    {{2.0, 2.0}, {2.0, 8.0}, {2.0, 2.0}, {3.0, 9.0}},
};

struct Err {
  double err = 0.0, x = 0.0;
  std::size_t n = 0, bad = 0;
};

std::map<int, Err> measure_link(int link_idx) {
  const std::string name = std::string(link_name[link_idx]) + "_log_odds";
  const auto r = bench::read_ref(refdir + "/bijector_" + name + ".csv");
  std::map<std::tuple<int, int, double>, std::pair<double, double>> ref;
  std::set<std::pair<double, int>> pairs;
  for (std::size_t i = 0; i < r.x.size(); ++i) {
    const double x = r.x[i][0];
    const int w = static_cast<int>(r.x[i][1]);
    const int k = static_cast<int>(r.x[i][2]);
    ref[{w, k, x}] = {r.hi[i], r.lo[i]};
    if (w >= 0 && w <= 3) pairs.insert({x, w});
  }
  std::vector<bench::Args> args;
  args.reserve(pairs.size() * 7);
  for (const auto& [x, w] : pairs) {
    for (int k = 0; k <= 6; ++k) args.push_back({x, static_cast<double>(w), static_cast<double>(k)});
  }
  const auto y = bench::eval_kernel(args, LogOddsEval{lb::scalar_bijector{log_odds_map[link_idx], false}});
  constexpr double eps = 0x1p-52;
  constexpr double min_scale = 2.2250738585072014e-308;
  std::map<int, Err> out;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double x = args[i][0];
    const int w = static_cast<int>(args[i][1]);
    const int k = static_cast<int>(args[i][2]);
    auto& e = out[w * 8 + k];
    ++e.n;
    if (!std::isfinite(y[i])) {
      ++e.bad;
      e.x = x;
      continue;
    }
    const auto it = ref.find({w, k, x});
    const double hi = it == ref.end() ? 0.0 : it->second.first;
    const double lo = it == ref.end() ? 0.0 : it->second.second;
    const auto it1 = ref.find({w, 1, x});
    const double fp = it1 == ref.end() ? 0.0 : it1->second.first;
    const double af = std::fabs(hi);
    const double afp = std::fabs(fp);
    double scale = 1.0;
    if (w == 0) {
      scale = (k == 0) ? (af + std::fabs(x * fp)) : std::max(af, afp);
    } else if (w == 1) {
      scale = (k == 0) ? (af + std::fabs(x * fp)) : std::max(af, std::min(1.0, afp));
    } else {
      scale = std::max(af, 1.0);
    }
    const double d = std::fabs((y[i] - hi) - lo);
    const double rel = d / (eps * std::max(scale, min_scale));
    if (rel > e.err) {
      e.err = rel;
      e.x = x;
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    for (const auto& [key, e] : out) {
      std::printf("%-16s %-11s k=%d  n=%4zu  max %9.3g  at x=%.6g%s\n", name.c_str(), which_name[key / 8], key % 8,
                  e.n, e.err, e.x, e.bad ? "  NOT FINITE" : "");
    }
  }
  return out;
}

}  // namespace

// Kernel for properties (b) and (c), with external linkage for CUDA builds.
constexpr int log_odds_pt_fields = 15;
constexpr int log_odds_meta_fields = 10;
using log_odds_pt_view = Kokkos::View<double* [log_odds_pt_fields], Kokkos::LayoutRight>;
using log_odds_meta_view = Kokkos::View<double* [log_odds_meta_fields], Kokkos::LayoutRight>;

void log_odds_maps_properties_kernel(Kokkos::View<double*> u_vals, log_odds_pt_view pts, log_odds_meta_view meta) {
  const int nu = static_cast<int>(u_vals.extent(0));
  Kokkos::parallel_for(
      "bijector_log_odds_pts", 4 * nu, KOKKOS_LAMBDA(int idx) {
        const int l = idx / nu;
        const int j = idx % nu;
        const double u = u_vals(j);
        laplace::bijector::scalar_bijector_map lo_m = laplace::bijector::scalar_bijector_map::probit_log_odds;
        laplace::bijector::scalar_bijector_map base_m = laplace::bijector::scalar_bijector_map::probit;
        if (l == 1) {
          lo_m = laplace::bijector::scalar_bijector_map::cauchit_log_odds;
          base_m = laplace::bijector::scalar_bijector_map::cauchit;
        } else if (l == 2) {
          lo_m = laplace::bijector::scalar_bijector_map::cloglog_log_odds;
          base_m = laplace::bijector::scalar_bijector_map::cloglog;
        } else if (l == 3) {
          lo_m = laplace::bijector::scalar_bijector_map::loglog_log_odds;
          base_m = laplace::bijector::scalar_bijector_map::loglog;
        }
        const laplace::bijector::scalar_bijector map{lo_m, false};
        const laplace::bijector::scalar_bijector inv_map{lo_m, true};
        const laplace::bijector::scalar_bijector base{base_m, false};
        const laplace::bijector::scalar_bijector logit{laplace::bijector::scalar_bijector_map::logit, false};
        const double v = map.inverse(u);
        pts(idx, 0) = v;
        pts(idx, 1) = logit.inverse(v);
        pts(idx, 2) = base.inverse(u);
        pts(idx, 3) = logit.inverse_distance_upper(v);
        pts(idx, 4) = base.inverse_distance_upper(u);
        pts(idx, 5) = map.forward(v);
        pts(idx, 6) = map.forward(u);
        pts(idx, 7) = inv_map.inverse(u);
        pts(idx, 8) = inv_map.forward(u);
        pts(idx, 9) = map.forward_d2(u);
        pts(idx, 10) = inv_map.inverse_d2(u);
        pts(idx, 11) = map.forward_log_jacobian(u);
        pts(idx, 12) = inv_map.inverse_log_jacobian(u);
        pts(idx, 13) = map.inverse_log_jacobian_d3(u);
        pts(idx, 14) = inv_map.forward_log_jacobian_d3(u);
      });
  Kokkos::parallel_for(
      "bijector_log_odds_meta", 4, KOKKOS_LAMBDA(int l) {
        laplace::bijector::scalar_bijector_map lo_m = laplace::bijector::scalar_bijector_map::probit_log_odds;
        if (l == 1) lo_m = laplace::bijector::scalar_bijector_map::cauchit_log_odds;
        else if (l == 2) lo_m = laplace::bijector::scalar_bijector_map::cloglog_log_odds;
        else if (l == 3) lo_m = laplace::bijector::scalar_bijector_map::loglog_log_odds;
        const laplace::bijector::scalar_bijector map{lo_m, false};
        const double pinf = laplace::math::detail::pos_inf();
        const double qnan = laplace::math::detail::quiet_nan();
        meta(l, 0) = map.is_decreasing() ? 1.0 : 0.0;
        meta(l, 1) = map.forward(pinf);
        meta(l, 2) = map.forward(-pinf);
        meta(l, 3) = map.inverse(pinf);
        meta(l, 4) = map.inverse(-pinf);
        meta(l, 5) = map.forward(qnan);
        meta(l, 6) = map.inverse(qnan);
        meta(l, 7) = map.forward_log_jacobian(qnan);
        meta(l, 8) = map.inverse_log_jacobian(qnan);
        meta(l, 9) = map.forward_domain_lower();
      });
}

TEST_CASE("bijector log-odds maps: accuracy against mpmath") {
  for (int l = 0; l < 4; ++l) {
    const auto errs = measure_link(l);
    for (const auto& [key, e] : errs) {
      const int w = key / 8;
      const int k = key % 8;
      INFO(std::string(link_name[l]), "_log_odds ", std::string(which_name[w]), " order ", k, ": max ", e.err,
           " at x = ", e.x, ", ", e.bad, " not finite");
      CHECK(e.bad == 0);
      CHECK(e.err <= bound[l][w][k >= 5 ? 1 : 0]);
    }
  }
}

TEST_CASE("bijector log-odds maps: consistency with logit and underlying links") {
  const double us[7] = {-5.0, -2.0, -0.5, 0.0, 0.5, 2.0, 5.0};
  Kokkos::View<double*> u_dev("u_vals", 7);
  auto u_host = Kokkos::create_mirror_view(u_dev);
  for (int j = 0; j < 7; ++j) u_host(j) = us[j];
  Kokkos::deep_copy(u_dev, u_host);
  log_odds_pt_view pts("pts", 4 * 7);
  log_odds_meta_view meta("meta", 4);
  log_odds_maps_properties_kernel(u_dev, pts, meta);
  const auto hpts = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pts);

  for (int l = 0; l < 4; ++l) {
    for (int j = 0; j < 7; ++j) {
      const int idx = l * 7 + j;
      const double u = us[j];
      const double v = hpts(idx, 0);
      const double p_via = hpts(idx, 1), p_ref = hpts(idx, 2);
      const double q_via = hpts(idx, 3), q_ref = hpts(idx, 4);
      const double tol_rel = 1e-13 * (1.0 + std::fabs(v));
      INFO(std::string(link_name[l]), "_log_odds at u = ", u, ", v = ", v);
      if (p_ref != 0.0) CHECK(std::fabs(p_via - p_ref) <= tol_rel * std::fabs(p_ref));
      if (q_ref != 0.0) CHECK(std::fabs(q_via - q_ref) <= tol_rel * std::fabs(q_ref));
    }
  }
}

TEST_CASE("bijector log-odds maps: round-trip, inversion, limits and domain") {
  const double us[7] = {-5.0, -2.0, -0.5, 0.0, 0.5, 2.0, 5.0};
  const double pinf = std::numeric_limits<double>::infinity();
  Kokkos::View<double*> u_dev("u_vals", 7);
  auto u_host = Kokkos::create_mirror_view(u_dev);
  for (int j = 0; j < 7; ++j) u_host(j) = us[j];
  Kokkos::deep_copy(u_dev, u_host);
  log_odds_pt_view pts("pts", 4 * 7);
  log_odds_meta_view meta("meta", 4);
  log_odds_maps_properties_kernel(u_dev, pts, meta);
  const auto hpts = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pts);
  const auto hmeta = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), meta);

  for (int l = 0; l < 4; ++l) {
    INFO(std::string(link_name[l]), "_log_odds");
    for (int j = 0; j < 7; ++j) {
      const int idx = l * 7 + j;
      const double u = us[j];
      // round-trip forward(inverse(u)) == u
      CHECK(std::fabs(hpts(idx, 5) - u) <= 1e-13 * (1.0 + std::fabs(u)));
      // inverted swaps the two directions exactly
      CHECK(hpts(idx, 6) == hpts(idx, 7));
      CHECK(hpts(idx, 0) == hpts(idx, 8));
      CHECK(hpts(idx, 9) == hpts(idx, 10));
      CHECK(hpts(idx, 11) == hpts(idx, 12));
      CHECK(hpts(idx, 13) == hpts(idx, 14));
    }
    CHECK(hmeta(l, 0) == 0.0);  // is_decreasing() is false
    CHECK(hmeta(l, 1) == pinf);
    CHECK(hmeta(l, 2) == -pinf);
    CHECK(hmeta(l, 3) == pinf);
    CHECK(hmeta(l, 4) == -pinf);
    CHECK(std::isnan(hmeta(l, 5)));
    CHECK(std::isnan(hmeta(l, 6)));
    CHECK(std::isnan(hmeta(l, 7)));
    CHECK(std::isnan(hmeta(l, 8)));
    CHECK(hmeta(l, 9) == -pinf);
  }
}
