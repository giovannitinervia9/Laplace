// Tests of transformed_distrib when the parent's support extends outside the map's domain and
// probability mass is lost: values against tests/data/reference/distrib_transformed_mass.csv,
// F + S = M, quantiles, structure, outside-support limits, atoms, refusals, inversion draws,
// and laws that lose no mass. Set LAPLACE_PRINT_ERRORS=1 to print the largest errors.
#include <doctest/doctest.h>

#include "transformed_mass_common.hpp"

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/exponential.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gamma2.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/distrib/transformed.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/normal.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace lb = laplace::bijector;
namespace ld = laplace::distrib;

using tm_view2 = Kokkos::View<double**, Kokkos::LayoutRight>;

template <class D>
void transformed_mass_value_kernel(D base, tm_view2 par, Kokkos::View<double*> out) {
  Kokkos::parallel_for(
      "transformed_mass_values", par.extent(0), KOKKOS_LAMBDA(const int r) {
        const double th[2] = {par(r, 0), par(r, 1)};
        const D d = base.at_unit(th, nullptr);
        const int what = static_cast<int>(par(r, 2));
        const double y = par(r, 3);
        double v = 0.0;
        if (what == 0) v = d.logpdf(y);
        else if (what == 1) v = d.log_cdf(y);
        else if (what == 2) v = d.log_ccdf(y);
        else v = ld::distrib_log_total_mass(d);
        out(r) = v;
      });
}

template <class D>
void transformed_mass_sum_kernel(D base, tm_view2 par, tm_view2 out) {
  Kokkos::parallel_for(
      "transformed_mass_sum", par.extent(0), KOKKOS_LAMBDA(const int r) {
        const double th[2] = {par(r, 0), par(r, 1)};
        const D d = base.at_unit(th, nullptr);
        const double y = par(r, 2);
        out(r, 0) = d.log_cdf(y);
        out(r, 1) = d.log_ccdf(y);
        out(r, 2) = ld::distrib_log_total_mass(d);
      });
}

template <class D>
void transformed_mass_quantile_kernel(D base, tm_view2 par, tm_view2 out) {
  Kokkos::parallel_for(
      "transformed_mass_quantile", par.extent(0), KOKKOS_LAMBDA(const int r) {
        const double th[2] = {par(r, 0), par(r, 1)};
        const D d = base.at_unit(th, nullptr);
        const double y = par(r, 2);
        const double lf = d.log_cdf(y);
        const double ls = d.log_ccdf(y);
        out(r, 0) = d.quantile(laplace::math::exp(lf));
        out(r, 1) = ld::distrib_quantile_from_log_upper(d, ls);
      });
}

void transformed_mass_draw_kernel(transformed_mass_test::tgauss d, Kokkos::View<double*> out) {
  Kokkos::parallel_for(
      "transformed_mass_draw", out.extent(0), KOKKOS_LAMBDA(const int i) {
        ld::counter_uniform_source src{12345u, std::uint64_t(i)};
        out(i) = ld::rng_by_inversion(d, src);
      });
}

namespace {

using transformed_mass_test::case_name;
using transformed_mass_test::read_rows;
using transformed_mass_test::row;

constexpr double value_bound = 20.0;  // units of 2^-52; measured 5.04
constexpr double sum_bound = 6e-15;  // measured 1.6e-15
constexpr double quantile_bound = 5.0;  // measured 1.54

template <class D>
void check_case_values(int case_id, int expected_rows, const D& base) {
  const auto all = read_rows(case_id);
  REQUIRE(int(all.size()) == expected_rows);
  std::vector<row> vals;
  for (const auto& r : all)
    if (r.a == 0 && r.b == 0) vals.push_back(r);
  const int nr = int(vals.size());
  REQUIRE(nr > 0);
  tm_view2 par("par", nr, 4);
  Kokkos::View<double*> out("out", nr);
  auto hp = Kokkos::create_mirror_view(par);
  for (int r = 0; r < nr; ++r) {
    hp(r, 0) = vals[r].p1;
    hp(r, 1) = vals[r].p2;
    hp(r, 2) = static_cast<double>(vals[r].what);
    hp(r, 3) = vals[r].y;
  }
  Kokkos::deep_copy(par, hp);
  transformed_mass_value_kernel(base, par, out);
  Kokkos::fence();
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  const char* what_lab[4] = {"logpdf", "log_cdf", "log_ccdf", "log_mass"};
  double worst[4] = {-1.0, -1.0, -1.0, -1.0};
  int worst_row[4] = {-1, -1, -1, -1};
  for (int r = 0; r < nr; ++r) {
    const auto& z = vals[r];
    REQUIRE(z.what >= 0);
    REQUIRE(z.what <= 3);
    const double x = ho(r);
    const double scale = 0x1p-52 * std::fmax(std::fabs(z.hi), 1.0);
    const double err = std::isfinite(x) ? std::fabs((x - z.hi) - z.lo) / scale : INFINITY;
    if (worst_row[z.what] < 0 || err > worst[z.what]) {
      worst[z.what] = err;
      worst_row[z.what] = r;
    }
    INFO(std::string(case_name(case_id)) << " " << std::string(what_lab[z.what]) << " p1 " << z.p1 << " p2 " << z.p2
                                         << " y " << z.y << " ref (" << z.hi << " + " << z.lo << ") val " << x
                                         << " err " << err);
    CHECK(err <= value_bound);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    std::printf("transformed mass values %-18s (%d value rows of %d), worst eps:\n", case_name(case_id), nr,
                expected_rows);
    for (int w = 0; w < 4; ++w) {
      if (worst_row[w] < 0) continue;
      const auto& z = vals[worst_row[w]];
      std::printf("  %-8s %.3g (p1=%.17g, p2=%.17g, y=%.17g)\n", what_lab[w], worst[w], z.p1, z.p2, z.y);
    }
  }
}

template <class D>
void check_case_sum(int case_id, const D& base) {
  const auto all = read_rows(case_id);
  std::vector<row> pts;
  for (const auto& r : all)
    if (r.what == 1 && r.a == 0 && r.b == 0) pts.push_back(r);
  const int nr = int(pts.size());
  REQUIRE(nr > 0);
  tm_view2 par("par", nr, 3);
  tm_view2 out("out", nr, 3);
  auto hp = Kokkos::create_mirror_view(par);
  for (int r = 0; r < nr; ++r) {
    hp(r, 0) = pts[r].p1;
    hp(r, 1) = pts[r].p2;
    hp(r, 2) = pts[r].y;
  }
  Kokkos::deep_copy(par, hp);
  transformed_mass_sum_kernel(base, par, out);
  Kokkos::fence();
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  double worst = -1.0;
  int worst_r = -1;
  for (int r = 0; r < nr; ++r) {
    const double lf = ho(r, 0), ls = ho(r, 1), lm = ho(r, 2);
    const double err =
        (std::isfinite(lf) && std::isfinite(ls) && std::isfinite(lm))
            ? std::fabs(std::exp(lf - lm) + std::exp(ls - lm) - 1.0)
            : INFINITY;
    if (worst_r < 0 || err > worst) {
      worst = err;
      worst_r = r;
    }
    INFO(std::string(case_name(case_id)) << " F+S=M p1 " << pts[r].p1 << " p2 " << pts[r].p2 << " y " << pts[r].y
                                         << " err " << err);
    CHECK(err <= sum_bound);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") && worst_r >= 0) {
    const auto& z = pts[worst_r];
    std::printf("transformed mass F+S=M %-18s: worst %.3g (p1=%.17g, p2=%.17g, y=%.17g)\n", case_name(case_id), worst,
                z.p1, z.p2, z.y);
  }
}

bool quantile_parent_selected(int case_id, double p1, double p2) {
  if (case_id == 2) return true;
  return (p1 == -1.0 && p2 == 1.0) || (p1 == 0.5 && p2 == 1.3) || (p1 == 5.0 && p2 == 1.0);
}

template <class D>
void check_case_quantile(int case_id, const D& base) {
  const auto all = read_rows(case_id);
  std::vector<row> pts;
  std::vector<std::pair<double, double>> parents;
  for (const auto& r : all) {
    if (r.what != 1 || r.a != 0 || r.b != 0) continue;
    if (!quantile_parent_selected(case_id, r.p1, r.p2)) continue;
    pts.push_back(r);
    bool seen = false;
    for (const auto& pr : parents)
      if (pr.first == r.p1 && pr.second == r.p2) seen = true;
    if (!seen) parents.emplace_back(r.p1, r.p2);
  }
  const int nr = int(pts.size());
  REQUIRE(nr > 0);
  tm_view2 par("par", nr, 3);
  tm_view2 out("out", nr, 2);
  auto hp = Kokkos::create_mirror_view(par);
  for (int r = 0; r < nr; ++r) {
    hp(r, 0) = pts[r].p1;
    hp(r, 1) = pts[r].p2;
    hp(r, 2) = pts[r].y;
  }
  Kokkos::deep_copy(par, hp);
  transformed_mass_quantile_kernel(base, par, out);
  Kokkos::fence();
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  double worst_q = -1.0, worst_qu = -1.0;
  int wr_q = -1, wr_qu = -1;
  for (int r = 0; r < nr; ++r) {
    const double y = pts[r].y;
    const double th[2] = {pts[r].p1, pts[r].p2};
    const D d = base.at_unit(th, nullptr);
    // the rounding of a probability P moves the quantile by eps P / f(y), that of log P by eps P |log P| / f(y)
    const double f = std::exp(d.logpdf(y)), at = std::fmax(std::fabs(y), 1.0), ls = d.log_ccdf(y);
    const double unit = 0x1p-52 * (at + std::exp(d.log_cdf(y)) / f);
    const double unit_u = 0x1p-52 * (at + std::exp(ls) * std::fmax(1.0, std::fabs(ls)) / f);
    const double eq = std::isfinite(ho(r, 0)) ? std::fabs(ho(r, 0) - y) / unit : INFINITY;
    const double equ = std::isfinite(ho(r, 1)) ? std::fabs(ho(r, 1) - y) / unit_u : INFINITY;
    if (wr_q < 0 || eq > worst_q) {
      worst_q = eq;
      wr_q = r;
    }
    if (wr_qu < 0 || equ > worst_qu) {
      worst_qu = equ;
      wr_qu = r;
    }
    INFO(std::string(case_name(case_id)) << " quantile p1 " << pts[r].p1 << " p2 " << pts[r].p2 << " y " << y << " q "
                                         << ho(r, 0) << " q_upper " << ho(r, 1));
    CHECK(eq <= quantile_bound);
    CHECK(equ <= quantile_bound);
  }

  for (const auto& [p1, p2] : parents) {
    const double th[2] = {p1, p2};
    const D d = base.at_unit(th, nullptr);
    const double M = std::exp(ld::distrib_log_total_mass(d));
    const double p_above = std::fmin(1.0, 1.01 * M);
    INFO(std::string(case_name(case_id)) << " quantile ends p1 " << p1 << " p2 " << p2 << " M " << M);
    if (p_above > M) CHECK(std::isnan(d.quantile(p_above)));
    if (M < 1.0) CHECK(std::isnan(d.quantile(1.0)));
    CHECK(d.quantile(0.0) == d.support_lower());
  }

  if (std::getenv("LAPLACE_PRINT_ERRORS") && wr_q >= 0 && wr_qu >= 0) {
    std::printf("transformed mass quantile %-18s: lower %.3g (y=%.6g), upper %.3g (y=%.6g)\n", case_name(case_id),
                worst_q, pts[wr_q].y, worst_qu, pts[wr_qu].y);
  }
}

}  // namespace

TEST_CASE("transformed mass: values against reference") {
  check_case_values(0, 256 * 5, transformed_mass_test::make_case0_base());
  check_case_values(1, 256 * 5, transformed_mass_test::make_case1_base());
  check_case_values(2, 1024, transformed_mass_test::make_case2_base());
}

TEST_CASE("transformed mass: F + S equals M at every reference y") {
  check_case_sum(0, transformed_mass_test::make_case0_base());
  check_case_sum(1, transformed_mass_test::make_case1_base());
  check_case_sum(2, transformed_mass_test::make_case2_base());
}

TEST_CASE("transformed mass: quantile and boundary values") {
  check_case_quantile(0, transformed_mass_test::make_case0_base());
  check_case_quantile(1, transformed_mass_test::make_case1_base());
  check_case_quantile(2, transformed_mass_test::make_case2_base());
}

TEST_CASE("transformed mass: structure of Gaussian(-10, 1) through log") {
  const auto d = ld::transformed(ld::gaussian1_distrib{-10.0, 1.0}, lb::scalar_bijector{lb::scalar_bijector_map::log});
  CHECK(d.loses_mass());
  CHECK(!d.decreasing);
  CHECK(d.support_lower() == -ld::distrib_infinity);
  CHECK(d.support_upper() == ld::distrib_infinity);
  CHECK(std::isfinite(d.center()));
  CHECK(std::isfinite(d.scale()));
  CHECK(std::isfinite(d.logpdf(0.0)));
}

TEST_CASE("transformed mass: cumulative functions outside the support") {
  const auto d = ld::transformed(ld::gaussian1_distrib{0.5, 1.3}, lb::scalar_bijector{lb::scalar_bijector_map::sqrt});
  const double lm = ld::distrib_log_total_mass(d);
  CHECK(d.support_lower() == 0.0);
  CHECK(d.support_upper() == ld::distrib_infinity);
  CHECK(d.log_cdf(-1.0) == -ld::distrib_infinity);
  CHECK(d.log_ccdf(-1.0) == lm);
  CHECK(d.log_cdf(ld::distrib_infinity) == lm);
  CHECK(d.log_ccdf(ld::distrib_infinity) == -ld::distrib_infinity);
}

TEST_CASE("transformed mass: atoms lost and kept") {
  constexpr double bound = 1e-14;
  double worst = 0.0;
  auto check_close = [&](double a, double b) {
    const double e = std::fabs(a - b);
    worst = std::fmax(worst, e);
    CHECK(e <= bound);
  };

  using zan2 = ld::atom_mixture_distrib<ld::gaussian1_distrib, ld::adjusted, ld::adjusted>;
  const zan2 p1{.parent = ld::gaussian1_distrib{0.4, 0.9}, .atom_alr = {-1.0, -0.5}, .point = {-2.0, 1.5}};
  const auto d1 = ld::transformed(p1, lb::scalar_bijector{lb::scalar_bijector_map::log});
  CHECK(std::isnan(ld::distrib_atom_point(d1, 0)));
  CHECK(ld::distrib_atom_log_mass(d1, 0) == -ld::distrib_infinity);
  check_close(ld::distrib_atom_point(d1, 1), std::log(1.5));
  check_close(ld::distrib_atom_log_mass(d1, 1), ld::distrib_atom_log_mass(p1, 1));
  const double e1 = std::exp(-1.0), e2 = std::exp(-0.5), s = e1 + e2 + 1.0;
  const double pi2 = e2 / s, pi0 = 1.0 / s;
  const double kept_ref = pi2 + pi0 * laplace::math::Phi(0.4 / 0.9);
  check_close(std::exp(ld::distrib_log_total_mass(d1)), kept_ref);
  // a step of 1e-15, since exp of the double next to log(1.5) still rounds to the atom
  const double y_atom = std::log(1.5);
  check_close(d1.cdf(y_atom) - d1.cdf(y_atom - 1e-15), pi2);

  using zag = ld::atom_mixture_distrib<ld::gamma2_distrib, ld::adjusted>;
  const zag p2{.parent = ld::gamma2_distrib{2.0, 0.5}, .atom_alr = {-1.0}, .point = {0.0}};
  const double q1 = std::exp(-1.0) / (std::exp(-1.0) + 1.0), q0 = 1.0 / (std::exp(-1.0) + 1.0);
  const auto d2 = ld::transformed(p2, lb::scalar_bijector{lb::scalar_bijector_map::log});
  CHECK(std::isnan(ld::distrib_atom_point(d2, 0)));
  CHECK(ld::distrib_atom_log_mass(d2, 0) == -ld::distrib_infinity);
  check_close(std::exp(ld::distrib_log_total_mass(d2)), 1.0 - q1);
  check_close(d2.log_cdf(0.3), std::log(q0 * p2.parent.cdf(std::exp(0.3))));

  const auto d3 = ld::transformed(p2, lb::scalar_bijector{lb::scalar_bijector_map::inverse});
  CHECK(d3.decreasing);
  check_close(d3.log_ccdf(0.7), std::log(q0 * p2.parent.cdf(1.0 / 0.7)));

  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    std::printf("transformed mass atoms: worst abs error %.3g\n", worst);
}

TEST_CASE("transformed mass: refusals when support and domain have no common interval") {
  CHECK_THROWS_AS(ld::transformed(ld::gamma1_distrib{2.0, 0.5}, lb::scalar_bijector::upper_bounded(-1.0)),
                  std::invalid_argument);
  CHECK_NOTHROW(ld::transformed(ld::gaussian1_distrib{0.5, 1.3}, lb::scalar_bijector{lb::scalar_bijector_map::log}));
}

TEST_CASE("transformed mass: inversion draws produce NaN with share 1 - M") {
  constexpr int n = 20000;
  const auto d = ld::transformed(ld::gaussian1_distrib{0.5, 1.3}, lb::scalar_bijector{lb::scalar_bijector_map::log});
  Kokkos::View<double*> out("draws", n);
  transformed_mass_draw_kernel(d, out);
  Kokkos::fence();
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  int n_nan = 0;
  for (int i = 0; i < n; ++i)
    if (std::isnan(h(i))) ++n_nan;
  const double share = double(n_nan) / double(n);
  const double p_lost = 1.0 - std::exp(ld::distrib_log_total_mass(d));
  const double se = std::sqrt(p_lost * (1.0 - p_lost) / double(n));
  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    std::printf("transformed mass draws: nan share %.6g, 1 - M = %.6g, diff %.3g (4 se = %.3g)\n", share, p_lost,
                std::fabs(share - p_lost), 4.0 * se);
  CHECK(std::fabs(share - p_lost) <= 4.0 * se);
}

TEST_CASE("transformed mass: laws that lose no mass") {
  const auto d_exp =
      ld::transformed(ld::gaussian1_distrib{0.5, 1.3}, lb::scalar_bijector{lb::scalar_bijector_map::exp});
  CHECK(!d_exp.loses_mass());
  CHECK(ld::distrib_log_total_mass(d_exp) == 0.0);
  for (double y : {0.2, 1.5, 5.0}) {
    CHECK(d_exp.score_log_tail(y, false) == d_exp.log_cdf(y));
    CHECK(d_exp.score_log_tail(y, true) == d_exp.log_ccdf(y));
  }

  const auto d_gam = ld::transformed(ld::gamma1_distrib{2.0, 0.5}, lb::scalar_bijector{lb::scalar_bijector_map::log});
  CHECK(!d_gam.loses_mass());
  CHECK(ld::distrib_log_total_mass(d_gam) == 0.0);
  for (double y : {-1.0, 0.5, 2.0}) {
    CHECK(d_gam.score_log_tail(y, false) == d_gam.log_cdf(y));
    CHECK(d_gam.score_log_tail(y, true) == d_gam.log_ccdf(y));
  }

  const auto d_pow = ld::transformed(ld::exponential_distrib{1.5}, lb::scalar_bijector::power(0.5));
  CHECK(!d_pow.loses_mass());
  CHECK(ld::distrib_log_total_mass(d_pow) == 0.0);
  for (double y : {0.3, 1.0, 2.5}) {
    CHECK(d_pow.score_log_tail(y, false) == d_pow.log_cdf(y));
    CHECK(d_pow.score_log_tail(y, true) == d_pow.log_ccdf(y));
  }
}
