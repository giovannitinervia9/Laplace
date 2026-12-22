// Compositions, edge cases, row validation, and starting values for censored_distrib and
// unit_truncated_distrib.
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/transformed.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <doctest/doctest.h>

namespace ld = laplace::distrib;
namespace lb = laplace::bijector;

using zero_gamma = ld::atom_mixture_distrib<ld::gamma1_distrib, ld::adjusted>;

namespace {

template <class D, class View>
LAPLACE_HD void store_orders_0_to_4(const D& d, double y, const View& dst, int i) {
  dst(i, 0) = d.logpdf(y);
  const auto d1 = d.logpdf_d1(y);
  const auto d2 = d.logpdf_d2(y);
  const auto d3 = d.logpdf_d3(y);
  const auto d4 = d.logpdf_d4(y);
  int pos = 1;
  for (int k = 0; k < d1.size; ++k) dst(i, pos++) = d1[k];
  for (int k = 0; k < d2.size; ++k) dst(i, pos++) = d2[k];
  for (int k = 0; k < d3.size; ++k) dst(i, pos++) = d3[k];
  for (int k = 0; k < d4.size; ++k) dst(i, pos++) = d4[k];
}

}  // namespace

// Named function with external linkage so Kokkos kernels compile under nvcc.
void eval_fixed_vs_unit_window(double mu, double sigma, double a, double b, const double (&lo)[4],
                               const double (&hi)[4], double (&out_fixed)[4][15], double (&out_unit)[4][15]) {
  const auto proto_fixed = ld::censored(ld::truncated(ld::gaussian1_distrib{mu, sigma}, a, b));
  const auto proto_unit = ld::censored(ld::unit_truncated(ld::gaussian1_distrib{mu, sigma}));

  Kokkos::View<double[4][2], Kokkos::LayoutRight> iv("iv");
  auto h_iv = Kokkos::create_mirror_view(iv);
  for (int i = 0; i < 4; ++i) {
    h_iv(i, 0) = lo[i];
    h_iv(i, 1) = hi[i];
  }
  Kokkos::deep_copy(iv, h_iv);

  Kokkos::View<double[4][15], Kokkos::LayoutRight> rf("rf"), ru("ru");
  Kokkos::parallel_for(
      "censored_fixed_vs_unit", 4, KOKKOS_LAMBDA(const int i) {
        const double th[2] = {mu, sigma};
        const double f_fixed[1] = {iv(i, 1)};
        const double f_unit[3] = {a, b, iv(i, 1)};
        const auto df = ld::distrib_at_unit(proto_fixed, th, f_fixed);
        const auto du = ld::distrib_at_unit(proto_unit, th, f_unit);
        const double y = iv(i, 0);
        store_orders_0_to_4(df, y, rf, i);
        store_orders_0_to_4(du, y, ru, i);
      });
  auto h_rf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rf);
  auto h_ru = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ru);
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 15; ++j) {
      out_fixed[i][j] = h_rf(i, j);
      out_unit[i][j] = h_ru(i, j);
    }
}

void eval_transformed_vs_gaussian(double mu, double sigma, double a, double b, double (&out_tr)[6],
                                  double (&out_g)[6]) {
  lb::scalar_bijector exp_map{lb::scalar_bijector_map::log};
  exp_map.inverted = true;
  const auto proto_tr = ld::censored(ld::transformed(ld::gaussian1_distrib{mu, sigma}, exp_map));
  const auto proto_g = ld::censored(ld::gaussian1_distrib{mu, sigma});

  Kokkos::View<double[6], Kokkos::LayoutRight> r_tr("r_tr"), r_g("r_g");
  Kokkos::parallel_for(
      "censored_transformed", 1, KOKKOS_LAMBDA(const int) {
        const double th[2] = {mu, sigma};
        const double ft[1] = {b};
        const double fg[1] = {Kokkos::log(b)};
        const auto dt = ld::distrib_at_unit(proto_tr, th, ft);
        const auto dg = ld::distrib_at_unit(proto_g, th, fg);
        const double la = Kokkos::log(a);
        r_tr(0) = dt.logpdf(a);
        const auto t1 = dt.logpdf_d1(a);
        const auto t2 = dt.logpdf_d2(a);
        r_tr(1) = t1[0];
        r_tr(2) = t1[1];
        r_tr(3) = t2[0];
        r_tr(4) = t2[1];
        r_tr(5) = t2[2];

        r_g(0) = dg.logpdf(la);
        const auto g1 = dg.logpdf_d1(la);
        const auto g2 = dg.logpdf_d2(la);
        r_g(1) = g1[0];
        r_g(2) = g1[1];
        r_g(3) = g2[0];
        r_g(4) = g2[1];
        r_g(5) = g2[2];
      });
  auto h_tr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r_tr);
  auto h_g = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), r_g);
  for (int j = 0; j < 6; ++j) {
    out_tr[j] = h_tr(j);
    out_g[j] = h_g(j);
  }
}

namespace {

double expit(double x) { return 1.0 / (1.0 + std::exp(-x)); }

double gauss_interval_prob(double mu, double sigma, double a, double b) {
  const double s2 = std::sqrt(2.0);
  const double za = (a - mu) / sigma;
  const double zb = (b - mu) / sigma;
  return 0.5 * (std::erfc(za / s2) - std::erfc(zb / s2));
}

template <class F>
void expect_row_refusal(F&& fn, int expected_row) {
  bool threw = false;
  std::string msg;
  try {
    fn();
  } catch (const std::invalid_argument& e) {
    threw = true;
    msg = e.what();
  }
  CHECK(threw);
  if (expected_row >= 0) {
    INFO("message = " << msg);
    CHECK(msg.find("row " + std::to_string(expected_row)) != std::string::npos);
  }
}

}  // namespace

TEST_CASE("censored compositions: censored<truncated<gaussian1>> equals censored<unit_truncated<gaussian1>>") {
  const double mu = 0.5, sigma = 1.4, a = -0.8, b = 2.6;
  const double lo[4] = {0.9, -ld::distrib_infinity, 1.1, 0.2};
  const double hi[4] = {0.9, 1.3, ld::distrib_infinity, 1.8};
  double rf[4][15], ru[4][15];
  eval_fixed_vs_unit_window(mu, sigma, a, b, lo, hi, rf, ru);
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 15; ++j) {
      INFO("row = " << i << ", entry = " << j);
      CHECK(rf[i][j] == ru[i][j]);
    }
}

TEST_CASE("censored compositions: censored<atom_mixture<gamma1, adjusted>> with atom at 0") {
  const double mu = 2.3, phi = 0.7, alr = -0.6, c = 1.4;
  const double w = expit(alr);
  const ld::gamma1_distrib g{mu, phi};
  const zero_gamma zg{.parent = g, .atom_alr = {alr}, .point = {0.0}};

  const auto czg_left = ld::censored_distrib<zero_gamma>{.parent = zg, .upper = c};
  const double ref_0_c = std::log(w + (1.0 - w) * g.cdf(c));
  CHECK(std::fabs(czg_left.logpdf(0.0) - ref_0_c) <= 1e-14 * std::fmax(1.0, std::fabs(ref_0_c)));

  const auto czg_right = ld::censored_distrib<zero_gamma>{.parent = zg, .upper = ld::distrib_infinity};
  const double ref_c_inf = std::log((1.0 - w) * g.ccdf(c));
  CHECK(std::fabs(czg_right.logpdf(c) - ref_c_inf) <= 1e-14 * std::fmax(1.0, std::fabs(ref_c_inf)));

  const auto proto = ld::censored(ld::unit_truncated(zg));
  const double th[3] = {mu, phi, alr};
  const double f_exact_c[3] = {0.0, ld::distrib_infinity, c};
  const auto d_c = ld::distrib_at_unit(proto, th, f_exact_c);
  const double ref_exact_c = g.logpdf(c) - g.log_ccdf(0.0);
  CHECK(std::fabs(d_c.logpdf(c) - ref_exact_c) <= 1e-14 * std::fmax(1.0, std::fabs(ref_exact_c)));

  const double f_exact_0[3] = {0.0, ld::distrib_infinity, 0.0};
  const auto d_0 = ld::distrib_at_unit(proto, th, f_exact_0);
  CHECK(d_0.logpdf(0.0) == -ld::distrib_infinity);
}

TEST_CASE("censored compositions: censored<transformed<gaussian1>> under exp equals censored<gaussian1> on log bounds") {
  const double mu = 0.4, sigma = 1.1, a = 0.7, b = 3.5;
  double r_tr[6], r_g[6];
  eval_transformed_vs_gaussian(mu, sigma, a, b, r_tr, r_g);
  for (int j = 0; j < 6; ++j) {
    INFO("entry = " << j);
    CHECK(std::fabs(r_tr[j] - r_g[j]) <= 1e-13 * std::fmax(1.0, std::fabs(r_g[j])));
  }
}

TEST_CASE("censored compositions: finite_mixture<censored<gaussian1>, 2> and expected_info NaN") {
  using cg = ld::censored_distrib<ld::gaussian1_distrib>;
  using fm = ld::finite_mixture_distrib<cg, 2>;
  const double mu0 = -0.5, s0 = 1.2, mu1 = 1.8, s1 = 0.9, u = 0.35;
  const double a = 0.2, b = 1.6;
  const fm mix{.component = {cg{.parent = {mu0, s0}, .upper = b}, cg{.parent = {mu1, s1}, .upper = b}},
               .mix_alr = {u}};
  const double pi0 = expit(u), pi1 = 1.0 - pi0;
  const double ref = std::log(pi0 * gauss_interval_prob(mu0, s0, a, b) + pi1 * gauss_interval_prob(mu1, s1, a, b));
  CHECK(std::fabs(mix.logpdf(a) - ref) <= 1e-13 * std::fmax(1.0, std::fabs(ref)));

  const auto fm_info0 = ld::distrib_expected_info<0>(mix);
  for (int i = 0; i < fm_info0.size; ++i) CHECK(std::isnan(fm_info0[i]));

  const cg d{.parent = {mu0, s0}, .upper = b};
  const auto cg_info0 = ld::distrib_expected_info<0>(d);
  for (int i = 0; i < cg_info0.size; ++i) CHECK(std::isnan(cg_info0[i]));
  const auto cg_info1 = ld::distrib_expected_info<1>(d);
  for (int p = 0; p < cg_info1.n_pairs; ++p)
    for (int i = 0; i < cg_info1.pair[p].size; ++i) CHECK(std::isnan(cg_info1.pair[p][i]));
}

TEST_CASE("censored compositions: values that are not a likelihood") {
  // lower > upper -> NaN value and NaN derivatives
  const auto bad = ld::censored_distrib<ld::gaussian1_distrib>{.parent = {0.0, 1.0}, .upper = 1.0};
  CHECK(std::isnan(bad.logpdf(2.0)));
  const auto d1 = bad.logpdf_d1(2.0);
  const auto d2 = bad.logpdf_d2(2.0);
  const auto d6 = bad.logpdf_d6(2.0);
  for (int i = 0; i < d1.size; ++i) CHECK(std::isnan(d1[i]));
  for (int i = 0; i < d2.size; ++i) CHECK(std::isnan(d2[i]));
  for (int i = 0; i < d6.size; ++i) CHECK(std::isnan(d6[i]));

  // interval without mass: gamma1 on [-2, -1] -> -inf
  const auto no_mass = ld::censored_distrib<ld::gamma1_distrib>{.parent = {2.0, 0.5}, .upper = -1.0};
  CHECK(no_mass.logpdf(-2.0) == -ld::distrib_infinity);

  // unit_truncated<gamma1> with a window without mass (entry -3, exit -1) at y = -2 -> NaN
  const auto ut_proto = ld::unit_truncated(ld::gamma1_distrib{2.0, 0.5});
  const double th_g[2] = {2.0, 0.5};
  const double f_empty[2] = {-3.0, -1.0};
  const auto ut_empty = ld::distrib_at_unit(ut_proto, th_g, f_empty);
  CHECK(std::isnan(ut_empty.logpdf(-2.0)));

  // interval holding the whole window -> exact 0 with zero derivatives
  const auto cw_proto = ld::censored(ld::unit_truncated(ld::gaussian1_distrib{0.3, 1.5}));
  const double th_n[2] = {0.3, 1.5};
  const double f_cover[3] = {0.0, 3.0, 5.0};
  const auto cw_cover = ld::distrib_at_unit(cw_proto, th_n, f_cover);
  CHECK(cw_cover.logpdf(-1.0) == 0.0);
  const auto c1 = cw_cover.logpdf_d1(-1.0);
  const auto c2 = cw_cover.logpdf_d2(-1.0);
  const auto c6 = cw_cover.logpdf_d6(-1.0);
  for (int i = 0; i < c1.size; ++i) CHECK(c1[i] == 0.0);
  for (int i = 0; i < c2.size; ++i) CHECK(c2[i] == 0.0);
  for (int i = 0; i < c6.size; ++i) CHECK(c6[i] == 0.0);
}

TEST_CASE("censored compositions: check_observation_rows") {
  const double inf = ld::distrib_infinity;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto cg = ld::censored(ld::gaussian1_distrib{0.0, 1.0});
  const auto cug = ld::censored(ld::unit_truncated(ld::gaussian1_distrib{0.0, 1.0}));
  const auto cup = ld::censored(ld::unit_truncated(ld::poisson_distrib{4.0}));

  // Valid sample passes
  CHECK_NOTHROW(ld::check_observation_rows(cug, {0.5, -inf, 1.0, 0.2},
                                           {-inf, inf, 0.5, -1.0, 4.0, 1.5, 0.0, inf, inf, 0.0, 3.0, 2.0}));

  // Empty y and wrong data length throw
  CHECK_THROWS_AS(ld::check_observation_rows(cg, {}, {}), std::invalid_argument);
  CHECK_THROWS_AS(ld::check_observation_rows(cg, {1.0, 2.0}, {1.0}), std::invalid_argument);

  // 1. NaN in y or in a field
  expect_row_refusal([&] { ld::check_observation_rows(cg, {1.0, nan}, {2.0, 3.0}); }, 1);
  expect_row_refusal([&] { ld::check_observation_rows(cg, {1.0, 2.0}, {2.0, nan}); }, 1);

  // 2. (censored) lower > upper; lower == upper infinite
  expect_row_refusal([&] { ld::check_observation_rows(cg, {1.0, 3.0}, {2.0, 2.5}); }, 1);
  expect_row_refusal([&] { ld::check_observation_rows(cg, {1.0, 2.0, inf}, {2.0, 3.0, inf}); }, 2);

  // 3. (unit window) entry >= exit
  expect_row_refusal([&] { ld::check_observation_rows(cug, {1.0, 2.0}, {0.0, 5.0, 2.0, 3.0, 3.0, 4.0}); }, 1);

  // 4. No common point (continuous and discrete)
  expect_row_refusal([&] { ld::check_observation_rows(cug, {1.0, 4.0}, {0.0, 3.0, 2.0, 0.0, 3.0, 5.0}); }, 1);
  expect_row_refusal([&] { ld::check_observation_rows(cug, {1.0, 0.0}, {0.0, 3.0, 2.0, 0.0, 3.0, 0.0}); }, 1);
  expect_row_refusal([&] { ld::check_observation_rows(cup, {3.0, 1.0}, {1.0, 5.0, 4.0, 2.0, 5.0, 2.0}); }, 1);

  // 5. unit_truncated over atom_mixture where a cell is inside the window of no row
  const zero_gamma zg{.parent = ld::gamma1_distrib{2.0, 0.5}, .atom_alr = {0.0}, .point = {0.0}};
  const auto ut_zg = ld::unit_truncated(zg);
  CHECK_THROWS_AS(ld::check_observation_rows(ut_zg, {1.0, 2.0}, {0.0, inf, 0.0, 5.0}), std::invalid_argument);
}

TEST_CASE("censored compositions: start_value") {
  const double inf = ld::distrib_infinity;

  // gaussian1 with exact, left, right, interval, and uninformative rows
  const std::vector<double> y = {1.0, -inf, 4.0, 2.0, -inf, 3.5};
  const std::vector<double> data = {1.0, 2.5, inf, 5.0, inf, 3.5};
  const std::vector<double> expected = {1.0, 2.5, 4.0, 3.5, 3.5};
  const auto cg = ld::distrib_start_value(ld::censored(ld::gaussian1_distrib{0.0, 1.0}), y, data);
  const auto g_ref = ld::distrib_start_value(ld::gaussian1_distrib{0.0, 1.0}, expected);
  CHECK(cg.parent.mu == g_ref.mu);
  CHECK(cg.parent.sigma == g_ref.sigma);

  // censored<binomial> keeps sizes aligned when an uninformative row is left out
  // row 0: exact y=3, n=10; row 1: uninformative [0, 20], n=20 (dropped); row 2: interval [2, 5], n=8 -> floor(3.5)=3
  const std::vector<double> yb = {3.0, 0.0, 2.0};
  const std::vector<double> datab = {10.0, 3.0, 20.0, 20.0, 8.0, 5.0};
  const auto cb = ld::distrib_start_value(ld::censored(ld::binomial_distrib{0.5, 1.0}), yb, datab);
  const auto b_ref = ld::distrib_start_value(ld::binomial_distrib{0.5, 1.0}, {3.0, 3.0}, {10.0, 8.0});
  CHECK(cb.parent.mu == b_ref.mu);

  // censored<unit_truncated<gamma1>> works
  const std::vector<double> yg = {1.2, -inf, 3.0, 1.5};
  const std::vector<double> datag = {0.5, inf, 1.2, 0.2, 4.0, 2.0, 0.5, 6.0, inf, 0.0, inf, 2.5};
  const auto cug = ld::distrib_start_value(ld::censored(ld::unit_truncated(ld::gamma1_distrib{1.0, 1.0})), yg, datag);
  CHECK(std::isfinite(cug.parent.parent.mu));
  CHECK(cug.parent.parent.mu > 0.0);
  CHECK(std::isfinite(cug.parent.parent.phi));
  CHECK(cug.parent.parent.phi > 0.0);
}
