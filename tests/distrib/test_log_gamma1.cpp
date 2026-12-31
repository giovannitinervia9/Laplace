// log_gamma1_distrib (include/laplace/distrib/log_gamma1.hpp): descriptors and kinks,
// mpmath reference values (tools/reference/distrib_log_gamma1.py), identity with gamma1,
// expected information and its derivatives, moments and starting value, far tails and
// the switch between the ratio and limit forms, and a kernel launch of the highest orders.
#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/log_gamma1.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "check_common.hpp"

using namespace laplace_distrib_check;  // the shared checks, ld included

namespace {

// Upper bounds in ulp per category and derivative order K (0..6), with the measured maxima beside them:
//   0: logpdf, 1: log_cdf ratio, 2: log_cdf limit,
//   3: log_ccdf ratio, 4: log_ccdf limit, 5: quantile, 6: moments
constexpr double bound[7][7] = {
    {60, 60, 60, 60, 80, 60, 170},             // 23, 22, 22, 22, 32, 20, 68
    {500, 260, 160, 270, 700, 1100, 1600},     // 204, 103, 61, 107, 285, 435, 633
    {45, 8, 8, 8, 12, 12, 12},                 // 18, 2.8, 2.9, 2.8, 4.4, 3.9, 3.8
    {800, 190, 130, 170, 470, 1600, 2800},     // 321, 73, 49, 68, 187, 623, 1110
    {540, 420, 470, 530, 580, 630, 450},       // 216, 166, 188, 210, 231, 250, 176
    {12, 0, 0, 0, 0, 0, 0},                    // 4.7
    {4, 0, 0, 0, 0, 0, 0},                     // 1.1
};

constexpr const char* category_name[7] = {
    "logpdf", "log_cdf ratio", "log_cdf limit", "log_ccdf ratio", "log_ccdf limit", "quantile", "moments"};

struct ref_row {
  int kind, J, K, q;
  double phi, m, b, hi, lo;
};

std::vector<ref_row> read_ref_rows() {
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_log_gamma1.csv", "r");
  REQUIRE(f != nullptr);
  char line[256];
  std::fgets(line, sizeof line, f);
  std::vector<ref_row> rows;
  while (std::fgets(line, sizeof line, f)) {
    ref_row r;
    char phis[64], ms[64], bs[64], his[64], los[64];
    if (std::sscanf(line, "%d,%63[^,],%63[^,],%63[^,],%d,%d,%d,%63[^,],%63s",
                    &r.kind, phis, ms, bs, &r.J, &r.K, &r.q, his, los) != 9)
      continue;
    r.phi = std::strtod(phis, nullptr);
    r.m = std::strtod(ms, nullptr);
    r.b = std::strtod(bs, nullptr);
    r.hi = std::strtod(his, nullptr);
    r.lo = std::strtod(los, nullptr);
    rows.push_back(r);
  }
  std::fclose(f);
  return rows;
}

}  // namespace

TEST_CASE("log_gamma1: descriptors and kinks") {
  CHECK(ld::log_gamma1_distrib::kind == ld::distrib_kind::continuous);
  CHECK(ld::log_gamma1_distrib::n_params == 2);
  CHECK(ld::log_gamma1_distrib::y_regularity == ld::infinitely_smooth);
  CHECK(ld::log_gamma1_distrib::params[0].lower == -ld::distrib_infinity);
  CHECK(ld::log_gamma1_distrib::params[0].upper == ld::distrib_infinity);
  CHECK(ld::log_gamma1_distrib::params[0].circular == false);
  CHECK(ld::log_gamma1_distrib::params[0].regularity == ld::infinitely_smooth);
  CHECK(ld::log_gamma1_distrib::params[0].cdf_regularity == ld::infinitely_smooth);
  CHECK(ld::log_gamma1_distrib::params[1].lower == 0.0);
  CHECK(ld::log_gamma1_distrib::params[1].upper == ld::distrib_infinity);
  CHECK(ld::log_gamma1_distrib::params[1].regularity == ld::infinitely_smooth);
  CHECK(ld::log_gamma1_distrib::params[1].cdf_regularity == ld::infinitely_smooth);
  const ld::log_gamma1_distrib d{0.4, 1.3};
  CHECK(d.param_kinks(0, 1.25).count == 0);
  CHECK(d.param_kinks(1, 1.25).count == 0);
  CHECK(d.y_kinks().count == 0);
  CHECK(d.support_lower() == -ld::distrib_infinity);
  CHECK(d.support_upper() == ld::distrib_infinity);
  CHECK(d.center() == 0.4);
  CHECK(d.scale() == doctest::Approx(std::sqrt(laplace::math::trigamma(1.0 / 1.3))).epsilon(1e-15));
}

TEST_CASE("log_gamma1: against mpmath") {
  const auto rows = read_ref_rows();
  CHECK(rows.size() == 14686);

  using group_key = std::tuple<int, double, double, double, int, int>;
  std::map<group_key, double> group_max;
  for (const auto& r : rows) {
    if (r.kind > 2) continue;
    // log F and log(1 - F) are read in log(phi), as the penalties read them, and an order is measured against the largest
    // derivative of the orders 1 to its own: in the lower tail d log F / dm tends to -1/phi and the next ones to 0
    const bool tail = r.kind > 0 && r.K > 0;
    for (int K = r.K; K <= (tail ? 6 : r.K); ++K) {
      double& mx = group_max[{r.kind, r.phi, r.m, r.b, r.J, K}];
      mx = std::fmax(mx, std::fabs(r.hi) * (tail ? std::pow(r.phi, r.q) : 1.0));
    }
  }

  struct cell_worst {
    double ulp = 0.0;
    double phi = 0.0, b = 0.0;
    int J = 0, q = 0;
    int count = 0;
  };
  cell_worst worst[7][7];

  for (const auto& r : rows) {
    const ld::log_gamma1_distrib d{r.m, r.phi};
    double val = 0.0;
    int cat = 0;
    if (r.kind == 0) {
      val = yderiv(d, r.b, r.J, r.K)[r.q];
      cat = 0;
    } else if (r.kind == 1) {
      val = cderiv(d, r.b, r.K, false)[r.q];
      cat = (r.b - r.m <= -18.7149) ? 2 : 1;
    } else if (r.kind == 2) {
      val = cderiv(d, r.b, r.K, true)[r.q];
      cat = (r.b - r.m <= -18.7149) ? 4 : 3;
    } else if (r.kind == 3) {
      val = d.quantile(r.b);
      cat = 5;
    } else {
      const auto mv = d.mean_and_variance();
      val = r.q == 0 ? mv.mean : mv.variance;
      cat = 6;
    }

    double ulp = 0.0;
    if (r.kind <= 2) {
      const double scale = group_max[{r.kind, r.phi, r.m, r.b, r.J, r.K}];
      if (scale == 0.0) {
        ulp = std::fabs(val) <= 1e-300 ? 0.0 : std::numeric_limits<double>::infinity();
      } else {
        const double err = std::fabs((val - r.hi) - r.lo) * (r.kind > 0 ? std::pow(r.phi, r.q) : 1.0);
        ulp = err / std::ldexp(1.0, std::ilogb(scale) - 52);
      }
    } else {
      const double scale = std::fmax(1.0, std::fabs(r.hi));
      const double err = std::fabs((val - r.hi) - r.lo);
      ulp = err / std::ldexp(1.0, std::ilogb(scale) - 52);
    }

    auto& cell = worst[cat][r.K];
    ++cell.count;
    if (!(ulp <= cell.ulp)) {
      cell.ulp = ulp;
      cell.phi = r.phi;
      cell.b = r.b;
      cell.J = r.J;
      cell.q = r.q;
    }
  }

  const bool print = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  for (int cat = 0; cat < 7; ++cat) {
    for (int K = 0; K <= 6; ++K) {
      const auto& cell = worst[cat][K];
      if (cell.count == 0) continue;
      if (print) {
        std::printf("log_gamma1 %-15s K=%d: max %.3g ulp (phi=%g b=%g J=%d q=%d, n=%d)\n",
                    category_name[cat], K, cell.ulp, cell.phi, cell.b, cell.J, cell.q, cell.count);
      }
      INFO(std::string(category_name[cat]) << " K=" << K << " phi=" << cell.phi << " b=" << cell.b
                                           << " J=" << cell.J << " q=" << cell.q);
      CHECK(cell.ulp <= bound[cat][K]);
    }
  }
}

TEST_CASE("log_gamma1: the same law as gamma1") {
  for (double phi : {0.05, 0.5, 3.0}) {
    for (double m : {0.0, 0.7}) {
      const ld::log_gamma1_distrib lg{m, phi};
      const ld::gamma1_distrib g{std::exp(m), phi};
      for (double b : {-2.0, -0.3, 0.0, 0.8}) {
        const double u = std::exp(b);
        INFO("phi=" << phi << " m=" << m << " b=" << b);
        const double lp = lg.logpdf(b), gp = g.logpdf(u) + b;
        CHECK(std::fabs(lp - gp) <= 1e-13 * std::fmax(1.0, std::fabs(gp)));
        const double lc = lg.log_cdf(b), gc = g.log_cdf(u);
        CHECK(std::fabs(lc - gc) <= 1e-13 * std::fmax(1.0, std::fabs(gc)));
        const double lq = lg.log_ccdf(b), gq = g.log_ccdf(u);
        CHECK(std::fabs(lq - gq) <= 1e-13 * std::fmax(1.0, std::fabs(gq)));
      }
    }
  }
}

// a coupling of effects reads the law through its normal score z = Phi^-1(F(b)), which no change of variable moves
TEST_CASE("log_gamma1: normal score") {
  for (double phi : {0.05, 0.5, 3.0})
    for (double b : {-2.0, -0.3, 0.0, 0.8}) {
      const ld::log_gamma1_distrib lg{0.0, phi};
      const ld::gamma1_distrib g{1.0, phi};
      const double u = std::exp(b), z = ld::distrib_normal_score(lg, b);
      INFO("phi=" << phi << " b=" << b);
      CHECK(z == doctest::Approx(ld::distrib_normal_score(g, u)).epsilon(1e-12));
      CHECK(ld::distrib_normal_score_d1(lg, b, z)[1] == doctest::Approx(ld::distrib_normal_score_d1(g, u, z)[1]).epsilon(1e-11));
      CHECK(ld::distrib_normal_score_d2(lg, b, z, ld::distrib_normal_score_d1(lg, b, z))[2] ==
            doctest::Approx(ld::distrib_normal_score_d2(g, u, z, ld::distrib_normal_score_d1(g, u, z))[2]).epsilon(1e-10));
    }
  // where exp(b) underflows: the derivatives in phi against differences
  const double h = 1e-4;
  for (double b : {-30.0, -1000.0}) {
    const auto at = [&](double phi) { return ld::log_gamma1_distrib{0.0, phi}; };
    const auto score = [&](double phi) { return ld::distrib_normal_score(at(phi), b); };
    const double phi = 2.0, z = score(phi);
    const auto d1 = ld::distrib_normal_score_d1(at(phi), b, z);
    INFO("b=" << b);
    CHECK(std::isfinite(z));
    CHECK(d1[1] == doctest::Approx((score(phi + h) - score(phi - h)) / (2.0 * h)).epsilon(1e-7));
    CHECK(ld::distrib_normal_score_d2(at(phi), b, z, d1)[2] ==
          doctest::Approx((ld::distrib_normal_score_d1(at(phi + h), b, score(phi + h))[1] -
                           ld::distrib_normal_score_d1(at(phi - h), b, score(phi - h))[1]) / (2.0 * h)).epsilon(1e-6));
  }
}

TEST_CASE("log_gamma1: expected information") {
  for (double phi : {0.3, 1.5}) {
    const ld::log_gamma1_distrib d{0.4, phi};
    const auto q = score_variance_continuous(d);
    const auto e = d.expected_info();
    INFO("phi = " << phi);
    const double scale = std::fmax(e[0], e[2]);
    for (int i = 0; i < 3; ++i) CHECK(std::fabs(q[i] - e[i]) <= 1e-9 * scale);
    check_info_derivs<ld::log_gamma1_distrib>({0.4, phi}, 1e-8);
  }
}

TEST_CASE("log_gamma1: moments and start") {
  for (double phi : {0.3, 1.5, 4.0}) {
    const ld::log_gamma1_distrib d{0.4, phi};
    const auto d1 = d.mean_and_variance_d1();
    const double h = 1e-5;
    const auto mp = ld::log_gamma1_distrib{0.4 + h, phi}.mean_and_variance();
    const auto mm = ld::log_gamma1_distrib{0.4 - h, phi}.mean_and_variance();
    const auto pp = ld::log_gamma1_distrib{0.4, phi + h}.mean_and_variance();
    const auto pm = ld::log_gamma1_distrib{0.4, phi - h}.mean_and_variance();
    const double fd_m0 = (mp.mean - mm.mean) / (2.0 * h);
    const double fd_m1 = (pp.mean - pm.mean) / (2.0 * h);
    const double fd_v0 = (mp.variance - mm.variance) / (2.0 * h);
    const double fd_v1 = (pp.variance - pm.variance) / (2.0 * h);
    INFO("phi = " << phi);
    CHECK(std::fabs(d1.mean[0] - fd_m0) <= 1e-8 * std::fmax(1.0, std::fabs(d1.mean[0])));
    CHECK(std::fabs(d1.mean[1] - fd_m1) <= 1e-8 * std::fmax(1.0, std::fabs(d1.mean[1])));
    CHECK(std::fabs(d1.variance[0] - fd_v0) <= 1e-8 * std::fmax(1.0, std::fabs(d1.variance[0])));
    CHECK(std::fabs(d1.variance[1] - fd_v1) <= 1e-8 * std::fmax(1.0, std::fabs(d1.variance[1])));
  }
  ld::distrib_sample_summary s;
  s.mean = 0.2;
  s.variance = 0.09;
  const auto started = ld::log_gamma1_distrib{0.0, 1.0}.start_value(s);
  const auto mv = started.mean_and_variance();
  CHECK(std::fabs(mv.mean - 0.2) <= 1e-14);
  CHECK(std::fabs(mv.variance - 0.09) <= 0.01 * 0.09);
}

TEST_CASE("log_gamma1: far tails") {
  {
    const ld::log_gamma1_distrib d{0.0, 1000.0};
    const double b = -1e5;
    const double lc = d.log_cdf(b), lq = d.log_ccdf(b);
    CHECK(std::isfinite(lc));
    CHECK(lc < 0.0);
    CHECK(std::isfinite(lq));
    const auto d2c = d.log_cdf_d2(b), d2q = d.log_ccdf_d2(b);
    for (int i = 0; i < 3; ++i) {
      CHECK(std::isfinite(d2c[i]));
      CHECK(std::isfinite(d2q[i]));
    }
  }
  {
    const ld::log_gamma1_distrib d{0.0, 0.5};
    const double b = 800.0;
    CHECK(d.logpdf(b) == -ld::distrib_infinity);
    CHECK(d.log_cdf(b) == 0.0);
    CHECK(d.log_ccdf(b) == -ld::distrib_infinity);
  }
  for (double phi : {0.5, 30.0}) {
    const ld::log_gamma1_distrib d{0.0, phi};
    const double s = 1.0 / phi;
    const double diff = std::fabs(d.log_cdf(-18.7149) - d.log_cdf(-18.7150));
    INFO("phi = " << phi << ", diff = " << diff);
    CHECK(diff < 2e-4 * s);
  }
  {
    const ld::log_gamma1_distrib d{0.0, 30.0};
    for (double b : {-19.0, -18.0}) {
      const double q = d.quantile(std::exp(d.log_cdf(b)));
      INFO("b = " << b << ", q = " << q);
      CHECK(std::fabs(q - b) <= 1e-12 * std::fabs(b));
    }
  }
}

void log_gamma1_kernel_case() {
  const int n = 64;
  Kokkos::View<double*> out("out", n);
  Kokkos::parallel_for(
      "distrib_log_gamma1", n, KOKKOS_LAMBDA(const int i) {
        const double b = -22.0 + 0.4 * i;
        const ld::log_gamma1_distrib g{0.4, 1.3};
        out(i) = g.logpdf_d6(b)[3] + g.logpdf_dy_dk<2, 3>(b)[1] + g.expected_info_d4().pair[2][4] +
                 g.log_cdf_d6(b)[6] + g.log_ccdf_d6(b)[2] + g.log_ccdf(b) + g.quantile(0.3) +
                 g.expected_info_d4().pair[0][4];
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int i = 0; i < n; ++i) {
    const double b = -22.0 + 0.4 * i;
    const ld::log_gamma1_distrib g{0.4, 1.3};
    const double r = g.logpdf_d6(b)[3] + g.logpdf_dy_dk<2, 3>(b)[1] + g.expected_info_d4().pair[2][4] +
                     g.log_cdf_d6(b)[6] + g.log_ccdf_d6(b)[2] + g.log_ccdf(b) + g.quantile(0.3) +
                     g.expected_info_d4().pair[0][4];
    CHECK(h(i) == doctest::Approx(r).epsilon(1e-14));
  }
}

TEST_CASE("log_gamma1: every order inside a kernel") { log_gamma1_kernel_case(); }
