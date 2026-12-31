// log_weibull_distrib (include/laplace/distrib/log_weibull.hpp): descriptors and kinks,
// mpmath reference values (tools/reference/distrib_log_weibull.py), identity with weibull,
// normal score, expected information and its derivatives, moments and starting value,
// far tails and the switch between the two log F forms, weak convexity, and a kernel
// launch of the highest orders.
#include <doctest/doctest.h>

#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/log_weibull.hpp>
#include <laplace/distrib/weibull.hpp>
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
//   0: logpdf, 1: log_cdf T < 1, 2: log_cdf T >= 1,
//   3: log_ccdf, 4: quantile, 5: moments
constexpr double bound[6][7] = {
    {93, 130, 260, 5800, 1200, 1100, 2300},  // 37.2, 50.8, 104, 2.29e+03, 462, 417, 888
    {5.8, 2.6, 12, 25, 77, 160, 860},  // 2.31, 1.03, 4.73, 9.84, 30.7, 60.9, 342
    {74, 190, 160, 170, 250, 400, 1900},  // 29.4, 73.9, 63, 64.1, 98.2, 160, 752
    {520, 360, 520, 360, 510, 440, 550},  // 205, 144, 205, 144, 204, 173, 219
    {3.6, 0, 0, 0, 0, 0, 0},  // 1.42
    {2, 0, 0, 0, 0, 0, 0},  // 0.676
};

constexpr const char* category_name[6] = {
    "logpdf", "log_cdf T<1", "log_cdf T>=1", "log_ccdf", "quantile", "moments"};

struct ref_row {
  int kind, J, K, q;
  double sigma, m, b, hi, lo;
};

std::vector<ref_row> read_ref_rows() {
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_log_weibull.csv", "r");
  REQUIRE(f != nullptr);
  char line[256];
  std::fgets(line, sizeof line, f);
  std::vector<ref_row> rows;
  while (std::fgets(line, sizeof line, f)) {
    ref_row r;
    char sigmas[64], ms[64], bs[64], his[64], los[64];
    if (std::sscanf(line, "%d,%63[^,],%63[^,],%63[^,],%d,%d,%d,%63[^,],%63s",
                    &r.kind, sigmas, ms, bs, &r.J, &r.K, &r.q, his, los) != 9)
      continue;
    r.sigma = std::strtod(sigmas, nullptr);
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

TEST_CASE("log_weibull: descriptors and kinks") {
  CHECK(ld::log_weibull_distrib::kind == ld::distrib_kind::continuous);
  CHECK(ld::log_weibull_distrib::n_params == 2);
  CHECK(ld::log_weibull_distrib::y_regularity == ld::infinitely_smooth);
  CHECK(ld::log_weibull_distrib::params[0].lower == -ld::distrib_infinity);
  CHECK(ld::log_weibull_distrib::params[0].upper == ld::distrib_infinity);
  CHECK(ld::log_weibull_distrib::params[0].circular == false);
  CHECK(ld::log_weibull_distrib::params[0].regularity == ld::infinitely_smooth);
  CHECK(ld::log_weibull_distrib::params[0].cdf_regularity == ld::infinitely_smooth);
  CHECK(ld::log_weibull_distrib::params[1].lower == 0.0);
  CHECK(ld::log_weibull_distrib::params[1].upper == ld::distrib_infinity);
  CHECK(ld::log_weibull_distrib::params[1].regularity == ld::infinitely_smooth);
  CHECK(ld::log_weibull_distrib::params[1].cdf_regularity == ld::infinitely_smooth);
  const ld::log_weibull_distrib d{0.4, 1.3};
  CHECK(d.param_kinks(0, 1.25).count == 0);
  CHECK(d.param_kinks(1, 1.25).count == 0);
  CHECK(d.y_kinks().count == 0);
  CHECK(d.support_lower() == -ld::distrib_infinity);
  CHECK(d.support_upper() == ld::distrib_infinity);
  CHECK(d.center() == 0.4);
  CHECK(d.scale() == doctest::Approx(std::sqrt(ld::detail_weibull::pi2_over_6) / 1.3).epsilon(1e-15));
  CHECK(ld::distrib_weak_convexity(d) == 0.0);
}

TEST_CASE("log_weibull: against mpmath") {
  const auto rows = read_ref_rows();
  CHECK(rows.size() == 10757);

  using group_key = std::tuple<int, double, double, double, int, int>;
  std::map<group_key, double> group_max;
  for (const auto& r : rows) {
    if (r.kind > 2) continue;
    const bool tail = r.kind > 0 && r.K > 0;
    for (int K = r.K; K <= (tail ? 6 : r.K); ++K) {
      double& mx = group_max[{r.kind, r.sigma, r.m, r.b, r.J, K}];
      mx = std::fmax(mx, std::fabs(r.hi) * (tail ? std::pow(r.sigma, r.q) : 1.0));
    }
  }

  struct cell_worst {
    double ulp = 0.0;
    double sigma = 0.0, b = 0.0;
    int J = 0, q = 0;
    int count = 0;
  };
  cell_worst worst[6][7];

  for (const auto& r : rows) {
    const ld::log_weibull_distrib d{r.m, r.sigma};
    double val = 0.0;
    int cat = 0;
    if (r.kind == 0) {
      val = yderiv(d, r.b, r.J, r.K)[r.q];
      cat = 0;
    } else if (r.kind == 1) {
      val = cderiv(d, r.b, r.K, false)[r.q];
      const double h = r.sigma * (r.b - r.m) + ld::detail_weibull::phi_value(1.0 / r.sigma);
      cat = (h < 0.0) ? 1 : 2;
    } else if (r.kind == 2) {
      val = cderiv(d, r.b, r.K, true)[r.q];
      cat = 3;
    } else if (r.kind == 3) {
      val = d.quantile(r.b);
      cat = 4;
    } else {
      const auto mv = d.mean_and_variance();
      val = r.q == 0 ? mv.mean : mv.variance;
      cat = 5;
    }

    double ulp = 0.0;
    if (r.kind <= 2) {
      const double scale = group_max[{r.kind, r.sigma, r.m, r.b, r.J, r.K}];
      if (scale == 0.0) {
        ulp = std::fabs(val) <= 1e-300 ? 0.0 : std::numeric_limits<double>::infinity();
      } else {
        const double err = std::fabs((val - r.hi) - r.lo) * (r.kind > 0 ? std::pow(r.sigma, r.q) : 1.0);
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
      cell.sigma = r.sigma;
      cell.b = r.b;
      cell.J = r.J;
      cell.q = r.q;
    }
  }

  const bool print = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  for (int cat = 0; cat < 6; ++cat) {
    for (int K = 0; K <= 6; ++K) {
      const auto& cell = worst[cat][K];
      if (cell.count == 0) continue;
      if (print) {
        std::printf("log_weibull %-15s K=%d: max %.3g ulp (sigma=%g b=%g J=%d q=%d, n=%d)\n",
                    category_name[cat], K, cell.ulp, cell.sigma, cell.b, cell.J, cell.q, cell.count);
      }
      INFO(std::string(category_name[cat]) << " K=" << K << " sigma=" << cell.sigma << " b=" << cell.b
                                           << " J=" << cell.J << " q=" << cell.q);
      CHECK(cell.ulp <= bound[cat][K]);
    }
  }
}

TEST_CASE("log_weibull: the same law as weibull") {
  for (double sigma : {0.5, 1.7, 6.0}) {
    for (double m : {0.0, 0.7}) {
      const ld::log_weibull_distrib lw{m, sigma};
      const ld::weibull_distrib w{std::exp(m), sigma};
      for (double b : {-2.0, -0.3, 0.0, 0.8}) {
        const double u = std::exp(b);
        INFO("sigma=" << sigma << " m=" << m << " b=" << b);
        const double lp = lw.logpdf(b), wp = w.logpdf(u) + b;
        CHECK(std::fabs(lp - wp) <= 1e-13 * std::fmax(1.0, std::fabs(wp)));
        const double lc = lw.log_cdf(b), wc = w.log_cdf(u);
        CHECK(std::fabs(lc - wc) <= 1e-13 * std::fmax(1.0, std::fabs(wc)));
        const double lq = lw.log_ccdf(b), wq = w.log_ccdf(u);
        CHECK(std::fabs(lq - wq) <= 1e-13 * std::fmax(1.0, std::fabs(wq)));
      }
    }
  }
}

// a coupling of effects reads the law through its normal score z = Phi^-1(F(b)), which no change of variable moves
TEST_CASE("log_weibull: normal score") {
  for (double sigma : {0.5, 1.7, 6.0})
    for (double b : {-2.0, -0.3, 0.0, 0.8}) {
      const ld::log_weibull_distrib lw{0.0, sigma};
      const ld::weibull_distrib w{1.0, sigma};
      const double u = std::exp(b), z = ld::distrib_normal_score(lw, b);
      INFO("sigma=" << sigma << " b=" << b);
      CHECK(z == doctest::Approx(ld::distrib_normal_score(w, u)).epsilon(1e-12));
      CHECK(ld::distrib_normal_score_d1(lw, b, z)[1] == doctest::Approx(ld::distrib_normal_score_d1(w, u, z)[1]).epsilon(1e-11));
      CHECK(ld::distrib_normal_score_d2(lw, b, z, ld::distrib_normal_score_d1(lw, b, z))[2] ==
            doctest::Approx(ld::distrib_normal_score_d2(w, u, z, ld::distrib_normal_score_d1(w, u, z))[2]).epsilon(1e-10));
    }
  // where exp(b) underflows: the derivatives in sigma against differences
  const double h = 1e-4;
  for (double b : {-30.0, -1000.0}) {
    const auto at = [&](double sigma) { return ld::log_weibull_distrib{0.0, sigma}; };
    const auto score = [&](double sigma) { return ld::distrib_normal_score(at(sigma), b); };
    const double sigma = 0.5, z = score(sigma);
    const auto d1 = ld::distrib_normal_score_d1(at(sigma), b, z);
    INFO("b=" << b);
    CHECK(std::isfinite(z));
    CHECK(d1[1] == doctest::Approx((score(sigma + h) - score(sigma - h)) / (2.0 * h)).epsilon(1e-7));
    CHECK(ld::distrib_normal_score_d2(at(sigma), b, z, d1)[2] ==
          doctest::Approx((ld::distrib_normal_score_d1(at(sigma + h), b, score(sigma + h))[1] -
                           ld::distrib_normal_score_d1(at(sigma - h), b, score(sigma - h))[1]) / (2.0 * h)).epsilon(1e-6));
  }
}

TEST_CASE("log_weibull: expected information") {
  for (double sigma : {0.7, 2.5}) {
    const ld::log_weibull_distrib d{0.4, sigma};
    const auto q = score_variance_continuous(d);
    const auto e = d.expected_info();
    INFO("sigma = " << sigma);
    const double scale = std::fmax(e[0], e[2]);
    for (int i = 0; i < 3; ++i) CHECK(std::fabs(q[i] - e[i]) <= 1e-9 * scale);
    check_info_derivs<ld::log_weibull_distrib>({0.4, sigma}, 1e-8);
  }
}

TEST_CASE("log_weibull: moments and start") {
  for (double sigma : {0.3, 1.5, 4.0}) {
    const ld::log_weibull_distrib d{0.4, sigma};
    const auto d1 = d.mean_and_variance_d1();
    const double h = 1e-5;
    const auto mp = ld::log_weibull_distrib{0.4 + h, sigma}.mean_and_variance();
    const auto mm = ld::log_weibull_distrib{0.4 - h, sigma}.mean_and_variance();
    const auto sp = ld::log_weibull_distrib{0.4, sigma + h}.mean_and_variance();
    const auto sm = ld::log_weibull_distrib{0.4, sigma - h}.mean_and_variance();
    const double fd_m0 = (mp.mean - mm.mean) / (2.0 * h);
    const double fd_m1 = (sp.mean - sm.mean) / (2.0 * h);
    const double fd_v0 = (mp.variance - mm.variance) / (2.0 * h);
    const double fd_v1 = (sp.variance - sm.variance) / (2.0 * h);
    INFO("sigma = " << sigma);
    CHECK(std::fabs(d1.mean[0] - fd_m0) <= 1e-8 * std::fmax(1.0, std::fabs(d1.mean[0])));
    CHECK(std::fabs(d1.mean[1] - fd_m1) <= 1e-8 * std::fmax(1.0, std::fabs(d1.mean[1])));
    CHECK(std::fabs(d1.variance[0] - fd_v0) <= 1e-8 * std::fmax(1.0, std::fabs(d1.variance[0])));
    CHECK(std::fabs(d1.variance[1] - fd_v1) <= 1e-8 * std::fmax(1.0, std::fabs(d1.variance[1])));
  }
  {
    ld::distrib_sample_summary s;
    s.mean = 0.2;
    s.variance = 0.09;
    const auto started = ld::log_weibull_distrib{0.0, 1.0}.start_value(s);
    const auto mv = started.mean_and_variance();
    CHECK(std::fabs(mv.mean - 0.2) <= 1e-14);
    CHECK(std::fabs(mv.variance - 0.09) <= 1e-14);
  }
  {
    ld::distrib_sample_summary s;
    s.mean = 0.2;
    s.variance = 0.0;
    const auto started = ld::log_weibull_distrib{0.0, 2.0}.start_value(s);
    CHECK(started.sigma == 1.0);
  }
}

TEST_CASE("log_weibull: far tails") {
  {
    const ld::log_weibull_distrib d{0.0, 0.01};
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
    const ld::log_weibull_distrib d{0.0, 2.0};
    const double b = 800.0;
    CHECK(d.logpdf(b) == -ld::distrib_infinity);
    CHECK(d.log_cdf(b) == 0.0);
    CHECK(d.log_ccdf(b) == -ld::distrib_infinity);
  }
  {
    const ld::log_weibull_distrib d{0.0, 2.0};
    const double b0 = d.quantile(1.0 - std::exp(-1.0));
    const double diff = std::fabs(d.log_cdf(b0 - 1e-9) - d.log_cdf(b0 + 1e-9));
    INFO("b0 = " << b0 << ", diff = " << diff);
    CHECK(diff < 1e-8);
  }
  {
    const ld::log_weibull_distrib d{0.0, 0.3};
    for (double b : {-9.0, -4.0}) {
      const double q = d.quantile(std::exp(d.log_cdf(b)));
      INFO("b = " << b << ", q = " << q);
      CHECK(std::fabs(q - b) <= 1e-12 * std::fabs(b));
    }
    CHECK(ld::distrib_weak_convexity(d) == 0.0);
  }
}

void log_weibull_kernel_case() {
  const int n = 64;
  Kokkos::View<double*> out("out", n);
  Kokkos::parallel_for(
      "distrib_log_weibull", n, KOKKOS_LAMBDA(const int i) {
        const double b = -22.0 + 23.0 * i / 63.0;
        const ld::log_weibull_distrib g{0.4, 1.3};
        out(i) = g.logpdf_d6(b)[3] + g.logpdf_dy_dk<2, 3>(b)[1] + g.expected_info_d4().pair[2][4] +
                 g.log_cdf_d6(b)[6] + g.log_ccdf_d6(b)[2] + g.log_ccdf(b) + g.quantile(0.3) +
                 g.expected_info_d4().pair[0][4];
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int i = 0; i < n; ++i) {
    const double b = -22.0 + 23.0 * i / 63.0;
    const ld::log_weibull_distrib g{0.4, 1.3};
    const double r = g.logpdf_d6(b)[3] + g.logpdf_dy_dk<2, 3>(b)[1] + g.expected_info_d4().pair[2][4] +
                     g.log_cdf_d6(b)[6] + g.log_ccdf_d6(b)[2] + g.log_ccdf(b) + g.quantile(0.3) +
                     g.expected_info_d4().pair[0][4];
    CHECK(h(i) == doctest::Approx(r).epsilon(1e-14));
  }
}

TEST_CASE("log_weibull: every order inside a kernel") { log_weibull_kernel_case(); }
