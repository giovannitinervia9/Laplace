// Speed of negbin1_distrib and negbin2_distrib (include/laplace/distrib/negbin1.hpp,
// negbin2.hpp): the log-mass, its derivatives of orders 1 and 6, the closed cdf through the
// incomplete beta, the derivatives of log F by the generic summation route, and the expected
// information and its second derivative (negbin2: its member, negbin_info.hpp; negbin1: the generic
// sum over the support); and negbin2's information at orders 0, 1, 2 and 4 on both sides of the cut
// mu / theta = 1/2 and at the corners where the generic sum was slow. ns per call on one host thread
// (Serial) and on the default execution space. The accuracy is measured by
// tests/distrib/test_negbin.cpp and tests/distrib/test_negbin_info.cpp.
//
//   distrib_negbin
#include "measure.hpp"

#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>

#include <cstdio>
#include <random>

namespace ld = laplace::distrib;

namespace {

// kind 0 negbin1, 1 negbin2; the quantity by a code
template <int FAM, int WHAT>
struct negbin_f {
  KOKKOS_INLINE_FUNCTION double operator()(double y, double mu, double theta) const {
    using D = std::conditional_t<FAM == 0, ld::negbin1_distrib, ld::negbin2_distrib>;
    const D d{mu, theta};
    if constexpr (WHAT == 0) return d.logpmf(y);
    else if constexpr (WHAT == 1) return d.logpmf_d1(y)[0] + d.logpmf_d1(y)[1];
    else if constexpr (WHAT == 2) {
      const auto t = d.logpmf_d6(y);
      double s = 0.0;
      for (int b = 0; b <= 6; ++b) s += t[b];
      return s;
    } else if constexpr (WHAT == 3) return d.log_cdf(y);
    else if constexpr (WHAT == 4) {
      const auto t = ld::distrib_log_cdf_dk<2>(d, y);
      return t[0] + t[1] + t[2];
    } else if constexpr (WHAT == 5) {
      const auto t = ld::distrib_expected_info<0>(d);
      return t[0] + t[1] + t[2];
    } else if constexpr (WHAT == 6) {
      const auto t = ld::distrib_expected_info<2>(d);
      double s = 0.0;
      for (int p = 0; p < 3; ++p)
        for (int i = 0; i < 3; ++i) s += t.pair[p][i];
      return s;
    } else if constexpr (WHAT == 7) {
      const auto t = ld::distrib_expected_info<1>(d);
      double s = 0.0;
      for (int p = 0; p < 3; ++p)
        for (int i = 0; i < 2; ++i) s += t.pair[p][i];
      return s;
    } else {
      const auto t = ld::distrib_expected_info<4>(d);
      double s = 0.0;
      for (int p = 0; p < 3; ++p)
        for (int i = 0; i < 5; ++i) s += t.pair[p][i];
      return s;
    }
  }
};

template <class F>
void time_line(const char* what, F f, const bench::TimeArgs& t, int reps = 3) {
  std::printf("%-44s | ns/call Serial %11.1f, %s %10.2f\n", what, bench::time_ns<bench::HostOne>(t.host, f, reps),
              bench::Exec::name(), bench::time_ns<bench::Exec>(t.dev, f, reps));
}

template <int FAM>
void family_lines(const char* name, double mu, double theta, int n) {
  std::mt19937_64 g(20261115);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const double sd = FAM == 0 ? std::sqrt(mu * (1.0 + theta)) : std::sqrt(mu + mu * mu / theta);
  const auto t = bench::make_time_args(n, [&] {
    return bench::Args{std::floor(std::fmax(0.0, mu + sd * (4.0 * u(g) - 2.0))), mu, theta};
  });
  char what[96];
  const char* q[7] = {"log p", "log p d1", "log p d6", "log F (ibeta)", "log F d2 (sum)",
                      FAM == 1 ? "info (member)" : "info (sum)", FAM == 1 ? "info d2 (member)" : "info d2 (sum)"};
  std::snprintf(what, sizeof what, "%s %s", name, q[0]);
  time_line(what, negbin_f<FAM, 0>{}, t);
  std::snprintf(what, sizeof what, "%s %s", name, q[1]);
  time_line(what, negbin_f<FAM, 1>{}, t);
  std::snprintf(what, sizeof what, "%s %s", name, q[2]);
  time_line(what, negbin_f<FAM, 2>{}, t);
  std::snprintf(what, sizeof what, "%s %s", name, q[3]);
  time_line(what, negbin_f<FAM, 3>{}, t);
  std::snprintf(what, sizeof what, "%s %s", name, q[4]);
  time_line(what, negbin_f<FAM, 4>{}, t, 1);
  std::snprintf(what, sizeof what, "%s %s", name, q[5]);
  time_line(what, negbin_f<FAM, 5>{}, t, 1);
  std::snprintf(what, sizeof what, "%s %s", name, q[6]);
  time_line(what, negbin_f<FAM, 6>{}, t, 1);
}

// negbin2's information member alone at one (mu, theta), orders 0, 1, 2, 4
void info_lines(const char* name, double mu, double theta, int n) {
  const auto t = bench::make_time_args(n, [&] { return bench::Args{0.0, mu, theta}; });
  char what[96];
  std::snprintf(what, sizeof what, "%s info", name);
  time_line(what, negbin_f<1, 5>{}, t, 1);
  std::snprintf(what, sizeof what, "%s info d1", name);
  time_line(what, negbin_f<1, 7>{}, t, 1);
  std::snprintf(what, sizeof what, "%s info d2", name);
  time_line(what, negbin_f<1, 6>{}, t, 1);
  std::snprintf(what, sizeof what, "%s info d4", name);
  time_line(what, negbin_f<1, 8>{}, t, 1);
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    bench::print_spaces();
    family_lines<1>("negbin2(3.5, 2)", 3.5, 2.0, 1 << 10);
    family_lines<1>("negbin2(40, 1e3) Poisson limit", 40.0, 1e3, 1 << 8);
    family_lines<0>("negbin1(3.5, 2)", 3.5, 2.0, 1 << 10);
    family_lines<0>("negbin1(2242, 0.028)", 2242.0, 0.028, 1 << 6);
    info_lines("negbin2(10, 100) series side", 10.0, 100.0, 1 << 10);
    info_lines("negbin2(1, 1) integral side", 1.0, 1.0, 1 << 8);
    info_lines("negbin2(7000, 0.01)", 7000.0, 0.01, 1 << 8);
    info_lines("negbin2(1e6, 1e-4)", 1e6, 1e-4, 1 << 8);
  }
  Kokkos::finalize();
  return 0;
}
