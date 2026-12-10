// The cumulants to order 7 of the Gaussian-lasso law, gaussian_laplace_cumulants
// (include/laplace/math/gaussian_laplace.hpp), against the mpmath references of
// tools/reference/gaussian_laplace_cumulants.py (one-factor Sigma, k = 1..3 in
// gaussian_laplace_cumulants.csv and k = 4, 5 in gaussian_laplace_cumulants_k45.csv; correlation
// to 0.99, lam sd from 0 to 20, means at the kinks, random, and 4, 7.5 and 10 sd off), evaluated in
// a Kokkos kernel on the default execution space, one team of one thread per row, on the default
// lattice. The error of a cumulant is read in units of prod_q sd_{t_q}, the product of the law's
// standard deviations over the tuple; the error of log I is absolute. Orders 1 and 2 are also
// compared with gaussian_laplace_mean and gaussian_laplace_cov. At k = 5 only orders 1 and 2 are
// offered. Bounds: the errors measured on the gcc/OpenMP and CUDA builds (docs/numerics.md) with a
// margin.

#include <doctest/doctest.h>

#include <laplace/math/gaussian_laplace.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

namespace lm = laplace::math;
namespace dm = laplace::math::detail_mvnormal;
using Rows = Kokkos::View<double**, Kokkos::LayoutRight>;
using Team = Kokkos::TeamPolicy<Kokkos::Schedule<Kokkos::Dynamic>>;

constexpr int CR = 7;

// the rows of a reference file and its number of coordinate slots KM (from the header m[KM])
std::vector<std::vector<double>> read_glc_rows(const char* name, int& KM) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + name);
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  KM = std::atoi(line.c_str() + line.find("m[") + 2);
  std::vector<std::vector<double>> v;
  while (std::getline(f, line)) {
    std::vector<double> x;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) x.push_back(std::strtod(tok.c_str(), nullptr));
    if (!x.empty()) v.push_back(x);
  }
  return v;
}

// columns of a row of KM slots: k, m, sd, l, lam, hi, lo, kap.
// y: log I, kap[nkap], log I (mean), mean[KM], log I (cov), cov[KM (KM + 1) / 2]
struct GaussianLaplaceCumulants {
  Rows x, y, w;
  int KM, nkap;
  bool moments;  // also gaussian_laplace_mean and gaussian_laplace_cov
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = int(x(i, 0));
    double m[5], lam[5], S[15];
    for (int p = 0; p < k; ++p) {
      m[p] = x(i, 1 + p);
      lam[p] = x(i, 1 + 3 * KM + p);
      for (int q = 0; q <= p; ++q)
        S[p * (p + 1) / 2 + q] = x(i, 1 + KM + p) * x(i, 1 + KM + q) * (p == q ? 1.0 : x(i, 1 + 2 * KM + p) * x(i, 1 + 2 * KM + q));
    }
    const int o1 = 1 + nkap, o2 = o1 + 1 + KM;
    y(i, 0) = lm::gaussian_laplace_cumulants(k, CR, m, S, lam, &y(i, 1), &w(i, 0));
    if (!moments) return;
    y(i, o1) = lm::gaussian_laplace_mean(k, m, S, lam, &y(i, o1 + 1), &w(i, 0));
    y(i, o2) = lm::gaussian_laplace_cov(k, m, S, lam, &y(i, o2 + 1), &w(i, 0));
  }
};

// k = 5 (orders 1 and 2 only), one-factor correlation 0.5, unit standard deviations, rates 2, means
// at the kinks except the first, on the lattice of 1021 points: y(0, 0..20) the cumulants at order 2
// (log I, then kap), y(1, 0..5) the mean, y(2, 0..15) the covariance, y(3, 0..5) the cumulants at
// order 1. Each call on its own thread.
struct GaussianLaplaceCumulantsK5 {
  Rows y, w;
  KOKKOS_INLINE_FUNCTION void operator()(const int c) const {
    double m[5] = {0.7, 0.0, 0.0, 0.0, 0.0}, S[15] = {}, lam[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
    for (int p = 0; p < 5; ++p)
      for (int q = 0; q <= p; ++q) S[p * (p + 1) / 2 + q] = p == q ? 1.0 : 0.5;
    if (c == 0) y(0, 0) = lm::gaussian_laplace_cumulants(5, 2, m, S, lam, &y(0, 1), &w(0, 0), 1021);
    if (c == 1) y(1, 0) = lm::gaussian_laplace_mean(5, m, S, lam, &y(1, 1), &w(1, 0), 1021);
    if (c == 2) y(2, 0) = lm::gaussian_laplace_cov(5, m, S, lam, &y(2, 1), &w(2, 0), 1021);
    if (c == 3) y(3, 0) = lm::gaussian_laplace_cumulants(5, 1, m, S, lam, &y(3, 1), &w(3, 0), 1021);
  }
};

// invalid arguments: y(c, 0) the return, y(c, 1..) the first entries of kap (preset to 7)
struct GaussianLaplaceCumulantsInvalid {
  Rows y, w;
  KOKKOS_INLINE_FUNCTION void operator()(const int c) const {
    double m[5] = {0.1, -0.2, 0.3, 0.0, -0.1}, S[15] = {}, lam[5] = {1.0, 2.0, 0.5, 1.5, 1.0};
    for (int p = 0; p < 5; ++p)
      for (int q = 0; q <= p; ++q) S[p * (p + 1) / 2 + q] = p == q ? 1.0 : 0.3;
    int k = 2, order = 7;
    if (c == 0) k = 0;
    if (c == 1) k = lm::mvn_max_dim + 1;
    if (c == 2) order = 0;
    if (c == 3) order = 8;
    if (c == 4) k = 5, order = 3;
    if (c == 5) k = 5, order = 7;
    if (c == 6) m[1] = dm::nan();
    if (c == 7) lam[0] = -1.0;
    if (c == 8) lam[1] = dm::inf();
    if (c == 9) lam[0] = dm::nan();
    y(c, 0) = lm::gaussian_laplace_cumulants(k, order, m, S, lam, &y(c, 1), &w(c, 0));
  }
};

constexpr int n_invalid = 10;

}  // namespace

// The kernels sit in functions with external linkage (note/brief_agenti.md).
Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> gaussian_laplace_cumulants_run(
    const std::vector<std::vector<double>>& v, int KM, bool moments) {
  const int nkap = dm::tuples_upto(KM, CR);
  Rows x("x", v.size(), v[0].size());
  auto h = Kokkos::create_mirror_view(x);
  for (std::size_t i = 0; i < v.size(); ++i)
    for (std::size_t j = 0; j < v[i].size(); ++j) h(i, j) = v[i][j];
  Kokkos::deep_copy(x, h);
  Rows y("y", v.size(), 3 + nkap + KM + KM * (KM + 1) / 2), w("w", v.size(), lm::gaussian_laplace_scratch(KM, CR));
  Kokkos::parallel_for("gaussian_laplace_cumulants", Team(int(v.size()), 1), GaussianLaplaceCumulants{x, y, w, KM, nkap, moments});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> gaussian_laplace_cumulants_k5_run() {
  Rows y("y", 4, 1 + dm::tuples_upto(5, 2)), w("w", 4, lm::gaussian_laplace_scratch(5, 2));
  Kokkos::parallel_for("gaussian_laplace_cumulants_k5", Kokkos::RangePolicy<>(0, 4), GaussianLaplaceCumulantsK5{y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> gaussian_laplace_cumulants_invalid_run() {
  Rows y("y", n_invalid, 1 + dm::tuples_upto(2, CR)), w("w", n_invalid, lm::gaussian_laplace_scratch(5, CR));
  Kokkos::deep_copy(y, 7.0);
  Kokkos::parallel_for("gaussian_laplace_cumulants_invalid", Kokkos::RangePolicy<>(0, n_invalid),
                       GaussianLaplaceCumulantsInvalid{y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

namespace {

// worst[k][n]: n = 0 log I, 1..7 the orders in scale units, 8 the largest difference of orders 1
// and 2 from gaussian_laplace_mean and gaussian_laplace_cov in the same units (with moments only);
// rows with k > 4 are skipped; NaN components counted in bad
void glc_worst(const char* name, bool moments, double (&worst)[5][CR + 2], int& bad) {
  int KM = 0;
  auto rows = read_glc_rows(name, KM);
  std::vector<std::vector<double>> kept;
  for (const auto& r : rows)
    if (int(r[0]) <= 4) kept.push_back(r);
  rows = kept;
  const auto y = gaussian_laplace_cumulants_run(rows, KM, moments);
  const int nkap = dm::tuples_upto(KM, CR), ckap = 3 + 4 * KM, chi = 1 + 4 * KM;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    const int k = int(r[0]);
    const double* ref = &r[ckap];
    double sd[4];
    for (int p = 0; p < k; ++p) {
      int tt[2] = {p, p};
      sd[p] = std::sqrt(ref[dm::tuples_upto(k, 1) + dm::tuple_rank(k, 2, tt)]);
    }
    double e[CR + 2] = {std::fabs(y(i, 0) - r[chi] - r[chi + 1])};
    for (int o = 1; o <= CR; ++o) {
      int t[CR] = {};
      int pos = dm::tuples_upto(k, o - 1);
      do {
        double sc = 1.0;
        for (int q = 0; q < o; ++q) sc *= sd[t[q]];
        const double d = std::fabs(y(i, 1 + pos) - ref[pos]) / sc;
        e[o] = d == d ? std::fmax(e[o], d) : d;
        ++pos;
      } while (dm::next_tuple(k, o, t));
    }
    if (moments) {
      const int o1 = 1 + nkap, o2 = o1 + 1 + KM;
      double g = std::fmax(std::fabs(y(i, o1) - y(i, 0)), std::fabs(y(i, o2) - y(i, 0)));
      for (int p = 0; p < k; ++p) {
        g = std::fmax(g, std::fabs(y(i, o1 + 1 + p) - y(i, 2 + p)) / sd[p]);
        for (int q = 0; q <= p; ++q) {
          int tt[2] = {q, p};
          g = std::fmax(g, std::fabs(y(i, o2 + 1 + p * (p + 1) / 2 + q) - y(i, 1 + dm::tuples_upto(k, 1) + dm::tuple_rank(k, 2, tt))) /
                               (sd[p] * sd[q]));
        }
      }
      e[CR + 1] = g;
    }
    for (int n = 0; n <= CR + 1; ++n) {
      if (!std::isfinite(e[n])) ++bad;
      worst[k][n] = std::fmax(worst[k][n], e[n]);
    }
  }
}

// bound[k][n], n as in glc_worst: the largest error measured on gcc and CUDA times about 1.5
// (docs/numerics.md); at k = 4 the agreement with the moment functions is not run (0, unread)
constexpr double glc_bound[5][CR + 2] = {
    {0},
    {5.1e-14, 2.1e-14, 1.3e-13, 1.4e-15, 2.9e-14, 1.3e-14, 1.7e-13, 4.9e-13, 1.8e-15},
    {2.1e-13, 9.2e-14, 1.4e-13, 8.6e-14, 2.1e-13, 5.7e-13, 2.3e-12, 9.9e-12, 5.2e-13},
    {1.8e-13, 2.7e-13, 2.2e-13, 7.4e-13, 1.3e-12, 7.1e-12, 3.7e-11, 1.8e-10, 9.1e-12},
    {6.6e-14, 4.3e-13, 1.8e-12, 6.5e-13, 8.5e-12, 5.3e-12, 3.8e-11, 2.3e-10, 0},
};

void glc_check(int k, bool moments, const double (&worst)[5][CR + 2]) {
  MESSAGE("k = ", k, ": log I ", worst[k][0], ", orders 1..7 ", worst[k][1], " ", worst[k][2], " ", worst[k][3], " ",
          worst[k][4], " ", worst[k][5], " ", worst[k][6], " ", worst[k][7], ", mean/cov ", worst[k][8]);
  for (int n = 0; n <= (moments ? CR + 1 : CR); ++n) {
    INFO("k = ", k, ", n = ", n);
    CHECK(worst[k][n] <= glc_bound[k][n]);
  }
}

}  // namespace

TEST_CASE("gaussian_laplace_cumulants: orders 1..7 against mpmath, k = 1..3" * doctest::test_suite("slow")) {
  double worst[5][CR + 2] = {};
  int bad = 0;
  glc_worst("gaussian_laplace_cumulants.csv", true, worst, bad);
  CHECK(bad == 0);
  for (int k = 1; k <= 3; ++k) glc_check(k, true, worst);
}

TEST_CASE("gaussian_laplace_cumulants: orders 1..7 against mpmath, k = 4" * doctest::test_suite("slow")) {
  double worst[5][CR + 2] = {};
  int bad = 0;
  glc_worst("gaussian_laplace_cumulants_k45.csv", false, worst, bad);
  CHECK(bad == 0);
  glc_check(4, false, worst);
}

TEST_CASE("gaussian_laplace_cumulants: orders 1 and 2 at k = 5 against gaussian_laplace_mean and gaussian_laplace_cov" *
          doctest::test_suite("slow")) {
  const auto y = gaussian_laplace_cumulants_k5_run();
  // the same lattice and the same truncated rule at orders 1 and 2: the same orthant sums
  double g = std::fmax(std::fabs(y(1, 0) - y(0, 0)), std::fmax(std::fabs(y(2, 0) - y(0, 0)), std::fabs(y(3, 0) - y(0, 0))));
  for (int p = 0; p < 5; ++p) {
    g = std::fmax(g, std::fmax(std::fabs(y(1, 1 + p) - y(0, 2 + p)), std::fabs(y(3, 2 + p) - y(0, 2 + p))));
    for (int q = 0; q <= p; ++q) {
      int tt[2] = {q, p};
      g = std::fmax(g, std::fabs(y(2, 1 + p * (p + 1) / 2 + q) - y(0, 1 + dm::tuples_upto(5, 1) + dm::tuple_rank(5, 2, tt))));
    }
  }
  MESSAGE("k = 5: largest difference ", g, ", log I ", y(0, 0));
  CHECK(std::isfinite(y(0, 0)));
  CHECK(g <= 1.3e-16);  // measured 6.9e-18 (gcc), 8.3e-17 (CUDA)
}

TEST_CASE("gaussian_laplace_cumulants: invalid arguments") {
  const auto y = gaussian_laplace_cumulants_invalid_run();
  for (int c = 0; c < n_invalid; ++c) {
    INFO("case ", c);
    CHECK(std::isnan(y(c, 0)));
    // k or order out of range: kap is not written; otherwise every entry is NaN
    for (int q = 1; q <= dm::tuples_upto(2, CR); ++q) CHECK((c < 6 ? y(c, q) == 7.0 : std::isnan(y(c, q))));
  }
}
