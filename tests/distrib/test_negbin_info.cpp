// The expected information of negbin2 and negbin1 (include/laplace/distrib/negbin2.hpp, negbin1.hpp,
// negbin_info.hpp) and its derivatives to order 4: every component against the mpmath references of
// tools/reference/distrib_negbin_info.py (from the definition: the sum over the support, or the
// plain integral of the probability generating function where the support is too long), computed
// inside a Kokkos kernel; both forms, the series and the integral, on the cells next to the cut
// x = 1/2 (x = mu / theta for negbin2, theta for negbin1), so that each side is tested across it;
// and the dispatch of distrib_expected_info to the member.
#include <doctest/doctest.h>

#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/negbin_info.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <vector>

namespace ld = laplace::distrib;

namespace {

struct info_ref_row {
  int fam, K, pair, b;
  double mu, theta, hi, lo;
};

std::vector<info_ref_row> read_info_refs(int fam) {
  std::vector<info_ref_row> rows;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_negbin_info.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    info_ref_row r;
    char a[64], b[64], c[64], d[64];
    if (std::sscanf(line, "%d,%63[^,],%63[^,],%d,%d,%d,%63[^,],%63[^,]", &r.fam, a, b, &r.K, &r.pair, &r.b, c, d) != 8)
      continue;
    r.mu = std::strtod(a, nullptr), r.theta = std::strtod(b, nullptr);
    r.hi = std::strtod(c, nullptr), r.lo = std::strtod(d, nullptr);
    if (r.fam == fam) rows.push_back(r);
  }
  std::fclose(f);
  return rows;
}

}  // namespace

// One component of the information or of a derivative order, by the member. A named function with
// external linkage, called from the kernel below (not a lambda in a TEST_CASE: see the comment on
// gaussian3_kernel_case in test_gaussian3.cpp).
LAPLACE_HD double negbin2_info_component(double mu, double theta, int K, int pair, int b) {
  const ld::negbin2_distrib d{mu, theta};
  switch (K) {
    case 0: return d.expected_info()[pair];
    case 1: return d.expected_info_d1().pair[pair][b];
    case 2: return d.expected_info_d2().pair[pair][b];
    case 3: return d.expected_info_d3().pair[pair][b];
    default: return d.expected_info_d4().pair[pair][b];
  }
}

// d^K I_theta_theta / dmu^(K-b) dtheta^b by one of the two forms, whichever side of the cut
LAPLACE_HD double negbin2_info_form(double mu, double theta, int K, int b, bool series) {
  double out[5];
  switch (K) {
    case 0: series ? ld::detail_negbin::shape_info_series_dk<0>(theta, mu, out)
                   : ld::detail_negbin::shape_info_integral_dk<0>(theta, mu, out); break;
    case 1: series ? ld::detail_negbin::shape_info_series_dk<1>(theta, mu, out)
                   : ld::detail_negbin::shape_info_integral_dk<1>(theta, mu, out); break;
    case 2: series ? ld::detail_negbin::shape_info_series_dk<2>(theta, mu, out)
                   : ld::detail_negbin::shape_info_integral_dk<2>(theta, mu, out); break;
    case 3: series ? ld::detail_negbin::shape_info_series_dk<3>(theta, mu, out)
                   : ld::detail_negbin::shape_info_integral_dk<3>(theta, mu, out); break;
    default: series ? ld::detail_negbin::shape_info_series_dk<4>(theta, mu, out)
                    : ld::detail_negbin::shape_info_integral_dk<4>(theta, mu, out); break;
  }
  return out[b];
}

LAPLACE_HD double negbin1_info_component(double mu, double theta, int K, int pair, int b) {
  const ld::negbin1_distrib d{mu, theta};
  switch (K) {
    case 0: return d.expected_info()[pair];
    case 1: return d.expected_info_d1().pair[pair][b];
    case 2: return d.expected_info_d2().pair[pair][b];
    case 3: return d.expected_info_d3().pair[pair][b];
    default: return d.expected_info_d4().pair[pair][b];
  }
}

// negbin1's block of order K by one of the two forms, whichever side of the cut
template <int K>
LAPLACE_HD double negbin1_form_k(double mu, double theta, int pair, int b, bool series) {
  double o[3][K + 1];
  if (series) ld::detail_negbin::nb1_series_dk<K>(mu, theta, o[0], o[1], o[2]);
  else ld::detail_negbin::nb1_integral_dk<K>(mu, theta, o[0], o[1], o[2]);
  return o[pair][b];
}

LAPLACE_HD double negbin1_info_form(double mu, double theta, int K, int pair, int b, bool series) {
  switch (K) {
    case 0: return negbin1_form_k<0>(mu, theta, pair, b, series);
    case 1: return negbin1_form_k<1>(mu, theta, pair, b, series);
    case 2: return negbin1_form_k<2>(mu, theta, pair, b, series);
    case 3: return negbin1_form_k<3>(mu, theta, pair, b, series);
    default: return negbin1_form_k<4>(mu, theta, pair, b, series);
  }
}

// every row evaluated inside one kernel; form = 0 the member, 1 the series, 2 the integral
std::vector<double> negbin_info_on_device(const std::vector<info_ref_row>& rows, int fam, int form) {
  const int n = int(rows.size());
  Kokkos::View<double*> mu("mu", n), th("th", n), out("out", n);
  Kokkos::View<int*> K("K", n), pair("pair", n), b("b", n);
  auto hmu = Kokkos::create_mirror_view(mu);
  auto hth = Kokkos::create_mirror_view(th);
  auto hK = Kokkos::create_mirror_view(K);
  auto hp = Kokkos::create_mirror_view(pair);
  auto hb = Kokkos::create_mirror_view(b);
  for (int i = 0; i < n; ++i)
    hmu(i) = rows[i].mu, hth(i) = rows[i].theta, hK(i) = rows[i].K, hp(i) = rows[i].pair, hb(i) = rows[i].b;
  Kokkos::deep_copy(mu, hmu);
  Kokkos::deep_copy(th, hth);
  Kokkos::deep_copy(K, hK);
  Kokkos::deep_copy(pair, hp);
  Kokkos::deep_copy(b, hb);
  Kokkos::parallel_for(
      "negbin_info", n, KOKKOS_LAMBDA(const int i) {
        if (fam == 1)
          out(i) = form == 0 ? negbin1_info_component(mu(i), th(i), K(i), pair(i), b(i))
                             : negbin1_info_form(mu(i), th(i), K(i), pair(i), b(i), form == 1);
        else
          out(i) = form == 0 ? negbin2_info_component(mu(i), th(i), K(i), pair(i), b(i))
                             : negbin2_info_form(mu(i), th(i), K(i), b(i), form == 1);
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> v(n);
  for (int i = 0; i < n; ++i) v[i] = h(i);
  return v;
}

// the error of each row in eps of the largest component of its (mu, theta, K) group: every order
// has genuine zeros (I_mu_theta and its derivatives) and components far below the largest
// (the theta derivatives at the Poisson limit), so the scale of the order is the unit, as in
// test_negbin.cpp; the error relative to the component itself is printed beside it
void check_negbin_info(const std::vector<info_ref_row>& rows, const std::vector<double>& got, const double* bound,
                        const char* what) {
  std::map<std::tuple<double, double, int>, double> scale;
  for (const auto& r : rows) {
    auto& s = scale[{r.mu, r.theta, r.K}];
    s = std::fmax(s, std::fabs(r.hi));
  }
  double worst[5] = {}, worst_rel[5] = {};
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    const double err = std::fabs((got[i] - r.hi) - r.lo);
    const double e = err / (scale[{r.mu, r.theta, r.K}] * 0x1p-52);
    const double rel = r.hi != 0.0 ? err / (std::fabs(r.hi) * 0x1p-52) : e;
    worst[r.K] = std::fmax(worst[r.K], e);
    worst_rel[r.K] = std::fmax(worst_rel[r.K], rel);
    INFO(what << ": mu " << r.mu << " theta " << r.theta << " K " << r.K << " pair " << r.pair << " b " << r.b
              << " got " << got[i] << " ref " << r.hi << " (" << e << " eps of the order)");
    CHECK(std::isfinite(got[i]));
    CHECK(e <= bound[r.K]);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    for (int K = 0; K <= 4; ++K)
      std::printf("negbin information (%s) K %d: %.3g eps of the order, %.3g eps of the component\n", what, K,
                  worst[K], worst_rel[K]);
}

TEST_CASE("distrib negbin2: the expected information against mpmath, inside a kernel") {
  const auto rows = read_info_refs(2);
  CHECK(rows.size() > 3000);
  const auto got = negbin_info_on_device(rows, 2, 0);
  // bounds: 1.5 times the worst measured on the gcc (Serial + OpenMP) and the CUDA build (2026-12-02,
  // LAPLACE_PRINT_ERRORS): 4.4, 3.6, 5.8, 5.0, 4.8 eps on gcc; 4.8, 3.2, 5.1, 4.1, 4.6 on CUDA
  const double bound[5] = {7.2, 5.4, 8.7, 7.6, 7.3};
  check_negbin_info(rows, got, bound, "negbin2 member");
}

TEST_CASE("distrib negbin2: both forms of I_theta_theta across the cut") {
  // the cells at x = 0.45, 0.5, 0.55 of the reference grid, theta-theta block only, by each form
  std::vector<info_ref_row> near;
  for (const auto& r : read_info_refs(2)) {
    const double x = r.mu / r.theta;
    if (r.pair == 2 && x > 0.44 && x < 0.56) near.push_back(r);
  }
  CHECK(near.size() >= 6 * 15);
  // 1.5 times the worst of gcc and CUDA (2026-12-02); the series is used only up to x = 1/2 and is
  // measured here at x = 0.55 too, where its terms decay more slowly
  const double bound_series[5] = {7.9, 13.5, 30.0, 49.0, 98.0};      // gcc 5.2, 9.0, 19.8, 32.3, 63.3; CUDA 5.2, 9.0, 15.9, 22.5, 65.1
  const double bound_integral[5] = {10.3, 6.4, 6.7, 7.5, 7.6};      // gcc 6.8, 4.3, 4.4, 5.0, 5.1; CUDA 5.0, 3.8, 4.2, 4.0, 4.0
  check_negbin_info(near, negbin_info_on_device(near, 2, 1), bound_series, "negbin2 series at the cut");
  check_negbin_info(near, negbin_info_on_device(near, 2, 2), bound_integral, "negbin2 integral at the cut");
}

TEST_CASE("distrib negbin2: distrib_expected_info takes the member") {
  const ld::negbin2_distrib d{3.5, 2.0};
  const auto a = ld::distrib_expected_info<0>(d);
  const auto b = d.expected_info();
  for (int i = 0; i < 3; ++i) CHECK(a[i] == b[i]);
  const auto a2 = ld::distrib_expected_info<2>(d);
  const auto b2 = d.expected_info_d2();
  for (int p = 0; p < 3; ++p)
    for (int k = 0; k <= 2; ++k) CHECK(a2.pair[p][k] == b2.pair[p][k]);
}

TEST_CASE("distrib negbin1: the expected information against mpmath, inside a kernel") {
  const auto rows = read_info_refs(1);
  CHECK(rows.size() > 2500);
  const auto got = negbin_info_on_device(rows, 1, 0);
  // bounds: 1.5 times the worst of gcc and CUDA (2026-12-03, LAPLACE_PRINT_ERRORS): 3.2, 19, 109, 799,
  // 4960 eps on gcc; 3.2, 12.5, 72, 532, 3760 on CUDA. The large orders come from the integral side,
  // worst at theta = 0.55 with large mu: Leibniz's rule on the prefactor r^4 / m^2 sums terms up to
  // 4.5e5 times the result
  const double bound[5] = {4.9, 29, 164, 1200, 7440};
  check_negbin_info(rows, got, bound, "negbin1 member");
}

TEST_CASE("distrib negbin1: both forms across the cut") {
  // the cells at theta = 0.45, 0.5, 0.55 of the reference grid, every block, by each form
  std::vector<info_ref_row> near;
  for (const auto& r : read_info_refs(1))
    if (r.theta > 0.44 && r.theta < 0.56) near.push_back(r);
  CHECK(near.size() >= 6 * 3 * 15);
  // 1.5 times the worst of gcc and CUDA (2026-12-03); the series is measured at theta = 0.55 too
  const double bound_series[5] = {4.6, 23.3, 52.7, 180, 563};      // gcc 3.1, 15.5, 35.1, 119, 247; CUDA 3.1, 11.7, 35.1, 120, 375
  const double bound_integral[5] = {5.2, 32.4, 237, 1545, 11280};  // gcc 3.5, 19, 158, 1030, 7520; CUDA 2.0, 21.6, 157, 973, 5550
  check_negbin_info(near, negbin_info_on_device(near, 1, 1), bound_series, "negbin1 series at the cut");
  check_negbin_info(near, negbin_info_on_device(near, 1, 2), bound_integral, "negbin1 integral at the cut");
}

TEST_CASE("distrib negbin1: distrib_expected_info takes the member") {
  const ld::negbin1_distrib d{3.5, 2.0};
  const auto a = ld::distrib_expected_info<0>(d);
  const auto b = d.expected_info();
  for (int i = 0; i < 3; ++i) CHECK(a[i] == b[i]);
  const auto a2 = ld::distrib_expected_info<2>(d);
  const auto b2 = d.expected_info_d2();
  for (int p = 0; p < 3; ++p)
    for (int k = 0; k <= 2; ++k) CHECK(a2.pair[p][k] == b2.pair[p][k]);
}
