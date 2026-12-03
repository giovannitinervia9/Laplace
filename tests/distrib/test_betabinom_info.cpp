// The expected information of betabinom (include/laplace/distrib/betabinom.hpp,
// betabinom_info.hpp) and its derivatives to order 4: every component against the mpmath
// references of tools/reference/distrib_betabinom_info.py (from the definition: the sum over the
// support of the score-form summand, differentiated by SymPy), computed inside a Kokkos kernel; the
// member against the generic sum over the support where both run; the dispatch of
// distrib_expected_info to the member; and the budget of the walk.
#include <doctest/doctest.h>

#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <vector>

namespace ld = laplace::distrib;

namespace {

struct bb_info_row {
  int K, pair, b;
  double mu, sigma, n, hi, lo;
};

std::vector<bb_info_row> read_bb_info_refs() {
  std::vector<bb_info_row> rows;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_betabinom_info.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    bb_info_row r;
    char a[64], s[64], c[64], d[64];
    int n;
    if (std::sscanf(line, "%63[^,],%63[^,],%d,%d,%d,%d,%63[^,],%63s", a, s, &n, &r.K, &r.pair, &r.b, c, d) != 8)
      continue;
    r.mu = std::strtod(a, nullptr), r.sigma = std::strtod(s, nullptr), r.n = n;
    r.hi = std::strtod(c, nullptr), r.lo = std::strtod(d, nullptr);
    rows.push_back(r);
  }
  std::fclose(f);
  return rows;
}

// one (mu, sigma, n, K) group of rows and the place of each of its rows in the output
struct bb_info_group {
  double mu, sigma, n;
  int K;
};

}  // namespace

// The 3 (K + 1) components of order K at (mu, sigma, n), pair-major, by the member (route 0) or by
// the generic sum over the support (route 1). A named function with external linkage, called from
// the kernel below (not a lambda in a TEST_CASE: see the comment on gaussian3_kernel_case in
// test_gaussian3.cpp).
template <int K>
LAPLACE_HD void betabinom_info_order(double mu, double sigma, double n, int route, double* out) {
  const ld::betabinom_distrib d{mu, sigma, n};
  if constexpr (K == 0) {
    const auto t = route == 0 ? d.expected_info() : ld::expected_info_by_integral<0, ld::info_form::score>(d);
    for (int p = 0; p < 3; ++p) out[p] = t[p];
  } else {
    const auto t = route == 0 ? d.template expected_info_dk<K>()
                              : ld::expected_info_by_integral<K, ld::info_form::score>(d);
    for (int p = 0; p < 3; ++p)
      for (int b = 0; b <= K; ++b) out[p * (K + 1) + b] = t.pair[p][b];
  }
}

LAPLACE_HD void betabinom_info_group(double mu, double sigma, double n, int K, int route, double* out) {
  switch (K) {
    case 0: betabinom_info_order<0>(mu, sigma, n, route, out); break;
    case 1: betabinom_info_order<1>(mu, sigma, n, route, out); break;
    case 2: betabinom_info_order<2>(mu, sigma, n, route, out); break;
    case 3: betabinom_info_order<3>(mu, sigma, n, route, out); break;
    default: betabinom_info_order<4>(mu, sigma, n, route, out); break;
  }
}

// every group evaluated once inside one kernel; out holds 15 values per group
std::vector<double> betabinom_info_on_device(const std::vector<bb_info_group>& groups, int route) {
  const int ng = int(groups.size());
  Kokkos::View<double**, Kokkos::LayoutRight> par("par", ng, 4), out("out", ng, 15);
  auto hp = Kokkos::create_mirror_view(par);
  for (int g = 0; g < ng; ++g)
    hp(g, 0) = groups[g].mu, hp(g, 1) = groups[g].sigma, hp(g, 2) = groups[g].n, hp(g, 3) = groups[g].K;
  Kokkos::deep_copy(par, hp);
  Kokkos::parallel_for(
      "betabinom_info", ng, KOKKOS_LAMBDA(const int g) {
        double v[15];
        betabinom_info_group(par(g, 0), par(g, 1), par(g, 2), int(par(g, 3)), route, v);
        const int m = 3 * (int(par(g, 3)) + 1);
        for (int k = 0; k < m; ++k) out(g, k) = v[k];
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> v(ng * 15);
  for (int g = 0; g < ng; ++g)
    for (int k = 0; k < 15; ++k) v[g * 15 + k] = h(g, k);
  return v;
}

namespace {

// the groups of the rows and, for each row, the index of its value in the kernel's output
std::vector<bb_info_group> groups_of(const std::vector<bb_info_row>& rows, std::vector<int>& at) {
  std::map<std::tuple<double, double, double, int>, int> idx;
  std::vector<bb_info_group> g;
  at.resize(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    const auto key = std::make_tuple(r.mu, r.sigma, r.n, r.K);
    auto it = idx.find(key);
    if (it == idx.end()) it = idx.emplace(key, int(g.size())).first, g.push_back({r.mu, r.sigma, r.n, r.K});
    at[i] = it->second * 15 + r.pair * (r.K + 1) + r.b;
  }
  return g;
}

}  // namespace

TEST_CASE("distrib betabinom: the expected information against mpmath, inside a kernel" * doctest::test_suite("slow")) {
  // slow: 56 s on the GPU (3.7 s on gcc), the cells at n = 1e5 dominating
  const auto rows = read_bb_info_refs();
  CHECK(rows.size() == 127 * 45);
  std::vector<int> at;
  const auto groups = groups_of(rows, at);
  const auto got = betabinom_info_on_device(groups, 0);
  // the error of each row in eps of the largest component of its (mu, sigma, n, K) group: every order
  // has genuine zeros (the odd derivatives in mu at mu = 1/2, every derivative in sigma at n = 1) and
  // components many orders below the largest at small sigma, whose relative error is printed beside
  // it. A reference below 1e-60 is such a zero carried by the evaluation at 400 bits as noise.
  // bounds: 1.5 times the worst of the gcc and CUDA builds (2026-12-03, LAPLACE_PRINT_ERRORS): 1.62,
  // 3.07, 3.55, 37.9, 8.91 eps on gcc; 1.62, 3.07, 3.64, 37.9, 7.3 on CUDA. The 37.9 at K = 3 is one
  // cell, (0.5, 100, 10), on a genuine zero (d^3 I_mumu / dmu^3 at mu = 1/2): with U-shaped masses the
  // two ends are walked as two segments of different lengths (0..4 and 10..5), so the terms at y
  // and n - y, about 4e3 times the largest component of the order, do not cancel exactly
  const double bound[5] = {2.5, 4.7, 5.5, 57.0, 13.4};
  std::map<std::tuple<double, double, double, int>, double> scale;
  for (const auto& r : rows) {
    auto& s = scale[{r.mu, r.sigma, r.n, r.K}];
    s = std::fmax(s, std::fabs(r.hi) < 1e-60 ? 0.0 : std::fabs(r.hi));
  }
  double worst[5] = {}, worst_rel[5] = {};
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    const double sc = scale[{r.mu, r.sigma, r.n, r.K}];
    const double ref = std::fabs(r.hi) < 1e-60 ? 0.0 : r.hi;
    const double err = ref == 0.0 ? std::fabs(got[at[i]]) : std::fabs((got[at[i]] - r.hi) - r.lo);
    INFO("mu " << r.mu << " sigma " << r.sigma << " n " << r.n << " K " << r.K << " pair " << r.pair << " b "
               << r.b << " got " << got[at[i]] << " ref " << r.hi);
    CHECK(std::isfinite(got[at[i]]));
    if (sc == 0.0) {  // every component of the order is zero (n = 1, derivatives in sigma)
      CHECK(err <= 1e-300);
      continue;
    }
    const double e = err / (sc * 0x1p-52);
    INFO(e << " eps of the order");
    worst[r.K] = std::fmax(worst[r.K], e);
    if (ref != 0.0) worst_rel[r.K] = std::fmax(worst_rel[r.K], err / (std::fabs(ref) * 0x1p-52));
    CHECK(e <= bound[r.K]);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    for (int K = 0; K <= 4; ++K)
      std::printf("betabinom information K %d: %.3g eps of the order, %.3g eps of the component\n", K, worst[K],
                  worst_rel[K]);
}

TEST_CASE("distrib betabinom: the member against the generic sum over the support" * doctest::test_suite("slow")) {
  // The cells of the reference grid with n <= 1000, where the generic sum (n^2 terms through
  // logpmf_dk) is affordable; both against the same mpmath values, the member within the bounds
  // above, the generic sum within its own accuracy, which reaches 2.4e4 eps of the order at
  // n = 1000 (the shift sums of logpmf_dk at large sigma): the two agree within 1e-10 of the order.
  // Slow: 36 s on the GPU (0.6 s on gcc).
  std::vector<bb_info_row> rows;
  for (const auto& r : read_bb_info_refs())
    if (r.n <= 1000) rows.push_back(r);
  CHECK(rows.size() == 59 * 45);
  std::vector<int> at;
  const auto groups = groups_of(rows, at);
  const auto walk = betabinom_info_on_device(groups, 0);
  const auto sum = betabinom_info_on_device(groups, 1);
  std::map<std::tuple<double, double, double, int>, double> scale;
  for (const auto& r : rows) {
    auto& s = scale[{r.mu, r.sigma, r.n, r.K}];
    s = std::fmax(s, std::fabs(r.hi));
  }
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    const double sc = scale[{r.mu, r.sigma, r.n, r.K}];
    INFO("mu " << r.mu << " sigma " << r.sigma << " n " << r.n << " K " << r.K << " pair " << r.pair << " b "
               << r.b << " walk " << walk[at[i]] << " sum " << sum[at[i]]);
    CHECK(std::fabs(walk[at[i]] - sum[at[i]]) <= 1e-10 * sc + 1e-300);
  }
}

TEST_CASE("distrib betabinom: distrib_expected_info takes the member") {
  const ld::betabinom_distrib d{0.3, 0.7, 25.0};
  const auto a = ld::distrib_expected_info<0>(d);
  const auto b = d.expected_info();
  for (int i = 0; i < 3; ++i) CHECK(a[i] == b[i]);
  const auto a2 = ld::distrib_expected_info<2>(d);
  const auto b2 = d.expected_info_d2();
  for (int p = 0; p < 3; ++p)
    for (int k = 0; k <= 2; ++k) CHECK(a2.pair[p][k] == b2.pair[p][k]);
}

TEST_CASE("distrib betabinom: the walk past its budget") {
  // more than 2 discrete_sweep_max_terms masses: not started, every component NaN, as the generic sum
  const double n = 2.0 * double(ld::detail_generic::discrete_sweep_max_terms) + 1.0;
  const ld::betabinom_distrib d{0.3, 0.01, n};
  const auto t0 = d.expected_info();
  for (int i = 0; i < 3; ++i) CHECK(std::isnan(t0[i]));
  const auto t2 = d.expected_info_d2();
  for (int p = 0; p < 3; ++p)
    for (int k = 0; k <= 2; ++k) CHECK(std::isnan(t2.pair[p][k]));
  // at the budget itself the walk runs
  const ld::betabinom_distrib e{0.3, 0.01, 2.0 * double(ld::detail_generic::discrete_sweep_max_terms)};
  CHECK(std::isfinite(e.expected_info()[0]));
}
