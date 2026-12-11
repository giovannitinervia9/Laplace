// Shared by test_poisson_mixture_cdf_negbin2.cpp, _negbin1.cpp and _pig.cpp: the derivatives of log F and
// log(1 - F) in the parameters of a Poisson mixture, as the library returns them (distrib_log_cdf_dk and
// distrib_log_ccdf_dk, which take the law's members: the quadrature over the mixing law where the generic
// sum's walk is long and k >= mu, the generic sum otherwise), computed inside Kokkos kernels on the default
// execution space against the mpmath references of tools/reference/distrib_poisson_mixture_cdf.py (from
// the definition). One law per translation unit and one kernel per order. The error of an order is the
// largest error over its components in eps of the largest reference component of that order.
#pragma once

#include <doctest/doctest.h>

#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/poisson_mixture_cdf.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace pmc {

namespace ld = laplace::distrib;
using view2 = Kokkos::View<double**, Kokkos::LayoutRight>;

struct cell {
  int upper, k;
  double mu, q;
  double ref[28];  // orders 1..6, K + 1 components each, at K (K + 1) / 2 - 1 + s; NaN where absent
};

constexpr int order_offset(int K) { return (K * (K + 1)) / 2 - 1; }

inline std::vector<cell> read_cells(int law) {
  std::vector<cell> cells;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_poisson_mixture_cdf.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    int lw, up, k, K, s;
    char hi[64], lo[64], mu[64], q[64];
    if (std::sscanf(line, "%d,%d,%d,%d,%d,%63[^,],%63[^,],%63[^,],%63s", &lw, &up, &k, &K, &s, hi, lo, mu, q) != 9 ||
        lw != law)
      continue;
    const double m = std::strtod(mu, nullptr), qq = std::strtod(q, nullptr);
    if (cells.empty() || cells.back().upper != up || cells.back().k != k || cells.back().mu != m || cells.back().q != qq) {
      cells.push_back({up, k, m, qq, {}});
      for (double& r : cells.back().ref) r = NAN;
    }
    cells.back().ref[order_offset(K) + s] = std::strtod(hi, nullptr) + std::strtod(lo, nullptr);
  }
  std::fclose(f);
  return cells;
}

// Named functions with external linkage launch the kernels (not a lambda in a TEST_CASE: see the comment on
// gaussian3_kernel_case in test_gaussian3.cpp). Law::make(mu, q) builds the law.
template <class Law, int K>
void order_kernel(view2 par, view2 out) {
  Kokkos::parallel_for("poisson_mixture_cdf_order", par.extent(0), KOKKOS_LAMBDA(const int c) {
    const auto d = Law::make(par(c, 0), par(c, 1));
    const double y = par(c, 3);
    const auto t = par(c, 2) != 0.0 ? ld::distrib_log_ccdf_dk<K>(d, y) : ld::distrib_log_cdf_dk<K>(d, y);
    for (int s = 0; s <= K; ++s) out(c, order_offset(K) + s) = t[s];
  });
}

template <class Law, int K, int MaxOrder>
void order_kernels(view2 par, view2 out) {
  if constexpr (K <= MaxOrder) {
    order_kernel<Law, K>(par, out);
    order_kernels<Law, K + 1, MaxOrder>(par, out);
  }
}

// Whether the law's members take the quadrature at this cell: the library's own rule.
template <class Law>
bool takes_mixture(const cell& z) {
  using D = decltype(Law::make(0.0, 0.0));
  const D d = Law::make(z.mu, z.q);
  double w[1], r[1];
  d.template poisson_mixing_shape_dk<0>(w, r);
  const double walk = ld::detail_poisson_mixture::predicted_walk(ld::detail_poisson_mixture::mixing_rate<D::poisson_mixing_law>(r[0]));
  return z.k >= z.mu && walk > D::poisson_mixing_walk_cut;
}

// Runs every cell of the law at orders 1..MaxOrder and checks each order against bound_m[K - 1] on the cells
// the rule sends to the quadrature and bound_g[K - 1] on those left to the generic sum. limited(z) marks
// cells where the quadrature is outside its bounds by a known limit: checked at orders 1 and 2 only.
// LAPLACE_PRINT_ERRORS prints the worst errors (and those of the limited cells at every order).
template <class Law, int MaxOrder, class Limited>
void check_law(int law, const char* name, int n_cells, const double* bound_m, const double* bound_g, Limited limited) {
  const auto cells = read_cells(law);
  REQUIRE(int(cells.size()) == n_cells);
  const int nc = int(cells.size());
  view2 par("par", nc, 4), out("out", nc, order_offset(MaxOrder + 1));
  auto hp = Kokkos::create_mirror_view(par);
  for (int c = 0; c < nc; ++c) {
    hp(c, 0) = cells[c].mu;
    hp(c, 1) = cells[c].q;
    hp(c, 2) = cells[c].upper;
    hp(c, 3) = cells[c].k;
  }
  Kokkos::deep_copy(par, hp);
  order_kernels<Law, 1, MaxOrder>(par, out);
  Kokkos::fence();
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  double worst_m[6] = {}, worst_g[6] = {}, worst_l[6] = {};
  int n_m = 0, n_l = 0;
  for (int c = 0; c < nc; ++c) {
    const auto& z = cells[c];
    const bool m = takes_mixture<Law>(z), lim = m && limited(z);
    n_m += m;
    n_l += lim;
    for (int K = 1; K <= MaxOrder; ++K) {
      double big = 0.0, err = 0.0;
      for (int s = 0; s <= K; ++s)
        if (std::isfinite(z.ref[order_offset(K) + s])) big = std::fmax(big, std::fabs(z.ref[order_offset(K) + s]));
      for (int s = 0; s <= K; ++s) {
        const double r = z.ref[order_offset(K) + s], x = ho(c, order_offset(K) + s);
        if (!std::isfinite(r)) continue;
        err = std::fmax(err, std::isfinite(x) ? std::fabs(x - r) / (big * 0x1p-52) : INFINITY);
      }
      double& w = lim ? worst_l[K - 1] : (m ? worst_m[K - 1] : worst_g[K - 1]);
      w = std::fmax(w, err);
      if (lim && K > 2) continue;
      INFO(name << " cell " << c << " upper " << z.upper << " k " << z.k << " mu " << z.mu << " q " << z.q << " order "
                << K << (m ? " (quadrature)" : " (generic sum)"));
      CHECK(err <= (m ? bound_m[K - 1] : bound_g[K - 1]));
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    std::printf("poisson mixture cdf %-7s %d cells (%d quadrature, %d of them limited), eps by order:\n", name, nc, n_m,
                n_l);
    const double* w3[3] = {worst_m, worst_g, worst_l};
    const char* lab[3] = {"quadrature", "generic sum", "limited"};
    for (int i = 0; i < 3; ++i) {
      std::printf("  %-11s", lab[i]);
      for (int K = 1; K <= MaxOrder; ++K) std::printf(" %.3g", w3[i][K - 1]);
      std::printf("\n");
    }
  }
}

// The quadrature's panel guard: at a cell whose window or tail would take more than 4096 panels (an
// infinite end among them, where the cast of the count to int differs between the host and the device),
// every component of the route is NaN, on both sides, inside a kernel.
template <class Law>
void guard_kernel(view2 par, view2 out) {
  Kokkos::parallel_for("poisson_mixture_cdf_guard", par.extent(0), KOKKOS_LAMBDA(const int c) {
    const auto d = Law::make(par(c, 0), par(c, 1));
    const double y = par(c, 3);
    const auto t = par(c, 2) != 0.0 ? ld::log_ccdf_dk_by_poisson_mixture<2>(d, y) : ld::log_cdf_dk_by_poisson_mixture<2>(d, y);
    for (int s = 0; s <= 2; ++s) out(c, s) = t[s];
  });
}

template <class Law>
void check_guard(double mu, double q, double k) {
  view2 par("par", 2, 4), out("out", 2, 3);
  auto hp = Kokkos::create_mirror_view(par);
  for (int c = 0; c < 2; ++c) {
    hp(c, 0) = mu;
    hp(c, 1) = q;
    hp(c, 2) = c;
    hp(c, 3) = k;
  }
  Kokkos::deep_copy(par, hp);
  guard_kernel<Law>(par, out);
  Kokkos::fence();
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int c = 0; c < 2; ++c)
    for (int s = 0; s <= 2; ++s) {
      INFO("guard mu " << mu << " q " << q << " k " << k << " upper " << c << " component " << s << " value " << ho(c, s));
      CHECK(std::isnan(ho(c, s)));
    }
}

}  // namespace pmc
