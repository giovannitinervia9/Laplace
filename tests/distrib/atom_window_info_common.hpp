// Shared by test_atom_window_info_bb_ii.cpp, test_atom_window_info_nb2_ai.cpp and
// test_atom_window_info_nb2_trunc.cpp: the expected information (orders 0 to AWI_MAX_ORDER) of one wrapped
// discrete law, as the library returns it (distrib_expected_info), and E[1], E[Y], computed inside Kokkos
// kernels on the default execution space against the mpmath references of
// tools/reference/distrib_atom_window_info.py (from the definition). One law per translation unit and one
// kernel per order, so that each device entry stays small. Errors are in eps of the largest reference
// component of the same order (E[1], E[Y]: in eps of the value).
#pragma once

#include <doctest/doctest.h>

#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace awi {

namespace ld = laplace::distrib;
using view2 = Kokkos::View<double**, Kokkos::LayoutRight>;

// q: p1, p2, n, L, c0, c1, u0, u1
struct cell {
  double q[8];
  std::vector<int> k;  // -1 for E[1], E[Y]
  std::vector<double> ref;
};

inline std::vector<cell> read_cells(const char* law) {
  std::vector<cell> cells;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_atom_window_info.csv", "r");
  REQUIRE(f != nullptr);
  char line[512], last[512] = "";
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    char name[16], a[64], b[64], c0[64], c1[64], u0[64], u1[64], v[64];
    int n, L, k, pr, comp;
    if (std::sscanf(line, "%15[^,],%63[^,],%63[^,],%d,%d,%63[^,],%63[^,],%63[^,],%63[^,],%d,%d,%d,%63s", name, a, b, &n,
                    &L, c0, c1, u0, u1, &k, &pr, &comp, v) != 13 ||
        std::strcmp(name, law) != 0)
      continue;
    char key[512];
    std::snprintf(key, sizeof key, "%s,%s,%d,%d,%s,%s,%s,%s", a, b, n, L, c0, c1, u0, u1);
    if (std::strcmp(key, last) != 0) {
      std::strcpy(last, key);
      cells.push_back({{std::strtod(a, nullptr), std::strtod(b, nullptr), double(n), double(L), std::strtod(c0, nullptr),
                        std::strtod(c1, nullptr), std::strtod(u0, nullptr), std::strtod(u1, nullptr)},
                       {},
                       {}});
    }
    cells.back().k.push_back(k);
    cells.back().ref.push_back(std::strtod(v, nullptr));
  }
  std::fclose(f);
  return cells;
}

// where order K starts in a row of the output: E[1], E[Y], then orders 0 .. K - 1 (P parameters)
template <int P>
constexpr int order_offset(int K) {
  int o = 2;
  for (int j = 0; j < K; ++j) o += ld::sym_tensor_size(P, 2) * (j == 0 ? 1 : ld::sym_tensor_size(P, j));
  return o;
}

// Named functions with external linkage launch the kernels (not a lambda in a TEST_CASE: see the comment
// on gaussian3_kernel_case in test_gaussian3.cpp). Law::make(q) builds the law from a parameter row.
template <class Law>
void expectation_kernel(view2 par, view2 out) {
  Kokkos::parallel_for("atom_window_info_E", par.extent(0), KOKKOS_LAMBDA(const int c) {
    const auto w = Law::make(&par(c, 0));
    out(c, 0) = ld::expectation_by_integral(w, [](double) { return 1.0; }).value;
    out(c, 1) = ld::expectation_by_integral(w, [](double y) { return y; }).value;
  });
}

// writes order K of the information, pair-major, from o on (outside the lambda: nvcc refuses a variable
// captured for the first time inside an if constexpr of an extended lambda)
template <int K, int P, class T>
LAPLACE_HD void write_order(const T& a, double* o) {
  constexpr int NP = ld::sym_tensor<P, 2>::size;
  if constexpr (K == 0) {
    for (int pr = 0; pr < NP; ++pr) *o++ = a[pr];
  } else {
    for (int pr = 0; pr < NP; ++pr)
      for (int j = 0; j < ld::sym_tensor<P, K>::size; ++j) *o++ = a.pair[pr][j];
  }
}

template <class Law, int K>
void order_kernel(view2 par, view2 out) {
  using W = decltype(Law::make(nullptr));
  constexpr int P = W::n_params;
  Kokkos::parallel_for("atom_window_info_order", par.extent(0), KOKKOS_LAMBDA(const int c) {
    const auto w = Law::make(&par(c, 0));
    write_order<K, P>(ld::distrib_expected_info<K>(w), &out(c, order_offset<P>(K)));
  });
}

template <class Law, int K, int MaxOrder>
void order_kernels(view2 par, view2 out) {
  if constexpr (K <= MaxOrder) {
    order_kernel<Law, K>(par, out);
    order_kernels<Law, K + 1, MaxOrder>(par, out);
  }
}

// Runs every cell of law, checks the errors against bound[0] (E[1], E[Y]) and bound[1 + k] (order k),
// and prints the worst errors when LAPLACE_PRINT_ERRORS is set.
template <class Law, int MaxOrder>
void check_law(const char* law, int n_cells, const double* bound) {
  using W = decltype(Law::make(nullptr));
  constexpr int P = W::n_params;
  constexpr int width = order_offset<P>(MaxOrder + 1);
  const auto cells = read_cells(law);
  REQUIRE(int(cells.size()) == n_cells);
  const int nc = int(cells.size());
  view2 par("par", nc, 8), out("out", nc, width);
  auto hp = Kokkos::create_mirror_view(par);
  for (int c = 0; c < nc; ++c)
    for (int j = 0; j < 8; ++j) hp(c, j) = cells[c].q[j];
  Kokkos::deep_copy(par, hp);
  expectation_kernel<Law>(par, out);
  order_kernels<Law, 0, MaxOrder>(par, out);
  Kokkos::fence();
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  double worst[1 + 5] = {};
  for (int c = 0; c < nc; ++c) {
    const auto& z = cells[c];
    double big[5] = {};
    for (std::size_t i = 0; i < z.ref.size(); ++i)
      if (z.k[i] >= 0) big[z.k[i]] = std::fmax(big[z.k[i]], std::fabs(z.ref[i]));
    int col = 0;
    for (std::size_t i = 0; i < z.ref.size(); ++i) {
      const int k = z.k[i];
      if (k > MaxOrder) break;
      const double scale = k < 0 ? std::fabs(z.ref[i]) : big[k];
      const double x = ho(c, col++);
      const double err = std::isfinite(x) ? std::fabs(x - z.ref[i]) / (scale * 0x1p-52) : INFINITY;
      worst[k + 1] = std::fmax(worst[k + 1], err);
      INFO(law << " cell " << c << " order " << k << " entry " << i << " value " << x << " reference " << z.ref[i]);
      CHECK(err <= bound[k + 1]);
    }
    REQUIRE(col == width);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    std::printf("atom window info %-9s against mpmath, eps: E %.3g, orders 0-%d:", law, worst[0], MaxOrder);
    for (int k = 0; k <= MaxOrder; ++k) std::printf(" %.3g", worst[k + 1]);
    std::printf("\n");
  }
}

}  // namespace awi
