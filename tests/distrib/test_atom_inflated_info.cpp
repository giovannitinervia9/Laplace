// The closed expected information of atom_mixture with every atom inflated over a discrete parent that
// has its own information (include/laplace/distrib/atom_mixture_info.hpp), orders 0 to 4, against the
// mpmath references of tools/reference/distrib_atom_inflated_info.py (from the definition, a sum over
// the support of truncated power series) and against the library's generic sum, inside a Kokkos kernel
// on the default execution space. Cells: poisson (3) with one atom at 0 (u = -2, 0, 3, 10) or at 2, and
// two atoms at 0 and 4, and off its support one atom at 2.5 or at -1 and two at 0 and 2.5; negbin2
// (2, 1.5) with one atom at 0 (u = -1, 2) and two at 0 and 1; betabinom (0.3, 0.2, 20) with one atom at 0,
// at 20 or at 25 (outside the support, where the parent has no mass), and two atoms at 0 and 25. Errors
// in eps of the largest component of the same parameter pair and order (of the same order when that pair
// is zero up to rounding). Set LAPLACE_PRINT_ERRORS=1 to print the worst by parent and order.
#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ld = laplace::distrib;

using infl_po1 = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated>;
using infl_po2 = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated, ld::atom_mode::inflated>;
using infl_nb1 = ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::inflated>;
using infl_nb2 = ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::inflated, ld::atom_mode::inflated>;
using infl_bb1 = ld::atom_mixture_distrib<ld::betabinom_distrib, ld::atom_mode::inflated>;
using infl_bb2 = ld::atom_mixture_distrib<ld::betabinom_distrib, ld::atom_mode::inflated, ld::atom_mode::inflated>;
static_assert(infl_po1::inflated_info_closed && infl_po2::inflated_info_closed && infl_nb1::inflated_info_closed &&
              infl_nb2::inflated_info_closed && infl_bb1::inflated_info_closed && infl_bb2::inflated_info_closed);
static_assert(!ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted>::inflated_info_closed);
static_assert(!ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated,
                                        ld::atom_mode::adjusted>::inflated_info_closed);

namespace {

constexpr int max_buf = 700;  // 10 pairs x (1 + 4 + 10 + 20 + 35) components, four parameters

struct infl_cell {
  int parent;  // 0 poisson, 1 negbin2, 2 betabinom
  int na;
  double p1, p2, n, c[2], u[2];
  std::vector<double> ref;  // orders 0 .. 4, each pair-major, as the file
  std::vector<int> korder;  // the order of each entry of ref
  std::vector<int> pair;
};

std::vector<infl_cell> read_infl_cells() {
  std::vector<infl_cell> cells;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_atom_inflated_info.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  std::string last;
  while (std::fgets(line, sizeof line, f)) {
    char par[8], a[64], b[64], c[160], u[160], v[64];
    int n, k, pr, comp;
    if (std::sscanf(line, "%7[^,],%63[^,],%63[^,],%d,%159[^,],%159[^,],%d,%d,%d,%63s", par, a, b, &n, c, u, &k, &pr,
                    &comp, v) != 10)
      continue;
    const std::string key = std::string(par) + a + b + std::to_string(n) + c + u;
    if (key != last) {
      infl_cell z{};
      z.parent = std::string(par) == "po" ? 0 : std::string(par) == "nb2" ? 1 : 2;
      z.p1 = std::strtod(a, nullptr), z.p2 = std::strtod(b, nullptr), z.n = n;
      char* p = c;
      for (z.na = 0; z.na < 2 && *p; ++z.na) {
        z.c[z.na] = std::strtod(p, &p);
        if (*p == ';') ++p;
      }
      p = u;
      for (int j = 0; j < z.na; ++j) {
        z.u[j] = std::strtod(p, &p);
        if (*p == ';') ++p;
      }
      cells.push_back(z);
      last = key;
    }
    cells.back().ref.push_back(std::strtod(v, nullptr));
    cells.back().korder.push_back(k);
    cells.back().pair.push_back(pr);
  }
  std::fclose(f);
  return cells;
}

}  // namespace

// orders 0 .. 4 of one law by the member (through distrib_expected_info) and by the generic sum, flat
// in the order of the reference file. Named functions with external linkage, called from the kernel
// below (not a lambda in a TEST_CASE: see the comment on gaussian3_kernel_case in test_gaussian3.cpp).
template <int K, class W>
LAPLACE_HD void infl_order(const W& w, double*& m, double*& g) {
  constexpr int P = W::n_params, NP = ld::sym_tensor<P, 2>::size;
  const auto a = ld::distrib_expected_info<K>(w);
  const auto b = ld::expected_info_by_integral<K, ld::generic_info_form<W>()>(w);
  if constexpr (K == 0) {
    for (int pr = 0; pr < NP; ++pr) *m++ = a[pr], *g++ = b[pr];
  } else {
    for (int pr = 0; pr < NP; ++pr)
      for (int c = 0; c < ld::sym_tensor<P, K>::size; ++c) *m++ = a.pair[pr][c], *g++ = b.pair[pr][c];
  }
}

template <class W>
LAPLACE_HD void infl_law(const W& w, double* m, double* g) {
  infl_order<0>(w, m, g);
  infl_order<1>(w, m, g);
  infl_order<2>(w, m, g);
  infl_order<3>(w, m, g);
  infl_order<4>(w, m, g);
}

LAPLACE_HD void infl_on_device(int parent, int na, double p1, double p2, double n, const double* c, const double* u,
                               double* m, double* g) {
  if (parent == 0 && na == 1) infl_law(infl_po1{.parent = {p1}, .atom_alr = {u[0]}, .point = {c[0]}}, m, g);
  else if (parent == 0) infl_law(infl_po2{.parent = {p1}, .atom_alr = {u[0], u[1]}, .point = {c[0], c[1]}}, m, g);
  else if (parent == 1 && na == 1) infl_law(infl_nb1{.parent = {p1, p2}, .atom_alr = {u[0]}, .point = {c[0]}}, m, g);
  else if (parent == 1)
    infl_law(infl_nb2{.parent = {p1, p2}, .atom_alr = {u[0], u[1]}, .point = {c[0], c[1]}}, m, g);
  else if (na == 1) infl_law(infl_bb1{.parent = {p1, p2, n}, .atom_alr = {u[0]}, .point = {c[0]}}, m, g);
  else infl_law(infl_bb2{.parent = {p1, p2, n}, .atom_alr = {u[0], u[1]}, .point = {c[0], c[1]}}, m, g);
}

void infl_cells_on_device(const std::vector<infl_cell>& cells, std::vector<double>& mem, std::vector<double>& gen) {
  const int nc = int(cells.size());
  Kokkos::View<double**, Kokkos::LayoutRight> par("par", nc, 9), m("m", nc, max_buf), g("g", nc, max_buf);
  auto hp = Kokkos::create_mirror_view(par);
  for (int i = 0; i < nc; ++i) {
    const auto& z = cells[i];
    const double row[9] = {double(z.parent), double(z.na), z.p1, z.p2, z.n, z.c[0], z.c[1], z.u[0], z.u[1]};
    for (int k = 0; k < 9; ++k) hp(i, k) = row[k];
  }
  Kokkos::deep_copy(par, hp);
  Kokkos::parallel_for(
      "atom_inflated_info", nc, KOKKOS_LAMBDA(const int i) {
        const double c[2] = {par(i, 5), par(i, 6)}, u[2] = {par(i, 7), par(i, 8)};
        infl_on_device(int(par(i, 0)), int(par(i, 1)), par(i, 2), par(i, 3), par(i, 4), c, u, &m(i, 0), &g(i, 0));
      });
  auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m);
  auto hg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g);
  mem.assign(nc * max_buf, 0.0), gen.assign(nc * max_buf, 0.0);
  for (int i = 0; i < nc; ++i)
    for (int k = 0; k < max_buf; ++k) mem[i * max_buf + k] = hm(i, k), gen[i * max_buf + k] = hg(i, k);
}

TEST_CASE("distrib atom_mixture: closed expected information of inflated atoms over a discrete parent") {
  const auto cells = read_infl_cells();
  REQUIRE(cells.size() == 16);
  std::vector<double> mem, gen;
  infl_cells_on_device(cells, mem, gen);
  // worst by parent (poisson, negbin2, betabinom) and order, against mpmath and against the generic sum
  // index 3: the betabinom cells with an atom outside the support, measured apart
  // index 4: the poisson cells with an atom off the support (at 2.5 or -1), measured apart
  double wm[5][5] = {}, wg[3][5] = {}, wr[3][5] = {}, wro[5] = {};
  // Bounds: 1.5 times the worse of the gcc and CUDA builds (2026-12-04, LAPLACE_PRINT_ERRORS), by order.
  // Against mpmath, worst over the three parents: gcc 11.3 19.8 19.8 30.7 40.4, CUDA 11.3 41.8 19.8 23.4
  // 34.1. Against the generic sum the difference is the generic sum's own error (betabinom: 443 180 109
  // 354 620 on gcc and 667 218 146 280 187 on CUDA against mpmath): worst 669 220 144 354 620
  const double bound_ref[5] = {17, 62.7, 29.7, 46.1, 60.6}, bound_gen[5] = {1004, 330, 216, 531, 930};
  // Atom outside the support (betabinom, atoms at 25, and at 0 and 25): gcc 4.8 16.5 16.4 38.5 560, CUDA 1.6
  // 44 13 38.5 140; the 560 is 7e-15 absolute on components that are exactly zero
  const double bound_off[5] = {7.2, 66, 24.6, 57.8, 840};
  // Atom off the support of poisson (at 2.5, at -1, and at 0 and 2.5; 2026-12-05): gcc 0.993 2.06 3.92 3.61
  // 3.28, CUDA 0.993 1.38 2.8 5.41 4.2
  const double bound_off_po[5] = {1.49, 3.09, 5.88, 8.12, 6.3};
  for (std::size_t i = 0; i < cells.size(); ++i) {
    const auto& z = cells[i];
    const int nr = int(z.ref.size());
    REQUIRE(nr <= max_buf);
    // the largest reference of each (order, pair), and of each order; a pair whose largest is below eps
    // of its order's is zero up to the references' rounding (the blocks that separate at an atom outside
    // the support, 1e-60 in the references) and is measured against its order's largest
    std::vector<double> big(nr, 0.0), bigk(nr, 0.0);
    for (int r = 0; r < nr; ++r)
      for (int s = 0; s < nr; ++s)
        if (z.korder[s] == z.korder[r]) {
          bigk[r] = std::fmax(bigk[r], std::fabs(z.ref[s]));
          if (z.pair[s] == z.pair[r]) big[r] = std::fmax(big[r], std::fabs(z.ref[s]));
        }
    for (int r = 0; r < nr; ++r) {
      const int k = z.korder[r];
      const double scale = big[r] >= 0x1p-52 * bigk[r] ? big[r] : bigk[r];
      const double em = std::fabs(mem[i * max_buf + r] - z.ref[r]) / (scale * 0x1p-52);
      const double eg = std::fabs(mem[i * max_buf + r] - gen[i * max_buf + r]) / (scale * 0x1p-52);
      const double er = std::fabs(gen[i * max_buf + r] - z.ref[r]) / (scale * 0x1p-52);
      // an atom outside the support: the closed route is measured apart, since the pairs of that atom are
      // small exact sums of larger terms; the generic sum is not compared there, its own error reaching
      // 1.28e4 eps at order 4 (numerics entry), which is not this test's
      const auto off = [&](double c) { return c < 0.0 || c != std::floor(c) || (z.parent == 2 && c > z.n); };
      const bool off_support = off(z.c[0]) || (z.na == 2 && off(z.c[1]));
      INFO("parent " << z.parent << " atoms " << z.na << " u0 " << z.u[0] << " order " << k << " entry " << r);
      if (off_support && z.parent == 0) {
        wm[4][k] = std::fmax(wm[4][k], em);
        wro[k] = std::fmax(wro[k], er);
        CHECK(em <= bound_off_po[k]);
      } else if (off_support) {
        wm[3][k] = std::fmax(wm[3][k], em);
        CHECK(em <= bound_off[k]);
      } else {
        wm[z.parent][k] = std::fmax(wm[z.parent][k], em);
        wg[z.parent][k] = std::fmax(wg[z.parent][k], eg);
        wr[z.parent][k] = std::fmax(wr[z.parent][k], er);
        CHECK(em <= bound_ref[k]);
        CHECK(eg <= bound_gen[k]);
      }
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    const char* name[3] = {"poisson", "negbin2", "betabinom"};
    for (int p = 0; p < 3; ++p) {
      std::printf("inflated info over %-9s against mpmath, eps by order 0-4:", name[p]);
      for (int k = 0; k < 5; ++k) std::printf(" %.3g", wm[p][k]);
      std::printf("; against the generic sum:");
      for (int k = 0; k < 5; ++k) std::printf(" %.3g", wg[p][k]);
      std::printf("; generic sum against mpmath:");
      for (int k = 0; k < 5; ++k) std::printf(" %.3g", wr[p][k]);
      std::printf("\n");
    }
    std::printf("inflated info over betabinom, atom outside the support, against mpmath, eps by order 0-4:");
    for (int k = 0; k < 5; ++k) std::printf(" %.3g", wm[3][k]);
    std::printf("\n");
    std::printf("inflated info over poisson, atom off the support, against mpmath, eps by order 0-4:");
    for (int k = 0; k < 5; ++k) std::printf(" %.3g", wm[4][k]);
    std::printf("; generic sum against mpmath:");
    for (int k = 0; k < 5; ++k) std::printf(" %.3g", wro[k]);
    std::printf("\n");
  }
}
