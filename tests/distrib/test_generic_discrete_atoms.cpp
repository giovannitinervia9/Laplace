// The generic discrete expectation over a law whose atom lies beyond the sweeps from the parent's
// centre (include/laplace/distrib/generic_expectation.hpp, the atom points a sweep did not reach):
// atom_mixture with one atom at 0, adjusted or inflated, over betabinom (0.3, 0.01, 1000), whose mass
// sits near 300, at u = -3, 0, 3; and over negbin2 (0.5, 1), where the sweep reaches the atom, so that
// it must not be counted twice. Both routes, the scalar expectation (E[Y], E[Y^2], and E[1] and
// E[1 / (1 + Y)], whose integrands are not zero at the atom, so that they alone see whether the scalar
// route adds the atom, misses it or adds it twice) and the vector one
// (the expected information in the score form), against the mpmath references of
// tools/reference/distrib_generic_discrete_atoms.py (from the definition), inside a Kokkos kernel.
#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace ld = laplace::distrib;

namespace {

// one wrapper cell: mode 0 adjusted, 1 inflated; parent 0 betabinom, 1 negbin2; the 8 references
// (E[Y], E[Y^2], E[1], E[1 / (1 + Y)], then the information's upper triangle) in the order of the file
struct atom_cell {
  int mode, parent;
  double p1, p2, n, u;
  double ref[10];
};

std::vector<atom_cell> read_atom_cells() {
  std::vector<atom_cell> cells;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_generic_discrete_atoms.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  int k = 0;
  while (std::fgets(line, sizeof line, f)) {
    char mode[8], par[8], a[64], b[64], u[64], what[16], v[64];
    int n, i, j;
    if (std::sscanf(line, "%7[^,],%7[^,],%63[^,],%63[^,],%d,%63[^,],%15[^,],%d,%d,%63s", mode, par, a, b, &n, u, what,
                    &i, &j, v) != 10)
      continue;
    if (std::string(what) == "mean") {
      cells.push_back({std::string(mode) == "infl", std::string(par) == "nb2", std::strtod(a, nullptr),
                       std::strtod(b, nullptr), double(n), std::strtod(u, nullptr), {}});
      k = 0;
    }
    cells.back().ref[k++] = std::strtod(v, nullptr);
  }
  std::fclose(f);
  return cells;
}

}  // namespace

// The 8 quantities of one cell by the generic routes. A named function with external linkage, called
// from the kernel below (not a lambda in a TEST_CASE: see the comment on gaussian3_kernel_case in
// test_gaussian3.cpp).
template <class P, ld::atom_mode M>
LAPLACE_HD void atom_cell_generic(const P& parent, double u, double* out) {
  const ld::atom_mixture_distrib<P, M> w{.parent = parent, .atom_alr = {u}, .point = {0.0}};
  out[0] = ld::expectation_by_integral(w, [](double y) { return y; }).value;
  out[1] = ld::expectation_by_integral(w, [](double y) { return y * y; }).value;
  out[2] = ld::expectation_by_integral(w, [](double) { return 1.0; }).value;
  out[3] = ld::expectation_by_integral(w, [](double y) { return 1.0 / (1.0 + y); }).value;
  const auto I = ld::expected_info_by_integral<0, ld::info_form::score>(w);
  for (int k = 0; k < 6; ++k) out[4 + k] = I[k];
}

LAPLACE_HD void atom_cell_on_device(int mode, int parent, double p1, double p2, double n, double u, double* out) {
  if (parent == 0) {
    const ld::betabinom_distrib d{p1, p2, n};
    if (mode == 0) atom_cell_generic<ld::betabinom_distrib, ld::atom_mode::adjusted>(d, u, out);
    else atom_cell_generic<ld::betabinom_distrib, ld::atom_mode::inflated>(d, u, out);
  } else {
    const ld::negbin2_distrib d{p1, p2};
    if (mode == 0) atom_cell_generic<ld::negbin2_distrib, ld::atom_mode::adjusted>(d, u, out);
    else atom_cell_generic<ld::negbin2_distrib, ld::atom_mode::inflated>(d, u, out);
  }
}

std::vector<double> atom_cells_on_device(const std::vector<atom_cell>& cells) {
  const int nc = int(cells.size());
  Kokkos::View<double**, Kokkos::LayoutRight> par("par", nc, 6), out("out", nc, 10);
  auto hp = Kokkos::create_mirror_view(par);
  for (int c = 0; c < nc; ++c) {
    hp(c, 0) = cells[c].mode, hp(c, 1) = cells[c].parent, hp(c, 2) = cells[c].p1, hp(c, 3) = cells[c].p2;
    hp(c, 4) = cells[c].n, hp(c, 5) = cells[c].u;
  }
  Kokkos::deep_copy(par, hp);
  Kokkos::parallel_for(
      "atom_cells", nc, KOKKOS_LAMBDA(const int c) {
        double v[10];
        atom_cell_on_device(int(par(c, 0)), int(par(c, 1)), par(c, 2), par(c, 3), par(c, 4), par(c, 5), v);
        for (int k = 0; k < 10; ++k) out(c, k) = v[k];
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> v(nc * 10);
  for (int c = 0; c < nc; ++c)
    for (int k = 0; k < 10; ++k) v[c * 10 + k] = h(c, k);
  return v;
}

TEST_CASE("distrib generic: the discrete expectation adds an atom its sweeps do not reach, once") {
  const auto cells = read_atom_cells();
  CHECK(cells.size() == 12);
  const auto got = atom_cells_on_device(cells);
  // errors in eps of the reference for the four scalar expectations, and of the largest information
  // component for the information (the u row is exactly zero across the blocks for the adjusted atom).
  // Bounds: 1.5 times the worst of the gcc and CUDA builds (2026-12-03, LAPLACE_PRINT_ERRORS): scalar
  // expectations 8.2 eps on gcc and 8.96 on CUDA (the moments; E[1] and E[1 / (1 + Y)] within them),
  // information 7.22 and 6.47. Before the repair the information at the betabinom cells was off by 2.7e11
  // eps, and E[1] there would miss the atom's mass pi0 in the scalar route
  const double bound_moment = 13.4, bound_info = 10.9;
  double worst_moment = 0.0, worst_info = 0.0;
  for (std::size_t c = 0; c < cells.size(); ++c) {
    const auto& z = cells[c];
    double big = 0.0;
    for (int k = 4; k < 10; ++k) big = std::fmax(big, std::fabs(z.ref[k]));
    for (int k = 0; k < 10; ++k) {
      const double x = got[c * 10 + k], scale = k < 4 ? std::fabs(z.ref[k]) : big;
      const double e = std::fabs(x - z.ref[k]) / (scale * 0x1p-52);
      INFO((z.mode ? "inflated" : "adjusted") << " over " << (z.parent ? "negbin2" : "betabinom") << " (" << z.p1
                                              << ", " << z.p2 << ", " << z.n << ") u " << z.u << " quantity " << k
                                              << " got " << x << " ref " << z.ref[k] << " (" << e << " eps)");
      CHECK(std::isfinite(x));
      if (k < 4) {
        worst_moment = std::fmax(worst_moment, e);
        CHECK(e <= bound_moment);
      } else {
        worst_info = std::fmax(worst_info, e);
        CHECK(e <= bound_info);
      }
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    std::printf("discrete atoms: scalar expectations %.3g eps, information %.3g eps of the largest component\n", worst_moment,
                worst_info);
}
