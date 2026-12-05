// The generic discrete cumulative routes at the edges of an adjusted atom (include/laplace/distrib/
// generic_cdf.hpp): a walk that meets an atom whose mass underflows to zero against the centre, and a
// walk that starts on an atom far below the parent's mass there. atom_mixture<poisson (30), adjusted>,
// log F and log(1 - F) and their derivatives of orders 1 to 4 in (mu, u), against references from the
// definition (tools/reference/distrib_generic_cdf_atom_edges.py, mpmath at 200 bits), inside a Kokkos
// kernel on the default execution space. Error in eps of the largest reference of the same cell, side
// and order. Set LAPLACE_PRINT_ERRORS=1 to print the worst by order.
#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ld = laplace::distrib;

namespace {

constexpr int edge_values = 15;  // orders 0 .. 4: 1 + 2 + 3 + 4 + 5

struct edge_cell {
  double c, u, y;
  int upper;
  std::vector<double> ref;
  std::vector<int> korder;
};

std::vector<edge_cell> read_edge_cells() {
  std::vector<edge_cell> cells;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_generic_cdf_atom_edges.csv", "r");
  REQUIRE(f != nullptr);
  char line[256], v[64];
  double c, u, y;
  int side, k, comp;
  while (std::fgets(line, sizeof line, f)) {
    if (std::sscanf(line, "%lf,%lf,%lf,%d,%d,%d,%63s", &c, &u, &y, &side, &k, &comp, v) != 7) continue;
    if (cells.empty() || cells.back().c != c || cells.back().u != u || cells.back().y != y || cells.back().upper != side)
      cells.push_back({c, u, y, side, {}, {}});
    cells.back().ref.push_back(std::strtod(v, nullptr));
    cells.back().korder.push_back(k);
  }
  std::fclose(f);
  return cells;
}

}  // namespace

using edge_law = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted>;

template <int K>
LAPLACE_HD void edge_order(const edge_law& w, double y, bool upper, double*& o) {
  const auto t = upper ? ld::distrib_log_ccdf_dk<K>(w, y) : ld::distrib_log_cdf_dk<K>(w, y);
  for (int b = 0; b <= K; ++b) *o++ = t[b];
}

// one cell and side, flat in the order of the reference file; a named function with external linkage,
// called from the kernel below (not a lambda in a TEST_CASE: see test_gaussian3.cpp)
LAPLACE_HD void edge_on_device(double c, double u, double y, bool upper, double* o) {
  const edge_law w{.parent = ld::poisson_distrib{30.0}, .atom_alr = {u}, .point = {c}};
  *o++ = upper ? ld::distrib_log_ccdf(w, y) : ld::distrib_log_cdf(w, y);
  edge_order<1>(w, y, upper, o);
  edge_order<2>(w, y, upper, o);
  edge_order<3>(w, y, upper, o);
  edge_order<4>(w, y, upper, o);
}

void edge_cells_on_device(const std::vector<edge_cell>& cells, std::vector<double>& out) {
  const int nc = int(cells.size());
  Kokkos::View<double**, Kokkos::LayoutRight> par("par", nc, 4), res("res", nc, edge_values);
  auto hp = Kokkos::create_mirror_view(par);
  for (int i = 0; i < nc; ++i) hp(i, 0) = cells[i].c, hp(i, 1) = cells[i].u, hp(i, 2) = cells[i].y, hp(i, 3) = cells[i].upper;
  Kokkos::deep_copy(par, hp);
  Kokkos::parallel_for(
      "cdf_atom_edges", nc, KOKKOS_LAMBDA(const int i) {
        edge_on_device(par(i, 0), par(i, 1), par(i, 2), par(i, 3) != 0.0, &res(i, 0));
      });
  auto hr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), res);
  out.assign(nc * edge_values, 0.0);
  for (int i = 0; i < nc; ++i)
    for (int k = 0; k < edge_values; ++k) out[i * edge_values + k] = hr(i, k);
}

TEST_CASE("distrib generic cdf: walks at the edges of an adjusted atom") {
  const auto cells = read_edge_cells();
  REQUIRE(cells.size() == 12);
  std::vector<double> out;
  edge_cells_on_device(cells, out);
  // Bounds: 1.5 times the worse of the gcc and CUDA builds, by order 0-4 (2026-12-05, LAPLACE_PRINT_ERRORS):
  // gcc 3.94 4.87 7.21 49.4 124, CUDA build 3.94 4.87 7.21 36.5 105
  const double bound[5] = {5.91, 7.31, 10.8, 74.1, 186};
  double worst[5] = {};
  for (std::size_t i = 0; i < cells.size(); ++i) {
    const auto& z = cells[i];
    REQUIRE(z.ref.size() == std::size_t(edge_values));
    double big[5] = {};
    for (int r = 0; r < edge_values; ++r) big[z.korder[r]] = std::fmax(big[z.korder[r]], std::fabs(z.ref[r]));
    for (int r = 0; r < edge_values; ++r) {
      const int k = z.korder[r];
      const double e = std::fabs(out[i * edge_values + r] - z.ref[r]) / (big[k] * 0x1p-52);
      worst[k] = std::fmax(worst[k], e);
      INFO("atom " << z.c << " u " << z.u << " y " << z.y << " upper " << z.upper << " order " << k << " entry " << r);
      CHECK(e <= bound[k]);
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    std::printf("cdf at the edges of an adjusted atom, eps by order 0-4:");
    for (int k = 0; k < 5; ++k) std::printf(" %.3g", worst[k]);
    std::printf("\n");
  }
}
