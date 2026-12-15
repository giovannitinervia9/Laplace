// The expected information of truncated_distrib (y >= L) and of atom_mixture_distrib with every atom
// adjusted, over poisson and negbin2, whose own information takes no sum over the support
// (include/laplace/distrib/removed_points_info.hpp), orders 0 to 4, against the mpmath references of
// tools/reference/distrib_removed_points_info.py (from the definition, a sum over the support of
// truncated power series), inside a Kokkos kernel on the default execution space. The cells lie inside the
// closed route's region and on both sides of the cut A = 10 (mu = mu* (1 -+ 0.01) along lines that cross
// it), where the closed form gives way to the generic sum; each cell's route is read on the host from the
// ratio A, and a cell beyond the cut must equal the generic sum (within 4 eps). The bounds are on errors in eps
// of the largest component of the same order; the errors in eps of the largest component of the same
// parameter pair, much larger on negbin2's pair (mu, theta) just under the cut, are printed only (numerics
// entry). Set LAPLACE_PRINT_ERRORS=1 to print the worst by wrapper, parent, route and order. The kernels
// are in test_removed_points_info_<law>.cpp, one law type per translation unit, so that no compilation of this
// test holds every law.
#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/truncated.hpp>
#include "removed_points_info_common.hpp"
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// declared on the parents whose information takes no sum over the support, and only on those
template <class W>
concept rp_has_member = requires(const W w) { w.expected_info(); };
static_assert(rp_has_member<rp_tpo> && rp_has_member<rp_tnb> && rp_has_member<rp_apo1> && rp_has_member<rp_anb2>);
static_assert(!rp_has_member<ld::truncated_distrib<ld::betabinom_distrib>>);
static_assert(!rp_has_member<ld::atom_mixture_distrib<ld::betabinom_distrib, ld::atom_mode::adjusted>>);
static_assert(!rp_has_member<ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated,
                                                      ld::atom_mode::adjusted>>);

namespace {

constexpr int rp_max_buf = 700;  // 10 pairs x (1 + 4 + 10 + 20 + 35) components, four parameters

struct rp_cell {
  int wrapper;  // 0 truncation, 1 adjusted atoms
  int parent;   // 0 poisson, 1 negbin2
  int na;
  double p1, p2, L, c[2], u[2];
  std::vector<double> ref;  // orders 0 .. 4, each pair-major, as the file
  std::vector<int> korder;
  std::vector<int> pair;
};

std::vector<rp_cell> read_rp_cells() {
  std::vector<rp_cell> cells;
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_removed_points_info.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  std::string last;
  while (std::fgets(line, sizeof line, f)) {
    char wr[8], par[8], a[64], b[64], c[160], u[160], v[64];
    int L, k, pr, comp;
    if (std::sscanf(line, "%7[^,],%7[^,],%63[^,],%63[^,],%d,%159[^,],%159[^,],%d,%d,%d,%63s", wr, par, a, b, &L, c, u,
                    &k, &pr, &comp, v) != 11)
      continue;
    const std::string key = std::string(wr) + par + a + b + std::to_string(L) + c + u;
    if (key != last) {
      rp_cell z{};
      z.wrapper = std::string(wr) == "trunc" ? 0 : 1;
      z.parent = std::string(par) == "po" ? 0 : 1;
      z.p1 = std::strtod(a, nullptr), z.p2 = std::strtod(b, nullptr), z.L = L;
      if (z.wrapper == 1) {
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

void rp_cells_on_device(const std::vector<rp_cell>& cells, std::vector<double>& mem, std::vector<double>& gen) {
  const int nc = int(cells.size());
  Kokkos::View<double**, Kokkos::LayoutRight> par("par", nc, 10), m("m", nc, rp_max_buf), g("g", nc, rp_max_buf);
  auto hp = Kokkos::create_mirror_view(par);
  for (int i = 0; i < nc; ++i) {
    const auto& z = cells[i];
    const double row[10] = {double(z.wrapper), double(z.parent), double(z.na), z.p1, z.p2, z.L,
                            z.c[0],           z.c[1],           z.u[0],       z.u[1]};
    for (int k = 0; k < 10; ++k) hp(i, k) = row[k];
  }
  Kokkos::deep_copy(par, hp);
  rp_launch_tpo(par, m, g);
  rp_launch_tnb(par, m, g);
  rp_launch_apo1(par, m, g);
  rp_launch_apo2(par, m, g);
  rp_launch_anb1(par, m, g);
  rp_launch_anb2(par, m, g);
  auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m);
  auto hg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g);
  mem.assign(nc * rp_max_buf, 0.0), gen.assign(nc * rp_max_buf, 0.0);
  for (int i = 0; i < nc; ++i)
    for (int k = 0; k < rp_max_buf; ++k) mem[i * rp_max_buf + k] = hm(i, k), gen[i * rp_max_buf + k] = hg(i, k);
}

// whether the closed route applies to a cell (A <= 10), read on the host the way the members read it
bool rp_closed(const rp_cell& z) {
  namespace rm = ld::detail_removed_info;
  const auto check = [](const auto& d, const double* pts, int n, double R) {
    ld::expected_info_result<std::decay_t<decltype(d)>::n_params, 0> o;
    return rm::removed_info<0>(d, pts, n, R, nullptr, o);
  };
  double pts[64];
  int n = 0;
  if (z.wrapper == 0) {
    for (; n < int(z.L); ++n) pts[n] = n;
  } else {
    for (; n < z.na; ++n) pts[n] = z.c[n];
  }
  const auto go = [&](const auto& d) {
    if (z.wrapper == 1 || n <= 1) return check(d, pts, n, std::nan(""));
    const ld::truncated_distrib<std::decay_t<decltype(d)>> t{.parent = d, .lower = z.L, .upper = ld::distrib_infinity};
    return check(d, pts, n, std::exp(t.log_norm()));
  };
  return z.parent == 0 ? go(ld::poisson_distrib{z.p1}) : go(ld::negbin2_distrib{z.p1, z.p2});
}

TEST_CASE("distrib truncated and adjusted atoms: closed expected information off removed points") {
  const auto cells = read_rp_cells();
  REQUIRE(cells.size() == 42);
  std::vector<double> mem, gen;
  rp_cells_on_device(cells, mem, gen);
  // worst by wrapper (truncation, adjusted), parent (poisson, negbin2), route (closed, generic) and order
  double w[2][2][2][5] = {}, wo[2][2][2][5] = {};
  int nroute[2] = {};
  // Bounds: 1.5 times the worse of the gcc and CUDA builds, by route and order, in eps of the order's
  // largest component (2026-12-08, LAPLACE_PRINT_ERRORS). Closed: gcc 21.4 62.5 208 294 775, CUDA 25.7 98.3
  // 333 755 1160 (both worst on the truncated poisson at orders 1 to 4). Generic: gcc 15.2 20.2 31.4 40.9
  // 54.6, CUDA 13.4 18.3 33.9 43.1 51.8.
  const double bound[2][5] = {{38.6, 147, 500, 1133, 1740}, {22.8, 30.3, 50.9, 64.7, 81.9}};
  for (std::size_t i = 0; i < cells.size(); ++i) {
    const auto& z = cells[i];
    const int nr = int(z.ref.size()), route = rp_closed(z) ? 0 : 1;
    ++nroute[route];
    REQUIRE(nr <= rp_max_buf);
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
      const double em = std::fabs(mem[i * rp_max_buf + r] - z.ref[r]) / (scale * 0x1p-52);
      const double eo = std::fabs(mem[i * rp_max_buf + r] - z.ref[r]) / (bigk[r] * 0x1p-52);
      wo[z.wrapper][z.parent][route][k] = std::fmax(wo[z.wrapper][z.parent][route][k], eo);
      w[z.wrapper][z.parent][route][k] = std::fmax(w[z.wrapper][z.parent][route][k], em);
      INFO("wrapper " << z.wrapper << " parent " << z.parent << " p " << z.p1 << " " << z.p2 << " L " << z.L
                      << " route " << route << " order " << k << " entry " << r);
      CHECK(eo <= bound[route][k]);
      // the generic sum itself: bit for bit on the host; on the device nvcc contracts the two inlined copies
      // differently, and the last bits may differ
      if (route == 1) CHECK(std::fabs(mem[i * rp_max_buf + r] - gen[i * rp_max_buf + r]) <= 4.0 * 0x1p-52 * bigk[r]);
    }
  }
  // both routes are exercised
  CHECK(nroute[0] > 0);
  CHECK(nroute[1] > 0);
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    const char* wn[2] = {"truncated", "adjusted"};
    const char* pn[2] = {"poisson", "negbin2"};
    const char* rn[2] = {"closed", "generic"};
    std::printf("removed points info: %d cells closed, %d generic\n", nroute[0], nroute[1]);
    for (int a = 0; a < 2; ++a)
      for (int p = 0; p < 2; ++p)
        for (int r = 0; r < 2; ++r) {
          std::printf("removed points info %-9s %-7s %-7s against mpmath, eps of the order's largest by order 0-4:",
                      wn[a], pn[p], rn[r]);
          for (int k = 0; k < 5; ++k) std::printf(" %.3g", wo[a][p][r][k]);
          std::printf("; of the pair's largest:");
          for (int k = 0; k < 5; ++k) std::printf(" %.3g", w[a][p][r][k]);
          std::printf("\n");
        }
  }
}
