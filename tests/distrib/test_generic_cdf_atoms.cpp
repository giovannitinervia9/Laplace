// The generic discrete cumulative routes over a law with atom points (include/laplace/distrib/
// generic_cdf.hpp): atom_mixture with one atom, adjusted or inflated, at u = -3, 0, 3, over
//   betabinom (0.3, 0.01, 1000), whose mass sits near 300, with the atom at 0 (beyond the lower walks'
//     stop for y = 100 to 250, reached by the walk at y = 20, where it is the centre of the sum) and at
//     1000 (beyond the upper walks' stop for y = 300 to 400);
//   negbin2 (0.5, 1) with the atom at 0, which every walk reaches, so that it must not be counted twice;
//   poisson (30) with the atom at 3, 70 and 75, which the walks visit in the parent's far tail, so that
//     the stopping test, taken on the ratio from the atom to the next point, would stop there and drop
//     the parent's mass beyond (up to 9.5e5 eps in log F and log(1 - F) before it skipped the atom
//     points);
// and, where the atom points on the side a route sums hold more than half of the mass, so that the side
// asked for is summed directly by two walks from the centre instead of as 1 - S (up to 6.9e5 eps in the
// value and 1e7 in the derivatives through the complement):
//   poisson (30) with the atom at 70 at u = 3, 6, 10, 15 (log F at y = 40 to 69), with the atom at 500 at
//     u = 15 (y = 300 and 450: a start far below the mode), and with two inflated atoms at 0 and 500 at
//     u = (0, 15) (y = 450: atoms on both sides of y);
//   poisson (1000) with the atom at 0 at u = 3 and 15 (log(1 - F) at y = 5 and 200: the mirror);
//   poisson (30) with the atom at 70 at u = -0.01 (y = 31 to 60): atom mass 0.4975, just below the
//     criterion, so that the complement is kept and its residual loss is checked.
// Against the mpmath references of tools/reference/distrib_generic_cdf_atoms.py (from the definition),
// inside a Kokkos kernel:
//   log F and log(1 - F)            log_tail_by_sum, lower and upper walk (the side asked for, and its
//                                   complement), and side_walks_from_centre;
//   their derivatives, orders 1-6   tail_ratios_by_sum, lower and upper walk, through the complement
//                                   too, and from the centre: the atom's term in u is the largest of
//                                   each tensor;
//   quantiles on both sides of each quantile_by_search, on log F below 1/2 and log(1 - F) above it.
//   atom's jump
// A missed atom moves log F at the betabinom cells by up to log 2 and the quantiles below the jump to
// 260-300; a doubled one moves log F by up to log 2 at the negbin2 cells.
#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace ld = laplace::distrib;

namespace {

constexpr int cdf_atoms_order = 6;
constexpr int cdf_atoms_width = 28;  // the largest tensor, order 6 over 3 parameters
constexpr int cdf_atoms_parents = 5;
const char* const cdf_atoms_parent_name[cdf_atoms_parents] = {"betabinom", "negbin2", "poisson (30)",
                                                              "poisson (1000)", "two atoms over poisson (30)"};

// the size of a tensor of order k over the parameters of the wrapper: 2 over poisson with one atom
// (parents 2 and 3), 3 otherwise
LAPLACE_HD int tensor_size(int k, int parent) { return parent == 2 || parent == 3 ? k + 1 : (k + 1) * (k + 2) / 2; }

int parent_index(const std::string& p) {
  return p == "nb2" ? 1 : p == "po" ? 2 : p == "pok" ? 3 : p == "po2" ? 4 : 0;
}

// one point: parent as in cdf_atoms_parent_name; mode 0 adjusted, 1 inflated; the atom at c (and c2,
// u2 for two atoms); the references of log F, log(1 - F) (order 0) and of the tensors of orders 1-6,
// F's then S's
struct cdf_atom_point {
  int parent, mode;
  double c, u, c2, u2, y;
  std::vector<double> ref[cdf_atoms_order + 1];
};

struct cdf_atom_level {
  int parent, mode;
  double c, u, c2, u2, p, ref;
};

// "a" or "a;b" as hexadecimal doubles
void read_pair(const char* s, double& a, double& b) {
  char* end;
  a = std::strtod(s, &end);
  b = *end == ';' ? std::strtod(end + 1, nullptr) : 0.0;
}

// one component of the wrapper's own log mass at its atom point: k = 0 the value
struct cdf_atom_mass {
  int mode, k, comp;
  double c, u, ref;
};

void read_cdf_atom_cells(std::vector<cdf_atom_point>& pts, std::vector<cdf_atom_level>& lev,
                         std::vector<cdf_atom_mass>* mass = nullptr) {
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_generic_cdf_atoms.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    char par[8], mode[8], c[64], u[64], what[8], x[64], v[64];
    int k, comp;
    if (std::sscanf(line, "%7[^,],%7[^,],%63[^,],%63[^,],%7[^,],%63[^,],%d,%d,%63s", par, mode, c, u, what, x, &k, &comp,
                    v) != 9)
      continue;
    const int ip = parent_index(par), im = std::string(mode) == "infl";
    double cc, c2, uu, u2;
    read_pair(c, cc, c2);
    read_pair(u, uu, u2);
    const double xx = std::strtod(x, nullptr), vv = std::strtod(v, nullptr);
    const std::string w = what;
    if (w == "q") {
      lev.push_back({ip, im, cc, uu, c2, u2, xx, vv});
      continue;
    }
    if (w == "logq" || w == "dq") {
      if (mass) mass->push_back({im, w == "logq" ? 0 : k, comp, cc, uu, vv});
      continue;
    }
    if (w == "logF") pts.push_back({ip, im, cc, uu, c2, u2, xx, {}});
    auto& z = pts.back();
    if (w == "logF" || w == "logS") z.ref[0].push_back(vv);
    else z.ref[k].push_back(vv);  // dF's components come before dS's of the same order
  }
  std::fclose(f);
}

}  // namespace

// One order of one side of one point by the generic routes: order 0 writes log F or log(1 - F), order k
// its tensor. Named functions with external linkage, called from the kernels below
// (not a lambda in a TEST_CASE: see the comment on gaussian3_kernel_case in test_gaussian3.cpp).
template <int K, class W>
LAPLACE_HD void cdf_atom_order(const W& w, double y, int side, double* out) {
  const auto a = side ? ld::distrib_log_ccdf_dk<K>(w, y) : ld::distrib_log_cdf_dk<K>(w, y);
  for (int i = 0; i < ld::sym_tensor<W::n_params, K>::size; ++i) out[i] = a[i];
}

template <class W>
LAPLACE_HD void cdf_atom_law(const W& w, double y, int order, int side, double* out) {
  switch (order) {
    case 0: out[0] = side ? ld::distrib_log_ccdf(w, y) : ld::distrib_log_cdf(w, y); break;
    case 1: cdf_atom_order<1>(w, y, side, out); break;
    case 2: cdf_atom_order<2>(w, y, side, out); break;
    case 3: cdf_atom_order<3>(w, y, side, out); break;
    case 4: cdf_atom_order<4>(w, y, side, out); break;
    case 5: cdf_atom_order<5>(w, y, side, out); break;
    default: cdf_atom_order<6>(w, y, side, out); break;
  }
}

template <class P>
LAPLACE_HD void cdf_atom_typed(const P& parent, int mode, double c, double u, double y, int order, int side, double* out) {
  if (mode == 0)
    cdf_atom_law(ld::atom_mixture_distrib<P, ld::atom_mode::adjusted>{.parent = parent, .atom_alr = {u}, .point = {c}}, y,
                 order, side, out);
  else
    cdf_atom_law(ld::atom_mixture_distrib<P, ld::atom_mode::inflated>{.parent = parent, .atom_alr = {u}, .point = {c}}, y,
                 order, side, out);
}

LAPLACE_HD void cdf_atom_on_device(int parent, int mode, double c, double u, double c2, double u2, double y, int order,
                                   int side, double* out) {
  if (parent == 0) cdf_atom_typed(ld::betabinom_distrib{0.3, 0.01, 1000.0}, mode, c, u, y, order, side, out);
  else if (parent == 1) cdf_atom_typed(ld::negbin2_distrib{0.5, 1.0}, mode, c, u, y, order, side, out);
  else if (parent == 2) cdf_atom_typed(ld::poisson_distrib{30.0}, mode, c, u, y, order, side, out);
  else if (parent == 3) cdf_atom_typed(ld::poisson_distrib{1000.0}, mode, c, u, y, order, side, out);
  else
    cdf_atom_law(ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated, ld::atom_mode::inflated>{
                     .parent = ld::poisson_distrib{30.0}, .atom_alr = {u, u2}, .point = {c, c2}},
                 y, order, side, out);
}

template <class P>
LAPLACE_HD double quantile_atom_typed(const P& parent, int mode, double c, double u, double p) {
  if (mode == 0)
    return ld::distrib_quantile(
        ld::atom_mixture_distrib<P, ld::atom_mode::adjusted>{.parent = parent, .atom_alr = {u}, .point = {c}}, p);
  return ld::distrib_quantile(
      ld::atom_mixture_distrib<P, ld::atom_mode::inflated>{.parent = parent, .atom_alr = {u}, .point = {c}}, p);
}

LAPLACE_HD double quantile_atom_on_device(int parent, int mode, double c, double u, double c2, double u2, double p) {
  if (parent == 0) return quantile_atom_typed(ld::betabinom_distrib{0.3, 0.01, 1000.0}, mode, c, u, p);
  if (parent == 1) return quantile_atom_typed(ld::negbin2_distrib{0.5, 1.0}, mode, c, u, p);
  if (parent == 2) return quantile_atom_typed(ld::poisson_distrib{30.0}, mode, c, u, p);
  if (parent == 3) return quantile_atom_typed(ld::poisson_distrib{1000.0}, mode, c, u, p);
  return ld::distrib_quantile(ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated, ld::atom_mode::inflated>{
                                  .parent = ld::poisson_distrib{30.0}, .atom_alr = {u, u2}, .point = {c, c2}},
                              p);
}

// one work item per (point, order, side), every item in one launch on the execution space Space;
// items[j] = {point, order, side}
template <class Space>
std::vector<double> cdf_atoms_in_space(const std::vector<cdf_atom_point>& pts, const std::vector<int>& items) {
  const int n = int(items.size()) / 3;
  using view = Kokkos::View<double**, Kokkos::LayoutRight, typename Space::memory_space>;
  view par("par", n, 9), out("out", n, cdf_atoms_width);
  auto hp = Kokkos::create_mirror_view(par);
  for (int j = 0; j < n; ++j) {
    const auto& z = pts[items[3 * j]];
    hp(j, 0) = z.parent, hp(j, 1) = z.mode, hp(j, 2) = z.c, hp(j, 3) = z.u, hp(j, 4) = z.c2, hp(j, 5) = z.u2;
    hp(j, 6) = z.y, hp(j, 7) = items[3 * j + 1], hp(j, 8) = items[3 * j + 2];
  }
  Kokkos::deep_copy(par, hp);
  Kokkos::parallel_for(
      "cdf_atoms", Kokkos::RangePolicy<Space>(0, n), KOKKOS_LAMBDA(const int j) {
        double v[cdf_atoms_width];
        const int k = int(par(j, 7)), parent = int(par(j, 0));
        cdf_atom_on_device(parent, int(par(j, 1)), par(j, 2), par(j, 3), par(j, 4), par(j, 5), par(j, 6), k,
                           int(par(j, 8)), v);
        const int w = k == 0 ? 1 : tensor_size(k, parent);
        for (int m = 0; m < w; ++m) out(j, m) = v[m];
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> v(std::size_t(n) * cdf_atoms_width);
  for (int j = 0; j < n; ++j)
    for (int m = 0; m < cdf_atoms_width; ++m) v[std::size_t(j) * cdf_atoms_width + m] = h(j, m);
  return v;
}

// Orders 5 and 6 cost about 4 and 16 times order 4 per term, and one thread walks a few hundred terms
// in sequence: on the GPU (FP64 at 1/64 of FP32) one order-6 item alone took about 240 s, 403 s with
// every point and 244 s with six. They run in the host execution space, as the cap case of
// test_generic.cpp does, the walk being the same source on every space and orders 0 to 4 being checked
// on the device at every point. They run on eleven points, one per case of the routes: the atom
// unreached below (betabinom, atom at 0, y = 100) and above (atom at 1000, y = 300 and 400), the atom as
// the centre of a walk that reaches it (y = 20), the walks that reach it over negbin2 (y = 0 and 100),
// the walks that visit it in the far tail of poisson (30), above (atom at 70, y = 65) and below (atom at
// 3, y = 8), and the side asked for summed from the centre: poisson (30) with the atom at 70 at u = 15,
// y = 40; poisson (1000) with the atom at 0 at u = 15, y = 200; the two atoms at y = 450.
bool cdf_atom_high_order_point(const cdf_atom_point& z) {
  switch (z.parent) {
    case 0:
      return (z.c == 0.0 && z.mode == 0 && z.u == 0.0 && z.y == 100.0) ||
             (z.c == 0.0 && z.mode == 1 && z.u == 0.0 && z.y == 20.0) ||
             (z.c == 1000.0 && z.mode == 0 && z.u == 0.0 && z.y == 300.0) ||
             (z.c == 1000.0 && z.mode == 1 && z.u == -3.0 && z.y == 400.0);
    case 1: return (z.mode == 1 && z.u == 3.0 && z.y == 0.0) || (z.mode == 0 && z.u == 0.0 && z.y == 100.0);
    case 2:
      return (z.c == 70.0 && z.mode == 1 && z.u == 0.0 && z.y == 65.0) ||
             (z.c == 3.0 && z.mode == 0 && z.u == 3.0 && z.y == 8.0) ||
             (z.c == 70.0 && z.mode == 1 && z.u == 15.0 && z.y == 40.0);
    case 3: return z.mode == 0 && z.u == 15.0 && z.y == 200.0;
    default: return z.y == 450.0;
  }
}

std::vector<double> quantile_atoms_on_device(const std::vector<cdf_atom_level>& lev) {
  const int n = int(lev.size());
  Kokkos::View<double**, Kokkos::LayoutRight> par("par", n, 7);
  Kokkos::View<double*> out("out", n);
  auto hp = Kokkos::create_mirror_view(par);
  for (int i = 0; i < n; ++i) {
    hp(i, 0) = lev[i].parent, hp(i, 1) = lev[i].mode, hp(i, 2) = lev[i].c, hp(i, 3) = lev[i].u;
    hp(i, 4) = lev[i].c2, hp(i, 5) = lev[i].u2, hp(i, 6) = lev[i].p;
  }
  Kokkos::deep_copy(par, hp);
  Kokkos::parallel_for(
      "quantile_atoms", n, KOKKOS_LAMBDA(const int i) {
        out(i) = quantile_atom_on_device(int(par(i, 0)), int(par(i, 1)), par(i, 2), par(i, 3), par(i, 4), par(i, 5),
                                         par(i, 6));
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  return std::vector<double>(h.data(), h.data() + n);
}

std::string cdf_atom_cell_name(int parent, int mode, double c, double u, double c2, double u2) {
  std::string s = std::string(mode ? "inflated" : "adjusted") + " at " + std::to_string(int(c));
  if (parent == 4) s += " and " + std::to_string(int(c2));
  s += std::string(" over ") + cdf_atoms_parent_name[parent] + " u " + std::to_string(u);
  if (parent == 4) s += " and " + std::to_string(u2);
  return s;
}

TEST_CASE("distrib generic: the discrete cumulative routes add an atom their walks do not reach, once" *
          doctest::test_suite("slow")) {
  std::vector<cdf_atom_point> pts;
  std::vector<cdf_atom_level> lev;
  read_cdf_atom_cells(pts, lev);
  CHECK(pts.size() == 421);
  CHECK(lev.size() == 301);
  for (const auto& z : pts) {
    CHECK(z.ref[0].size() == 2);
    for (int k = 1; k <= cdf_atoms_order; ++k) CHECK(int(z.ref[k].size()) == 2 * tensor_size(k, z.parent));
  }
  std::vector<int> dev, host;
  for (int i = 0; i < int(pts.size()); ++i) {
    const bool high = cdf_atom_high_order_point(pts[i]);
    for (int k = 0; k <= (high ? cdf_atoms_order : 4); ++k)
      for (int side = 0; side < 2; ++side) (k <= 4 ? dev : host).insert((k <= 4 ? dev : host).end(), {i, k, side});
  }
  CHECK(host.size() == 11 * 2 * 2 * 3);
  Kokkos::Timer timer;
  auto got = cdf_atoms_in_space<Kokkos::DefaultExecutionSpace>(pts, dev);
  const double seconds_dev = timer.seconds();
  timer.reset();
  const auto got_host = cdf_atoms_in_space<Kokkos::DefaultHostExecutionSpace>(pts, host);
  const double seconds_host = timer.seconds();
  got.insert(got.end(), got_host.begin(), got_host.end());
  std::vector<int> items = dev;
  items.insert(items.end(), host.begin(), host.end());
  // errors in eps: log F and log(1 - F) of max(|reference|, 1); a derivative of order k of the largest
  // |component| of its tensor, the tensor of log F or of log(1 - F), and 1.
  // Bounds: 1.5 times the worse of the gcc and CUDA builds (2026-12-04, LAPLACE_PRINT_ERRORS), by order
  // 0-6: gcc 5.85 17.8 75.3 95 156 110 178; CUDA build 6.5 16.8 54.6 76.6 132 on the device and, for
  // orders 5 and 6, 102 and 267 on its host. Orders 5 and 6 are not run on the device by this test: one
  // device run on six betabinom and negbin2 points gave 79 and 257 eps; it is not repeated here, and
  // these bounds do not cover it.
  const double bound[cdf_atoms_order + 1] = {9.75, 26.7, 113, 143, 234, 165, 401};
  double worst[cdf_atoms_parents][cdf_atoms_order + 1] = {};  // by parent
  std::string where[cdf_atoms_parents][cdf_atoms_order + 1];
  for (std::size_t j = 0; j < items.size() / 3; ++j) {
    const auto& z = pts[items[3 * j]];
    const int k = items[3 * j + 1], side = items[3 * j + 2];
    const double* g = &got[j * cdf_atoms_width];
    const int n = k == 0 ? 1 : tensor_size(k, z.parent);
    double big = 1.0;
    for (int m = 0; m < n; ++m) big = std::fmax(big, std::fabs(z.ref[k][side * n + m]));
    const std::string cell = cdf_atom_cell_name(z.parent, z.mode, z.c, z.u, z.c2, z.u2) + " y " +
                             std::to_string(int(z.y)) + (side ? " log(1 - F)" : " log F");
    for (int m = 0; m < n; ++m) {
      const double r = z.ref[k][side * n + m], x = g[m];
      const double e = std::fabs(x - r) / ((k == 0 ? std::fmax(std::fabs(r), 1.0) : big) * 0x1p-52);
      INFO(cell << " order " << k << " component " << m << " got " << x << " ref " << r << " (" << e << " eps)");
      CHECK(std::isfinite(x));
      if (e > worst[z.parent][k]) {
        worst[z.parent][k] = e;
        where[z.parent][k] = cell + " component " + std::to_string(m);
      }
      CHECK(e <= bound[k]);
    }
  }
  const auto q = quantile_atoms_on_device(lev);
  for (std::size_t i = 0; i < lev.size(); ++i) {
    const auto& z = lev[i];
    INFO(cdf_atom_cell_name(z.parent, z.mode, z.c, z.u, z.c2, z.u2) << " level " << z.p << " got " << q[i] << " ref "
                                                                     << z.ref);
    CHECK(q[i] == z.ref);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    std::printf("discrete cdf atoms, %.3g s for %d items on the default space, %.3g s for %d on the host\n", seconds_dev,
                int(dev.size() / 3), seconds_host, int(host.size() / 3));
    for (int p = 0; p < cdf_atoms_parents; ++p) {
      std::printf("  %s, eps by order 0-6:", cdf_atoms_parent_name[p]);
      for (int k = 0; k <= cdf_atoms_order; ++k) std::printf(" %.3g", worst[p][k]);
      std::printf("\n");
      for (int k = 0; k <= cdf_atoms_order; ++k) std::printf("    order %d worst at %s\n", k, where[p][k].c_str());
    }
  }
}

// The wrapper's own log mass at its atom point and its derivatives, orders 1-6 (atom_mixture's
// log_cell_dk and log_two_part_dk), over poisson (30) with the atom at 70 at u = 6, 10, 15, where the
// atom holds nearly all the mass: the adjusted order-1 u component is 1 - pi0, 2.5e-3 to 3.1e-7, which
// formed as a difference was 7.5e6 eps of itself at u = 15. Derivatives measured relative to each
// component, a component whose reference is zero in eps of the largest of its tensor; the value, which is
// near 0, in eps of max(|reference|, 1), as the cumulative routes above (alr_bijector::inverse_log gives
// log pi0 with an absolute error of a few eps).
template <int K, class W>
LAPLACE_HD void atom_mass_order(const W& w, double c, double* out) {
  const auto a = w.template logpmf_dk<K>(c);
  for (int i = 0; i < K + 1; ++i) out[i] = a[i];
}

template <class W>
LAPLACE_HD void atom_mass_law(const W& w, double c, int k, double* out) {
  switch (k) {
    case 0: out[0] = w.logpmf(c); break;
    case 1: atom_mass_order<1>(w, c, out); break;
    case 2: atom_mass_order<2>(w, c, out); break;
    case 3: atom_mass_order<3>(w, c, out); break;
    case 4: atom_mass_order<4>(w, c, out); break;
    case 5: atom_mass_order<5>(w, c, out); break;
    default: atom_mass_order<6>(w, c, out); break;
  }
}

LAPLACE_HD void atom_mass_on_device(int mode, double c, double u, int k, double* out) {
  using P = ld::poisson_distrib;
  if (mode == 0)
    atom_mass_law(ld::atom_mixture_distrib<P, ld::atom_mode::adjusted>{.parent = P{30.0}, .atom_alr = {u}, .point = {c}},
                  c, k, out);
  else
    atom_mass_law(ld::atom_mixture_distrib<P, ld::atom_mode::inflated>{.parent = P{30.0}, .atom_alr = {u}, .point = {c}},
                  c, k, out);
}

// cells[j] = {mode, c, u, k}; out row j holds the K + 1 components of the tensor of order k
std::vector<double> atom_mass_in_kernel(const std::vector<double>& cells) {
  const int n = int(cells.size()) / 4;
  Kokkos::View<double**, Kokkos::LayoutRight> par("par", n, 4), out("out", n, cdf_atoms_order + 1);
  auto hp = Kokkos::create_mirror_view(par);
  for (int j = 0; j < n; ++j)
    for (int m = 0; m < 4; ++m) hp(j, m) = cells[4 * j + m];
  Kokkos::deep_copy(par, hp);
  Kokkos::parallel_for(
      "atom_mass", n, KOKKOS_LAMBDA(const int j) {
        double v[cdf_atoms_order + 1];
        const int k = int(par(j, 3));
        atom_mass_on_device(int(par(j, 0)), par(j, 1), par(j, 2), k, v);
        for (int m = 0; m < (k == 0 ? 1 : k + 1); ++m) out(j, m) = v[m];
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> v(std::size_t(n) * (cdf_atoms_order + 1));
  for (int j = 0; j < n; ++j)
    for (int m = 0; m <= cdf_atoms_order; ++m) v[std::size_t(j) * (cdf_atoms_order + 1) + m] = h(j, m);
  return v;
}

TEST_CASE("distrib atom_mixture: the log mass at an atom point holding nearly all the mass, against mpmath") {
  std::vector<cdf_atom_point> pts;
  std::vector<cdf_atom_level> lev;
  std::vector<cdf_atom_mass> mass;
  read_cdf_atom_cells(pts, lev, &mass);
  REQUIRE(mass.size() == 2 * 3 * 28);  // two modes, three u, the value and 2 + 3 + ... + 7 components
  // one cell per (mode, u, k), in the order of the file
  std::vector<double> cells;
  std::vector<std::size_t> first;
  for (std::size_t i = 0; i < mass.size(); ++i)
    if (mass[i].comp == 0) {
      cells.insert(cells.end(), {double(mass[i].mode), mass[i].c, mass[i].u, double(mass[i].k)});
      first.push_back(i);
    }
  const auto got = atom_mass_in_kernel(cells);
  // Bounds: 1.5 times the worse of the two modes and of the gcc and CUDA builds (2026-12-04,
  // LAPLACE_PRINT_ERRORS; order 0 measured again on 2026-12-05, after alr_bijector::inverse_log
  // factored its largest term out), by order 0-6: adjusted gcc 3.05e-5 4.03 8.07 12.1 15.5 18.8 23.6,
  // CUDA build 0 4.03 8.07 12.1 16.1 19.5 23.6; inflated gcc 0.269 48 51.6 56.4 59.4 62.4 66, CUDA build
  // 0.269 33.8 32.6 32.7 31.3 33.3 37.3. The inflated components carry the parent's mass p(70), whose
  // logarithm the poisson gives within 40.6 eps absolute: that is 40.6 eps relative in p(70). The adjusted
  // order 1 with 1 - pi0 formed as a difference was 7.54e6.
  const double bound[cdf_atoms_order + 1] = {0.404, 72, 77.4, 84.6, 89.1, 93.6, 99};
  double worst[2][cdf_atoms_order + 1] = {};
  for (std::size_t j = 0; j < first.size(); ++j) {
    const auto& z = mass[first[j]];
    const int n = z.k == 0 ? 1 : z.k + 1;
    double big = 0.0;
    for (int m = 0; m < n; ++m) big = std::fmax(big, std::fabs(mass[first[j] + m].ref));
    for (int m = 0; m < n; ++m) {
      const double r = mass[first[j] + m].ref, x = got[j * (cdf_atoms_order + 1) + m];
      const double scale = z.k == 0 ? std::fmax(std::fabs(r), 1.0) : r != 0.0 ? std::fabs(r) : big;
      const double e = std::fabs(x - r) / (scale * 0x1p-52);
      INFO((z.mode ? "inflated" : "adjusted") << " u " << z.u << " order " << z.k << " component " << m << " got " << x
                                              << " ref " << r << " (" << e << " eps)");
      CHECK(std::isfinite(x));
      CHECK(e <= bound[z.k]);
      worst[z.mode][z.k] = std::fmax(worst[z.mode][z.k], e);
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    for (int md = 0; md < 2; ++md) {
      std::printf("atom mass at the atom point, %s, eps by order 0-6:", md ? "inflated" : "adjusted");
      for (int k = 0; k <= cdf_atoms_order; ++k) std::printf(" %.3g", worst[md][k]);
      std::printf("\n");
    }
}
