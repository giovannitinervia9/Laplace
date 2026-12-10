// Accuracy of the expected information (orders 0 to 4) and of E[1], E[Y] of wrapped discrete laws, against
// tests/data/reference/distrib_atom_window_grid.csv (mpmath from the definition): atom_mixture over betabinom,
// negbin2 and poisson with one or two atoms in every mode combination, and truncated_distrib over the same
// parents with windows that remove more than 64 points. Each law is its own target,
// distrib_atom_window_grid_k<kind> (kinds 0 to 16, the kinds of tools/reference/distrib_atom_window_grid.py),
// with one kernel per route and order on the default execution space: two routes, the library's
// (distrib_expected_info: the member where one exists, the generic sum otherwise) and the generic sum
// (expected_info_by_integral). One translation unit for every law at once would keep ptxas at about 20 GB
// for over an hour; one law takes about 12 minutes and 4.7 GB on the CUDA build, so the targets are not
// built by default (EXCLUDE_FROM_ALL).
// Errors: E[1], E[Y] in eps of the reference; order k in eps of the order's largest reference component.
// Usage: distrib_atom_window_grid_k<kind> [csv]
#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/truncated.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace ld = laplace::distrib;
using AM = ld::atom_mode;
using BB = ld::betabinom_distrib;
using NB = ld::negbin2_distrib;
using PO = ld::poisson_distrib;
constexpr int BUF = 2 + 10 * (1 + 4 + 10 + 20 + 35);  // E[1], E[Y], then orders 0..4 at 4 parameters

#ifndef AWG_KIND
#define AWG_KIND 0
#endif

// q: kind, p1, p2, n, L, U, c0, c1, u0, u1
LAPLACE_HD auto make_law(const double* q) {
  const double p1 = q[1], p2 = q[2], n = q[3], L = q[4], U = q[5] < 0 ? ld::distrib_infinity : q[5];
  const double c0 = q[6], c1 = q[7], u0 = q[8], u1 = q[9];
  const BB bb{p1, p2, n};
  const NB nb{p1, p2};
  const PO po{p1};
  (void)bb, (void)nb, (void)po, (void)L, (void)U, (void)c0, (void)c1, (void)u0, (void)u1;
  constexpr int k = AWG_KIND;
  if constexpr (k == 0) return ld::atom_mixture_distrib<BB, AM::adjusted>{.parent = bb, .atom_alr = {u0}, .point = {c0}};
  else if constexpr (k == 1) return ld::atom_mixture_distrib<BB, AM::inflated>{.parent = bb, .atom_alr = {u0}, .point = {c0}};
  else if constexpr (k == 2) return ld::atom_mixture_distrib<BB, AM::adjusted, AM::adjusted>{.parent = bb, .atom_alr = {u0, u1}, .point = {c0, c1}};
  else if constexpr (k == 3) return ld::atom_mixture_distrib<BB, AM::inflated, AM::inflated>{.parent = bb, .atom_alr = {u0, u1}, .point = {c0, c1}};
  else if constexpr (k == 4) return ld::atom_mixture_distrib<BB, AM::adjusted, AM::inflated>{.parent = bb, .atom_alr = {u0, u1}, .point = {c0, c1}};
  else if constexpr (k == 5) return ld::atom_mixture_distrib<BB, AM::inflated, AM::adjusted>{.parent = bb, .atom_alr = {u0, u1}, .point = {c0, c1}};
  else if constexpr (k == 6) return ld::atom_mixture_distrib<NB, AM::adjusted>{.parent = nb, .atom_alr = {u0}, .point = {c0}};
  else if constexpr (k == 7) return ld::atom_mixture_distrib<NB, AM::inflated>{.parent = nb, .atom_alr = {u0}, .point = {c0}};
  else if constexpr (k == 8) return ld::atom_mixture_distrib<NB, AM::inflated, AM::adjusted>{.parent = nb, .atom_alr = {u0, u1}, .point = {c0, c1}};
  else if constexpr (k == 9) return ld::atom_mixture_distrib<NB, AM::adjusted, AM::inflated>{.parent = nb, .atom_alr = {u0, u1}, .point = {c0, c1}};
  else if constexpr (k == 10) return ld::atom_mixture_distrib<PO, AM::adjusted>{.parent = po, .atom_alr = {u0}, .point = {c0}};
  else if constexpr (k == 11) return ld::atom_mixture_distrib<PO, AM::inflated>{.parent = po, .atom_alr = {u0}, .point = {c0}};
  else if constexpr (k == 12) return ld::atom_mixture_distrib<PO, AM::inflated, AM::inflated>{.parent = po, .atom_alr = {u0, u1}, .point = {c0, c1}};
  else if constexpr (k == 13) return ld::atom_mixture_distrib<PO, AM::inflated, AM::adjusted>{.parent = po, .atom_alr = {u0, u1}, .point = {c0, c1}};
  else if constexpr (k == 14) return ld::truncated_distrib<PO>{.parent = po, .lower = L, .upper = U};
  else if constexpr (k == 15) return ld::truncated_distrib<NB>{.parent = nb, .lower = L, .upper = U};
  else return ld::truncated_distrib<BB>{.parent = bb, .lower = L, .upper = U};
}
using LAW = decltype(make_law(nullptr));
constexpr int P = LAW::n_params, NP = ld::sym_tensor<P, 2>::size;
constexpr int order_offset(int K) {  // where order K starts in a row: E[1], E[Y], then orders 0..K-1
  int o = 2;
  for (int j = 0; j < K; ++j) o += NP * (j == 0 ? 1 : ld::sym_tensor_size(P, j));
  return o;
}
using V2 = Kokkos::View<double**, Kokkos::LayoutRight>;

void expect_kernel(V2 par, V2 m, V2 g) {
  Kokkos::parallel_for("atom_window_grid_E", par.extent(0), KOKKOS_LAMBDA(const int c) {
    const auto w = make_law(&par(c, 0));
    m(c, 0) = g(c, 0) = ld::expectation_by_integral(w, [](double) { return 1.0; }).value;
    m(c, 1) = g(c, 1) = ld::expectation_by_integral(w, [](double y) { return y; }).value;
  });
}

template <int K, int R>  // R = 0 the dispatcher, 1 the generic sum
void order_kernel(V2 par, V2 out) {
  Kokkos::parallel_for("atom_window_grid_order", par.extent(0), KOKKOS_LAMBDA(const int c) {
    const auto w = make_law(&par(c, 0));
    double* o = &out(c, order_offset(K));
    const auto a = [&] {
      if constexpr (R == 0) return ld::distrib_expected_info<K>(w);
      else return ld::expected_info_by_integral<K, ld::generic_info_form<LAW>()>(w);
    }();
    if constexpr (K == 0) {
      for (int pr = 0; pr < NP; ++pr) *o++ = a[pr];
    } else {
      for (int pr = 0; pr < NP; ++pr)
        for (int j = 0; j < ld::sym_tensor<P, K>::size; ++j) *o++ = a.pair[pr][j];
    }
  });
}

template <int K>
void orders_from(V2 par, V2 m, V2 g) {
  if constexpr (K <= 4) {
    order_kernel<K, 0>(par, m);
    order_kernel<K, 1>(par, g);
    Kokkos::fence();
    orders_from<K + 1>(par, m, g);
  }
}

struct cell4 {
  double q[10];
  std::string label;
  std::vector<int> k;  // -1 for E[1], E[Y]
  std::vector<double> ref;
};

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  const char* path = argc > 1 ? argv[1] : LAPLACE_REFERENCE_DIR "/distrib_atom_window_grid.csv";
  std::FILE* f = std::fopen(path, "r");
  if (!f) { std::printf("cannot open %s\n", path); return 1; }
  char line[1024];
  std::fgets(line, sizeof line, f);
  std::vector<cell4> cells;
  int last = -1;
  while (std::fgets(line, sizeof line, f)) {
    int cell, kind, n, L, U, k, pr, comp;
    char a[64], b[64], c0[64], c1[64], u0[64], u1[64], v[64];
    if (std::sscanf(line, "%d,%d,%63[^,],%63[^,],%d,%d,%d,%63[^,],%63[^,],%63[^,],%63[^,],%d,%d,%d,%63s", &cell, &kind,
                    a, b, &n, &L, &U, c0, c1, u0, u1, &k, &pr, &comp, v) != 15)
      continue;
    if (kind != AWG_KIND) continue;
    if (cell != last) {
      last = cell;
      cell4 z{{double(kind), std::strtod(a, nullptr), std::strtod(b, nullptr), double(n), double(L), double(U),
               std::strtod(c0, nullptr), std::strtod(c1, nullptr), std::strtod(u0, nullptr), std::strtod(u1, nullptr)},
              {}, {}, {}};
      char lab[160];
      std::snprintf(lab, sizeof lab, "k%d (%g,%g,%d) L%d U%d c(%g,%g) u(%g,%g)", kind, z.q[1], z.q[2], n, L, U, z.q[6],
                    z.q[7], z.q[8], z.q[9]);
      z.label = lab;
      cells.push_back(z);
    }
    cells.back().k.push_back(k);
    cells.back().ref.push_back(std::strtod(v, nullptr));
  }
  std::fclose(f);
  const int nc = int(cells.size());
  Kokkos::View<double**, Kokkos::LayoutRight> par("par", nc, 10), m("m", nc, BUF), g("g", nc, BUF);
  auto hp = Kokkos::create_mirror_view(par);
  for (int c = 0; c < nc; ++c)
    for (int j = 0; j < 10; ++j) hp(c, j) = cells[c].q[j];
  Kokkos::deep_copy(par, hp);
  expect_kernel(par, m, g);
  orders_from<0>(par, m, g);
  Kokkos::fence();
  auto hm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m);
  auto hg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g);
  double worst[2][6] = {};  // route (dispatcher, generic), quantity (E[1]/E[Y], orders 0..4)
  std::printf("%-58s %5s | dispatcher: E   o0     o1     o2     o3     o4 | generic: o0     o1     o2     o3     o4\n",
              "cell", "");
  for (int c = 0; c < nc; ++c) {
    const auto& z = cells[c];
    double big[5] = {}, e[2][6] = {};
    for (std::size_t i = 0; i < z.ref.size(); ++i)
      if (z.k[i] >= 0) big[z.k[i]] = std::fmax(big[z.k[i]], std::fabs(z.ref[i]));
    for (std::size_t i = 0; i < z.ref.size(); ++i) {
      const int col = z.k[i] + 1;
      const double scale = z.k[i] < 0 ? std::fabs(z.ref[i]) : big[z.k[i]];
      const double x[2] = {hm(c, int(i)), hg(c, int(i))};
      for (int r = 0; r < 2; ++r) {
        const double err = std::isfinite(x[r]) ? std::fabs(x[r] - z.ref[i]) / (scale * 0x1p-52) : INFINITY;
        e[r][col] = std::fmax(e[r][col], err);
      }
    }
    for (int r = 0; r < 2; ++r)
      for (int j = 0; j < 6; ++j) worst[r][j] = std::fmax(worst[r][j], e[r][j]);
    std::printf("%-64s | %6.3g %6.3g %6.3g %6.3g %6.3g %6.3g | %6.3g %6.3g %6.3g %6.3g %6.3g\n", z.label.c_str(), e[0][0],
                e[0][1], e[0][2], e[0][3], e[0][4], e[0][5], e[1][1], e[1][2], e[1][3], e[1][4], e[1][5]);
  }
  std::printf("worst dispatcher: E %.3g, orders 0..4 %.3g %.3g %.3g %.3g %.3g\n", worst[0][0], worst[0][1], worst[0][2],
              worst[0][3], worst[0][4], worst[0][5]);
  std::printf("worst generic:    orders 0..4 %.3g %.3g %.3g %.3g %.3g\n", worst[1][1], worst[1][2], worst[1][3],
              worst[1][4], worst[1][5]);
  return 0;
}
