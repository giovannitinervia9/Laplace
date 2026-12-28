// Tests of the ordinal cell partials (detail_ordinal::cell_partials) against
// mpmath references (distrib_ordinal_cell.csv) and consistency across orders N = 0..5.
#include <doctest/doctest.h>

#include <laplace/distrib/detail/ordinal_cell.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace ordinal_cell_test {

namespace lb = laplace::bijector;
namespace lo = laplace::distrib::detail_ordinal;
using bmap = lb::scalar_bijector_map;

constexpr const char* link_names[5] = {"logit", "probit", "cauchit", "cloglog", "loglog"};
constexpr bmap link_maps[5] = {bmap::logit, bmap::probit, bmap::cauchit, bmap::cloglog, bmap::loglog};

// Where the errors on the card are larger, 1.5 times those.
// Bounds in units of 2^-52, by link (0..4) and order m (0..5): about 1.5 times the largest error measured with gcc, at
// least 3.
constexpr double bound_scaled[5][6] = {
    {3.0, 3.0, 4.0, 4.0, 6.0, 6.0},
    {50.0, 5.0, 6.0, 12.0, 16.0, 20.0},
    {15.0, 4.0, 6.0, 15.0, 20.0, 25.0},
    {3.0, 3.0, 5.0, 5.0, 7.0, 9.0},
    {6.0, 3.0, 4.0, 5.0, 7.0, 12.0},
};
constexpr double bound_pure[5][6] = {
    {3.0, 3.0, 3.0, 3.0, 3.0, 3.0},
    {3.0, 3.0, 3.0, 4.0, 7.0, 14.0},
    {3.0, 4.0, 4.0, 7.0, 11.0, 60.0},
    {3.0, 3.0, 3.0, 3.0, 3.0, 9.0},
    {3.0, 3.0, 3.0, 3.0, 3.0, 8.0},
};

struct CellPoint {
  int link_idx = 0;
  double c = 0.0;
  double w = 0.0;
  double hi[lo::cell_doubles] = {};
  double lo_val[lo::cell_doubles] = {};
};

inline int find_link(const std::string& name) {
  for (int i = 0; i < 5; ++i) {
    if (name == link_names[i]) return i;
  }
  return -1;
}

inline std::vector<CellPoint> read_points(const std::string& path) {
  std::ifstream in(path);
  REQUIRE(in.good());
  std::string line;
  std::map<std::tuple<int, double, double>, int> idx_map;
  std::vector<CellPoint> pts;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) f.push_back(tok);
    REQUIRE(f.size() == 7);
    const int li = find_link(f[0]);
    REQUIRE(li >= 0);
    const double c = std::strtod(f[1].c_str(), nullptr);
    const double w = std::strtod(f[2].c_str(), nullptr);
    const int i = std::atoi(f[3].c_str());
    const int j = std::atoi(f[4].c_str());
    const double hi = std::strtod(f[5].c_str(), nullptr);
    const double lv = std::strtod(f[6].c_str(), nullptr);
    const auto key = std::make_tuple(li, c, w);
    auto it = idx_map.find(key);
    if (it == idx_map.end()) {
      it = idx_map.emplace(key, int(pts.size())).first;
      CellPoint pt;
      pt.link_idx = li;
      pt.c = c;
      pt.w = w;
      pts.push_back(pt);
    }
    const int m = i + j;
    const int pos = lo::cell_index(m, j);
    pts[it->second].hi[pos] = hi;
    pts[it->second].lo_val[pos] = lv;
  }
  return pts;
}

void eval_cell_all(const std::vector<CellPoint>& pts, std::vector<double>& out_flat) {
  const int n = int(pts.size());
  Kokkos::View<int*, Kokkos::LayoutRight> link_v("link", n);
  Kokkos::View<double*, Kokkos::LayoutRight> c_v("c", n);
  Kokkos::View<double*, Kokkos::LayoutRight> w_v("w", n);
  Kokkos::View<double**, Kokkos::LayoutRight> h_v("h", n, lo::cell_doubles);

  auto hl = Kokkos::create_mirror_view(link_v);
  auto hc = Kokkos::create_mirror_view(c_v);
  auto hw = Kokkos::create_mirror_view(w_v);
  for (int i = 0; i < n; ++i) {
    hl(i) = pts[i].link_idx;
    hc(i) = pts[i].c;
    hw(i) = pts[i].w;
  }
  Kokkos::deep_copy(link_v, hl);
  Kokkos::deep_copy(c_v, hc);
  Kokkos::deep_copy(w_v, hw);

  Kokkos::parallel_for(
      "ordinal_cell_eval_5", n, KOKKOS_LAMBDA(int i) {
        const int li = link_v(i);
        const bmap l = li == 0 ? bmap::logit : li == 1 ? bmap::probit : li == 2 ? bmap::cauchit
                       : li == 3 ? bmap::cloglog : bmap::loglog;
        lo::cell_partials<5>(l, c_v(i), w_v(i), &h_v(i, 0));
      });
  Kokkos::fence();

  auto hh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), h_v);
  out_flat.resize(std::size_t(n) * lo::cell_doubles);
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < lo::cell_doubles; ++k) out_flat[std::size_t(i) * lo::cell_doubles + k] = hh(i, k);
  }
}

// The largest difference between the partials of orders 0..n of two calls, each order m relative to its own size, as in
// the test against mpmath: the largest |h_mj| min(w, 1)^j, at least 1 for m > 0. Entries of one order can cancel to 0.
LAPLACE_HD double worst_order_ulp(const double* hn, const double* h5, int n, double w) {
  constexpr double eps = 0x1p-52;
  const double wt = Kokkos::fmin(w, 1.0);
  double worst = 0.0;
  for (int m = 0; m <= n; ++m) {
    double gap = 0.0, scale = m == 0 ? 1e-300 : 1.0, pw = 1.0;
    for (int j = 0; j <= m; ++j) {
      const int k = lo::cell_index(m, j);
      const double d = hn[k] == h5[k] ? 0.0 : Kokkos::fabs(hn[k] - h5[k]);
      if (!(d >= 0.0)) return 1e300;
      gap = Kokkos::fmax(gap, d * pw);
      scale = Kokkos::fmax(scale, Kokkos::fabs(h5[k]) * pw);
      pw *= wt;
    }
    worst = Kokkos::fmax(worst, (gap / scale) / eps);
  }
  return worst;
}

void eval_cell_orders(const std::vector<CellPoint>& pts, std::vector<double>& max_order_ulp) {
  const int n = int(pts.size());
  Kokkos::View<int*, Kokkos::LayoutRight> link_v("link", n);
  Kokkos::View<double*, Kokkos::LayoutRight> c_v("c", n);
  Kokkos::View<double*, Kokkos::LayoutRight> w_v("w", n);
  Kokkos::View<double**, Kokkos::LayoutRight> err_v("err", n, 5);

  auto hl = Kokkos::create_mirror_view(link_v);
  auto hc = Kokkos::create_mirror_view(c_v);
  auto hw = Kokkos::create_mirror_view(w_v);
  for (int i = 0; i < n; ++i) {
    hl(i) = pts[i].link_idx;
    hc(i) = pts[i].c;
    hw(i) = pts[i].w;
  }
  Kokkos::deep_copy(link_v, hl);
  Kokkos::deep_copy(c_v, hc);
  Kokkos::deep_copy(w_v, hw);

  Kokkos::parallel_for(
      "ordinal_cell_eval_orders", n, KOKKOS_LAMBDA(int i) {
        const int li = link_v(i);
        const bmap l = li == 0 ? bmap::logit : li == 1 ? bmap::probit : li == 2 ? bmap::cauchit
                       : li == 3 ? bmap::cloglog : bmap::loglog;
        const double c = c_v(i);
        const double w = w_v(i);
        double h5[lo::cell_doubles];
        double h0[1], h1[3], h2[6], h3[10], h4[15];
        lo::cell_partials<5>(l, c, w, h5);
        lo::cell_partials<0>(l, c, w, h0);
        lo::cell_partials<1>(l, c, w, h1);
        lo::cell_partials<2>(l, c, w, h2);
        lo::cell_partials<3>(l, c, w, h3);
        lo::cell_partials<4>(l, c, w, h4);

        err_v(i, 0) = worst_order_ulp(h0, h5, 0, w);
        err_v(i, 1) = worst_order_ulp(h1, h5, 1, w);
        err_v(i, 2) = worst_order_ulp(h2, h5, 2, w);
        err_v(i, 3) = worst_order_ulp(h3, h5, 3, w);
        err_v(i, 4) = worst_order_ulp(h4, h5, 4, w);
      });
  Kokkos::fence();

  auto he = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), err_v);
  max_order_ulp.assign(5, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int ord = 0; ord < 5; ++ord) {
      max_order_ulp[ord] = std::fmax(max_order_ulp[ord], he(i, ord));
    }
  }
}

}  // namespace ordinal_cell_test

TEST_CASE("ordinal cell partials: against mpmath") {
  using namespace ordinal_cell_test;
  const auto pts = read_points(std::string(LAPLACE_REFERENCE_DIR) + "/distrib_ordinal_cell.csv");
  REQUIRE(!pts.empty());

  std::vector<double> got_flat;
  eval_cell_all(pts, got_flat);

  constexpr double eps = 0x1p-52;
  double worst_scaled[5][6] = {};
  double worst_pure[5][6] = {};

  for (std::size_t idx = 0; idx < pts.size(); ++idx) {
    const CellPoint& pt = pts[idx];
    const double* got = got_flat.data() + idx * lo::cell_doubles;
    const double wt = std::fmin(pt.w, 1.0);
    for (int m = 0; m <= 5; ++m) {
      double max_ref_w = 0.0;
      double max_err_w = 0.0;
      double pw = 1.0;
      for (int j = 0; j <= m; ++j) {
        const int pos = lo::cell_index(m, j);
        const double diff = std::fabs((got[pos] - pt.hi[pos]) - pt.lo_val[pos]);
        const double ref_abs = std::fabs(pt.hi[pos] + pt.lo_val[pos]);
        if (!(diff >= 0.0)) {
          max_err_w = INFINITY;
        } else {
          max_ref_w = std::fmax(max_ref_w, ref_abs * pw);
          max_err_w = std::fmax(max_err_w, diff * pw);
        }
        pw *= wt;
      }
      const double sc = (m == 0) ? std::fmax(max_ref_w, std::ldexp(1.0, -1000)) : std::fmax(1.0, max_ref_w);
      const double e_scaled = (max_err_w / sc) / eps;
      worst_scaled[pt.link_idx][m] = std::fmax(worst_scaled[pt.link_idx][m], e_scaled);

      const int pos0 = lo::cell_index(m, 0);
      const double diff0 = std::fabs((got[pos0] - pt.hi[pos0]) - pt.lo_val[pos0]);
      const double ref0 = std::fabs(pt.hi[pos0] + pt.lo_val[pos0]);
      const double e_pure = (!(diff0 >= 0.0)) ? INFINITY : (diff0 / std::fmax(1.0, ref0)) / eps;
      worst_pure[pt.link_idx][m] = std::fmax(worst_pure[pt.link_idx][m], e_pure);
    }
  }

  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    for (int li = 0; li < 5; ++li) {
      std::printf("%-8s scaled | %8.3g %8.3g %8.3g %8.3g %8.3g %8.3g\n", link_names[li], worst_scaled[li][0],
                  worst_scaled[li][1], worst_scaled[li][2], worst_scaled[li][3], worst_scaled[li][4],
                  worst_scaled[li][5]);
      std::printf("%-8s pure   | %8.3g %8.3g %8.3g %8.3g %8.3g %8.3g\n", link_names[li], worst_pure[li][0],
                  worst_pure[li][1], worst_pure[li][2], worst_pure[li][3], worst_pure[li][4], worst_pure[li][5]);
    }
  }

  for (int li = 0; li < 5; ++li) {
    for (int m = 0; m <= 5; ++m) {
      CHECK_MESSAGE(worst_scaled[li][m] <= bound_scaled[li][m],
                    std::string(link_names[li]) << " scaled order " << m << ": " << worst_scaled[li][m] << " ulp");
      CHECK_MESSAGE(worst_pure[li][m] <= bound_pure[li][m],
                    std::string(link_names[li]) << " pure order " << m << ": " << worst_pure[li][m] << " ulp");
    }
  }
}

TEST_CASE("ordinal cell partials: lower orders match order 5") {
  using namespace ordinal_cell_test;
  const auto pts = read_points(std::string(LAPLACE_REFERENCE_DIR) + "/distrib_ordinal_cell.csv");
  REQUIRE(!pts.empty());

  std::vector<double> max_ulp;
  eval_cell_orders(pts, max_ulp);
  for (int ord = 0; ord < 5; ++ord) {
    CHECK_MESSAGE(max_ulp[ord] <= 1.0, "cell_partials<" << ord << "> vs <5>: " << max_ulp[ord] << " ulp");
  }
}
