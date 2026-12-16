// Matrix power F(A) = A^(-d) and its partial derivatives to order 6
// (include/laplace/math/matrix_power.hpp) against the mpmath references
// (tools/reference/math_matrix_power.py), against central differences of the
// derivative one order below, at the special exponents d = 0 and d = -1, and
// on non-positive-definite or non-finite inputs, evaluated in Kokkos kernels
// on the default execution space.
//
// For each (case, tuple) the error against the double-double mpmath reference is
//   ulpN = max_e |(y_e - hi_e) - lo_e| / (S * 2^-52),
// with S the largest |hi| over every tuple and output of the same case and order: the
// error is normwise over the whole order-K derivative at that point. A mixed derivative
// that nearly vanishes (near A = c I, where the true value is O(gap)) is computed to an
// absolute error of that size, which is all that rounding A to doubles permits.
// Set LAPLACE_PRINT_ERRORS=1 to print the per-(p, class, order) table.
#include <doctest/doctest.h>

#include <laplace/math/matrix_power.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

namespace lm = laplace::math;

constexpr int max_p = 4;
constexpr int max_out = max_p * (max_p + 1) / 2;
constexpr int max_chunk = 4096;

const std::string cls_names[6] = {"separated", "gap4", "gap8", "gap12", "diag_equal", "scalar"};

struct CasePoint {
  int cid = 0;
  int p = 0;
  double d = 0.0;
  std::vector<double> a;
};

struct RefGroup {
  int cid = 0;
  int order = 0;
  std::array<int, 6> t = {-1, -1, -1, -1, -1, -1};
  std::vector<int> out;
  std::vector<double> hi;
  std::vector<double> lo;
};

std::vector<std::string> split(const std::string& line) {
  std::vector<std::string> f;
  std::stringstream ss(line);
  std::string s;
  while (std::getline(ss, s, ',')) f.push_back(s);
  return f;
}

std::map<int, CasePoint> read_points(const std::string& dir) {
  std::map<int, CasePoint> pts;
  std::ifstream in(dir + "/math_matrix_power_points.csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const auto f = split(line);
    const int cid = std::stoi(f[0]);
    auto& pt = pts[cid];
    pt.cid = cid;
    pt.p = std::stoi(f[1]);
    pt.d = std::strtod(f[2].c_str(), nullptr);
    const int k = std::stoi(f[3]);
    if (int(pt.a.size()) <= k) pt.a.resize(k + 1);
    pt.a[k] = std::strtod(f[4].c_str(), nullptr);
  }
  return pts;
}

std::vector<RefGroup> read_refs(const std::string& dir) {
  std::vector<RefGroup> groups;
  std::ifstream in(dir + "/math_matrix_power.csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  std::map<std::array<int, 8>, int> where;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const auto f = split(line);
    std::array<int, 8> key{};
    for (int k = 0; k < 8; ++k) key[k] = std::stoi(f[k]);
    auto it = where.find(key);
    if (it == where.end()) {
      it = where.emplace(key, int(groups.size())).first;
      RefGroup g;
      g.cid = key[0];
      g.order = key[1];
      for (int k = 0; k < 6; ++k) g.t[k] = key[2 + k];
      groups.push_back(g);
    }
    RefGroup& g = groups[it->second];
    g.out.push_back(std::stoi(f[8]));
    g.hi.push_back(std::strtod(f[9].c_str(), nullptr));
    g.lo.push_back(std::strtod(f[10].c_str(), nullptr));
  }
  return groups;
}

template <int K>
KOKKOS_INLINE_FUNCTION bool eval_power_k(int p, double d, const double* a, const int* t, double* out, double* w) {
  int idx[K];
  for (int k = 0; k < K; ++k) idx[k] = t[k];
  return lm::matrix_power_dk<K>(p, d, a, idx, out, w);
}

KOKKOS_INLINE_FUNCTION bool eval_power(int p, double d, int K, const double* a, const int* t, double* out, double* w) {
  switch (K) {
    case 0: return lm::matrix_power(p, d, a, out, w);
    case 1: return eval_power_k<1>(p, d, a, t, out, w);
    case 2: return eval_power_k<2>(p, d, a, t, out, w);
    case 3: return eval_power_k<3>(p, d, a, t, out, w);
    case 4: return eval_power_k<4>(p, d, a, t, out, w);
    case 5: return eval_power_k<5>(p, d, a, t, out, w);
    case 6: return eval_power_k<6>(p, d, a, t, out, w);
  }
  return false;
}

}  // namespace

// Named functions with external linkage for every kernel launch (nvcc does not
// allow a KOKKOS_LAMBDA inside a doctest TEST_CASE body).

void matrix_power_mpmath_case() {
  const std::string dir = LAPLACE_REFERENCE_DIR;
  const auto pts = read_points(dir);
  const auto groups = read_refs(dir);
  const int ng = int(groups.size());
  REQUIRE(ng > 0);

  Kokkos::View<int* [8], Kokkos::LayoutRight> meta("meta", ng);  // p, order, t0..t5
  Kokkos::View<double*> ds("ds", ng);
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> a_view("a", ng);
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> y_view("y", ng);
  Kokkos::View<int*> ok_view("ok", ng);

  auto hm = Kokkos::create_mirror_view(meta);
  auto hd = Kokkos::create_mirror_view(ds);
  auto ha = Kokkos::create_mirror_view(a_view);
  for (int g = 0; g < ng; ++g) {
    const auto& G = groups[g];
    const auto& pt = pts.at(G.cid);
    hm(g, 0) = pt.p;
    hm(g, 1) = G.order;
    for (int k = 0; k < 6; ++k) hm(g, 2 + k) = G.t[k];
    hd(g) = pt.d;
    for (int k = 0; k < max_out; ++k) ha(g, k) = k < int(pt.a.size()) ? pt.a[k] : 0.0;
  }
  Kokkos::deep_copy(meta, hm);
  Kokkos::deep_copy(ds, hd);
  Kokkos::deep_copy(a_view, ha);

  const int ws = lm::matrix_power_scratch(max_p);
  const int chunk = std::min(ng, max_chunk);
  Kokkos::View<double**, Kokkos::LayoutRight> scratch("scratch", chunk, ws);
  for (int g0 = 0; g0 < ng; g0 += chunk) {
    const int g1 = std::min(ng, g0 + chunk);
    Kokkos::parallel_for(
        "matrix_power_mpmath", Kokkos::RangePolicy<>(g0, g1), KOKKOS_LAMBDA(int g) {
          const int p = meta(g, 0), K = meta(g, 1);
          int t[6];
          for (int k = 0; k < 6; ++k) t[k] = meta(g, 2 + k);
          double out[max_out];
          for (int k = 0; k < max_out; ++k) out[k] = 0.0;
          const bool ok = eval_power(p, ds(g), K, &a_view(g, 0), t, out, &scratch(g - g0, 0));
          ok_view(g) = ok ? 1 : 0;
          for (int k = 0; k < max_out; ++k) y_view(g, k) = out[k];
        });
    Kokkos::fence();
  }

  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y_view);
  auto hok = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ok_view);

  std::map<std::array<int, 2>, double> order_scale;
  for (const auto& G : groups) {
    double& s = order_scale[{G.cid, G.order}];
    for (double h : G.hi) s = std::fmax(s, std::fabs(h));
  }

  double worst_pck[max_p + 1][6][7] = {};
  bool seen_pck[max_p + 1][6][7] = {};
  double worst_order[7] = {};
  const double eps = std::ldexp(1.0, -52);

  for (int g = 0; g < ng; ++g) {
    const auto& G = groups[g];
    const auto& pt = pts.at(G.cid);
    const int cls = (G.cid % 30) / 5;
    CHECK(hok(g) == 1);
    const double os = order_scale.at({G.cid, G.order});
    double S = os;
    if (S == 0.0) S = 1.0;
    double err = 0.0;
    for (std::size_t r = 0; r < G.out.size(); ++r) {
      const double e = std::fabs((hy(g, G.out[r]) - G.hi[r]) - G.lo[r]);
      err = std::fmax(err, std::isfinite(e) ? e : INFINITY);
    }
    const double u = err / (S * eps);
    seen_pck[pt.p][cls][G.order] = true;
    worst_pck[pt.p][cls][G.order] = std::fmax(worst_pck[pt.p][cls][G.order], u);
    worst_order[G.order] = std::fmax(worst_order[G.order], u);
  }

  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    for (int p = 2; p <= max_p; ++p)
      for (int c = 0; c < 6; ++c)
        for (int K = 0; K <= 6; ++K)
          if (seen_pck[p][c][K])
            MESSAGE("matrix_power p ", p, " ", cls_names[c], " order ", K, ": ulpN ", worst_pck[p][c][K]);
  }

  // worst measured on gcc, orders 0 to 6: 15.2, 41.1, 52.7, 151, 307, 528, 813
  constexpr double bound_ulpN[7] = {32, 64, 96, 256, 512, 1024, 1536};
  for (int K = 0; K <= 6; ++K) {
    INFO("order ", K, " worst ulpN ", worst_order[K]);
    CHECK(worst_order[K] <= bound_ulpN[K]);
  }
}

void matrix_power_differences_case() {
  const std::string dir = LAPLACE_REFERENCE_DIR;
  const auto pts = read_points(dir);
  const auto all_groups = read_refs(dir);

  std::vector<RefGroup> groups;
  for (const auto& G : all_groups) {
    if (G.order < 1 || G.order > 4) continue;
    const auto& pt = pts.at(G.cid);
    const int cls = (G.cid % 30) / 5;
    if (pt.p != 3) continue;
    if (cls != 0 && cls != 2) continue;  // separated, gap8
    if (pt.d != 0.37 && pt.d != -0.5) continue;
    groups.push_back(G);
  }
  const int ng = int(groups.size());
  REQUIRE(ng > 0);

  Kokkos::View<int* [8], Kokkos::LayoutRight> meta("meta", ng);
  Kokkos::View<double*> ds("ds", ng);
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> a_view("a", ng);
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> y_view("y", ng);
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> lo_view("lo", ng);
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> fp_view("fp", ng);
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> fm_view("fm", ng);
  Kokkos::View<double*> hs_view("hs", ng);
  Kokkos::View<int*> ok_view("ok", ng);

  auto hm = Kokkos::create_mirror_view(meta);
  auto hd = Kokkos::create_mirror_view(ds);
  auto ha = Kokkos::create_mirror_view(a_view);
  for (int g = 0; g < ng; ++g) {
    const auto& G = groups[g];
    const auto& pt = pts.at(G.cid);
    hm(g, 0) = pt.p;
    hm(g, 1) = G.order;
    for (int k = 0; k < 6; ++k) hm(g, 2 + k) = G.t[k];
    hd(g) = pt.d;
    for (int k = 0; k < max_out; ++k) ha(g, k) = k < int(pt.a.size()) ? pt.a[k] : 0.0;
  }
  Kokkos::deep_copy(meta, hm);
  Kokkos::deep_copy(ds, hd);
  Kokkos::deep_copy(a_view, ha);

  const int ws = lm::matrix_power_scratch(max_p);
  const int chunk = std::min(ng, max_chunk);
  Kokkos::View<double**, Kokkos::LayoutRight> scratch("scratch", chunk, ws);
  for (int g0 = 0; g0 < ng; g0 += chunk) {
    const int g1 = std::min(ng, g0 + chunk);
    Kokkos::parallel_for(
        "matrix_power_fd", Kokkos::RangePolicy<>(g0, g1), KOKKOS_LAMBDA(int g) {
          const int p = meta(g, 0), K = meta(g, 1);
          const double d = ds(g);
          int t[6];
          for (int k = 0; k < 6; ++k) t[k] = meta(g, 2 + k);
          double aa[max_out], out[max_out];
          for (int k = 0; k < max_out; ++k) aa[k] = a_view(g, k), out[k] = 0.0;
          double* w = &scratch(g - g0, 0);

          bool ok = eval_power(p, d, K, aa, t, out, w);
          for (int k = 0; k < max_out; ++k) y_view(g, k) = out[k];

          ok = eval_power(p, d, K - 1, aa, t, out, w) && ok;
          for (int k = 0; k < max_out; ++k) lo_view(g, k) = out[k];

          const int j = t[K - 1];
          const double aj = aa[j];
          const double ax = aj < 0.0 ? -aj : aj;
          const double h = 1e-5 * (ax < 1.0 ? 1.0 : ax);
          hs_view(g) = h;

          aa[j] = aj + h;
          ok = eval_power(p, d, K - 1, aa, t, out, w) && ok;
          for (int k = 0; k < max_out; ++k) fp_view(g, k) = out[k];

          aa[j] = aj - h;
          ok = eval_power(p, d, K - 1, aa, t, out, w) && ok;
          for (int k = 0; k < max_out; ++k) fm_view(g, k) = out[k];

          ok_view(g) = ok ? 1 : 0;
        });
    Kokkos::fence();
  }

  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y_view);
  auto hlo = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), lo_view);
  auto hfp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fp_view);
  auto hfm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), fm_view);
  auto hhs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hs_view);
  auto hok = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ok_view);

  std::map<std::array<int, 2>, double> max_entry;
  for (int g = 0; g < ng; ++g) {
    const auto& G = groups[g];
    const int n = pts.at(G.cid).p * (pts.at(G.cid).p + 1) / 2;
    double& mk = max_entry[{G.cid, G.order}];
    double& ml = max_entry[{G.cid, G.order - 1}];
    for (int k = 0; k < n; ++k) {
      mk = std::fmax(mk, std::fabs(hy(g, k)));
      ml = std::fmax(ml, std::fabs(hlo(g, k)));
    }
  }

  constexpr double bound_fd = 1e-8;  // worst measured 6.8e-10 (order 4)
  double worst_fd[5] = {};
  for (int g = 0; g < ng; ++g) {
    const auto& G = groups[g];
    const int n = pts.at(G.cid).p * (pts.at(G.cid).p + 1) / 2;
    CHECK(hok(g) == 1);
    const double denom = max_entry.at({G.cid, G.order}) + max_entry.at({G.cid, G.order - 1});
    double err = 0.0;
    for (int k = 0; k < n; ++k) {
      const double fd = (hfp(g, k) - hfm(g, k)) / (2.0 * hhs(g));
      err = std::fmax(err, std::fabs(fd - hy(g, k)) / denom);
    }
    worst_fd[G.order] = std::fmax(worst_fd[G.order], err);
  }

  for (int K = 1; K <= 4; ++K) {
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
      MESSAGE("matrix_power fd order ", K, ": worst ", worst_fd[K]);
    INFO("order ", K, " worst fd ", worst_fd[K]);
    CHECK(worst_fd[K] <= bound_fd);
  }
}

void matrix_power_special_d_case() {
  const std::string dir = LAPLACE_REFERENCE_DIR;
  const auto pts = read_points(dir);
  const auto all_groups = read_refs(dir);

  // Three case points: p = 2, 3, 4, class separated (first d of each: case 0, 30, 60).
  const int cids[3] = {0, 30, 60};
  struct EvalJob {
    int cid;
    int p;
    double d;
    int order;
    std::array<int, 6> t;
  };
  std::vector<EvalJob> jobs;
  for (int cid : cids) {
    const auto& pt = pts.at(cid);
    for (double d : {0.0, -1.0}) {
      jobs.push_back({cid, pt.p, d, 0, {-1, -1, -1, -1, -1, -1}});
      for (const auto& G : all_groups) {
        if (G.cid != cid || G.order < 1 || G.order > 4) continue;
        jobs.push_back({cid, pt.p, d, G.order, G.t});
      }
    }
  }
  const int nj = int(jobs.size());
  REQUIRE(nj > 0);

  Kokkos::View<int* [8], Kokkos::LayoutRight> meta("meta", nj);
  Kokkos::View<double*> ds("ds", nj);
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> a_view("a", nj);
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> y_view("y", nj);
  Kokkos::View<int*> ok_view("ok", nj);

  auto hm = Kokkos::create_mirror_view(meta);
  auto hd = Kokkos::create_mirror_view(ds);
  auto ha = Kokkos::create_mirror_view(a_view);
  double w_val = 0.0, w_d1 = 0.0, w_dk = 0.0;
  for (int g = 0; g < nj; ++g) {
    const auto& J = jobs[g];
    const auto& pt = pts.at(J.cid);
    hm(g, 0) = J.p;
    hm(g, 1) = J.order;
    for (int k = 0; k < 6; ++k) hm(g, 2 + k) = J.t[k];
    hd(g) = J.d;
    for (int k = 0; k < max_out; ++k) ha(g, k) = k < int(pt.a.size()) ? pt.a[k] : 0.0;
  }
  Kokkos::deep_copy(meta, hm);
  Kokkos::deep_copy(ds, hd);
  Kokkos::deep_copy(a_view, ha);

  const int ws = lm::matrix_power_scratch(max_p);
  const int chunk = std::min(nj, max_chunk);
  Kokkos::View<double**, Kokkos::LayoutRight> scratch("scratch", chunk, ws);
  for (int g0 = 0; g0 < nj; g0 += chunk) {
    const int g1 = std::min(nj, g0 + chunk);
    Kokkos::parallel_for(
        "matrix_power_special_d", Kokkos::RangePolicy<>(g0, g1), KOKKOS_LAMBDA(int g) {
          const int p = meta(g, 0), K = meta(g, 1);
          int t[6];
          for (int k = 0; k < 6; ++k) t[k] = meta(g, 2 + k);
          double out[max_out];
          for (int k = 0; k < max_out; ++k) out[k] = 0.0;
          const bool ok = eval_power(p, ds(g), K, &a_view(g, 0), t, out, &scratch(g - g0, 0));
          ok_view(g) = ok ? 1 : 0;
          for (int k = 0; k < max_out; ++k) y_view(g, k) = out[k];
        });
    Kokkos::fence();
  }

  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y_view);
  auto hok = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ok_view);

  const double eps = std::ldexp(1.0, -52);
  constexpr double bound_dm1_val_ulpN = 16.0;  // worst measured 7.2
  constexpr double bound_dm1_d1 = 1e-14;  // worst measured 2.7e-15
  constexpr double bound_dm1_dk = 5e-14;  // worst measured 1.5e-14

  for (int g = 0; g < nj; ++g) {
    const auto& J = jobs[g];
    const auto& pt = pts.at(J.cid);
    const int n = J.p * (J.p + 1) / 2;
    CHECK(hok(g) == 1);
    if (J.d == 0.0) {
      if (J.order == 0) {
        for (int i = 0; i < J.p; ++i)
          for (int j = 0; j <= i; ++j)
            CHECK(hy(g, lm::detail_matrix_taylor::packed(i, j)) == (i == j ? 1.0 : 0.0));
      } else {
        for (int k = 0; k < n; ++k) CHECK(hy(g, k) == 0.0);
      }
    } else {
      double max_a = 0.0;
      for (int k = 0; k < n; ++k) max_a = std::fmax(max_a, std::fabs(pt.a[k]));
      if (J.order == 0) {
        double err = 0.0;
        for (int k = 0; k < n; ++k) err = std::fmax(err, std::fabs(hy(g, k) - pt.a[k]));
        w_val = std::fmax(w_val, err / (max_a * eps));
        CHECK(err / (max_a * eps) <= bound_dm1_val_ulpN);
      } else if (J.order == 1) {
        const int dir_k = J.t[0];
        double err = 0.0;
        for (int k = 0; k < n; ++k) err = std::fmax(err, std::fabs(hy(g, k) - (k == dir_k ? 1.0 : 0.0)));
        w_d1 = std::fmax(w_d1, err);
        CHECK(err <= bound_dm1_d1);
      } else {
        double err = 0.0;
        for (int k = 0; k < n; ++k) err = std::fmax(err, std::fabs(hy(g, k)));
        w_dk = std::fmax(w_dk, err / max_a);
        CHECK(err / max_a <= bound_dm1_dk);
      }
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
    MESSAGE("matrix_power d = -1: value ulpN ", w_val, ", order 1 ", w_d1, ", orders 2-4 ", w_dk);
}

void matrix_power_non_spd_case() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  Kokkos::View<double[3][3], Kokkos::LayoutRight> a_view("a");
  Kokkos::View<double[3][3], Kokkos::LayoutRight> y0_view("y0");
  Kokkos::View<double[3][3], Kokkos::LayoutRight> y2_view("y2");
  Kokkos::View<int[3]> ok0_view("ok0");
  Kokkos::View<int[3]> ok2_view("ok2");

  auto ha = Kokkos::create_mirror_view(a_view);
  // 0: eigenvalues 3, -1
  ha(0, 0) = 1.0;
  ha(0, 1) = 2.0;
  ha(0, 2) = 1.0;
  // 1: NaN off-diagonal
  ha(1, 0) = 1.0;
  ha(1, 1) = qnan;
  ha(1, 2) = 1.0;
  // 2: eigenvalue 0
  ha(2, 0) = 0.0;
  ha(2, 1) = 0.0;
  ha(2, 2) = 0.0;
  Kokkos::deep_copy(a_view, ha);

  const int ws = lm::matrix_power_scratch(2);
  Kokkos::View<double**, Kokkos::LayoutRight> scratch("scratch", 3, ws);
  Kokkos::parallel_for(
      "matrix_power_non_spd", Kokkos::RangePolicy<>(0, 3), KOKKOS_LAMBDA(int i) {
        const int idx[2] = {0, 1};
        double out0[3] = {0.0, 0.0, 0.0};
        double out2[3] = {0.0, 0.0, 0.0};
        double* w = &scratch(i, 0);
        ok0_view(i) = lm::matrix_power(2, 0.5, &a_view(i, 0), out0, w) ? 1 : 0;
        ok2_view(i) = lm::matrix_power_dk<2>(2, 0.5, &a_view(i, 0), idx, out2, w) ? 1 : 0;
        for (int k = 0; k < 3; ++k) {
          y0_view(i, k) = out0[k];
          y2_view(i, k) = out2[k];
        }
      });
  Kokkos::fence();

  auto hy0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y0_view);
  auto hy2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y2_view);
  auto hok0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ok0_view);
  auto hok2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ok2_view);

  for (int i = 0; i < 3; ++i) {
    CHECK(hok0(i) == 0);
    CHECK(hok2(i) == 0);
    for (int k = 0; k < 3; ++k) {
      CHECK(std::isnan(hy0(i, k)));
      CHECK(std::isnan(hy2(i, k)));
    }
  }
}

TEST_CASE("math: matrix_power against mpmath") { matrix_power_mpmath_case(); }
TEST_CASE("math: matrix_power derivatives against differences") { matrix_power_differences_case(); }
TEST_CASE("math: matrix_power at d = 0 and d = -1") { matrix_power_special_d_case(); }
TEST_CASE("math: matrix_power refuses a matrix that is not positive definite") { matrix_power_non_spd_case(); }
