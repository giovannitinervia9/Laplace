// factor_analytic_pdmat at vanishing specific variances: M^-1 and log det M
// with their derivatives to order 6 against the mpmath reference
// (tools/reference/pdmat_factor_analytic_vanishing.py), agreement of Woodbury
// and the sweep at woodbury_max_ratio, non-representable regime with more tiny
// variances than factors, and cholesky_factor() against log_det() and matrix().
// Set LAPLACE_PRINT_ERRORS=1 to print the error table.
#include <doctest/doctest.h>

#include <laplace/pdmat/factor_analytic.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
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

namespace {

namespace lp = laplace::pdmat;
using fa_pdmat = lp::factor_analytic_pdmat;

constexpr int max_p = 5;
constexpr int max_out = 15;  // packed_size(5)
constexpr int max_n = 14;    // parameters at (p, d) = (5, 2)

template <int K>
KOKKOS_INLINE_FUNCTION bool eval_k(const fa_pdmat& s, int quantity, const int* tup, const double* u, double* out,
                                   double* w) {
  int idx[K];
  for (int k = 0; k < K; ++k) idx[k] = tup[k];
  if (quantity == 0) return s.template matrix_dk<K>(u, idx, out, w);
  if (quantity == 1) return s.template inverse_dk<K>(u, idx, out, w);
  out[0] = s.template log_det_dk<K>(u, idx, w);
  return true;
}

// out = the quantity along the tuple of order K; zeroed if identically zero
KOKKOS_INLINE_FUNCTION void eval(const fa_pdmat& s, int quantity, int K, const int* tup, const double* u, double* out,
                                 double* w) {
  const int n = quantity == 2 ? 1 : lp::packed_size(s.dim);
  bool nz = true;
  switch (K) {
    case 0:
      if (quantity == 0) s.matrix(u, out, w);
      else if (quantity == 1) s.inverse(u, out, w);
      else out[0] = s.log_det(u, w);
      break;
    case 1: nz = eval_k<1>(s, quantity, tup, u, out, w); break;
    case 2: nz = eval_k<2>(s, quantity, tup, u, out, w); break;
    case 3: nz = eval_k<3>(s, quantity, tup, u, out, w); break;
    case 4: nz = eval_k<4>(s, quantity, tup, u, out, w); break;
    case 5: nz = eval_k<5>(s, quantity, tup, u, out, w); break;
    default: nz = eval_k<6>(s, quantity, tup, u, out, w); break;
  }
  if (!nz)
    for (int k = 0; k < n; ++k) out[k] = 0.0;
}

struct Group {
  int p, d, quantity, order;
  std::string ukey;
  std::vector<int> tup;
  std::vector<double> u;
  std::vector<int> pos;
  std::vector<double> hi, lo;
};

std::vector<double> split_hex(const std::string& s) {
  std::vector<double> v;
  std::stringstream ss(s);
  std::string f;
  while (std::getline(ss, f, ';')) v.push_back(std::strtod(f.c_str(), nullptr));
  return v;
}

std::vector<Group> read_groups(const std::string& path) {
  std::ifstream in(path);
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  std::map<std::tuple<int, int, std::string, int, std::string>, int> where;
  std::vector<Group> g;
  while (std::getline(in, line)) {
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string x;
    while (std::getline(ss, x, ',')) f.push_back(x);
    const int p = std::stoi(f[0]), d = std::stoi(f[1]), q = std::stoi(f[3]), K = std::stoi(f[4]);
    const auto key = std::make_tuple(p, d, f[2], q, f[5]);
    auto it = where.find(key);
    if (it == where.end()) {
      it = where.emplace(key, int(g.size())).first;
      Group G{p, d, q, K, f[2], {}, split_hex(f[2]), {}, {}, {}};
      if (K > 0)
        for (double t : split_hex(f[5])) G.tup.push_back(int(t));
      g.push_back(G);
    }
    Group& gr = g[it->second];
    gr.pos.push_back(q == 2 ? 0 : lp::packed_index(std::stoi(f[6]), std::stoi(f[7])));
    gr.hi.push_back(std::strtod(f[8].c_str(), nullptr));
    gr.lo.push_back(std::strtod(f[9].c_str(), nullptr));
  }
  return g;
}

const char* qname[] = {"inverse", "log_det"};

}  // namespace

void pdmat_factor_analytic_vanishing_case() {
  const auto groups = read_groups(std::string(LAPLACE_REFERENCE_DIR) + "/pdmat_factor_analytic_vanishing.csv");
  const int ng = int(groups.size());
  REQUIRE(ng > 0);
  int sw = 0;
  for (int p = 1; p <= max_p; ++p)
    for (int d = 0; d <= p; ++d) sw = std::max(sw, fa_pdmat(p, d).scratch_size());

  Kokkos::View<int* [11]> meta("meta", ng);
  Kokkos::View<double* [max_n]> uu("u", ng);
  auto hm = Kokkos::create_mirror_view(meta);
  auto hu = Kokkos::create_mirror_view(uu);
  for (int g = 0; g < ng; ++g) {
    const Group& G = groups[g];
    hm(g, 0) = G.p, hm(g, 1) = G.d, hm(g, 2) = G.quantity, hm(g, 3) = G.order;
    for (int k = 0; k < 6; ++k) hm(g, 4 + k) = k < G.order ? G.tup[k] : 0;
    hm(g, 10) = 0;
    for (int k = 0; k < max_n; ++k) hu(g, k) = k < int(G.u.size()) ? G.u[k] : 0.0;
  }
  Kokkos::deep_copy(meta, hm);
  Kokkos::deep_copy(uu, hu);

  Kokkos::View<double* [max_out]> y("y", ng);
  constexpr int chunk = 2048;
  Kokkos::View<double**, Kokkos::LayoutRight> scratch("scratch", chunk, sw);
  for (int g0 = 0; g0 < ng; g0 += chunk) {
    const int g1 = std::min(ng, g0 + chunk);
    Kokkos::parallel_for(
        "pdmat_factor_analytic_vanishing", Kokkos::RangePolicy<>(g0, g1), KOKKOS_LAMBDA(int g) {
          const fa_pdmat s(meta(g, 0), meta(g, 1));
          const int q = meta(g, 2), K = meta(g, 3);
          int tup[6];
          for (int k = 0; k < 6; ++k) tup[k] = meta(g, 4 + k);
          double u[max_n], a[max_out];
          for (int k = 0; k < max_n; ++k) u[k] = uu(g, k);
          double* w = &scratch(g - g0, 0);
          eval(s, q, K, tup, u, a, w);
          for (int k = 0; k < max_out; ++k) y(g, k) = a[k];
        });
    Kokkos::fence();
  }
  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);

  std::map<std::tuple<int, int, std::string>, double> value_scale;
  for (const Group& G : groups)
    if (G.quantity == 1 && G.order == 0) {
      double s = 0.0;
      for (double h : G.hi) s = std::fmax(s, std::fabs(h));
      value_scale[{G.p, G.d, G.ukey}] = s;
    }

  double worst[2][7] = {};
  int worst_g[2][7];
  for (int q = 0; q < 2; ++q)
    for (int K = 0; K <= 6; ++K) worst_g[q][K] = -1;
  const double eps = std::ldexp(1.0, -52);
  for (int g = 0; g < ng; ++g) {
    const Group& G = groups[g];
    if (G.quantity != 1 && G.quantity != 2) continue;
    double scale = 0.0, err = 0.0;
    auto ref = [&](std::size_t r) { return std::fabs(G.hi[r]) < 1e-25 ? 0.0 : G.hi[r]; };
    for (std::size_t r = 0; r < G.pos.size(); ++r) scale = std::fmax(scale, std::fabs(ref(r)));
    // The scale is the size of the derivative, but for the inverse with d = p. There A = Lambda^-1 is a polynomial in the
    // loadings, so M^-1, about A^T A of order 1, has loading derivatives of order 3 and more that are sums of terms of the
    // order of M^-1 with exact sum of the order of psi: no route in double precision gives them a relative accuracy. For
    // these alone the scale is the size of the terms: |M^-1|, times psi_i |M^-1| for each distinct log(sd_i) of the tuple.
    if (G.quantity == 2) {
      scale = std::fmax(scale, 1.0);
    } else {
      const double inverse = value_scale.at({G.p, G.d, G.ukey});
      const int nl = int(G.u.size()) - G.p;
      int loadings = 0;
      double terms = inverse;
      for (std::size_t k = 0; k < G.tup.size(); ++k) {
        if (G.tup[k] < nl) {
          ++loadings;
        } else if (k == 0 || G.tup[k] != G.tup[k - 1]) {
          terms *= std::exp(2.0 * G.u[G.tup[k]]) * inverse;
        }
      }
      // a reference below 1e-25, taken as 0 (see ref), is asked of the library beside the inverse
      if (scale == 0.0) {
        scale = inverse;
      } else if (G.p == G.d && loadings >= 3) {
        scale = std::fmax(scale, terms);
      }
    }
    for (std::size_t r = 0; r < G.pos.size(); ++r) {
      const double lo = ref(r) == 0.0 ? 0.0 : G.lo[r];
      const double val = hy(g, G.pos[r]);
      const double e = std::isfinite(val) ? std::fabs((val - ref(r)) - lo) : INFINITY;
      err = std::fmax(err, std::isfinite(e) ? e : INFINITY);
    }
    const double ulp = err / (scale * eps);
    const int row = G.quantity - 1;
    double& w = worst[row][G.order];
    if (worst_g[row][G.order] < 0 || !(ulp <= w)) w = ulp, worst_g[row][G.order] = g;
  }

  const double bound[2][7] = {{4, 10, 15, 40, 150, 100, 80},
                              {4, 6, 20, 40, 100, 250, 1500}};
  const bool print = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  for (int q = 0; q < 2; ++q)
    for (int K = 0; K <= 6; ++K) {
      REQUIRE(worst_g[q][K] >= 0);
      const Group& G = groups[worst_g[q][K]];
      const double min_t = *std::min_element(G.u.end() - G.p, G.u.end());
      std::string tup;
      for (int t : G.tup) tup += std::to_string(t) + " ";
      if (print)
        std::printf("factor_analytic_vanishing %-8s K=%d  %10.2f  (p %d d %d, min_t %g, tuple %s)\n", qname[q], K,
                    worst[q][K], G.p, G.d, min_t, tup.c_str());
      CHECK_MESSAGE(worst[q][K] <= bound[q][K],
                    std::string(qname[q]) << " order " << K << ": " << worst[q][K] << " ulp at p " << G.p << " d "
                                          << G.d << " min_t " << min_t);
    }
}

TEST_CASE("factor_analytic_pdmat: vanishing variances against mpmath") { pdmat_factor_analytic_vanishing_case(); }

TEST_CASE("factor_analytic_pdmat: the two routes agree at the change of formula") {
  const int shapes[][2] = {{5, 2}, {4, 1}};
  for (const auto& sh : shapes) {
    const fa_pdmat s(sh[0], sh[1]);
    const int p = s.dim, d = s.n_factors, nl = s.n_loadings(), np = lp::packed_size(p);
    std::vector<double> u_lo(s.n_params(), 0.0), u_hi(s.n_params(), 0.0), w(s.scratch_size());
    for (int k = 0; k < nl; ++k) u_lo[k] = u_hi[k] = 0.5 * std::sin(1.3 * k + 0.4);
    double sq = 0.0;
    for (int c = 0; c < d; ++c) sq += u_lo[nl - d + c] * u_lo[nl - d + c];
    u_lo[nl + p - 1] = 0.5 * std::log(sq / (fa_pdmat::woodbury_max_ratio * (1.0 - 1e-9)));
    u_hi[nl + p - 1] = 0.5 * std::log(sq / (fa_pdmat::woodbury_max_ratio * (1.0 + 1e-9)));

    const double ld_lo = s.log_det(u_lo.data(), w.data());
    const double ld_hi = s.log_det(u_hi.data(), w.data());
    CHECK(std::fabs(ld_lo - ld_hi) <= 1e-10 * std::fmax(1.0, std::fmax(std::fabs(ld_lo), std::fabs(ld_hi))));

    std::vector<double> inv_lo(np), inv_hi(np);
    s.inverse(u_lo.data(), inv_lo.data(), w.data());
    s.inverse(u_hi.data(), inv_hi.data(), w.data());
    double scale = 0.0;
    for (int k = 0; k < np; ++k) scale = std::fmax(scale, std::fmax(std::fabs(inv_lo[k]), std::fabs(inv_hi[k])));
    for (int k = 0; k < np; ++k) CHECK(std::fabs(inv_lo[k] - inv_hi[k]) <= 1e-10 * scale);
  }
}

TEST_CASE("factor_analytic_pdmat: more tiny variances than factors, not representable") {
  const fa_pdmat s(3, 1);
  const double theta[6] = {0.0, 0.5, 0.5, -400.0, -400.0, -400.0};
  std::vector<double> w(s.scratch_size()), inv(lp::packed_size(3));
  CHECK_FALSE(std::isfinite(s.log_det(theta, w.data())));
  s.inverse(theta, inv.data(), w.data());
  for (int i = 0; i < 3; ++i) CHECK_FALSE(std::isfinite(inv[lp::packed_index(i, i)]));
}

TEST_CASE("factor_analytic_pdmat: the Cholesky factor") {
  const auto groups = read_groups(std::string(LAPLACE_REFERENCE_DIR) + "/pdmat_factor_analytic_vanishing.csv");
  int tested = 0;
  for (const Group& G : groups) {
    if (G.quantity != 2 || G.order != 0) continue;
    ++tested;
    const fa_pdmat s(G.p, G.d);
    const int p = G.p, np = lp::packed_size(p);
    std::vector<double> w(s.scratch_size()), L(np), M(np);
    s.cholesky_factor(G.u.data(), L.data(), w.data());
    const double ld = s.log_det(G.u.data(), w.data());
    double sum_log = 0.0;
    for (int a = 0; a < p; ++a) sum_log += std::log(L[lp::packed_index(a, a)]);
    CHECK(std::fabs(2.0 * sum_log - ld) <= 1e-13 * std::fmax(1.0, std::fabs(ld)));

    s.matrix(G.u.data(), M.data(), w.data());
    double max_m = 0.0;
    for (int k = 0; k < np; ++k) max_m = std::fmax(max_m, std::fabs(M[k]));
    for (int i = 0; i < p; ++i)
      for (int j = 0; j <= i; ++j) {
        double prod = 0.0;
        for (int k = 0; k <= j; ++k) prod += L[lp::packed_index(i, k)] * L[lp::packed_index(j, k)];
        CHECK(std::fabs(prod - M[lp::packed_index(i, j)]) <= 8.0 * 1e-15 * max_m);
      }
  }
  REQUIRE(tested > 0);
}
