// Tests for the closed parameter derivatives of log F and log(1 - F) of powerexp_distrib
// (include/laplace/distrib/powerexp.hpp): comparison against the mpmath references on the device,
// exact reductions to gaussian1_distrib at p = 2 and laplace1_distrib at p = 1, and limits at the
// location y = mu.
#include <doctest/doctest.h>

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/powerexp.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace ld = laplace::distrib;
using pe = ld::powerexp_distrib;
using ld::detail_powerexp::pos3;

constexpr double EPS = 2.220446049250313e-16;
constexpr double INF = std::numeric_limits<double>::infinity();

struct ref_row {
  int K = 0, a = 0, b = 0, c = 0;
  double y = 0, hi = 0, lo = 0, mu = 0, sigma = 0, p = 0;
};

struct point_key {
  double y = 0, mu = 0, sigma = 0, p = 0;
  bool operator<(const point_key& o) const {
    return std::tie(y, mu, sigma, p) < std::tie(o.y, o.mu, o.sigma, o.p);
  }
};

std::vector<std::string> split_csv(const char* line) {
  std::vector<std::string> f;
  std::string cur;
  for (const char* q = line; *q && *q != '\n' && *q != '\r'; ++q) {
    if (*q == ',') {
      f.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(*q);
    }
  }
  f.push_back(cur);
  return f;
}

// y,K,a,b,c,hi,lo,mu,sigma,p
std::vector<ref_row> read_reference(const char* name) {
  std::vector<ref_row> rows;
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/" + name;
  std::FILE* f = std::fopen(path.c_str(), "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    const auto s = split_csv(line);
    if (s.size() != 10) continue;
    ref_row r;
    auto num = [&](int i) { return std::strtod(s[i].c_str(), nullptr); };
    auto in = [&](int i) { return std::atoi(s[i].c_str()); };
    r.y = num(0), r.K = in(1), r.a = in(2), r.b = in(3), r.c = in(4), r.hi = num(5), r.lo = num(6);
    r.mu = num(7), r.sigma = num(8), r.p = num(9);
    rows.push_back(r);
  }
  std::fclose(f);
  return rows;
}

}  // namespace

// Evaluate log_cdf_dk<K> at (mu, sigma, p, y) and log_ccdf_dk<K> at the mirrored law
// (2*y - mu, sigma, p, y) inside a Kokkos kernel (named function with external linkage for nvcc).
template <int K>
void powerexp_cdf_eval_order(const std::vector<double>& ys, const std::vector<double>& mus,
                             const std::vector<double>& sigmas, const std::vector<double>& ps,
                             std::vector<double>& out_cdf, std::vector<double>& out_ccdf) {
  const int n = static_cast<int>(ys.size());
  constexpr int sz = laplace::distrib::sym_tensor<3, K>::size;
  Kokkos::View<double*, Kokkos::LayoutRight> yv("yv", n), muv("muv", n), sgv("sgv", n), pv("pv", n);
  auto hy = Kokkos::create_mirror_view(yv);
  auto hmu = Kokkos::create_mirror_view(muv);
  auto hsg = Kokkos::create_mirror_view(sgv);
  auto hp = Kokkos::create_mirror_view(pv);
  for (int i = 0; i < n; ++i) {
    hy(i) = ys[i];
    hmu(i) = mus[i];
    hsg(i) = sigmas[i];
    hp(i) = ps[i];
  }
  Kokkos::deep_copy(yv, hy);
  Kokkos::deep_copy(muv, hmu);
  Kokkos::deep_copy(sgv, hsg);
  Kokkos::deep_copy(pv, hp);

  Kokkos::View<double**, Kokkos::LayoutRight> d_cdf("cdf", n, sz), d_ccdf("ccdf", n, sz);
  Kokkos::parallel_for(
      "powerexp_cdf_ref", n, KOKKOS_LAMBDA(const int i) {
        const laplace::distrib::powerexp_distrib law{muv(i), sgv(i), pv(i)};
        const auto tc = law.log_cdf_dk<K>(yv(i));
        const laplace::distrib::powerexp_distrib mir{2.0 * yv(i) - muv(i), sgv(i), pv(i)};
        const auto tu = mir.log_ccdf_dk<K>(yv(i));
        for (int j = 0; j < sz; ++j) {
          d_cdf(i, j) = tc[j];
          d_ccdf(i, j) = tu[j];
        }
      });
  auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_cdf);
  auto hu = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_ccdf);
  out_cdf.resize(static_cast<std::size_t>(n) * sz);
  out_ccdf.resize(static_cast<std::size_t>(n) * sz);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < sz; ++j) {
      out_cdf[static_cast<std::size_t>(i) * sz + j] = hc(i, j);
      out_ccdf[static_cast<std::size_t>(i) * sz + j] = hu(i, j);
    }
  }
}

void powerexp_cdf_reference_case() {
  constexpr double bound[7] = {0, 560, 550, 580, 2200, 2700, 1500};
  const auto rows = read_reference("distrib_powerexp_cdf.csv");
  REQUIRE(rows.size() > 100);

  std::map<point_key, int> pt_index;
  std::vector<double> ys, mus, sigmas, ps;
  std::map<std::pair<int, int>, double> scale;
  std::vector<std::pair<int, ref_row>> by_order[7];

  for (const auto& r : rows) {
    if (r.K < 1 || r.K > 6) continue;
    const point_key pk{r.y, r.mu, r.sigma, r.p};
    auto it = pt_index.find(pk);
    int idx = 0;
    if (it == pt_index.end()) {
      idx = static_cast<int>(ys.size());
      pt_index.emplace(pk, idx);
      ys.push_back(r.y);
      mus.push_back(r.mu);
      sigmas.push_back(r.sigma);
      ps.push_back(r.p);
    } else {
      idx = it->second;
    }
    double& sc = scale[{idx, r.K}];
    sc = std::fmax(sc, std::fabs(r.hi));
    by_order[r.K].push_back({idx, r});
  }

  std::vector<double> val_cdf[7], val_ccdf[7];
  powerexp_cdf_eval_order<1>(ys, mus, sigmas, ps, val_cdf[1], val_ccdf[1]);
  powerexp_cdf_eval_order<2>(ys, mus, sigmas, ps, val_cdf[2], val_ccdf[2]);
  powerexp_cdf_eval_order<3>(ys, mus, sigmas, ps, val_cdf[3], val_ccdf[3]);
  powerexp_cdf_eval_order<4>(ys, mus, sigmas, ps, val_cdf[4], val_ccdf[4]);
  powerexp_cdf_eval_order<5>(ys, mus, sigmas, ps, val_cdf[5], val_ccdf[5]);
  powerexp_cdf_eval_order<6>(ys, mus, sigmas, ps, val_cdf[6], val_ccdf[6]);

  constexpr int sizes[7] = {1, 3, 6, 10, 15, 21, 28};
  // worst error and its zeta per (side, K, p)
  std::map<double, std::pair<double, double>> worst[2][7];
  for (int K = 1; K <= 6; ++K) {
    const int sz = sizes[K];
    for (const auto& entry : by_order[K]) {
      const int idx = entry.first;
      const ref_row& r = entry.second;
      const int pos = pos3(r.a, r.b, r.c);
      const double sc = std::fmax(scale[{idx, K}], 1e-300);
      const double zeta = (r.y - r.mu) / r.sigma;

      const double vc = val_cdf[K][static_cast<std::size_t>(idx) * sz + pos];
      const double ec = std::isfinite(vc) ? std::fabs((vc - r.hi) - r.lo) / sc / EPS : INF;
      auto& wc = worst[0][K][r.p];
      if (ec >= wc.first) wc = {ec, zeta};
      INFO("log_cdf K=" << K << " (a,b,c)=" << r.a << r.b << r.c << " p=" << r.p << " zeta=" << zeta
                        << " err=" << ec);
      CHECK(ec <= bound[K]);

      const double sgn = (r.a % 2 == 0) ? 1.0 : -1.0;
      const double vu = val_ccdf[K][static_cast<std::size_t>(idx) * sz + pos];
      const double eu = std::isfinite(vu) ? std::fabs((vu - sgn * r.hi) - sgn * r.lo) / sc / EPS : INF;
      auto& wu = worst[1][K][r.p];
      if (eu >= wu.first) wu = {eu, zeta};
      INFO("log_ccdf K=" << K << " (a,b,c)=" << r.a << r.b << r.c << " p=" << r.p << " zeta=" << zeta
                         << " err=" << eu);
      CHECK(eu <= bound[K]);
    }
  }

  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    const char* sides[2] = {"log_cdf", "log_ccdf"};
    for (int side = 0; side < 2; ++side) {
      for (int K = 1; K <= 6; ++K) {
        for (const auto& kv : worst[side][K]) {
          std::printf("%s K=%d p=%g %.3g zeta=%g\n", sides[side], K, kv.first, kv.second.first, kv.second.second);
        }
      }
    }
  }
}

TEST_CASE("powerexp: derivatives of log F against the mpmath references") { powerexp_cdf_reference_case(); }

namespace {

template <int K>
void check_reduction_order(double mu, double sigma, const double* zetas, int nz, double bound,
                           std::pair<double, double>& worst_g, std::pair<double, double>& worst_l) {
  const double inv_s2 = 1.0 / std::sqrt(2.0);
  const pe d2{mu, sigma, 2.0};
  const pe d1{mu, sigma, 1.0};
  const ld::gaussian1_distrib g{mu, sigma};
  const ld::laplace1_distrib l{mu, sigma * inv_s2};

  for (int i = 0; i < nz; ++i) {
    const double zeta = zetas[i];
    const double y = mu + sigma * zeta;

    const auto pg = d2.log_cdf_dk<K>(y);
    const auto rg = g.log_cdf_dk<K>(y);
    double sc_g = 0.0;
    for (int b = 0; b <= K; ++b) sc_g = std::fmax(sc_g, std::fabs(rg[b]));
    sc_g = std::fmax(sc_g, 1e-300);
    for (int b = 0; b <= K; ++b) {
      const double v = pg[pos3(K - b, b, 0)];
      const double e = std::isfinite(v) ? std::fabs(v - rg[b]) / sc_g / EPS : INF;
      if (e >= worst_g.first) worst_g = {e, zeta};
      INFO("reduction p=2 K=" << K << " b=" << b << " zeta=" << zeta << " err=" << e);
      CHECK(e <= bound);
    }

    const auto pl = d1.log_cdf_dk<K>(y);
    const auto rl = l.log_cdf_dk<K>(y);
    double sc_l = 0.0;
    double fac = 1.0;
    for (int b = 0; b <= K; ++b, fac *= inv_s2) sc_l = std::fmax(sc_l, std::fabs(rl[b] * fac));
    sc_l = std::fmax(sc_l, 1e-300);
    fac = 1.0;
    for (int b = 0; b <= K; ++b, fac *= inv_s2) {
      const double v = pl[pos3(K - b, b, 0)];
      const double ref = rl[b] * fac;
      const double e = std::isfinite(v) ? std::fabs(v - ref) / sc_l / EPS : INF;
      if (e >= worst_l.first) worst_l = {e, zeta};
      INFO("reduction p=1 K=" << K << " b=" << b << " zeta=" << zeta << " err=" << e);
      CHECK(e <= bound);
    }
  }
}

template <int K>
void check_location_gaussian(double mu, double sigma) {
  const pe d{mu, sigma, 2.0};
  const ld::gaussian1_distrib g{mu, sigma};
  const auto p = d.log_cdf_dk<K>(mu);
  const auto r = g.log_cdf_dk<K>(mu);
  double sc = 0.0;
  for (int b = 0; b <= K; ++b) sc = std::fmax(sc, std::fabs(r[b]));
  sc = std::fmax(sc, 1e-300);
  for (int b = 0; b <= K; ++b) {
    const double v = p[pos3(K - b, b, 0)];
    INFO("location p=2 K=" << K << " b=" << b);
    CHECK(std::isfinite(v));
    CHECK(std::fabs(v - r[b]) <= 64.0 * EPS * sc);
  }
}

}  // namespace

TEST_CASE("powerexp: derivatives of log F at p = 2 and p = 1 are those of gaussian1 and laplace1") {
  constexpr double reduction_bound[7] = {0, 170, 170, 170, 170, 170, 600};
  const double mu = 0.5, sigma = 2.0;
  const double zetas[6] = {-9.0, -1.3, -0.2, 0.2, 1.3, 9.0};
  std::pair<double, double> wg[7], wl[7];
  check_reduction_order<1>(mu, sigma, zetas, 6, reduction_bound[1], wg[1], wl[1]);
  check_reduction_order<2>(mu, sigma, zetas, 6, reduction_bound[2], wg[2], wl[2]);
  check_reduction_order<3>(mu, sigma, zetas, 6, reduction_bound[3], wg[3], wl[3]);
  check_reduction_order<4>(mu, sigma, zetas, 6, reduction_bound[4], wg[4], wl[4]);
  check_reduction_order<5>(mu, sigma, zetas, 6, reduction_bound[5], wg[5], wl[5]);
  check_reduction_order<6>(mu, sigma, zetas, 6, reduction_bound[6], wg[6], wl[6]);
  if (std::getenv("LAPLACE_PRINT_ERRORS")) {
    for (int K = 1; K <= 6; ++K) {
      std::printf("reduction K=%d p=%g %.3g zeta=%g\n", K, 1.0, wl[K].first, wl[K].second);
      std::printf("reduction K=%d p=%g %.3g zeta=%g\n", K, 2.0, wg[K].first, wg[K].second);
    }
  }
}

TEST_CASE("powerexp: derivatives of log F at the location") {
  const double mu = 0.5, sigma = 2.0;

  SUBCASE("p = 3: orders 1 to 3 finite, exact order 1 and (2,0,0)") {
    const pe d{mu, sigma, 3.0};
    const auto d1 = d.log_cdf_dk<1>(mu);
    const auto d2 = d.log_cdf_dk<2>(mu);
    const auto d3 = d.log_cdf_dk<3>(mu);
    for (int i = 0; i < ld::sym_tensor<3, 1>::size; ++i) CHECK(std::isfinite(d1[i]));
    for (int i = 0; i < ld::sym_tensor<3, 2>::size; ++i) CHECK(std::isfinite(d2[i]));
    for (int i = 0; i < ld::sym_tensor<3, 3>::size; ++i) CHECK(std::isfinite(d3[i]));

    const double f0 = std::exp(d.logpdf(mu));
    const double want1 = -2.0 * f0;
    CHECK(std::fabs(d1[pos3(1, 0, 0)] - want1) <= 4.0 * EPS * std::fabs(want1));
    CHECK(d1[pos3(0, 1, 0)] == 0.0);
    CHECK(d1[pos3(0, 0, 1)] == 0.0);

    const double want2 = -want1 * want1;
    CHECK(std::fabs(d2[pos3(2, 0, 0)] - want2) <= 8.0 * EPS * std::fabs(want2));
  }

  SUBCASE("p = 1.5: component (3,0,0) of log F is +infinity and of log(1 - F) is -infinity") {
    const pe d{mu, sigma, 1.5};
    CHECK(d.log_cdf_dk<3>(mu)[pos3(3, 0, 0)] == INF);
    CHECK(d.log_ccdf_dk<3>(mu)[pos3(3, 0, 0)] == -INF);
  }

  SUBCASE("p = 2: components with c = 0 of orders 1 to 5 equal gaussian1") {
    check_location_gaussian<1>(mu, sigma);
    check_location_gaussian<2>(mu, sigma);
    check_location_gaussian<3>(mu, sigma);
    check_location_gaussian<4>(mu, sigma);
    check_location_gaussian<5>(mu, sigma);
  }
}
