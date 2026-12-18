// The partial-autocorrelation bijector (pacf_ar_bijector) against the mpmath
// references (tools/reference/bijector_pacf_ar.py), central differences, round
// trips, scalar/Toeplitz twins, and non-stationary inputs.
// Set LAPLACE_PRINT_ERRORS=1 to print the error table.
#include <doctest/doctest.h>

#include <laplace/bijector/pacf_ar.hpp>
#include <laplace/pdmat/toeplitz.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

namespace lb = laplace::bijector;

static_assert(sizeof(lb::pacf_ar_bijector) == sizeof(int));

// Bounds: the measured worst on gcc (in brackets) with a margin. [direction][order], ulpN.
// inverse map [0.95 1.5 2.4 3.3 5.9 16 15]; inverse log-Jacobian [1.2 1.4 1.2 1.7 1.9 5.4 15];
// forward map [412 6528 11151 20422 17929 32590 25999] and forward log-Jacobian
// [146 5541 8111 19199 17061 37729 25696], all at q = 5, point 2, where |r_a| reaches tanh 2.5 = 0.987
// and the step-down divides by 1 - r_a^2 down to 0.027 five times.
constexpr double bound_map[2][7] = {
    {2, 4, 8, 8, 16, 32, 32},
    {1000, 15000, 25000, 45000, 40000, 70000, 60000},
};
constexpr double bound_lj[2][7] = {
    {4, 4, 4, 4, 4, 16, 32},
    {300, 12000, 17000, 40000, 35000, 80000, 60000},
};
constexpr double bound_round_y = 1e-10;   // [2.5e-11, at y = 6, where dy/dxi is about 4e4]
constexpr double bound_round_xi = 1e-14;  // [3.6e-15]
constexpr double bound_q1 = 2e-15;        // [4.9e-16], relative
constexpr double bound_unit_root = 1e-14; // [2.3e-15], absolute
constexpr double bound_toeplitz = 1e-11;  // [4.8e-12], relative: the error is toeplitz_pdmat's, whose
                                          // Durbin-Levinson coefficients form 1 - r_a by subtraction

double worst_q1 = 0.0;  // the worst relative error of the q = 1 twin, printed by its case

constexpr int max_out = 5;  // q = 1..5
constexpr long scratch_doubles = 160000000;

template <int K>
KOKKOS_INLINE_FUNCTION bool eval_k(const lb::pacf_ar_bijector& b, int dir, int q, const int* t, const double* x,
                                   double* out, double* w) {
  int idx[K];
  for (int k = 0; k < K; ++k) idx[k] = t[k];
  if (q == 1) {
    out[0] = dir == 0 ? b.inverse_log_jacobian_dk<K>(x, idx, w) : b.forward_log_jacobian_dk<K>(x, idx, w);
    return true;
  }
  return dir == 0 ? b.inverse_dk<K>(x, idx, out, w) : b.forward_dk<K>(x, idx, out, w);
}

KOKKOS_INLINE_FUNCTION bool eval_pacf(int dim, int dir, int q, int K, const int* t, const double* x, double* out,
                                      double* w) {
  const lb::pacf_ar_bijector b(dim);
  const int n = q == 1 ? 1 : dim;
  bool nz = true;
  switch (K) {
    case 0:
      if (q == 1) out[0] = dir == 0 ? b.inverse_log_jacobian(x, w) : b.forward_log_jacobian(x, w);
      else if (dir == 0) b.inverse(x, out, w);
      else b.forward(x, out, w);
      break;
    case 1: nz = eval_k<1>(b, dir, q, t, x, out, w); break;
    case 2: nz = eval_k<2>(b, dir, q, t, x, out, w); break;
    case 3: nz = eval_k<3>(b, dir, q, t, x, out, w); break;
    case 4: nz = eval_k<4>(b, dir, q, t, x, out, w); break;
    case 5: nz = eval_k<5>(b, dir, q, t, x, out, w); break;
    case 6: nz = eval_k<6>(b, dir, q, t, x, out, w); break;
  }
  if (!nz)
    for (int k = 0; k < n; ++k) out[k] = 0.0;
  return nz;
}

struct Group {
  int dim, point, dir, q, order;
  std::array<int, 6> t;
  std::vector<int> out;
  std::vector<double> hi, lo;
};

std::vector<std::string> split(const std::string& line) {
  std::vector<std::string> f;
  std::stringstream ss(line);
  std::string s;
  while (std::getline(ss, s, ',')) f.push_back(s);
  return f;
}

// points: (dim, point, side) -> values
std::map<std::array<int, 3>, std::vector<double>> load_pacf_points() {
  std::map<std::array<int, 3>, std::vector<double>> pts;
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/bijector_pacf_ar_points.csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const auto f = split(line);
    auto& v = pts[{std::stoi(f[0]), std::stoi(f[1]), std::stoi(f[2])}];
    const int k = std::stoi(f[3]);
    if (int(v.size()) <= k) v.resize(k + 1);
    v[k] = std::strtod(f[4].c_str(), nullptr);
  }
  return pts;
}

// The four evaluations of one group: part 0 order K at x, part 1 order K - 1
// at x, parts 2 and 3 order K - 1 at x + h and x - h along the last variable.
struct pacf_group_eval {
  Kokkos::View<int* [10]> meta;
  Kokkos::View<double* [max_out]> x, y, lower, fp, fm;
  Kokkos::View<double*> hs;
  Kokkos::View<int*> nonzero;

  KOKKOS_INLINE_FUNCTION void operator()(int g, int part, double* w) const {
    const int dim = meta(g, 0), d = meta(g, 1), q = meta(g, 2), K = meta(g, 3);
    if (K == 0 && part > 0) return;
    int t[6];
    for (int k = 0; k < 6; ++k) t[k] = meta(g, 4 + k);
    double xx[max_out], a[max_out];
    for (int k = 0; k < max_out; ++k) xx[k] = x(g, k), a[k] = 0.0;
    if (part == 0) {
      nonzero(g) = eval_pacf(dim, d, q, K, t, xx, a, w) ? 1 : 0;
      for (int k = 0; k < max_out; ++k) y(g, k) = a[k];
      return;
    }
    if (part == 1) {
      eval_pacf(dim, d, q, K - 1, t, xx, a, w);
      for (int k = 0; k < max_out; ++k) lower(g, k) = a[k];
      return;
    }
    const int j = t[K - 1];
    const double xj = xx[j], ax = xj < 0 ? -xj : xj;
    double h = 1e-6 * (ax < 1.0 ? 1.0 : ax);
    // forward side: multiply h by the smaller of min_a (1 - r_a^2) and
    // sqrt(prod_a (1 - r_a^2)), where 1 - r_a^2 = 1 / cosh(u_a)^2
    if (d == 1) {
      eval_pacf(dim, 1, 0, 0, t, xx, a, w);
      double lam = 1.0, prod = 1.0;
      for (int i = 0; i < dim; ++i) {
        const double ch = Kokkos::cosh(a[i]);
        const double s2 = 1.0 / (ch * ch);
        lam = s2 < lam ? s2 : lam;
        prod *= s2;
      }
      const double sp = Kokkos::sqrt(prod);
      lam = sp < lam ? sp : lam;
      h *= lam;
    }
    const double s = part == 2 ? 1.0 : -1.0;
    xx[j] = xj + s * h;
    for (int k = 0; k < max_out; ++k) a[k] = 0.0;
    eval_pacf(dim, d, q, K - 1, t, xx, a, w);
    const auto& out = part == 2 ? fp : fm;
    for (int k = 0; k < max_out; ++k) out(g, k) = a[k];
    if (part == 2) hs(g) = h;
  }
};

struct pacf_group_runner {
  pacf_group_eval ev;
  Kokkos::View<double**, Kokkos::LayoutRight> scratch;
  int g0;

  KOKKOS_INLINE_FUNCTION void operator()(int g) const {
    for (int part = 0; part < 4; ++part) ev(g, part, &scratch(g - g0, 0));
  }
};

struct pacf_round_trip_runner {
  Kokkos::View<int*> dims;
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> ys, xis;
  Kokkos::View<double**, Kokkos::LayoutRight> scratch;
  Kokkos::View<double*> err_y, err_xi;

  KOKKOS_INLINE_FUNCTION void operator()(int p) const {
    const int q = dims(p);
    const lb::pacf_ar_bijector b(q);
    double* w = &scratch(p, 0);
    double xi_tmp[max_out], y_back[max_out], y_tmp[max_out], xi_back[max_out];
    b.inverse(&ys(p, 0), xi_tmp, w);
    b.forward(xi_tmp, y_back, w);
    b.forward(&xis(p, 0), y_tmp, w);
    b.inverse(y_tmp, xi_back, w);
    double ey = 0.0, exi = 0.0;
    for (int j = 0; j < q; ++j) {
      const double dy = Kokkos::fabs(y_back[j] - ys(p, j));
      const double dxi = Kokkos::fabs(xi_back[j] - xis(p, j));
      ey = dy > ey ? dy : ey;
      exi = dxi > exi ? dxi : exi;
    }
    err_y(p) = ey;
    err_xi(p) = exi;
  }
};

template <int K>
void check_q1_order(const lb::pacf_ar_bijector& b, double y, double xi, double* w) {
  int idx[K];
  for (int k = 0; k < K; ++k) idx[k] = 0;
  double out[1] = {};
  auto check_rel = [](double val, double ref) {
    const double scale = ref == 0.0 ? 1.0 : std::fabs(ref);
    worst_q1 = std::fmax(worst_q1, std::fabs(val - ref) / scale);
    CHECK(std::fabs(val - ref) <= bound_q1 * scale);
  };
  CHECK(b.inverse_dk<K>(&y, idx, out, w));
  check_rel(out[0], lb::detail_scalar::atanh_inv<K>(y));
  check_rel(b.inverse_log_jacobian_dk<K>(&y, idx, w), lb::detail_scalar::atanh_inv_lj<K>(y));
  CHECK(b.forward_dk<K>(&xi, idx, out, w));
  check_rel(out[0], lb::detail_scalar::atanh_fwd<K>(xi));
  check_rel(b.forward_log_jacobian_dk<K>(&xi, idx, w), lb::detail_scalar::atanh_fwd_lj<K>(xi));
}

const std::string qname[] = {"map", "log_jacobian"};
const std::string dname[] = {"inverse", "forward"};

}  // namespace

void pacf_ar_mpmath_case() {
  const auto pts = load_pacf_points();
  std::vector<Group> groups;
  {
    std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/bijector_pacf_ar.csv");
    REQUIRE(in.good());
    std::string line;
    std::getline(in, line);
    std::map<std::vector<int>, int> where;
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      const auto f = split(line);
      std::vector<int> key;
      for (int k = 0; k < 11; ++k) key.push_back(std::stoi(f[k]));
      auto it = where.find(key);
      if (it == where.end()) {
        it = where.emplace(key, int(groups.size())).first;
        Group g{key[0], key[1], key[2], key[3], key[4], {}, {}, {}, {}};
        for (int k = 0; k < 6; ++k) g.t[k] = key[5 + k];
        groups.push_back(g);
      }
      Group& g = groups[it->second];
      g.out.push_back(std::stoi(f[11]));
      g.hi.push_back(std::strtod(f[12].c_str(), nullptr));
      g.lo.push_back(std::strtod(f[13].c_str(), nullptr));
    }
  }
  const int ng = int(groups.size());
  REQUIRE(ng > 0);

  Kokkos::View<int* [10]> meta("meta", ng);
  Kokkos::View<double* [max_out]> x("x", ng);
  auto hm = Kokkos::create_mirror_view(meta);
  auto hx = Kokkos::create_mirror_view(x);
  int ws = 0;
  for (int g = 0; g < ng; ++g) {
    const Group& G = groups[g];
    ws = std::max(ws, lb::pacf_ar_bijector(G.dim).scratch_size());
    hm(g, 0) = G.dim;
    hm(g, 1) = G.dir;
    hm(g, 2) = G.q;
    hm(g, 3) = G.order;
    for (int k = 0; k < 6; ++k) hm(g, 4 + k) = G.t[k];
    const auto& p = pts.at({G.dim, G.point, G.dir});
    for (int k = 0; k < max_out; ++k) hx(g, k) = k < int(p.size()) ? p[k] : 0.0;
  }
  Kokkos::deep_copy(meta, hm);
  Kokkos::deep_copy(x, hx);

  const pacf_group_eval ev{meta, x, Kokkos::View<double* [max_out]>("y", ng),
                           Kokkos::View<double* [max_out]>("lower", ng), Kokkos::View<double* [max_out]>("fp", ng),
                           Kokkos::View<double* [max_out]>("fm", ng), Kokkos::View<double*>("hs", ng),
                           Kokkos::View<int*>("nonzero", ng)};

  const int max_chunk = 64 * Kokkos::DefaultExecutionSpace().concurrency();
  const int chunk = std::max(1, std::min({ng, max_chunk, int(scratch_doubles / ws)}));
  Kokkos::View<double**, Kokkos::LayoutRight> scratch("scratch", chunk, ws);
  for (int g0 = 0; g0 < ng; g0 += chunk) {
    const int g1 = std::min(ng, g0 + chunk);
    Kokkos::parallel_for("bijector_pacf_ar", Kokkos::RangePolicy<>(g0, g1), pacf_group_runner{ev, scratch, g0});
    Kokkos::fence();
  }

  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ev.y);
  auto hlo = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ev.lower);
  auto hfp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ev.fp);
  auto hfm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ev.fm);
  auto hh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ev.hs);
  auto hnz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ev.nonzero);
  auto hfd = [&](int g, int k) { return (hfp(g, k) - hfm(g, k)) / (2.0 * hh(g)); };

  std::map<std::vector<int>, std::vector<double>> pure;
  for (const Group& G : groups)
    if (G.order > 0 && G.t[0] == G.t[G.order - 1]) {
      auto& v = pure[{G.dim, G.point, G.dir, G.q, G.order, G.t[0]}];
      v.assign(max_out, 0.0);
      for (std::size_t r = 0; r < G.out.size(); ++r) v[G.out[r]] = std::fabs(G.hi[r]);
    }
  std::map<std::vector<int>, double> order_scale;
  for (const Group& G : groups) {
    double& s = order_scale[{G.dim, G.point, G.dir, G.q, G.order}];
    for (double h : G.hi) s = std::fmax(s, std::fabs(h));
  }

  double worst[2][2][7] = {};
  std::string where[2][2][7];
  double worst_fd = 0.0;
  const double eps = std::ldexp(1.0, -52);
  for (int g = 0; g < ng; ++g) {
    const Group& G = groups[g];
    double scale = 0.0, err = 0.0;
    for (std::size_t r = 0; r < G.out.size(); ++r) scale = std::fmax(scale, std::fabs(G.hi[r]));
    if (!hnz(g) && scale != 0.0)
      FAIL_CHECK("pacf_ar " << dname[G.dir] << " " << qname[G.q] << " order " << G.order << " dim " << G.dim
                            << " point " << G.point << ": reported zero, reference " << scale);
    if (scale == 0.0) continue;
    {
      int k = G.order;
      auto os = [&](int o) { return order_scale.at({G.dim, G.point, G.dir, G.q, o}); };
      while (k > 0 && os(k) <= 1e-40 * os(k - 1)) --k;
      if (k < G.order || scale <= 1e-40 * os(k)) scale = std::fmax(scale, os(k));
    }
    scale = std::fmax(scale, G.q == 1 && G.order == 0 ? 1.0 : 1e-300);
    if (G.order > 0 && G.t[0] != G.t[G.order - 1])
      for (std::size_t r = 0; r < G.out.size(); ++r) {
        double nm = 1.0;
        for (int k = 0; k < G.order;) {
          int m = 1;
          while (k + m < G.order && G.t[k + m] == G.t[k]) ++m;
          const auto& pv = pure.at({G.dim, G.point, G.dir, G.q, G.order, G.t[k]});
          nm *= std::pow(pv[G.out[r]], double(m) / G.order);
          k += m;
        }
        scale = std::fmax(scale, nm);
      }
    for (std::size_t r = 0; r < G.out.size(); ++r) {
      const double e = std::fabs((hy(g, G.out[r]) - G.hi[r]) - G.lo[r]);
      err = std::fmax(err, std::isfinite(e) ? e : INFINITY);
    }
    const double u = err / (scale * eps);
    double& w = worst[G.dir][G.q][G.order];
    if (!(u <= w)) {
      w = u;
      std::ostringstream s;
      s << "dim " << G.dim << " point " << G.point << " tuple";
      for (int k = 0; k < G.order; ++k) s << " " << G.t[k];
      where[G.dir][G.q][G.order] = s.str();
    }
    if (G.order > 0) {
      double lscale = 0.0;
      const int n = int(G.out.size());
      for (int k = 0; k < n; ++k) lscale = std::fmax(lscale, std::fabs(hlo(g, k)));
      for (int k = 0; k < n; ++k) {
        const double d = std::fabs(hfd(g, k) - hy(g, k)) / (1e-5 * (scale + lscale));
        worst_fd = std::fmax(worst_fd, d);
        if (!(d <= 1.0))
          FAIL_CHECK("pacf_ar " << dname[G.dir] << " " << qname[G.q] << " order " << G.order << " dim " << G.dim
                                << " point " << G.point << ": difference check " << d);
      }
    }
  }

  const bool print = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  for (int d = 0; d < 2; ++d)
    for (int q = 0; q < 2; ++q)
      for (int K = 0; K <= 6; ++K) {
        const double bnd = q == 0 ? bound_map[d][K] : bound_lj[d][K];
        if (print)
          std::printf("pacf_ar %-8s %-12s K=%d  %10.2f  (%s)\n", dname[d].c_str(), qname[q].c_str(), K, worst[d][q][K],
                      where[d][q][K].c_str());
        CHECK_MESSAGE(worst[d][q][K] <= bnd,
                      "pacf_ar " << dname[d] << " " << qname[q] << " order " << K << ": " << worst[d][q][K]
                                 << " ulp at " << where[d][q][K]);
      }
  if (print) std::printf("worst difference check: %.3g of its tolerance\n", worst_fd);
}

void pacf_ar_round_trip_case() {
  const auto pts = load_pacf_points();
  std::vector<std::array<int, 2>> keys;
  for (const auto& [k, v] : pts)
    if (k[2] == 0) keys.push_back({k[0], k[1]});
  const int np = int(keys.size());
  REQUIRE(np > 0);

  Kokkos::View<int*> dims("dims", np);
  Kokkos::View<double* [max_out], Kokkos::LayoutRight> ys("ys", np), xis("xis", np);
  auto hd = Kokkos::create_mirror_view(dims);
  auto hy = Kokkos::create_mirror_view(ys);
  auto hxi = Kokkos::create_mirror_view(xis);
  int ws = 0;
  for (int p = 0; p < np; ++p) {
    const int q = keys[p][0], pt = keys[p][1];
    hd(p) = q;
    ws = std::max(ws, lb::pacf_ar_bijector(q).scratch_size());
    const auto& yv = pts.at({q, pt, 0});
    const auto& xiv = pts.at({q, pt, 1});
    for (int j = 0; j < max_out; ++j) {
      hy(p, j) = j < q ? yv[j] : 0.0;
      hxi(p, j) = j < q ? xiv[j] : 0.0;
    }
  }
  Kokkos::deep_copy(dims, hd);
  Kokkos::deep_copy(ys, hy);
  Kokkos::deep_copy(xis, hxi);

  Kokkos::View<double**, Kokkos::LayoutRight> scratch("scratch", np, ws);
  Kokkos::View<double*> err_y("err_y", np), err_xi("err_xi", np);
  Kokkos::parallel_for("pacf_ar_round_trip", Kokkos::RangePolicy<>(0, np),
                       pacf_round_trip_runner{dims, ys, xis, scratch, err_y, err_xi});
  Kokkos::fence();

  auto hey = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), err_y);
  auto hexi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), err_xi);
  double worst_y = 0.0, worst_xi = 0.0;
  for (int p = 0; p < np; ++p) {
    worst_y = std::fmax(worst_y, hey(p));
    worst_xi = std::fmax(worst_xi, hexi(p));
  }
  MESSAGE("pacf_ar round trip worst abs error: y " << worst_y << ", xi " << worst_xi);
  CHECK(worst_y <= bound_round_y);
  CHECK(worst_xi <= bound_round_xi);
}

TEST_CASE("bijector: pacf_ar against mpmath and differences") { pacf_ar_mpmath_case(); }

TEST_CASE("bijector: pacf_ar round trips") { pacf_ar_round_trip_case(); }

TEST_CASE("bijector: pacf_ar q=1 matches scalar atanh") {
  const lb::pacf_ar_bijector b(1);
  std::vector<double> w(b.scratch_size());
  auto check_rel = [](double val, double ref) {
    const double scale = ref == 0.0 ? 1.0 : std::fabs(ref);
    worst_q1 = std::fmax(worst_q1, std::fabs(val - ref) / scale);
    CHECK(std::fabs(val - ref) <= bound_q1 * scale);
  };
  for (double y : {-6.0, -2.0, -0.3, 0.0, 0.3, 2.0, 6.0}) {
    const double xi = std::tanh(y);
    double out[1] = {};
    b.inverse(&y, out, w.data());
    check_rel(out[0], lb::detail_scalar::atanh_inv<0>(y));
    check_rel(b.inverse_log_jacobian(&y, w.data()), lb::detail_scalar::atanh_inv_lj<0>(y));
    b.forward(&xi, out, w.data());
    check_rel(out[0], lb::detail_scalar::atanh_fwd<0>(xi));
    check_rel(b.forward_log_jacobian(&xi, w.data()), lb::detail_scalar::atanh_fwd_lj<0>(xi));
    check_q1_order<1>(b, y, xi, w.data());
    check_q1_order<2>(b, y, xi, w.data());
    check_q1_order<3>(b, y, xi, w.data());
    check_q1_order<4>(b, y, xi, w.data());
    check_q1_order<5>(b, y, xi, w.data());
    check_q1_order<6>(b, y, xi, w.data());
  }
  MESSAGE("pacf_ar q = 1 twin worst relative error " << worst_q1);
}

TEST_CASE("bijector: pacf_ar unit-root identity") {
  const auto pts = load_pacf_points();
  double worst = 0.0;
  for (const auto& [k, y] : pts) {
    if (k[2] != 0) continue;
    const int q = k[0];
    const lb::pacf_ar_bijector b(q);
    std::vector<double> xi(q), w(b.scratch_size());
    b.inverse(y.data(), xi.data(), w.data());
    double sum_xi = 0.0, prod_1mr = 1.0;
    for (int j = 0; j < q; ++j) {
      sum_xi += xi[j];
      prod_1mr *= 1.0 - std::tanh(y[j]);
    }
    worst = std::fmax(worst, std::fabs((1.0 - sum_xi) - prod_1mr));
    CHECK(std::fabs((1.0 - sum_xi) - prod_1mr) <= bound_unit_root);
  }
  MESSAGE("pacf_ar unit-root identity worst absolute error " << worst);
}

TEST_CASE("bijector: pacf_ar matches toeplitz_pdmat inverse") {
  const auto pts = load_pacf_points();
  double worst = 0.0;
  for (const auto& [k, y] : pts) {
    if (k[2] != 0) continue;
    const int q = k[0];
    const lb::pacf_ar_bijector b(q);
    std::vector<double> xi(q), bw(b.scratch_size());
    b.inverse(y.data(), xi.data(), bw.data());
    const laplace::pdmat::toeplitz_pdmat tp(q + 1);
    std::vector<double> minv((q + 1) * (q + 2) / 2), tw(tp.scratch_size());
    tp.inverse(y.data(), minv.data(), tw.data());
    const int row = q * (q + 1) / 2;
    for (int j = 0; j < q; ++j) {
      const double ref = -minv[row + (q - 1 - j)] / minv[row + q];
      const double scale = ref == 0.0 ? 1.0 : std::fabs(ref);
      worst = std::fmax(worst, std::fabs(xi[j] - ref) / scale);
      CHECK(std::fabs(xi[j] - ref) <= bound_toeplitz * scale);
    }
  }
  MESSAGE("pacf_ar against toeplitz_pdmat worst relative error " << worst);
}

TEST_CASE("bijector: pacf_ar not stationary") {
  auto check_nonstationary = [](const std::vector<double>& xi) {
    const int q = int(xi.size());
    const lb::pacf_ar_bijector b(q);
    std::vector<double> u(q, 0.0), out(q, 0.0), w(b.scratch_size());
    b.forward(xi.data(), u.data(), w.data());
    for (int a = 0; a < q; ++a) CHECK(std::isnan(u[a]));
    int idx[1] = {0};
    CHECK(b.forward_dk<1>(xi.data(), idx, out.data(), w.data()));
    for (int a = 0; a < q; ++a) CHECK(std::isnan(out[a]));
    CHECK(std::isnan(b.forward_log_jacobian(xi.data(), w.data())));
    CHECK(std::isnan(b.forward_log_jacobian_dk<1>(xi.data(), idx, w.data())));
  };
  check_nonstationary({1.2});
  check_nonstationary({0.5, 0.6});
  check_nonstationary({2.0, -0.5});
}
