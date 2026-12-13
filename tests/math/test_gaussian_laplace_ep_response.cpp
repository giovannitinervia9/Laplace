// Tests for the tangent, second tangent, and adjoint of EP's fixed point: gaussian_laplace_ep_response_scratch_size,
// gaussian_laplace_ep_response_scratch, gaussian_laplace_ep_tangent, gaussian_laplace_ep_second_tangent, and
// gaussian_laplace_ep_adjoint
// (include/laplace/math/gaussian_laplace_ep.hpp). Covers: five-point central differences of the EP
// moments along natural-parameter tilts on 48 problems x 3 directions, tangent-adjoint duality and
// exact symmetry of g_M, symmetry of the second directional derivative of log Z_EP, exactness at
// k = 1 against gaussian_laplace_cumulants at order 4, and refusal of an improper cavity state.
// All evaluations run in Kokkos kernels on the default execution space.

#include <doctest/doctest.h>

#include <laplace/math/gaussian_laplace.hpp>
#include <laplace/math/gaussian_laplace_ep.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

namespace lm = laplace::math;
namespace dm = laplace::math::detail_mvnormal;
using Rows = Kokkos::View<double**, Kokkos::LayoutRight>;
using HostRows = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>;
using Team = Kokkos::TeamPolicy<Kokkos::Schedule<Kokkos::Dynamic>>;

constexpr int KM = 20;
constexpr int S_MAX = KM * (KM + 1) / 2;
constexpr int M_MAX = KM * KM;
constexpr int off_m = 1;
constexpr int off_S = 1 + KM;
constexpr int off_lam = 1 + KM + S_MAX;
constexpr int n_x_cols = 1 + KM + S_MAX + KM;
constexpr int n_kap_cols = 1 + KM + S_MAX;
constexpr int n_dir_cols = KM + M_MAX;

// Bounds: about 1.5 times the worst measured on gcc and CUDA (tangent 7.06e-8 on gcc, the five-point differences'
// noise at k = 20, AR 0.9, ls 6; duality 6.5e-16 on gcc, 1.02e-15 on CUDA; symmetry 3.6e-15 on gcc, 1.12e-14 on
// CUDA, where FMA contraction moves the rounding; k = 1 1.1e-14 on gcc, 1.28e-14 on CUDA).
constexpr double bound_tangent = 1.1e-7;
constexpr double bound_dual = 1.5e-15;
constexpr double bound_sym = 1.7e-14;
constexpr double bound_k1 = 1.7e-14;

// Second tangent: about 1.5 times the worst measured on gcc and CUDA (against differences of the tangent 2.45e-8
// on gcc, 2.95e-8 on CUDA, the five-point differences' noise; symmetry 4.7e-16 on gcc, 7.3e-16 on CUDA; k = 1
// 3.7e-14; tilted6 1.36e-14).
constexpr double bound_second_fd = 3.7e-8;
constexpr double bound_second_sym = 1.1e-15;
constexpr double bound_second_k1 = 5.6e-14;
constexpr double bound_tilted6 = 2e-14;

struct Problem {
  int k = 0;
  std::vector<double> m;
  std::vector<double> S_packed;  // packed lower by rows
  std::vector<double> S_full;    // row-major k x k
  std::vector<double> lam;
};

struct Cell {
  int kind = 0;
  double phi = 0.0;
  int k = 0;
  double ls = 0.0;
  std::uint64_t seed = 0;
};

Problem make_problem(int kind, double phi, int k, double ls, std::uint64_t seed) {
  Problem p;
  p.k = k;
  p.S_full.assign(std::size_t(k) * k, 0.0);
  p.S_packed.assign(std::size_t(k) * (k + 1) / 2, 0.0);
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < k; ++j) {
      double v = 0.0;
      if (kind == 0) {
        v = std::pow(phi, double(std::abs(i - j)));
      } else if (kind == 1) {
        v = (i == j) ? 1.0 : phi;
      } else {
        v = (i == j) ? 2.0 : (std::abs(i - j) == 1 ? -1.0 : 0.0);
      }
      p.S_full[std::size_t(i) * k + j] = v;
      if (j <= i) p.S_packed[std::size_t(i) * (i + 1) / 2 + j] = v;
    }
  }
  std::vector<double> L = p.S_full;
  double ld = 0.0;
  REQUIRE(dm::chol(k, L.data(), ld));
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> e(k);
  for (int i = 0; i < k; ++i) e[i] = nd(rng);
  p.m.assign(k, 0.0);
  for (int i = 0; i < k; ++i) {
    double s = 0.0;
    for (int j = 0; j <= i; ++j) s += L[std::size_t(i) * k + j] * e[j];
    p.m[i] = s;
  }
  const double lam_val = ls / std::sqrt(p.S_full[0]);
  p.lam.assign(k, lam_val);
  return p;
}

std::vector<Cell> make_cells() {
  std::vector<Cell> cells;
  const int ks[4] = {2, 4, 10, 20};
  const int kinds[4] = {0, 0, 1, 2};
  const double phis[4] = {0.5, 0.9, 0.9, 0.0};
  const double lss[3] = {0.5, 2.0, 6.0};
  for (int k : ks)
    for (int g = 0; g < 4; ++g)
      for (double ls : lss) cells.push_back({kinds[g], phis[g], k, ls, std::uint64_t(11 + k)});
  return cells;
}

void make_direction(int k, int dir_type, std::mt19937_64& rng, std::vector<double>& c, std::vector<double>& M) {
  std::normal_distribution<double> nd(0.0, 1.0);
  c.assign(k, 0.0);
  M.assign(std::size_t(k) * k, 0.0);
  if (dir_type == 0 || dir_type == 2) {
    for (int i = 0; i < k; ++i) c[i] = nd(rng);
  }
  if (dir_type == 1 || dir_type == 2) {
    std::vector<double> G(std::size_t(k) * k);
    for (int i = 0; i < k * k; ++i) G[i] = nd(rng);
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j)
        M[std::size_t(i) * k + j] = 0.2 * 0.5 * (G[std::size_t(i) * k + j] + G[std::size_t(j) * k + i]);
  }
}

void pack_problem_row(HostRows& hx, std::size_t row, int k, const std::vector<double>& m,
                      const std::vector<double>& S_packed, const std::vector<double>& lam) {
  hx(row, 0) = double(k);
  for (int i = 0; i < k; ++i) hx(row, off_m + i) = m[i];
  for (std::size_t q = 0; q < S_packed.size(); ++q) hx(row, off_S + q) = S_packed[q];
  for (int i = 0; i < k; ++i) hx(row, off_lam + i) = lam[i];
}

// Base EP + scratch + 3 tangent directions per cell.
// meta(i, 0..3) = converged, sweeps, damping, scratch_ok.
// out(3*i + d, 0..k-1) = dmu, out(3*i + d, KM..KM+k*k-1) = dV.
struct EpTangentBaseKernel {
  Rows x, dirs, meta, out, kap, w, r;
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = int(x(i, 0));
    lm::gaussian_laplace_ep_status st;
    lm::gaussian_laplace_ep_cumulants(k, &x(i, off_m), &x(i, off_S), &x(i, off_lam), &kap(i, 0), &w(i, 0), &st);
    meta(i, 0) = st.converged ? 1.0 : 0.0;
    meta(i, 1) = double(st.sweeps);
    meta(i, 2) = st.damping;
    bool ok = false;
    if (st.converged) ok = lm::gaussian_laplace_ep_response_scratch(k, &x(i, off_lam), &w(i, 0), &r(i, 0));
    meta(i, 3) = ok ? 1.0 : 0.0;
    if (!ok) return;
    for (int d = 0; d < 3; ++d) {
      const int idx = 3 * i + d;
      lm::gaussian_laplace_ep_tangent(k, &w(i, 0), &r(i, 0), &dirs(idx, 0), &dirs(idx, KM), &out(idx, 0),
                                      &out(idx, KM));
    }
  }
};

// Perturbed EP evaluations for five-point central differences.
// meta(idx, 0..1) = converged, sweeps; kap(idx, ..) = EP output cumulants.
struct EpPerturbedKernel {
  Rows x, meta, kap, w;
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int idx = t.league_rank();
    const int k = int(x(idx, 0));
    lm::gaussian_laplace_ep_status st;
    lm::gaussian_laplace_ep_cumulants(k, &x(idx, off_m), &x(idx, off_S), &x(idx, off_lam), &kap(idx, 0), &w(idx, 0),
                                      &st);
    meta(idx, 0) = st.converged ? 1.0 : 0.0;
    meta(idx, 1) = double(st.sweeps);
  }
};

// Duality test: EP + scratch + tangent + adjoint in one thread per cell.
// meta(i, 0..1) = converged, scratch_ok.
struct EpAdjointDualityKernel {
  Rows x, in_cm, in_g, meta, out_tan, out_adj, kap, w, r;
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = int(x(i, 0));
    lm::gaussian_laplace_ep_status st;
    lm::gaussian_laplace_ep_cumulants(k, &x(i, off_m), &x(i, off_S), &x(i, off_lam), &kap(i, 0), &w(i, 0), &st);
    meta(i, 0) = st.converged ? 1.0 : 0.0;
    bool ok = false;
    if (st.converged) ok = lm::gaussian_laplace_ep_response_scratch(k, &x(i, off_lam), &w(i, 0), &r(i, 0));
    meta(i, 1) = ok ? 1.0 : 0.0;
    if (!ok) return;
    lm::gaussian_laplace_ep_tangent(k, &w(i, 0), &r(i, 0), &in_cm(i, 0), &in_cm(i, KM), &out_tan(i, 0),
                                    &out_tan(i, KM));
    lm::gaussian_laplace_ep_adjoint(k, &w(i, 0), &r(i, 0), &in_g(i, 0), &in_g(i, KM), &out_adj(i, 0),
                                    &out_adj(i, KM));
  }
};

// Second derivative symmetry test: EP + scratch + two tangents per cell.
struct EpSymmetryKernel {
  Rows x, dir_a, dir_b, meta, mu_out, out_a, out_b, kap, w, r;
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = int(x(i, 0));
    lm::gaussian_laplace_ep_status st;
    lm::gaussian_laplace_ep_cumulants(k, &x(i, off_m), &x(i, off_S), &x(i, off_lam), &kap(i, 0), &w(i, 0), &st);
    meta(i, 0) = st.converged ? 1.0 : 0.0;
    bool ok = false;
    if (st.converged) ok = lm::gaussian_laplace_ep_response_scratch(k, &x(i, off_lam), &w(i, 0), &r(i, 0));
    meta(i, 1) = ok ? 1.0 : 0.0;
    if (!ok) return;
    for (int j = 0; j < k; ++j) mu_out(i, j) = kap(i, 1 + j);
    lm::gaussian_laplace_ep_tangent(k, &w(i, 0), &r(i, 0), &dir_a(i, 0), &dir_a(i, KM), &out_a(i, 0), &out_a(i, KM));
    lm::gaussian_laplace_ep_tangent(k, &w(i, 0), &r(i, 0), &dir_b(i, 0), &dir_b(i, KM), &out_b(i, 0), &out_b(i, KM));
  }
};

// k = 1 exactness test: x(i, 0..1) = (m, lam); y(i, 0..7) = converged, scratch_ok, dmu, dV, k1, k2, k3, k4.
struct EpK1ResponseKernel {
  Rows x, y, w_ep, r_ep, w_ex;
  KOKKOS_INLINE_FUNCTION void operator()(const int i) const {
    const double m[1] = {x(i, 0)};
    const double S[1] = {1.0};
    const double lam[1] = {x(i, 1)};
    const double c[1] = {0.7};
    const double M[1] = {0.4};
    double kap_ep[3] = {};
    lm::gaussian_laplace_ep_status st;
    lm::gaussian_laplace_ep_cumulants(1, m, S, lam, kap_ep, &w_ep(i, 0), &st);
    y(i, 0) = st.converged ? 1.0 : 0.0;
    bool ok = false;
    if (st.converged) ok = lm::gaussian_laplace_ep_response_scratch(1, lam, &w_ep(i, 0), &r_ep(i, 0));
    y(i, 1) = ok ? 1.0 : 0.0;
    double dmu[1] = {0.0}, dV[1] = {0.0};
    if (ok) lm::gaussian_laplace_ep_tangent(1, &w_ep(i, 0), &r_ep(i, 0), c, M, dmu, dV);
    y(i, 2) = dmu[0];
    y(i, 3) = dV[0];
    double kap_ex[5] = {};
    lm::gaussian_laplace_cumulants(1, 4, m, S, lam, kap_ex, &w_ex(i, 0));
    y(i, 4) = kap_ex[1];
    y(i, 5) = kap_ex[2];
    y(i, 6) = kap_ex[3];
    y(i, 7) = kap_ex[4];
  }
};

// Improper cavity state test: k = 2 with tau_0 = 2 / V_00 so tc = 1/V_00 - tau_0 < 0.
struct EpImproperScratchKernel {
  Rows w, r, out;
  KOKKOS_INLINE_FUNCTION void operator()(const int) const {
    constexpr int k = 2;
    double* ws = &w(0, 0);
    const int nw = lm::gaussian_laplace_ep_scratch(k);
    for (int i = 0; i < nw; ++i) ws[i] = 0.0;
    double* V = ws + k * k;
    double* mu = ws + 4 * k * k;
    double* tau = mu + k;
    double* nu = tau + k;
    V[0] = 1.0;
    V[3] = 1.0;
    tau[0] = 2.0 / V[0];
    tau[1] = 0.0;
    nu[0] = 0.0;
    nu[1] = 0.0;
    const double lam[k] = {1.0, 1.0};
    const bool ok = lm::gaussian_laplace_ep_response_scratch(k, lam, ws, &r(0, 0));
    out(0, 0) = ok ? 1.0 : 0.0;
  }
};

// tilted6 test: x(i, 0..2) = (mc, vc, lam); y(i, 0..5) = tilted6 k1..k6, y(i, 6..11) = exact k1..k6.
struct EpTilted6Kernel {
  Rows x, y, w_ex;
  KOKKOS_INLINE_FUNCTION void operator()(const int i) const {
    const double mc = x(i, 0), vc = x(i, 1), lam_val = x(i, 2);
    const auto t = lm::detail_gaussian_laplace_ep::tilted6(mc, vc, lam_val);
    y(i, 0) = t.k1;
    y(i, 1) = t.k2;
    y(i, 2) = t.k3;
    y(i, 3) = t.k4;
    y(i, 4) = t.k5;
    y(i, 5) = t.k6;
    const double m[1] = {mc};
    const double S[1] = {vc};
    const double lam[1] = {lam_val};
    double kap[7] = {};
    lm::gaussian_laplace_cumulants(1, 6, m, S, lam, kap, &w_ex(i, 0));
    for (int r = 1; r <= 6; ++r) y(i, 5 + r) = kap[r];
  }
};

// Base EP + scratch + 2 second-tangent direction pairs per cell.
// meta(i, 0..1) = converged, scratch_ok.
// out(2*i + p, 0..k-1) = d2mu, out(2*i + p, KM..KM+k*k-1) = d2V.
struct EpSecondTangentBaseKernel {
  Rows x, dirs_a, dirs_b, meta, out, kap, w, r;
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = int(x(i, 0));
    lm::gaussian_laplace_ep_status st;
    lm::gaussian_laplace_ep_cumulants(k, &x(i, off_m), &x(i, off_S), &x(i, off_lam), &kap(i, 0), &w(i, 0), &st);
    meta(i, 0) = st.converged ? 1.0 : 0.0;
    bool ok = false;
    if (st.converged) ok = lm::gaussian_laplace_ep_response_scratch(k, &x(i, off_lam), &w(i, 0), &r(i, 0));
    meta(i, 1) = ok ? 1.0 : 0.0;
    if (!ok) return;
    for (int p = 0; p < 2; ++p) {
      const int pidx = 2 * i + p;
      lm::gaussian_laplace_ep_second_tangent(k, &x(i, off_lam), &w(i, 0), &r(i, 0), &dirs_a(pidx, 0),
                                             &dirs_a(pidx, KM), &dirs_b(pidx, 0), &dirs_b(pidx, KM), &out(pidx, 0),
                                             &out(pidx, KM));
    }
  }
};

// Perturbed EP + scratch + first tangent along a for five-point differences of the tangent.
// meta(idx, 0..1) = converged, scratch_ok; out(idx, ..) = (dmu, dV).
struct EpPerturbedTangentKernel {
  Rows x, dirs_a, meta, out, kap, w, r;
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int idx = t.league_rank();
    const int pidx = idx / 4;
    const int k = int(x(idx, 0));
    lm::gaussian_laplace_ep_status st;
    lm::gaussian_laplace_ep_cumulants(k, &x(idx, off_m), &x(idx, off_S), &x(idx, off_lam), &kap(idx, 0), &w(idx, 0),
                                      &st);
    meta(idx, 0) = st.converged ? 1.0 : 0.0;
    bool ok = false;
    if (st.converged) ok = lm::gaussian_laplace_ep_response_scratch(k, &x(idx, off_lam), &w(idx, 0), &r(idx, 0));
    meta(idx, 1) = ok ? 1.0 : 0.0;
    if (!ok) return;
    lm::gaussian_laplace_ep_tangent(k, &w(idx, 0), &r(idx, 0), &dirs_a(pidx, 0), &dirs_a(pidx, KM), &out(idx, 0),
                                    &out(idx, KM));
  }
};

// Symmetry of second tangent in (a, b): EP + scratch + second_tangent(a, b) and second_tangent(b, a).
struct EpSecondTangentSymKernel {
  Rows x, dir_a, dir_b, meta, out_ab, out_ba, kap, w, r;
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = int(x(i, 0));
    lm::gaussian_laplace_ep_status st;
    lm::gaussian_laplace_ep_cumulants(k, &x(i, off_m), &x(i, off_S), &x(i, off_lam), &kap(i, 0), &w(i, 0), &st);
    meta(i, 0) = st.converged ? 1.0 : 0.0;
    bool ok = false;
    if (st.converged) ok = lm::gaussian_laplace_ep_response_scratch(k, &x(i, off_lam), &w(i, 0), &r(i, 0));
    meta(i, 1) = ok ? 1.0 : 0.0;
    if (!ok) return;
    lm::gaussian_laplace_ep_second_tangent(k, &x(i, off_lam), &w(i, 0), &r(i, 0), &dir_a(i, 0), &dir_a(i, KM),
                                           &dir_b(i, 0), &dir_b(i, KM), &out_ab(i, 0), &out_ab(i, KM));
    lm::gaussian_laplace_ep_second_tangent(k, &x(i, off_lam), &w(i, 0), &r(i, 0), &dir_b(i, 0), &dir_b(i, KM),
                                           &dir_a(i, 0), &dir_a(i, KM), &out_ba(i, 0), &out_ba(i, KM));
  }
};

// k = 1 exactness test for second tangent:
// x(i, 0..1) = (m, lam); y(i, 0..9) = converged, scratch_ok, d2mu, d2V, k1..k6.
struct EpK1SecondResponseKernel {
  Rows x, y, w_ep, r_ep, w_ex;
  KOKKOS_INLINE_FUNCTION void operator()(const int i) const {
    const double m[1] = {x(i, 0)};
    const double S[1] = {1.0};
    const double lam[1] = {x(i, 1)};
    const double c_a[1] = {0.7};
    const double M_a[1] = {0.4};
    const double c_b[1] = {-0.3};
    const double M_b[1] = {0.25};
    double kap_ep[3] = {};
    lm::gaussian_laplace_ep_status st;
    lm::gaussian_laplace_ep_cumulants(1, m, S, lam, kap_ep, &w_ep(i, 0), &st);
    y(i, 0) = st.converged ? 1.0 : 0.0;
    bool ok = false;
    if (st.converged) ok = lm::gaussian_laplace_ep_response_scratch(1, lam, &w_ep(i, 0), &r_ep(i, 0));
    y(i, 1) = ok ? 1.0 : 0.0;
    double d2mu[1] = {0.0}, d2V[1] = {0.0};
    if (ok) lm::gaussian_laplace_ep_second_tangent(1, lam, &w_ep(i, 0), &r_ep(i, 0), c_a, M_a, c_b, M_b, d2mu, d2V);
    y(i, 2) = d2mu[0];
    y(i, 3) = d2V[0];
    double kap_ex[7] = {};
    lm::gaussian_laplace_cumulants(1, 6, m, S, lam, kap_ex, &w_ex(i, 0));
    for (int r = 1; r <= 6; ++r) y(i, 3 + r) = kap_ex[r];
  }
};

}  // namespace

// Kernel launchers have external linkage for nvcc.
void ep_tangent_base_run(const HostRows& hx, const HostRows& hdirs, HostRows& hmeta, HostRows& hout) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, n_x_cols), dirs("dirs", 3 * n, n_dir_cols);
  Kokkos::deep_copy(x, hx);
  Kokkos::deep_copy(dirs, hdirs);
  Rows meta("meta", n, 4), out("out", 3 * n, n_dir_cols), kap("kap", n, n_kap_cols);
  Rows w("w", n, lm::gaussian_laplace_ep_scratch(KM));
  Rows r("r", n, lm::gaussian_laplace_ep_response_scratch_size(KM));
  Kokkos::parallel_for("ep_tangent_base", Team(int(n), 1), EpTangentBaseKernel{x, dirs, meta, out, kap, w, r});
  hmeta = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), meta);
  hout = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
}

void ep_perturbed_run(const HostRows& hx, HostRows& hmeta, HostRows& hkap) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, n_x_cols);
  Kokkos::deep_copy(x, hx);
  Rows meta("meta", n, 2), kap("kap", n, n_kap_cols);
  Rows w("w", n, lm::gaussian_laplace_ep_scratch(KM));
  Kokkos::parallel_for("ep_perturbed", Team(int(n), 1), EpPerturbedKernel{x, meta, kap, w});
  hmeta = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), meta);
  hkap = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), kap);
}

void ep_adjoint_duality_run(const HostRows& hx, const HostRows& hin_cm, const HostRows& hin_g, HostRows& hmeta,
                            HostRows& hout_tan, HostRows& hout_adj) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, n_x_cols), in_cm("in_cm", n, n_dir_cols), in_g("in_g", n, n_dir_cols);
  Kokkos::deep_copy(x, hx);
  Kokkos::deep_copy(in_cm, hin_cm);
  Kokkos::deep_copy(in_g, hin_g);
  Rows meta("meta", n, 2), out_tan("out_tan", n, n_dir_cols), out_adj("out_adj", n, n_dir_cols);
  Rows kap("kap", n, n_kap_cols);
  Rows w("w", n, lm::gaussian_laplace_ep_scratch(KM));
  Rows r("r", n, lm::gaussian_laplace_ep_response_scratch_size(KM));
  Kokkos::parallel_for("ep_adjoint_duality", Team(int(n), 1),
                       EpAdjointDualityKernel{x, in_cm, in_g, meta, out_tan, out_adj, kap, w, r});
  hmeta = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), meta);
  hout_tan = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_tan);
  hout_adj = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_adj);
}

void ep_symmetry_run(const HostRows& hx, const HostRows& hdir_a, const HostRows& hdir_b, HostRows& hmeta,
                     HostRows& hmu, HostRows& hout_a, HostRows& hout_b) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, n_x_cols), dir_a("dir_a", n, n_dir_cols), dir_b("dir_b", n, n_dir_cols);
  Kokkos::deep_copy(x, hx);
  Kokkos::deep_copy(dir_a, hdir_a);
  Kokkos::deep_copy(dir_b, hdir_b);
  Rows meta("meta", n, 2), mu_out("mu_out", n, KM);
  Rows out_a("out_a", n, n_dir_cols), out_b("out_b", n, n_dir_cols), kap("kap", n, n_kap_cols);
  Rows w("w", n, lm::gaussian_laplace_ep_scratch(KM));
  Rows r("r", n, lm::gaussian_laplace_ep_response_scratch_size(KM));
  Kokkos::parallel_for("ep_symmetry", Team(int(n), 1),
                       EpSymmetryKernel{x, dir_a, dir_b, meta, mu_out, out_a, out_b, kap, w, r});
  hmeta = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), meta);
  hmu = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mu_out);
  hout_a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_a);
  hout_b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_b);
}

HostRows ep_k1_response_run(const HostRows& hx) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, 2), y("y", n, 8);
  Kokkos::deep_copy(x, hx);
  Rows w_ep("w_ep", n, lm::gaussian_laplace_ep_scratch(1));
  Rows r_ep("r_ep", n, lm::gaussian_laplace_ep_response_scratch_size(1));
  Rows w_ex("w_ex", n, lm::gaussian_laplace_scratch(1, 4));
  Kokkos::parallel_for("ep_k1_response", Kokkos::RangePolicy<>(0, int(n)),
                       EpK1ResponseKernel{x, y, w_ep, r_ep, w_ex});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

double ep_improper_scratch_run() {
  Rows w("w", 1, lm::gaussian_laplace_ep_scratch(2));
  Rows r("r", 1, lm::gaussian_laplace_ep_response_scratch_size(2));
  Rows out("out", 1, 1);
  Kokkos::parallel_for("ep_improper_scratch", Kokkos::RangePolicy<>(0, 1), EpImproperScratchKernel{w, r, out});
  const auto hout = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  return hout(0, 0);
}

HostRows ep_tilted6_run(const HostRows& hx) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, 3), y("y", n, 12);
  Kokkos::deep_copy(x, hx);
  Rows w_ex("w_ex", n, lm::gaussian_laplace_scratch(1, 6));
  Kokkos::parallel_for("ep_tilted6", Kokkos::RangePolicy<>(0, int(n)), EpTilted6Kernel{x, y, w_ex});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

void ep_second_tangent_base_run(const HostRows& hx, const HostRows& hdirs_a, const HostRows& hdirs_b, HostRows& hmeta,
                                HostRows& hout) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, n_x_cols), dirs_a("dirs_a", 2 * n, n_dir_cols), dirs_b("dirs_b", 2 * n, n_dir_cols);
  Kokkos::deep_copy(x, hx);
  Kokkos::deep_copy(dirs_a, hdirs_a);
  Kokkos::deep_copy(dirs_b, hdirs_b);
  Rows meta("meta", n, 2), out("out", 2 * n, n_dir_cols), kap("kap", n, n_kap_cols);
  Rows w("w", n, lm::gaussian_laplace_ep_scratch(KM));
  Rows r("r", n, lm::gaussian_laplace_ep_response_scratch_size(KM));
  Kokkos::parallel_for("ep_second_tangent_base", Team(int(n), 1),
                       EpSecondTangentBaseKernel{x, dirs_a, dirs_b, meta, out, kap, w, r});
  hmeta = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), meta);
  hout = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
}

void ep_perturbed_tangent_run(const HostRows& hx, const HostRows& hdirs_a, HostRows& hmeta, HostRows& hout) {
  const std::size_t n = hx.extent(0);
  const std::size_t np = hdirs_a.extent(0);
  Rows x("x", n, n_x_cols), dirs_a("dirs_a", np, n_dir_cols);
  Kokkos::deep_copy(x, hx);
  Kokkos::deep_copy(dirs_a, hdirs_a);
  Rows meta("meta", n, 2), out("out", n, n_dir_cols), kap("kap", n, n_kap_cols);
  Rows w("w", n, lm::gaussian_laplace_ep_scratch(KM));
  Rows r("r", n, lm::gaussian_laplace_ep_response_scratch_size(KM));
  Kokkos::parallel_for("ep_perturbed_tangent", Team(int(n), 1),
                       EpPerturbedTangentKernel{x, dirs_a, meta, out, kap, w, r});
  hmeta = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), meta);
  hout = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
}

void ep_second_tangent_sym_run(const HostRows& hx, const HostRows& hdir_a, const HostRows& hdir_b, HostRows& hmeta,
                               HostRows& hout_ab, HostRows& hout_ba) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, n_x_cols), dir_a("dir_a", n, n_dir_cols), dir_b("dir_b", n, n_dir_cols);
  Kokkos::deep_copy(x, hx);
  Kokkos::deep_copy(dir_a, hdir_a);
  Kokkos::deep_copy(dir_b, hdir_b);
  Rows meta("meta", n, 2), out_ab("out_ab", n, n_dir_cols), out_ba("out_ba", n, n_dir_cols);
  Rows kap("kap", n, n_kap_cols);
  Rows w("w", n, lm::gaussian_laplace_ep_scratch(KM));
  Rows r("r", n, lm::gaussian_laplace_ep_response_scratch_size(KM));
  Kokkos::parallel_for("ep_second_tangent_sym", Team(int(n), 1),
                       EpSecondTangentSymKernel{x, dir_a, dir_b, meta, out_ab, out_ba, kap, w, r});
  hmeta = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), meta);
  hout_ab = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_ab);
  hout_ba = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_ba);
}

HostRows ep_k1_second_response_run(const HostRows& hx) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, 2), y("y", n, 10);
  Kokkos::deep_copy(x, hx);
  Rows w_ep("w_ep", n, lm::gaussian_laplace_ep_scratch(1));
  Rows r_ep("r_ep", n, lm::gaussian_laplace_ep_response_scratch_size(1));
  Rows w_ex("w_ex", n, lm::gaussian_laplace_scratch(1, 6));
  Kokkos::parallel_for("ep_k1_second_response", Kokkos::RangePolicy<>(0, int(n)),
                       EpK1SecondResponseKernel{x, y, w_ep, r_ep, w_ex});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

TEST_CASE("gaussian_laplace_ep_tangent: against differences of the EP moments along the natural parameters") {
  constexpr double h = 1e-4;
  const double eps_vals[4] = {-2.0 * h, -h, h, 2.0 * h};
  const auto cells = make_cells();
  const std::size_t nc = cells.size();

  HostRows hx_base("hx_base", nc, n_x_cols);
  HostRows hdirs("hdirs", 3 * nc, n_dir_cols);
  HostRows hx_pert("hx_pert", 12 * nc, n_x_cols);

  std::mt19937_64 dir_rng(3);
  for (std::size_t ci = 0; ci < nc; ++ci) {
    const auto& cell = cells[ci];
    const int k = cell.k;
    const Problem p = make_problem(cell.kind, cell.phi, k, cell.ls, cell.seed);
    pack_problem_row(hx_base, ci, k, p.m, p.S_packed, p.lam);

    // Precompute Q = S^-1 and q = Q m on the host.
    std::vector<double> L = p.S_full, Q(std::size_t(k) * k, 0.0), q(k, 0.0);
    double ld = 0.0;
    REQUIRE(dm::chol(k, L.data(), ld));
    dm::chol_inverse(k, L.data(), Q.data());
    for (int i = 0; i < k; ++i) {
      double s = 0.0;
      for (int j = 0; j < k; ++j) s += Q[std::size_t(i) * k + j] * p.m[j];
      q[i] = s;
    }

    for (int d = 0; d < 3; ++d) {
      std::vector<double> c, M;
      make_direction(k, d, dir_rng, c, M);
      const std::size_t didx = 3 * ci + d;
      for (int i = 0; i < k; ++i) hdirs(didx, i) = c[i];
      for (int i = 0; i < k * k; ++i) hdirs(didx, KM + i) = M[i];

      for (int s = 0; s < 4; ++s) {
        const double eps = eps_vals[s];
        std::vector<double> Qe(std::size_t(k) * k), Se(std::size_t(k) * k);
        for (int i = 0; i < k * k; ++i) Qe[i] = Q[i] - eps * M[i];
        double lde = 0.0;
        REQUIRE(dm::chol(k, Qe.data(), lde));
        dm::chol_inverse(k, Qe.data(), Se.data());
        std::vector<double> me(k, 0.0);
        for (int i = 0; i < k; ++i) {
          double acc = 0.0;
          for (int j = 0; j < k; ++j) acc += Se[std::size_t(i) * k + j] * (q[j] + eps * c[j]);
          me[i] = acc;
        }
        std::vector<double> Se_packed(std::size_t(k) * (k + 1) / 2);
        for (int i = 0; i < k; ++i)
          for (int j = 0; j <= i; ++j) Se_packed[std::size_t(i) * (i + 1) / 2 + j] = Se[std::size_t(i) * k + j];
        pack_problem_row(hx_pert, 4 * didx + s, k, me, Se_packed, p.lam);
      }
    }
  }

  HostRows hmeta_base, hout_tan;
  ep_tangent_base_run(hx_base, hdirs, hmeta_base, hout_tan);
  HostRows hmeta_pert, hkap_pert;
  ep_perturbed_run(hx_pert, hmeta_pert, hkap_pert);

  double worst = 0.0;
  int worst_ci = 0, worst_d = 0;
  int max_sweeps = 0;
  int damped_cells = 0;
  int bad = 0;

  for (std::size_t ci = 0; ci < nc; ++ci) {
    const int k = cells[ci].k;
    CHECK(hmeta_base(ci, 0) == 1.0);
    CHECK(hmeta_base(ci, 3) == 1.0);
    const int sw = int(hmeta_base(ci, 1));
    if (sw > max_sweeps) max_sweeps = sw;
    if (hmeta_base(ci, 2) < 1.0) ++damped_cells;

    for (int d = 0; d < 3; ++d) {
      const std::size_t didx = 3 * ci + d;
      for (int s = 0; s < 4; ++s) {
        const std::size_t pidx = 4 * didx + s;
        CHECK(hmeta_pert(pidx, 0) == 1.0);
        const int psw = int(hmeta_pert(pidx, 1));
        if (psw > max_sweeps) max_sweeps = psw;
      }

      // Unpack five-point differences of mu and V.
      std::vector<double> diff_mu(k), diff_V(std::size_t(k) * k);
      for (int i = 0; i < k; ++i) {
        const double fm2 = hkap_pert(4 * didx + 0, 1 + i);
        const double fm1 = hkap_pert(4 * didx + 1, 1 + i);
        const double fp1 = hkap_pert(4 * didx + 2, 1 + i);
        const double fp2 = hkap_pert(4 * didx + 3, 1 + i);
        diff_mu[i] = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
      }
      for (int i = 0, q = 0; i < k; ++i) {
        for (int j = i; j < k; ++j, ++q) {
          const double fm2 = hkap_pert(4 * didx + 0, 1 + k + q);
          const double fm1 = hkap_pert(4 * didx + 1, 1 + k + q);
          const double fp1 = hkap_pert(4 * didx + 2, 1 + k + q);
          const double fp2 = hkap_pert(4 * didx + 3, 1 + k + q);
          const double dv = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
          diff_V[std::size_t(i) * k + j] = dv;
          diff_V[std::size_t(j) * k + i] = dv;
        }
      }

      double scale_mu = 0.0, num_mu = 0.0;
      for (int i = 0; i < k; ++i) {
        const double t = hout_tan(didx, i);
        scale_mu = std::fmax(scale_mu, std::fabs(t));
        num_mu = std::fmax(num_mu, std::fabs(diff_mu[i] - t));
      }
      double scale_V = 0.0, num_V = 0.0;
      for (int i = 0; i < k * k; ++i) {
        const double t = hout_tan(didx, KM + i);
        scale_V = std::fmax(scale_V, std::fabs(t));
        num_V = std::fmax(num_V, std::fabs(diff_V[i] - t));
      }
      const double err_mu = num_mu / std::fmax(1e-300, scale_mu);
      const double err_V = num_V / std::fmax(1e-300, scale_V);
      const double err = std::fmax(err_mu, err_V);
      if (!std::isfinite(err)) {
        ++bad;
      } else if (err > worst) {
        worst = err;
        worst_ci = int(ci);
        worst_d = d;
      }
    }
  }

  const auto& wc = cells[worst_ci];
  MESSAGE("worst tangent error ", worst, " at kind=", wc.kind, " phi=", wc.phi, " k=", wc.k, " ls=", wc.ls,
          " dir=", worst_d, "; largest EP sweeps ", max_sweeps, "; damped cells ", damped_cells, "/", nc);
  CHECK(bad == 0);
  CHECK(worst <= bound_tangent);
}

TEST_CASE("gaussian_laplace_ep_adjoint: duality with the tangent") {
  const auto cells = make_cells();
  const std::size_t nc = cells.size();

  HostRows hx("hx", nc, n_x_cols);
  HostRows hin_cm("hin_cm", nc, n_dir_cols);
  HostRows hin_g("hin_g", nc, n_dir_cols);

  std::mt19937_64 dir_rng(3);
  std::mt19937_64 g_rng(5);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (std::size_t ci = 0; ci < nc; ++ci) {
    const auto& cell = cells[ci];
    const int k = cell.k;
    const Problem p = make_problem(cell.kind, cell.phi, k, cell.ls, cell.seed);
    pack_problem_row(hx, ci, k, p.m, p.S_packed, p.lam);

    std::vector<double> c, M;
    make_direction(k, 2, dir_rng, c, M);
    for (int i = 0; i < k; ++i) hin_cm(ci, i) = c[i];
    for (int i = 0; i < k * k; ++i) hin_cm(ci, KM + i) = M[i];

    for (int i = 0; i < k; ++i) hin_g(ci, i) = nd(g_rng);
    for (int i = 0; i < k * k; ++i) hin_g(ci, KM + i) = nd(g_rng);
  }

  HostRows hmeta, hout_tan, hout_adj;
  ep_adjoint_duality_run(hx, hin_cm, hin_g, hmeta, hout_tan, hout_adj);

  double worst = 0.0;
  int bad = 0;
  for (std::size_t ci = 0; ci < nc; ++ci) {
    const int k = cells[ci].k;
    CHECK(hmeta(ci, 0) == 1.0);
    CHECK(hmeta(ci, 1) == 1.0);

    double lhs = 0.0, rhs = 0.0, norm_term = 0.0;
    for (int i = 0; i < k; ++i) {
      lhs += hin_g(ci, i) * hout_tan(ci, i);
      rhs += hout_adj(ci, i) * hin_cm(ci, i);
      norm_term += std::fabs(hin_g(ci, i) * hout_tan(ci, i));
    }
    for (int i = 0; i < k; ++i) {
      for (int j = 0; j < k; ++j) {
        const int idx = KM + i * k + j;
        lhs += hin_g(ci, idx) * hout_tan(ci, idx);
        rhs += hout_adj(ci, idx) * hin_cm(ci, idx);
        norm_term += std::fabs(hin_g(ci, idx) * hout_tan(ci, idx));
        CHECK(hout_adj(ci, KM + i * k + j) == hout_adj(ci, KM + j * k + i));
      }
    }
    const double denom = std::fmax(1e-300, std::fmax(std::fabs(lhs), norm_term));
    const double err = std::fabs(lhs - rhs) / denom;
    if (!std::isfinite(err)) ++bad;
    else worst = std::fmax(worst, err);
  }

  MESSAGE("worst duality error ", worst);
  CHECK(bad == 0);
  CHECK(worst <= bound_dual);
}

TEST_CASE("gaussian_laplace_ep_tangent: the second derivative of log Z_EP is symmetric") {
  const auto cells = make_cells();
  const std::size_t nc = cells.size();

  HostRows hx("hx", nc, n_x_cols);
  HostRows hdir_a("hdir_a", nc, n_dir_cols);
  HostRows hdir_b("hdir_b", nc, n_dir_cols);

  std::mt19937_64 dir_rng(3);
  for (std::size_t ci = 0; ci < nc; ++ci) {
    const auto& cell = cells[ci];
    const int k = cell.k;
    const Problem p = make_problem(cell.kind, cell.phi, k, cell.ls, cell.seed);
    pack_problem_row(hx, ci, k, p.m, p.S_packed, p.lam);

    std::vector<double> ca, Ma, cb, Mb;
    make_direction(k, 2, dir_rng, ca, Ma);
    make_direction(k, 2, dir_rng, cb, Mb);
    for (int i = 0; i < k; ++i) hdir_a(ci, i) = ca[i], hdir_b(ci, i) = cb[i];
    for (int i = 0; i < k * k; ++i) hdir_a(ci, KM + i) = Ma[i], hdir_b(ci, KM + i) = Mb[i];
  }

  HostRows hmeta, hmu, hout_a, hout_b;
  ep_symmetry_run(hx, hdir_a, hdir_b, hmeta, hmu, hout_a, hout_b);

  double worst = 0.0;
  int bad = 0;
  for (std::size_t ci = 0; ci < nc; ++ci) {
    const int k = cells[ci].k;
    CHECK(hmeta(ci, 0) == 1.0);
    CHECK(hmeta(ci, 1) == 1.0);

    double dab = 0.0, dba = 0.0;
    for (int i = 0; i < k; ++i) {
      dab += hdir_a(ci, i) * hout_b(ci, i);
      dba += hdir_b(ci, i) * hout_a(ci, i);
    }
    for (int i = 0; i < k; ++i) {
      for (int j = 0; j < k; ++j) {
        const int idx = KM + i * k + j;
        dab += 0.5 * hdir_a(ci, idx) * (hout_b(ci, idx) + hout_b(ci, i) * hmu(ci, j) + hmu(ci, i) * hout_b(ci, j));
        dba += 0.5 * hdir_b(ci, idx) * (hout_a(ci, idx) + hout_a(ci, i) * hmu(ci, j) + hmu(ci, i) * hout_a(ci, j));
      }
    }
    const double err = std::fabs(dab - dba) / std::fmax(std::fabs(dab), 1e-300);
    if (!std::isfinite(err)) ++bad;
    else worst = std::fmax(worst, err);
  }

  MESSAGE("worst second-derivative symmetry error ", worst);
  CHECK(bad == 0);
  CHECK(worst <= bound_sym);
}

TEST_CASE("gaussian_laplace_ep_tangent: k = 1 equals the exact response") {
  const double ms[4] = {0.0, 2.0, -2.0, 5.0};
  const double lams[2] = {0.3, 3.0};
  constexpr double c = 0.7;
  constexpr double M = 0.4;

  HostRows hx("hx", 8, 2);
  int idx = 0;
  for (double m : ms)
    for (double lam : lams) {
      hx(idx, 0) = m;
      hx(idx, 1) = lam;
      ++idx;
    }

  const auto y = ep_k1_response_run(hx);
  double worst = 0.0;
  int bad = 0;
  for (int i = 0; i < 8; ++i) {
    CHECK(y(i, 0) == 1.0);
    CHECK(y(i, 1) == 1.0);
    const double dmu = y(i, 2), dV = y(i, 3);
    const double k1 = y(i, 4), k2 = y(i, 5), k3 = y(i, 6), k4 = y(i, 7);
    const double dmu_ex = c * k2 + 0.5 * M * (k3 + 2.0 * k1 * k2);
    const double dV_ex = c * k3 + 0.5 * M * (k4 + 2.0 * k2 * k2 + 2.0 * k1 * k3);
    const double e_mu = std::fabs(dmu - dmu_ex) / std::fmax(std::fabs(dmu_ex), 1e-300);
    const double e_V = std::fabs(dV - dV_ex) / std::fmax(std::fabs(dV_ex), 1e-300);
    const double err = std::fmax(e_mu, e_V);
    if (!std::isfinite(err)) ++bad;
    else worst = std::fmax(worst, err);
  }

  MESSAGE("worst k = 1 exactness error ", worst);
  CHECK(bad == 0);
  CHECK(worst <= bound_k1);
}

TEST_CASE("gaussian_laplace_ep_response_scratch: refuses a singular or improper state") {
  CHECK(ep_improper_scratch_run() == 0.0);
}

TEST_CASE("gaussian_laplace_ep tilted6: against the exact cumulants at k = 1") {
  const double vcs[3] = {0.25, 1.0, 4.0};
  const double zs[7] = {-6.0, -2.0, -0.5, 0.0, 0.5, 2.0, 6.0};
  const double ls[3] = {0.1, 1.0, 5.0};
  constexpr int n = 3 * 7 * 3;

  HostRows hx("hx", n, 3);
  std::vector<double> pt_vc(n), pt_z(n), pt_l(n);
  int idx = 0;
  for (double vc : vcs) {
    const double sd = std::sqrt(vc);
    for (double z : zs)
      for (double l : ls) {
        hx(idx, 0) = z * sd;
        hx(idx, 1) = vc;
        hx(idx, 2) = l / sd;
        pt_vc[idx] = vc;
        pt_z[idx] = z;
        pt_l[idx] = l;
        ++idx;
      }
  }

  const auto y = ep_tilted6_run(hx);
  double worst = 0.0;
  int worst_i = 0;
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    const double sd = std::sqrt(pt_vc[i]);
    double scale = 1.0;
    double err = 0.0;
    for (int r = 1; r <= 6; ++r) {
      scale *= sd;
      const double er = std::fabs(y(i, r - 1) - y(i, 5 + r)) / scale;
      if (!std::isfinite(er)) {
        err = er;
        break;
      }
      if (er > err) err = er;
    }
    if (!std::isfinite(err)) {
      ++bad;
    } else if (err > worst) {
      worst = err;
      worst_i = i;
    }
  }

  MESSAGE("worst tilted6 error ", worst, " at vc=", pt_vc[worst_i], " z=", pt_z[worst_i], " l=", pt_l[worst_i]);
  CHECK(bad == 0);
  CHECK(worst <= bound_tilted6);
}

TEST_CASE("gaussian_laplace_ep_second_tangent: against differences of the tangent") {
  constexpr double h = 1e-4;
  const double eps_vals[4] = {-2.0 * h, -h, h, 2.0 * h};
  const auto cells = make_cells();
  const std::size_t nc = cells.size();

  HostRows hx_base("hx_base", nc, n_x_cols);
  HostRows hdirs_a("hdirs_a", 2 * nc, n_dir_cols);
  HostRows hdirs_b("hdirs_b", 2 * nc, n_dir_cols);
  HostRows hx_pert("hx_pert", 8 * nc, n_x_cols);

  std::mt19937_64 dir_rng(5);
  for (std::size_t ci = 0; ci < nc; ++ci) {
    const auto& cell = cells[ci];
    const int k = cell.k;
    const Problem p = make_problem(cell.kind, cell.phi, k, cell.ls, cell.seed);
    pack_problem_row(hx_base, ci, k, p.m, p.S_packed, p.lam);

    std::vector<double> L = p.S_full, Q(std::size_t(k) * k, 0.0), q(k, 0.0);
    double ld = 0.0;
    REQUIRE(dm::chol(k, L.data(), ld));
    dm::chol_inverse(k, L.data(), Q.data());
    for (int i = 0; i < k; ++i) {
      double s = 0.0;
      for (int j = 0; j < k; ++j) s += Q[std::size_t(i) * k + j] * p.m[j];
      q[i] = s;
    }

    for (int pair = 0; pair < 2; ++pair) {
      const int type_a = (pair == 0) ? 0 : 2;
      const int type_b = (pair == 0) ? 1 : 2;
      std::vector<double> ca, Ma, cb, Mb;
      make_direction(k, type_a, dir_rng, ca, Ma);
      make_direction(k, type_b, dir_rng, cb, Mb);
      const std::size_t pidx = 2 * ci + pair;
      for (int i = 0; i < k; ++i) {
        hdirs_a(pidx, i) = ca[i];
        hdirs_b(pidx, i) = cb[i];
      }
      for (int i = 0; i < k * k; ++i) {
        hdirs_a(pidx, KM + i) = Ma[i];
        hdirs_b(pidx, KM + i) = Mb[i];
      }

      for (int s = 0; s < 4; ++s) {
        const double eps = eps_vals[s];
        std::vector<double> Qe(std::size_t(k) * k), Se(std::size_t(k) * k);
        for (int i = 0; i < k * k; ++i) Qe[i] = Q[i] - eps * Mb[i];
        double lde = 0.0;
        REQUIRE(dm::chol(k, Qe.data(), lde));
        dm::chol_inverse(k, Qe.data(), Se.data());
        std::vector<double> me(k, 0.0);
        for (int i = 0; i < k; ++i) {
          double acc = 0.0;
          for (int j = 0; j < k; ++j) acc += Se[std::size_t(i) * k + j] * (q[j] + eps * cb[j]);
          me[i] = acc;
        }
        std::vector<double> Se_packed(std::size_t(k) * (k + 1) / 2);
        for (int i = 0; i < k; ++i)
          for (int j = 0; j <= i; ++j) Se_packed[std::size_t(i) * (i + 1) / 2 + j] = Se[std::size_t(i) * k + j];
        pack_problem_row(hx_pert, 4 * pidx + s, k, me, Se_packed, p.lam);
      }
    }
  }

  HostRows hmeta_base, hout_base;
  ep_second_tangent_base_run(hx_base, hdirs_a, hdirs_b, hmeta_base, hout_base);
  HostRows hmeta_pert, hout_pert;
  ep_perturbed_tangent_run(hx_pert, hdirs_a, hmeta_pert, hout_pert);

  double worst = 0.0;
  int worst_ci = 0, worst_pair = 0;
  int bad = 0;

  for (std::size_t ci = 0; ci < nc; ++ci) {
    const int k = cells[ci].k;
    CHECK(hmeta_base(ci, 0) == 1.0);
    CHECK(hmeta_base(ci, 1) == 1.0);

    for (int pair = 0; pair < 2; ++pair) {
      const std::size_t pidx = 2 * ci + pair;
      for (int s = 0; s < 4; ++s) {
        const std::size_t idx = 4 * pidx + s;
        CHECK(hmeta_pert(idx, 0) == 1.0);
        CHECK(hmeta_pert(idx, 1) == 1.0);
      }

      double scale_mu = 0.0, num_mu = 0.0;
      for (int i = 0; i < k; ++i) {
        const double fm2 = hout_pert(4 * pidx + 0, i);
        const double fm1 = hout_pert(4 * pidx + 1, i);
        const double fp1 = hout_pert(4 * pidx + 2, i);
        const double fp2 = hout_pert(4 * pidx + 3, i);
        const double diff = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
        const double t = hout_base(pidx, i);
        scale_mu = std::fmax(scale_mu, std::fabs(t));
        num_mu = std::fmax(num_mu, std::fabs(diff - t));
      }
      double scale_V = 0.0, num_V = 0.0;
      for (int i = 0; i < k * k; ++i) {
        const double fm2 = hout_pert(4 * pidx + 0, KM + i);
        const double fm1 = hout_pert(4 * pidx + 1, KM + i);
        const double fp1 = hout_pert(4 * pidx + 2, KM + i);
        const double fp2 = hout_pert(4 * pidx + 3, KM + i);
        const double diff = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
        const double t = hout_base(pidx, KM + i);
        scale_V = std::fmax(scale_V, std::fabs(t));
        num_V = std::fmax(num_V, std::fabs(diff - t));
      }
      const double err_mu = num_mu / std::fmax(1e-300, scale_mu);
      const double err_V = num_V / std::fmax(1e-300, scale_V);
      const double err = std::fmax(err_mu, err_V);
      if (!std::isfinite(err)) {
        ++bad;
      } else if (err > worst) {
        worst = err;
        worst_ci = int(ci);
        worst_pair = pair;
      }
    }
  }

  const auto& wc = cells[worst_ci];
  MESSAGE("worst second tangent fd error ", worst, " at kind=", wc.kind, " phi=", wc.phi, " k=", wc.k, " ls=", wc.ls,
          " pair=", worst_pair);
  CHECK(bad == 0);
  CHECK(worst <= bound_second_fd);
}

TEST_CASE("gaussian_laplace_ep_second_tangent: symmetric in the two directions") {
  const auto cells = make_cells();
  const std::size_t nc = cells.size();

  HostRows hx("hx", nc, n_x_cols);
  HostRows hdir_a("hdir_a", nc, n_dir_cols);
  HostRows hdir_b("hdir_b", nc, n_dir_cols);

  std::mt19937_64 dir_rng(7);
  for (std::size_t ci = 0; ci < nc; ++ci) {
    const auto& cell = cells[ci];
    const int k = cell.k;
    const Problem p = make_problem(cell.kind, cell.phi, k, cell.ls, cell.seed);
    pack_problem_row(hx, ci, k, p.m, p.S_packed, p.lam);

    std::vector<double> ca, Ma, cb, Mb;
    make_direction(k, 2, dir_rng, ca, Ma);
    make_direction(k, 2, dir_rng, cb, Mb);
    for (int i = 0; i < k; ++i) hdir_a(ci, i) = ca[i], hdir_b(ci, i) = cb[i];
    for (int i = 0; i < k * k; ++i) hdir_a(ci, KM + i) = Ma[i], hdir_b(ci, KM + i) = Mb[i];
  }

  HostRows hmeta, hout_ab, hout_ba;
  ep_second_tangent_sym_run(hx, hdir_a, hdir_b, hmeta, hout_ab, hout_ba);

  double worst = 0.0;
  int worst_ci = 0;
  int bad = 0;
  for (std::size_t ci = 0; ci < nc; ++ci) {
    const int k = cells[ci].k;
    CHECK(hmeta(ci, 0) == 1.0);
    CHECK(hmeta(ci, 1) == 1.0);

    double scale = 0.0, num = 0.0;
    for (int i = 0; i < k; ++i) {
      const double ab = hout_ab(ci, i), ba = hout_ba(ci, i);
      scale = std::fmax(scale, std::fabs(ab));
      num = std::fmax(num, std::fabs(ab - ba));
    }
    for (int i = 0; i < k * k; ++i) {
      const double ab = hout_ab(ci, KM + i), ba = hout_ba(ci, KM + i);
      scale = std::fmax(scale, std::fabs(ab));
      num = std::fmax(num, std::fabs(ab - ba));
    }
    const double err = num / std::fmax(1e-300, scale);
    if (!std::isfinite(err)) {
      ++bad;
    } else if (err > worst) {
      worst = err;
      worst_ci = int(ci);
    }
  }

  const auto& wc = cells[worst_ci];
  MESSAGE("worst second tangent symmetry error ", worst, " at kind=", wc.kind, " phi=", wc.phi, " k=", wc.k,
          " ls=", wc.ls);
  CHECK(bad == 0);
  CHECK(worst <= bound_second_sym);
}

TEST_CASE("gaussian_laplace_ep_second_tangent: k = 1 equals the exact response") {
  const double ms[7] = {-3.0, -1.0, -0.2, 0.0, 0.4, 1.5, 4.0};
  const double lams[3] = {0.3, 1.0, 3.0};
  constexpr double c_a = 0.7;
  constexpr double M_a = 0.4;
  constexpr double c_b = -0.3;
  constexpr double M_b = 0.25;
  constexpr int n = 7 * 3;

  HostRows hx("hx", n, 2);
  int idx = 0;
  for (double m : ms)
    for (double lam : lams) {
      hx(idx, 0) = m;
      hx(idx, 1) = lam;
      ++idx;
    }

  const auto y = ep_k1_second_response_run(hx);
  double worst = 0.0;
  int worst_i = 0;
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    CHECK(y(i, 0) == 1.0);
    CHECK(y(i, 1) == 1.0);
    const double d2mu = y(i, 2), d2V = y(i, 3);
    const double k1 = y(i, 4), k2 = y(i, 5), k3 = y(i, 6), k4 = y(i, 7), k5 = y(i, 8), k6 = y(i, 9);
    const double u2 = k2;
    const double u3 = k3;
    const double u4 = k4 + 3.0 * k2 * k2;
    const double u5 = k5 + 10.0 * k3 * k2;
    const double u6 = k6 + 15.0 * k4 * k2 + 10.0 * k3 * k3 + 15.0 * k2 * k2 * k2;
    const double alpha_a = c_a + M_a * k1, beta_a = 0.5 * M_a;
    const double alpha_b = c_b + M_b * k1, beta_b = 0.5 * M_b;
    const double d2mu_ref = alpha_a * alpha_b * u3 + (alpha_a * beta_b + alpha_b * beta_a) * (u4 - u2 * u2) +
                            beta_a * beta_b * (u5 - 2.0 * u2 * u3);
    const double E_sa = alpha_a * u2 + beta_a * u3;
    const double E_sb = alpha_b * u2 + beta_b * u3;
    const double E_ab = alpha_a * alpha_b * u2 + (alpha_a * beta_b + alpha_b * beta_a) * u3 +
                        beta_a * beta_b * (u4 - u2 * u2);
    const double E_ssab = alpha_a * alpha_b * u4 + (alpha_a * beta_b + alpha_b * beta_a) * (u5 - u2 * u3) +
                          beta_a * beta_b * (u6 - 2.0 * u2 * u4 + u2 * u2 * u2);
    const double d2V_ref = E_ssab - u2 * E_ab - 2.0 * E_sa * E_sb;
    const double e_mu = std::fabs(d2mu - d2mu_ref) / std::fmax(1e-300, std::fabs(d2mu_ref));
    const double e_V = std::fabs(d2V - d2V_ref) / std::fmax(1e-300, std::fabs(d2V_ref));
    const double err = std::fmax(e_mu, e_V);
    if (!std::isfinite(err)) {
      ++bad;
    } else if (err > worst) {
      worst = err;
      worst_i = i;
    }
  }

  MESSAGE("worst k = 1 second tangent exactness error ", worst, " at m=", hx(worst_i, 0), " lam=", hx(worst_i, 1));
  CHECK(bad == 0);
  CHECK(worst <= bound_second_k1);
}
