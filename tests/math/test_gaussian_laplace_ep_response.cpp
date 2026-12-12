// Tests for the tangent and adjoint of EP's fixed point: gaussian_laplace_ep_response_scratch_size,
// gaussian_laplace_ep_response_scratch, gaussian_laplace_ep_tangent, and gaussian_laplace_ep_adjoint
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

// Bounds: about 1.5 times the worst measured on gcc (tangent 7.06e-8, the five-point differences' noise at
// k = 20, AR 0.9, ls 6; duality 6.5e-16; symmetry 3.6e-15; k = 1 1.1e-14). CUDA not yet measured.
constexpr double bound_tangent = 1.1e-7;
constexpr double bound_dual = 1e-15;
constexpr double bound_sym = 5.4e-15;
constexpr double bound_k1 = 1.7e-14;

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
