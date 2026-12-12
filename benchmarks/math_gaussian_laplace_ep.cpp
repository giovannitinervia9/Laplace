// Accuracy, cost and rounding floor of gaussian_laplace_ep_cumulants
// (include/laplace/math/gaussian_laplace_ep.hpp), the Expectation Propagation approximation of
// log I and the mean and covariance of the law proportional to
// N(beta; m, Sigma) exp(-sum_i lam_i |beta_i|).
//
// Chain oracle (namespace detail_chain_oracle): an exact oracle for the Gaussian-lasso integral
// when the coefficients form a chain, exact to its stated accuracy.
//   kind diff: x_0..x_k independent, x_i ~ N(a_i, d_i); kinks on s_i = x_{i+1} - x_i (i < k).
//   kind gmc:  x_0..x_{k-1} a Gaussian Markov chain, x_0 ~ N(a_0, d_0),
//              x_{i+1} | x_i ~ N(a_{i+1} + phi (x_i - a_i), d_{i+1}); kinks on s_i = x_i.
// L = E[exp(-sum lam_i |s_i|)] is evaluated by transfer recursion over one-dimensional grids, one
// per coordinate, x = c_i + m h with c_i a multiple of the coarsest h so every kink (x_{i+1} = x_i
// or x_i = 0) lies on grid nodes. With the kinks on nodes the trapezoid rule's error is an even
// series in h on each side (Euler-Maclaurin), so three levels h0, h0/2, h0/4 (h0 = 0.05, range
// R = 10 prior sd) and Richardson extrapolation give O(h^6); the difference between the last two
// Richardson stages is the stated accuracy. Scaled forward-backward gives log L and the marginals;
// one batched backward pass gives E[x_b | x_a] for all b > a.
//
// Modes (argv[1]):
//
// grid [kmax]: EP against gaussian_laplace_cumulants(k, 2, ...) for k = 2..kmax (default 6) over
// five covariance families (equi 0.1, equi 0.5, equi 0.9, equi -0.3 for k <= 4, tri), four rate
// patterns (0.3, 1, 3, mixed) and three distance patterns (0, 2, mixed), all cells in one Kokkos
// kernel on the default execution space (one team of one thread per cell). Prints per k the cell
// count and worst / median errors (log Z, mean, covariance) with the worst cell's description,
// tables of worst |err log Z| by Sigma x k and by rate (k pooled), EP's largest sweeps and any
// non-converged cells.
//
// chain: checks the chain oracle against gaussian_laplace_cumulants(k, 2, ...) on the host for
// diff, gmc0.5, gmc0.9 at k = 2..4, rates 0.3, 1, 3 and distances 0, 2, printing the worst
// differences and worst stated accuracy; then runs EP on the host against the chain oracle over
// 144 chain cells (diff, gmc0.5, gmc0.9; k = 6, 20, 50, 100; rates 0.3, 1, 3, mixed; distances
// 0, 2, mixed) in parallel on the default host execution space. Prints per kind and k the worst /
// median of the four errors (log Z, per index, mean, covariance), the count of cells with EP log Z
// below exact, EP's largest sweeps, the worst stated oracle accuracy and the worst cell.
//
// cost [reps]: median time per call (default reps 5, reps 1 for k >= 500) on the host thread for
// k in {2, 4, 6, 20, 50, 100, 200, 500, 1000}, Sigma gmc (0.9^|i-j|) and diff (2 on diagonal, -1
// on first off-diagonals), lam sd in {1, 3, 9}, distance mixed, printing seconds, sweeps and
// convergence; then the same on the default execution space for k <= 100 (one kernel launch of one
// thread per call, fenced before stopping the clock).
//
// floor: runs one undamped level (detail_gaussian_laplace_ep::level with delta 1, tol -1,
// max_sweeps 120, stall 1 << 30) on both the host and the default execution space for gmc and diff
// chains, k in {20, 50, 100, 200}, lam sd in {1, 3, 9, 12}, distance mixed. Prints per cell and
// side the first sweep with change <= 1e-12 and the min and max change over sweeps 61..120, then
// the largest such max per side.
//
// response [reps]: best of reps (default 5) on the host thread for k in {4, 20, 100, 200} (AR
// phi = 0.5, ls = 2, seed 99) of EP, gaussian_laplace_ep_response_scratch, one tangent and one
// adjoint (random direction and gradient, seed 1), printing seconds, duality error and EP sweeps.
//
// all: runs grid 6, chain, cost 5 and floor in that order.
#include <laplace/math/gaussian_laplace.hpp>
#include <laplace/math/gaussian_laplace_ep.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace lm = laplace::math;
namespace dge = laplace::math::detail_gaussian_laplace_ep;

using Rows = Kokkos::View<double**, Kokkos::LayoutRight>;
using Team = Kokkos::TeamPolicy<Kokkos::Schedule<Kokkos::Dynamic>>;

namespace detail_chain_oracle {

struct chain_spec {
  int kind = 0;  // 0 diff, 1 gmc
  std::vector<double> a, d;  // means and (conditional) variances of x
  std::vector<double> lam;   // rates of the k kinks
  double phi = 0.0;

  int nx() const { return static_cast<int>(a.size()); }
  int k() const { return static_cast<int>(lam.size()); }

  // The Gaussian law of s (mean ms and lower-triangular packed covariance S_packed).
  void s_law(std::vector<double>& ms, std::vector<double>& S_packed) const {
    const int n = nx();
    const int kk = k();
    ms.resize(kk);
    S_packed.assign(kk * (kk + 1) / 2, 0.0);
    if (kind == 0) {
      for (int i = 0; i < kk; ++i) {
        ms[i] = a[i + 1] - a[i];
        S_packed[i * (i + 1) / 2 + i] = d[i] + d[i + 1];
        if (i > 0) S_packed[i * (i + 1) / 2 + (i - 1)] = -d[i];
      }
      return;
    }
    std::vector<double> var(n);
    var[0] = d[0];
    for (int i = 1; i < n; ++i) var[i] = phi * phi * var[i - 1] + d[i];
    ms = a;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j)
        S_packed[i * (i + 1) / 2 + j] = std::pow(phi, i - j) * var[j];
  }
};

struct chain_result {
  double logL = 0.0, acc_logL = 0.0, acc_mean = 0.0, acc_cov = 0.0;
  std::vector<double> mean;  // size k
  std::vector<double> cov;   // size k * k, row-major
};

inline double gauss_pdf(double x, double m, double v) {
  constexpr double two_pi = 6.283185307179586476925286766559;
  return std::exp(-0.5 * (x - m) * (x - m) / v) / std::sqrt(two_pi * v);
}

// One discretization level: computes log L and the mean and covariance of s.
inline void chain_level(const chain_spec& c, double h0, double h, double R, double& logL,
                        std::vector<double>& ms, std::vector<double>& Cs) {
  const int n = c.nx();
  const int J = static_cast<int>(std::lround(R / h));
  const int N = 2 * J + 1;
  std::vector<std::vector<double>> z(n, std::vector<double>(N));
  std::vector<std::vector<double>> P(n, std::vector<double>(N));
  for (int i = 0; i < n; ++i) {
    const double ci = std::round(c.a[i] / h0) * h0;
    for (int u = 0; u < N; ++u) {
      const double x = ci + (u - J) * h;
      z[i][u] = x;
      double p = h;
      if (c.kind == 0) {
        p *= gauss_pdf(x, c.a[i], c.d[i]);
      } else {
        p *= std::exp(-c.lam[i] * std::fabs(x));
        if (i == 0) p *= gauss_pdf(x, c.a[0], c.d[0]);
      }
      P[i][u] = p;
    }
  }

  std::vector<double> Mi(static_cast<std::size_t>(N) * N);
  auto fill_trans = [&](int i) {
    for (int u = 0; u < N; ++u) {
      const double x = z[i][u];
      double* row = &Mi[static_cast<std::size_t>(u) * N];
      if (c.kind == 0) {
        const double li = c.lam[i];
        for (int v = 0; v < N; ++v) row[v] = std::exp(-li * std::fabs(z[i + 1][v] - x));
      } else {
        const double mean_next = c.a[i + 1] + c.phi * (x - c.a[i]);
        const double var_next = c.d[i + 1];
        for (int v = 0; v < N; ++v) row[v] = gauss_pdf(z[i + 1][v], mean_next, var_next);
      }
    }
  };

  // Scaled forward pass.
  std::vector<std::vector<double>> al(n, std::vector<double>(N));
  {
    double s0 = 0.0;
    for (int u = 0; u < N; ++u) {
      al[0][u] = P[0][u];
      s0 += al[0][u];
    }
    logL = std::log(s0);
    for (int u = 0; u < N; ++u) al[0][u] /= s0;
  }
  std::vector<double> tmp(N);
  for (int i = 0; i + 1 < n; ++i) {
    fill_trans(i);
    std::fill(tmp.begin(), tmp.end(), 0.0);
    for (int u = 0; u < N; ++u) {
      const double a = al[i][u];
      const double* row = &Mi[static_cast<std::size_t>(u) * N];
      for (int v = 0; v < N; ++v) tmp[v] += row[v] * a;
    }
    double s = 0.0;
    for (int v = 0; v < N; ++v) {
      tmp[v] *= P[i + 1][v];
      s += tmp[v];
    }
    logL += std::log(s);
    for (int v = 0; v < N; ++v) al[i + 1][v] = tmp[v] / s;
  }

  // Scaled backward pass fused with the batched backward pass for E[x_b | x_c] (b > c).
  std::vector<double> be_next(N, 1.0), be_cur(N), q_cc(N), den(N), pi_cc(N);
  std::vector<double> mx(n, 0.0);
  std::vector<double> Ex(static_cast<std::size_t>(n) * n, 0.0);
  std::vector<double> G(static_cast<std::size_t>(N) * n, 0.0);
  {
    double s = 0.0;
    for (int u = 0; u < N; ++u) {
      pi_cc[u] = al[n - 1][u];
      s += pi_cc[u];
    }
    double m1 = 0.0, m2 = 0.0;
    for (int u = 0; u < N; ++u) {
      pi_cc[u] /= s;
      const double zu = z[n - 1][u];
      m1 += pi_cc[u] * zu;
      m2 += pi_cc[u] * zu * zu;
      G[static_cast<std::size_t>(u) * n + (n - 1)] = zu;
    }
    mx[n - 1] = m1;
    Ex[static_cast<std::size_t>(n - 1) * n + (n - 1)] = m2;
  }

  std::vector<double> Q;
  std::vector<double> trow;
  for (int cc = n - 2; cc >= 0; --cc) {
    fill_trans(cc);
    const int nb = n - 1 - cc;
    for (int v = 0; v < N; ++v) q_cc[v] = P[cc + 1][v] * be_next[v];
    Q.resize(static_cast<std::size_t>(N) * nb);
    for (int v = 0; v < N; ++v) {
      const double qv = q_cc[v];
      const double* grow = &G[static_cast<std::size_t>(v) * n + (cc + 1)];
      double* qrow = &Q[static_cast<std::size_t>(v) * nb];
      for (int j = 0; j < nb; ++j) qrow[j] = qv * grow[j];
    }
    trow.resize(nb);
    double sum_den = 0.0;
    for (int u = 0; u < N; ++u) {
      std::fill(trow.begin(), trow.end(), 0.0);
      const double* mrow = &Mi[static_cast<std::size_t>(u) * N];
      double du = 0.0;
      for (int v = 0; v < N; ++v) {
        const double muv = mrow[v];
        du += muv * q_cc[v];
        const double* qrow = &Q[static_cast<std::size_t>(v) * nb];
        for (int j = 0; j < nb; ++j) trow[j] += muv * qrow[j];
      }
      den[u] = du;
      sum_den += du;
      double* grow = &G[static_cast<std::size_t>(u) * n + (cc + 1)];
      if (du > 0.0) {
        const double inv = 1.0 / du;
        for (int j = 0; j < nb; ++j) grow[j] = trow[j] * inv;
      } else {
        for (int j = 0; j < nb; ++j) grow[j] = 0.0;
      }
      G[static_cast<std::size_t>(u) * n + cc] = z[cc][u];
    }
    for (int u = 0; u < N; ++u) be_cur[u] = den[u] / sum_den;
    double sp = 0.0;
    for (int u = 0; u < N; ++u) {
      pi_cc[u] = al[cc][u] * be_cur[u];
      sp += pi_cc[u];
    }
    double m1 = 0.0, m2 = 0.0;
    for (int u = 0; u < N; ++u) {
      pi_cc[u] /= sp;
      const double zu = z[cc][u];
      m1 += pi_cc[u] * zu;
      m2 += pi_cc[u] * zu * zu;
    }
    mx[cc] = m1;
    Ex[static_cast<std::size_t>(cc) * n + cc] = m2;
    for (int b = cc + 1; b < n; ++b) {
      double acc = 0.0;
      for (int u = 0; u < N; ++u)
        acc += pi_cc[u] * z[cc][u] * G[static_cast<std::size_t>(u) * n + b];
      Ex[static_cast<std::size_t>(cc) * n + b] = acc;
      Ex[static_cast<std::size_t>(b) * n + cc] = acc;
    }
    be_next.swap(be_cur);
  }

  std::vector<double> Cx(static_cast<std::size_t>(n) * n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      Cx[static_cast<std::size_t>(i) * n + j] = Ex[static_cast<std::size_t>(i) * n + j] - mx[i] * mx[j];

  if (c.kind == 1) {
    ms = std::move(mx);
    Cs = std::move(Cx);
    return;
  }
  const int kk = c.k();
  ms.resize(kk);
  Cs.resize(static_cast<std::size_t>(kk) * kk);
  for (int i = 0; i < kk; ++i) ms[i] = mx[i + 1] - mx[i];
  for (int i = 0; i < kk; ++i)
    for (int j = 0; j < kk; ++j)
      Cs[static_cast<std::size_t>(i) * kk + j] =
          Cx[static_cast<std::size_t>(i + 1) * n + (j + 1)] -
          Cx[static_cast<std::size_t>(i + 1) * n + j] -
          Cx[static_cast<std::size_t>(i) * n + (j + 1)] +
          Cx[static_cast<std::size_t>(i) * n + j];
}

inline chain_result chain_oracle(const chain_spec& c, double h0 = 0.05, double R = 10.0) {
  double l[3];
  std::vector<double> m[3], C[3];
  for (int t = 0; t < 3; ++t) chain_level(c, h0, h0 / (1 << t), R, l[t], m[t], C[t]);

  chain_result r;
  {
    const double r1 = (4.0 * l[1] - l[0]) / 3.0;
    const double r2 = (4.0 * l[2] - l[1]) / 3.0;
    r.logL = (16.0 * r2 - r1) / 15.0;
    r.acc_logL = std::fabs(r.logL - r2);
  }
  const std::size_t nm = m[0].size();
  r.mean.resize(nm);
  r.acc_mean = 0.0;
  for (std::size_t i = 0; i < nm; ++i) {
    const double r1 = (4.0 * m[1][i] - m[0][i]) / 3.0;
    const double r2 = (4.0 * m[2][i] - m[1][i]) / 3.0;
    r.mean[i] = (16.0 * r2 - r1) / 15.0;
    const double d = std::fabs(r.mean[i] - r2);
    if (!(d <= r.acc_mean)) r.acc_mean = d;
  }
  const std::size_t nc = C[0].size();
  r.cov.resize(nc);
  r.acc_cov = 0.0;
  for (std::size_t i = 0; i < nc; ++i) {
    const double r1 = (4.0 * C[1][i] - C[0][i]) / 3.0;
    const double r2 = (4.0 * C[2][i] - C[1][i]) / 3.0;
    r.cov[i] = (16.0 * r2 - r1) / 15.0;
    const double d = std::fabs(r.cov[i] - r2);
    if (!(d <= r.acc_cov)) r.acc_cov = d;
  }
  return r;
}

}  // namespace detail_chain_oracle

namespace {

double median_val(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end(), [](double a, double b) {
    if (std::isnan(b)) return !std::isnan(a);
    if (std::isnan(a)) return false;
    return a < b;
  });
  const std::size_t n = v.size();
  return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Compute the three normalized errors (log Z, mean, covariance) from packed output layouts.
void packed_errors(int k, double ep_logZ, const double* ep_kap, double ex_logZ, const double* ex_kap,
                   double& err_logZ, double& err_mean, double& err_cov) {
  err_logZ = std::fabs(ep_logZ - ex_logZ);
  std::vector<double> sd(k);
  for (int i = 0, q = 1 + k; i < k; ++i) {
    sd[i] = std::sqrt(ex_kap[q]);
    q += k - i;
  }
  err_mean = 0.0;
  for (int i = 0; i < k; ++i) {
    const double d = std::fabs(ep_kap[1 + i] - ex_kap[1 + i]) / sd[i];
    if (!(d <= err_mean)) err_mean = d;
  }
  err_cov = 0.0;
  for (int i = 0, q = 1 + k; i < k; ++i)
    for (int l = i; l < k; ++l, ++q) {
      const double d = std::fabs(ep_kap[q] - ex_kap[q]) / (sd[i] * sd[l]);
      if (!(d <= err_cov)) err_cov = d;
    }
}

// ---------- Mode 1: grid ----------

struct GridKernel {
  Kokkos::View<const int*> ks;
  Rows in, out, w;
  int kmax, ntmax;

  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = ks(i);
    const double* m = &in(i, 0);
    const double* lam = &in(i, kmax);
    const double* S = &in(i, 2 * kmax);
    double* ws = &w(i, 0);
    out(i, 0) = lm::gaussian_laplace_cumulants(k, 2, m, S, lam, &out(i, 1), ws);
    lm::gaussian_laplace_ep_status st;
    out(i, 1 + ntmax) = lm::gaussian_laplace_ep_cumulants(k, m, S, lam, &out(i, 2 + ntmax), ws, &st);
    out(i, 2 + 2 * ntmax) = static_cast<double>(st.sweeps);
    out(i, 3 + 2 * ntmax) = st.converged ? 1.0 : 0.0;
  }
};

struct GridCellMeta {
  int k, sig, rate, dist;
};

const char* grid_sig_name(int s) {
  static const char* const names[5] = {"equi 0.1", "equi 0.5", "equi 0.9", "equi -0.3", "tri"};
  return names[s];
}

const char* grid_rate_name(int r) {
  static const char* const names[4] = {"0.3", "1", "3", "mixed"};
  return names[r];
}

const char* grid_dist_name(int d) {
  static const char* const names[3] = {"0", "2", "mixed"};
  return names[d];
}

std::string grid_cell_desc(const GridCellMeta& c) {
  char buf[128];
  std::snprintf(buf, sizeof buf, "Sigma=%s rate=%s dist=%s",
                grid_sig_name(c.sig), grid_rate_name(c.rate), grid_dist_name(c.dist));
  return buf;
}

int run_grid(int kmax) {
  if (kmax < 2 || kmax > lm::mvn_max_dim) {
    std::fprintf(stderr, "grid: kmax must be in [2, %d]\n", lm::mvn_max_dim);
    return 1;
  }
  std::vector<GridCellMeta> cells;
  for (int k = 2; k <= kmax; ++k)
    for (int s = 0; s < 5; ++s) {
      if (s == 3 && k > 4) continue;
      for (int r = 0; r < 4; ++r)
        for (int d = 0; d < 3; ++d) cells.push_back({k, s, r, d});
    }
  const int nc = static_cast<int>(cells.size());
  const int ntmax = 1 + kmax + kmax * (kmax + 1) / 2;
  const int nin = 2 * kmax + kmax * (kmax + 1) / 2;
  const int nout = 4 + 2 * ntmax;
  const int ws_size = std::max(lm::gaussian_laplace_scratch(kmax, 2), lm::gaussian_laplace_ep_scratch(kmax));

  Kokkos::View<int*> ks("grid_ks", nc);
  Rows in("grid_in", nc, nin), out("grid_out", nc, nout), w("grid_w", nc, ws_size);
  auto ks_h = Kokkos::create_mirror_view(ks);
  auto in_h = Kokkos::create_mirror_view(in);
  const double rv[3] = {0.3, 1.0, 3.0};
  const double rhos[4] = {0.1, 0.5, 0.9, -0.3};
  for (int idx = 0; idx < nc; ++idx) {
    const auto& c = cells[idx];
    const int k = c.k;
    ks_h(idx) = k;
    for (int j = 0; j < k; ++j) {
      if (c.dist == 0) in_h(idx, j) = 0.0;
      else if (c.dist == 1) in_h(idx, j) = (j % 2 == 0) ? 2.0 : -2.0;
      else in_h(idx, j) = (j % 2 == 0) ? 0.0 : ((j % 4 == 1) ? 2.0 : -2.0);
      in_h(idx, kmax + j) = (c.rate < 3) ? rv[c.rate] : rv[j % 3];
    }
    for (int p = 0; p < k; ++p)
      for (int q = 0; q <= p; ++q) {
        double v = 0.0;
        if (p == q) v = 1.0;
        else if (c.sig < 4) v = rhos[c.sig];
        else v = (p - q == 1) ? -0.5 : 0.0;
        in_h(idx, 2 * kmax + p * (p + 1) / 2 + q) = v;
      }
  }
  Kokkos::deep_copy(ks, ks_h);
  Kokkos::deep_copy(in, in_h);

  const auto t0 = std::chrono::steady_clock::now();
  Kokkos::parallel_for("ep_grid", Team(nc, 1), GridKernel{ks, in, out, w, kmax, ntmax});
  Kokkos::fence();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  auto out_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);

  std::printf("=== grid (k = 2..%d, %d cells, %.3f s on %s) ===\n", kmax, nc, secs,
              Kokkos::DefaultExecutionSpace::name());
  std::printf("Note: the exact route uses a lattice from k = 5 (its noise is about 1e-5 to 1e-4 at k = 5, 6).\n\n");

  std::vector<std::vector<double>> worst_sig_k(5, std::vector<double>(kmax + 1, -1.0));
  double worst_rate[4] = {-1.0, -1.0, -1.0, -1.0};
  int max_sweeps = 0;
  std::vector<int> non_conv;

  std::printf("k  cells  logZ_worst  logZ_med   mean_worst  mean_med   cov_worst   cov_med    worst_cell (logZ)\n");
  for (int k = 2; k <= kmax; ++k) {
    std::vector<double> el_v, em_v, ec_v;
    double wl = -1.0, wm = -1.0, wc = -1.0;
    int il = -1, im = -1, ic = -1;
    for (int idx = 0; idx < nc; ++idx) {
      if (cells[idx].k != k) continue;
      double el = 0.0, em = 0.0, ec = 0.0;
      packed_errors(k, out_h(idx, 1 + ntmax), &out_h(idx, 2 + ntmax), out_h(idx, 0), &out_h(idx, 1), el, em, ec);
      const int sw = static_cast<int>(out_h(idx, 2 + 2 * ntmax));
      const bool conv = out_h(idx, 3 + 2 * ntmax) > 0.5;
      if (sw > max_sweeps) max_sweeps = sw;
      if (!conv) non_conv.push_back(idx);
      el_v.push_back(el);
      em_v.push_back(em);
      ec_v.push_back(ec);
      if (!(el <= wl)) wl = el, il = idx;
      if (!(em <= wm)) wm = em, im = idx;
      if (!(ec <= wc)) wc = ec, ic = idx;
      if (!(el <= worst_sig_k[cells[idx].sig][k])) worst_sig_k[cells[idx].sig][k] = el;
      if (!(el <= worst_rate[cells[idx].rate])) worst_rate[cells[idx].rate] = el;
    }
    std::printf("%d  %5zu  %10.3e  %9.3e  %10.3e  %9.3e  %10.3e  %9.3e  %s\n", k, el_v.size(), wl,
                median_val(el_v), wm, median_val(em_v), wc, median_val(ec_v),
                il >= 0 ? grid_cell_desc(cells[il]).c_str() : "-");
    if (im >= 0 && im != il)
      std::printf("   worst mean cell: %s\n", grid_cell_desc(cells[im]).c_str());
    if (ic >= 0 && ic != il && ic != im)
      std::printf("   worst cov  cell: %s\n", grid_cell_desc(cells[ic]).c_str());
  }

  std::printf("\nWorst |err log Z| by Sigma and k:\n");
  std::printf("%-10s", "Sigma");
  for (int k = 2; k <= kmax; ++k) std::printf("  k=%-8d", k);
  std::printf("\n");
  for (int s = 0; s < 5; ++s) {
    std::printf("%-10s", grid_sig_name(s));
    for (int k = 2; k <= kmax; ++k) {
      if (worst_sig_k[s][k] < 0.0) std::printf("  %-10s", "-");
      else std::printf("  %-10.3e", worst_sig_k[s][k]);
    }
    std::printf("\n");
  }

  std::printf("\nWorst |err log Z| by rate (k pooled):\n");
  for (int r = 0; r < 4; ++r) std::printf("  rate %-6s: %.3e\n", grid_rate_name(r), worst_rate[r]);

  std::printf("\nEP largest sweeps: %d; non-converged cells: %zu\n", max_sweeps, non_conv.size());
  for (int idx : non_conv)
    std::printf("  non-converged: k=%d %s\n", cells[idx].k, grid_cell_desc(cells[idx]).c_str());
  std::printf("\n");
  std::fflush(stdout);
  return 0;
}

// ---------- Mode 2: chain ----------

detail_chain_oracle::chain_spec make_chain_cell(const std::string& kind, int k, const std::string& rate,
                                                const std::string& dist) {
  detail_chain_oracle::chain_spec c;
  const bool diff = (kind == "diff");
  c.kind = diff ? 0 : 1;
  c.phi = (kind == "gmc0.5") ? 0.5 : (kind == "gmc0.9") ? 0.9 : 0.0;
  const double sd = diff ? std::sqrt(2.0) : 1.0;
  const double rv[3] = {0.3, 1.0, 3.0};
  const double rate_val = (rate == "mixed") ? 0.0 : std::atof(rate.c_str());
  c.lam.resize(k);
  std::vector<double> ms(k);
  for (int i = 0; i < k; ++i) {
    c.lam[i] = (rate == "mixed" ? rv[i % 3] : rate_val) / sd;
    const double sgn = (i % 2 ? -1.0 : 1.0);
    if (dist == "0") ms[i] = 0.0;
    else if (dist == "2") ms[i] = 2.0 * sd * sgn;
    else ms[i] = (i % 2 == 0) ? 0.0 : ((i % 4 == 1 ? 2.0 : -2.0) * sd);
  }
  const int n = diff ? k + 1 : k;
  c.a.resize(n);
  c.d.resize(n);
  if (diff) {
    std::fill(c.d.begin(), c.d.end(), 1.0);
    c.a[0] = 0.0;
    for (int i = 0; i < k; ++i) c.a[i + 1] = c.a[i] + ms[i];
  } else {
    std::fill(c.d.begin(), c.d.end(), 1.0 - c.phi * c.phi);
    c.d[0] = 1.0;
    c.a = std::move(ms);
  }
  return c;
}

struct ChainCell {
  std::string kind;
  int k;
  std::string rate, dist;
};

struct ChainResult {
  double err_logZ = 0.0, err_per_idx = 0.0, err_mean = 0.0, err_cov = 0.0;
  double acc_logL = 0.0, acc_mean = 0.0, acc_cov = 0.0;
  bool below = false;
  bool converged = false;
  int sweeps = 0;
};

int run_chain() {
  std::printf("=== chain ===\n");
  // Part 1: oracle check against gaussian_laplace_cumulants(k, 2, ...) on the host.
  double worst_diff[3] = {0.0, 0.0, 0.0};
  double worst_acc[3] = {0.0, 0.0, 0.0};
  for (const char* kind : {"diff", "gmc0.5", "gmc0.9"})
    for (int k : {2, 3, 4})
      for (const char* rate : {"0.3", "1", "3"})
        for (const char* dist : {"0", "2"}) {
          const auto spec = make_chain_cell(kind, k, rate, dist);
          std::vector<double> ms, S_packed;
          spec.s_law(ms, S_packed);
          std::vector<double> kap(1 + k + k * (k + 1) / 2);
          std::vector<double> ws(lm::gaussian_laplace_scratch(k, 2));
          const double ex_logL = lm::gaussian_laplace_cumulants(k, 2, ms.data(), S_packed.data(), spec.lam.data(),
                                                                kap.data(), ws.data());
          const auto O = detail_chain_oracle::chain_oracle(spec);
          const double el = std::fabs(O.logL - ex_logL);
          double em = 0.0, ec = 0.0;
          for (int i = 0; i < k; ++i) {
            const double d = std::fabs(O.mean[i] - kap[1 + i]);
            if (!(d <= em)) em = d;
          }
          for (int i = 0, q = 1 + k; i < k; ++i)
            for (int l = i; l < k; ++l, ++q) {
              const double d = std::fabs(O.cov[static_cast<std::size_t>(i) * k + l] - kap[q]);
              if (!(d <= ec)) ec = d;
            }
          if (!(el <= worst_diff[0])) worst_diff[0] = el;
          if (!(em <= worst_diff[1])) worst_diff[1] = em;
          if (!(ec <= worst_diff[2])) worst_diff[2] = ec;
          if (!(O.acc_logL <= worst_acc[0])) worst_acc[0] = O.acc_logL;
          if (!(O.acc_mean <= worst_acc[1])) worst_acc[1] = O.acc_mean;
          if (!(O.acc_cov <= worst_acc[2])) worst_acc[2] = O.acc_cov;
        }
  std::printf("Oracle check vs gaussian_laplace_cumulants (k = 2..4, 54 cells):\n");
  std::printf("  worst diff:       logZ %.3e  mean %.3e  cov %.3e\n", worst_diff[0], worst_diff[1], worst_diff[2]);
  std::printf("  worst stated acc: logZ %.3e  mean %.3e  cov %.3e\n\n", worst_acc[0], worst_acc[1], worst_acc[2]);
  std::fflush(stdout);

  // Part 2: 144-cell chain grid, EP on the host against the chain oracle.
  std::vector<ChainCell> cells;
  for (int k : {6, 20, 50, 100})
    for (const char* kind : {"diff", "gmc0.5", "gmc0.9"})
      for (const char* r : {"0.3", "1", "3", "mixed"})
        for (const char* d : {"0", "2", "mixed"}) cells.push_back({kind, k, r, d});
  // Run the largest k first for load balance across host threads.
  std::stable_sort(cells.begin(), cells.end(), [](const ChainCell& a, const ChainCell& b) { return a.k > b.k; });
  const int n = static_cast<int>(cells.size());
  std::vector<ChainResult> res(n);

  const auto t0 = std::chrono::steady_clock::now();
  Kokkos::parallel_for(
      "ep_chain_grid",
      Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Schedule<Kokkos::Dynamic>>(0, n),
      [&](int c) {
        const auto& cell = cells[c];
        const int k = cell.k;
        const auto spec = make_chain_cell(cell.kind, k, cell.rate, cell.dist);
        std::vector<double> ms, S_packed;
        spec.s_law(ms, S_packed);
        const auto O = detail_chain_oracle::chain_oracle(spec);
        std::vector<double> kap(1 + k + k * (k + 1) / 2);
        std::vector<double> ws(lm::gaussian_laplace_ep_scratch(k));
        lm::gaussian_laplace_ep_status st;
        const double ep_logZ = lm::gaussian_laplace_ep_cumulants(k, ms.data(), S_packed.data(), spec.lam.data(),
                                                                 kap.data(), ws.data(), &st);
        std::vector<double> sd(k);
        for (int i = 0; i < k; ++i) sd[i] = std::sqrt(O.cov[static_cast<std::size_t>(i) * k + i]);
        double em = 0.0, ec = 0.0;
        for (int i = 0; i < k; ++i) {
          const double d = std::fabs(kap[1 + i] - O.mean[i]) / sd[i];
          if (!(d <= em)) em = d;
        }
        for (int i = 0, q = 1 + k; i < k; ++i)
          for (int l = i; l < k; ++l, ++q) {
            const double d = std::fabs(kap[q] - O.cov[static_cast<std::size_t>(i) * k + l]) / (sd[i] * sd[l]);
            if (!(d <= ec)) ec = d;
          }
        ChainResult r;
        r.err_logZ = std::fabs(ep_logZ - O.logL);
        r.err_per_idx = r.err_logZ / k;
        r.err_mean = em;
        r.err_cov = ec;
        r.acc_logL = O.acc_logL;
        r.acc_mean = O.acc_mean;
        r.acc_cov = O.acc_cov;
        r.below = (ep_logZ < O.logL);
        r.converged = st.converged;
        r.sweeps = st.sweeps;
        res[c] = r;
      });
  Kokkos::DefaultHostExecutionSpace().fence();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  std::printf("Chain grid (%d cells, %.2f s on %s):\n", n, secs, Kokkos::DefaultHostExecutionSpace::name());
  std::printf("kind    k    logZ_w     logZ_m     perIdx_w   perIdx_m   mean_w     mean_m     cov_w      cov_m"
              "      below  sw  acc_logL  acc_mean  acc_cov   worst_cell\n");
  for (const char* kind : {"diff", "gmc0.5", "gmc0.9"}) {
    for (int k : {6, 20, 50, 100}) {
      std::vector<double> vl, vp, vm, vc;
      double wl = -1.0, wp = -1.0, wm = -1.0, wc = -1.0;
      double al = 0.0, am = 0.0, ac = 0.0;
      int below = 0, max_sw = 0, non_conv = 0, worst_idx = -1;
      for (int i = 0; i < n; ++i) {
        if (cells[i].kind != kind || cells[i].k != k) continue;
        const auto& r = res[i];
        vl.push_back(r.err_logZ);
        vp.push_back(r.err_per_idx);
        vm.push_back(r.err_mean);
        vc.push_back(r.err_cov);
        if (!(r.err_logZ <= wl)) wl = r.err_logZ, worst_idx = i;
        if (!(r.err_per_idx <= wp)) wp = r.err_per_idx;
        if (!(r.err_mean <= wm)) wm = r.err_mean;
        if (!(r.err_cov <= wc)) wc = r.err_cov;
        if (r.below) ++below;
        if (r.sweeps > max_sw) max_sw = r.sweeps;
        if (!r.converged) ++non_conv;
        if (!(r.acc_logL <= al)) al = r.acc_logL;
        if (!(r.acc_mean <= am)) am = r.acc_mean;
        if (!(r.acc_cov <= ac)) ac = r.acc_cov;
      }
      char wbuf[64] = "-";
      if (worst_idx >= 0)
        std::snprintf(wbuf, sizeof wbuf, "rate=%s dist=%s", cells[worst_idx].rate.c_str(),
                      cells[worst_idx].dist.c_str());
      std::printf("%-6s  %3d  %9.2e  %9.2e  %9.2e  %9.2e  %9.2e  %9.2e  %9.2e  %9.2e  %2d/%-2zu  %2d  %8.1e  %8.1e"
                  "  %8.1e  %s%s\n",
                  kind, k, wl, median_val(vl), wp, median_val(vp), wm, median_val(vm), wc, median_val(vc), below,
                  vl.size(), max_sw, al, am, ac, wbuf, non_conv > 0 ? " (NON-CONV)" : "");
    }
  }
  std::printf("\n");
  std::fflush(stdout);
  return 0;
}

// ---------- Helpers for cost and floor ----------

void build_chain_problem(bool diff, int k, double ls, std::vector<double>& m, std::vector<double>& lam,
                         std::vector<double>& S_packed, std::vector<double>* S_full = nullptr) {
  const double sd = diff ? std::sqrt(2.0) : 1.0;
  m.resize(k);
  lam.resize(k);
  for (int j = 0; j < k; ++j) {
    m[j] = (j % 2 == 0) ? 0.0 : ((j % 4 == 1 ? 2.0 : -2.0) * sd);
    lam[j] = ls / sd;
  }
  S_packed.assign(k * (k + 1) / 2, 0.0);
  if (S_full) S_full->assign(static_cast<std::size_t>(k) * k, 0.0);
  for (int i = 0; i < k; ++i)
    for (int j = 0; j <= i; ++j) {
      double v = 0.0;
      if (diff) {
        if (i == j) v = 2.0;
        else if (i - j == 1) v = -1.0;
      } else {
        v = std::pow(0.9, i - j);
      }
      S_packed[i * (i + 1) / 2 + j] = v;
      if (S_full) {
        (*S_full)[static_cast<std::size_t>(i) * k + j] = v;
        (*S_full)[static_cast<std::size_t>(j) * k + i] = v;
      }
    }
}

// ---------- Mode 3: cost ----------

struct SingleEpKernel {
  Kokkos::View<const double*> m, S, lam;
  Kokkos::View<double*> kap, ws, out;
  int k;

  KOKKOS_INLINE_FUNCTION void operator()(int) const {
    lm::gaussian_laplace_ep_status st;
    out(0) = lm::gaussian_laplace_ep_cumulants(k, m.data(), S.data(), lam.data(), kap.data(), ws.data(), &st);
    out(1) = static_cast<double>(st.sweeps);
    out(2) = st.converged ? 1.0 : 0.0;
  }
};

int run_cost(int reps) {
  if (reps < 1) reps = 1;
  std::printf("=== cost (reps = %d, reps = 1 for k >= 500) ===\n", reps);
  std::printf("Host thread (direct calls):\n");
  std::printf("Sigma  k     lam_sd  seconds     sweeps  converged\n");
  for (bool diff : {false, true}) {
    const char* name = diff ? "diff" : "gmc";
    for (int k : {2, 4, 6, 20, 50, 100, 200, 500, 1000}) {
      const int r = (k >= 500) ? 1 : reps;
      std::vector<double> m, lam, S_packed;
      std::vector<double> kap(1 + k + k * (k + 1) / 2);
      std::vector<double> ws(lm::gaussian_laplace_ep_scratch(k));
      for (double ls : {1.0, 3.0, 9.0}) {
        build_chain_problem(diff, k, ls, m, lam, S_packed);
        std::vector<double> times(r);
        lm::gaussian_laplace_ep_status st;
        for (int rep = 0; rep < r; ++rep) {
          const auto t0 = std::chrono::steady_clock::now();
          const double lz = lm::gaussian_laplace_ep_cumulants(k, m.data(), S_packed.data(), lam.data(), kap.data(),
                                                              ws.data(), &st);
          const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          (void)lz;
          times[rep] = dt;
        }
        std::printf("%-5s  %4d  %6.0f  %10.4e  %6d  %s\n", name, k, ls, median_val(times), st.sweeps,
                    st.converged ? "yes" : "no");
        std::fflush(stdout);
      }
    }
  }

  std::printf("\nDefault execution space (%s, RangePolicy(0, 1), k <= 100):\n",
              Kokkos::DefaultExecutionSpace::name());
  std::printf("Sigma  k     lam_sd  seconds\n");
  bool warmed = false;
  for (bool diff : {false, true}) {
    const char* name = diff ? "diff" : "gmc";
    for (int k : {2, 4, 6, 20, 50, 100}) {
      std::vector<double> m, lam, S_packed;
      Kokkos::View<double*> m_d("cost_m", k), lam_d("cost_lam", k), S_d("cost_S", k * (k + 1) / 2);
      Kokkos::View<double*> kap_d("cost_kap", 1 + k + k * (k + 1) / 2);
      Kokkos::View<double*> ws_d("cost_ws", lm::gaussian_laplace_ep_scratch(k));
      Kokkos::View<double*> out_d("cost_out", 3);
      auto m_h = Kokkos::create_mirror_view(m_d);
      auto lam_h = Kokkos::create_mirror_view(lam_d);
      auto S_h = Kokkos::create_mirror_view(S_d);
      for (double ls : {1.0, 3.0, 9.0}) {
        build_chain_problem(diff, k, ls, m, lam, S_packed);
        for (int j = 0; j < k; ++j) m_h(j) = m[j], lam_h(j) = lam[j];
        for (std::size_t q = 0; q < S_packed.size(); ++q) S_h(q) = S_packed[q];
        Kokkos::deep_copy(m_d, m_h);
        Kokkos::deep_copy(lam_d, lam_h);
        Kokkos::deep_copy(S_d, S_h);
        const SingleEpKernel kern{m_d, S_d, lam_d, kap_d, ws_d, out_d, k};
        if (!warmed) {
          Kokkos::parallel_for("ep_cost_warm", Kokkos::RangePolicy<>(0, 1), kern);
          Kokkos::fence();
          warmed = true;
        }
        std::vector<double> times(reps);
        for (int rep = 0; rep < reps; ++rep) {
          Kokkos::fence();
          const auto t0 = std::chrono::steady_clock::now();
          Kokkos::parallel_for("ep_cost_dev", Kokkos::RangePolicy<>(0, 1), kern);
          Kokkos::fence();
          times[rep] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        std::printf("%-5s  %4d  %6.0f  %10.4e\n", name, k, ls, median_val(times));
        std::fflush(stdout);
      }
    }
  }
  std::printf("\n");
  return 0;
}

// ---------- Mode 4: floor ----------

struct FloorKernel {
  Kokkos::View<const int*> ks;
  Rows ms, lams, Ss, ws, traces;

  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = ks(i);
    double* w = &ws(i, 0);
    double* V = w;
    double* mu = V + k * k;
    double* tau = mu + k;
    double* nu = tau + k;
    double* col = nu + k;
    double* tr = &traces(i, 0);
    for (int s = 0; s < 120; ++s) tr[s] = lm::detail_mvnormal::nan();
    dge::level(k, &ms(i, 0), &Ss(i, 0), &lams(i, 0), 1.0, -1.0, 120, 1 << 30, V, mu, tau, nu, col, tr);
  }
};

struct FloorStats {
  int first_1e12 = 0;  // 1-based sweep, 0 if never <= 1e-12
  double min_tail = 0.0;
  double max_tail = 0.0;
};

FloorStats summarize_trace(const double* tr) {
  FloorStats fs;
  for (int s = 0; s < 120; ++s) {
    if (tr[s] <= 1e-12) {
      fs.first_1e12 = s + 1;
      break;
    }
  }
  double lo = tr[60], hi = tr[60];
  for (int s = 61; s < 120; ++s) {
    const double v = tr[s];
    if (std::isnan(v) || std::isnan(lo)) lo = lm::detail_mvnormal::nan();
    else if (v < lo) lo = v;
    if (std::isnan(v) || std::isnan(hi)) hi = lm::detail_mvnormal::nan();
    else if (v > hi) hi = v;
  }
  fs.min_tail = lo;
  fs.max_tail = hi;
  return fs;
}

int run_floor() {
  struct FloorCell {
    bool diff;
    int k;
    double ls;
  };
  std::vector<FloorCell> cells;
  for (bool diff : {false, true})
    for (int k : {20, 50, 100, 200})
      for (double ls : {1.0, 3.0, 9.0, 12.0}) cells.push_back({diff, k, ls});
  const int nc = static_cast<int>(cells.size());
  const int kmax = 200;

  Kokkos::View<int*> ks("floor_ks", nc);
  Rows ms("floor_m", nc, kmax), lams("floor_lam", nc, kmax), Ss("floor_S", nc, kmax * kmax),
      ws("floor_ws", nc, kmax * kmax + 4 * kmax), traces("floor_tr", nc, 120);
  auto ks_h = Kokkos::create_mirror_view(ks);
  auto ms_h = Kokkos::create_mirror_view(ms);
  auto lams_h = Kokkos::create_mirror_view(lams);
  auto Ss_h = Kokkos::create_mirror_view(Ss);

  std::vector<FloorStats> host_stats(nc);
  for (int idx = 0; idx < nc; ++idx) {
    const auto& c = cells[idx];
    const int k = c.k;
    std::vector<double> m, lam, S_packed, S_full;
    build_chain_problem(c.diff, k, c.ls, m, lam, S_packed, &S_full);
    ks_h(idx) = k;
    for (int j = 0; j < k; ++j) ms_h(idx, j) = m[j], lams_h(idx, j) = lam[j];
    for (int q = 0; q < k * k; ++q) Ss_h(idx, q) = S_full[q];

    std::vector<double> V(k * k), mu(k), tau(k), nu(k), col(k);
    std::vector<double> tr(120, lm::detail_mvnormal::nan());
    dge::level(k, m.data(), S_full.data(), lam.data(), 1.0, -1.0, 120, 1 << 30, V.data(), mu.data(), tau.data(),
               nu.data(), col.data(), tr.data());
    host_stats[idx] = summarize_trace(tr.data());
  }

  Kokkos::deep_copy(ks, ks_h);
  Kokkos::deep_copy(ms, ms_h);
  Kokkos::deep_copy(lams, lams_h);
  Kokkos::deep_copy(Ss, Ss_h);
  Kokkos::parallel_for("ep_floor", Team(nc, 1), FloorKernel{ks, ms, lams, Ss, ws, traces});
  Kokkos::fence();
  auto traces_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), traces);

  std::printf("=== floor (undamped level, 120 sweeps, host vs %s) ===\n", Kokkos::DefaultExecutionSpace::name());
  std::printf("Sigma  k    lam_sd  | host: sw<=1e-12  min(61..120)  max(61..120)"
              " | dev: sw<=1e-12  min(61..120)  max(61..120)\n");
  double host_max_all = 0.0, dev_max_all = 0.0;
  for (int idx = 0; idx < nc; ++idx) {
    const auto& c = cells[idx];
    const auto& hs = host_stats[idx];
    const FloorStats ds = summarize_trace(&traces_h(idx, 0));
    if (std::isnan(hs.max_tail) || std::isnan(host_max_all)) host_max_all = lm::detail_mvnormal::nan();
    else if (hs.max_tail > host_max_all) host_max_all = hs.max_tail;
    if (std::isnan(ds.max_tail) || std::isnan(dev_max_all)) dev_max_all = lm::detail_mvnormal::nan();
    else if (ds.max_tail > dev_max_all) dev_max_all = ds.max_tail;
    char hb[16], db[16];
    if (hs.first_1e12 > 0) std::snprintf(hb, sizeof hb, "%3d", hs.first_1e12);
    else std::snprintf(hb, sizeof hb, "  -");
    if (ds.first_1e12 > 0) std::snprintf(db, sizeof db, "%3d", ds.first_1e12);
    else std::snprintf(db, sizeof db, "  -");
    std::printf("%-5s  %3d  %6.0f  |       %s       %12.3e  %12.3e |      %s       %12.3e  %12.3e\n",
                c.diff ? "diff" : "gmc", c.k, c.ls, hb, hs.min_tail, hs.max_tail, db, ds.min_tail, ds.max_tail);
  }
  std::printf("Largest max(61..120) over all %d cells: host %.3e, %s %.3e\n\n", nc, host_max_all,
              Kokkos::DefaultExecutionSpace::name(), dev_max_all);
  std::fflush(stdout);
  return 0;
}

// ---------- Mode 5: response ----------

struct ResponseProblem {
  std::vector<double> m;
  std::vector<double> S_packed;
  std::vector<double> lam;
};

ResponseProblem make_response_problem(int kind, double phi, int k, double ls, std::uint64_t seed) {
  ResponseProblem p;
  std::vector<double> S_full(static_cast<std::size_t>(k) * k, 0.0);
  p.S_packed.assign(static_cast<std::size_t>(k) * (k + 1) / 2, 0.0);
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < k; ++j) {
      double v = 0.0;
      if (kind == 0) {
        v = std::pow(phi, static_cast<double>(std::abs(i - j)));
      } else if (kind == 1) {
        v = (i == j) ? 1.0 : phi;
      } else {
        v = (i == j) ? 2.0 : (std::abs(i - j) == 1 ? -1.0 : 0.0);
      }
      S_full[static_cast<std::size_t>(i) * k + j] = v;
      if (j <= i) p.S_packed[static_cast<std::size_t>(i) * (i + 1) / 2 + j] = v;
    }
  }
  std::vector<double> L = S_full;
  double ld = 0.0;
  lm::detail_mvnormal::chol(k, L.data(), ld);
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> e(k);
  for (int i = 0; i < k; ++i) e[i] = nd(rng);
  p.m.assign(k, 0.0);
  for (int i = 0; i < k; ++i) {
    double s = 0.0;
    for (int j = 0; j <= i; ++j) s += L[static_cast<std::size_t>(i) * k + j] * e[j];
    p.m[i] = s;
  }
  const double lam_val = ls / std::sqrt(S_full[0]);
  p.lam.assign(k, lam_val);
  return p;
}

int run_response(int reps) {
  if (reps < 1) reps = 1;
  std::printf("=== response (reps = %d, host thread) ===\n", reps);
  std::printf("k     ep_s        scratch_s   tangent_s   adjoint_s   dual_err    sweeps\n");
  for (int k : {4, 20, 100, 200}) {
    const ResponseProblem p = make_response_problem(0, 0.5, k, 2.0, 99);
    std::mt19937_64 rng(1);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> c(k), G(static_cast<std::size_t>(k) * k), M(static_cast<std::size_t>(k) * k);
    std::vector<double> g_mu(k), g_V(static_cast<std::size_t>(k) * k);
    for (int i = 0; i < k; ++i) c[i] = nd(rng);
    for (int i = 0; i < k * k; ++i) G[i] = nd(rng);
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j)
        M[static_cast<std::size_t>(i) * k + j] =
            0.2 * 0.5 * (G[static_cast<std::size_t>(i) * k + j] + G[static_cast<std::size_t>(j) * k + i]);
    for (int i = 0; i < k; ++i) g_mu[i] = nd(rng);
    for (int i = 0; i < k * k; ++i) g_V[i] = nd(rng);

    std::vector<double> kap(1 + k + k * (k + 1) / 2);
    std::vector<double> w(lm::gaussian_laplace_ep_scratch(k));
    std::vector<double> r(lm::gaussian_laplace_ep_response_scratch_size(k));
    std::vector<double> dmu(k), dV(static_cast<std::size_t>(k) * k);
    std::vector<double> g_c(k), g_M(static_cast<std::size_t>(k) * k);

    double best_ep = 1e300, best_scr = 1e300, best_tan = 1e300, best_adj = 1e300;
    lm::gaussian_laplace_ep_status st;
    for (int rep = 0; rep < reps; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      const double lz = lm::gaussian_laplace_ep_cumulants(k, p.m.data(), p.S_packed.data(), p.lam.data(), kap.data(),
                                                          w.data(), &st);
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      (void)lz;
      if (dt < best_ep) best_ep = dt;
    }
    bool scr_ok = false;
    for (int rep = 0; rep < reps; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      scr_ok = lm::gaussian_laplace_ep_response_scratch(k, p.lam.data(), w.data(), r.data());
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (dt < best_scr) best_scr = dt;
    }
    if (!st.converged || !scr_ok) {
      std::printf("%4d  FAILED (converged=%d scratch=%d)\n", k, st.converged ? 1 : 0, scr_ok ? 1 : 0);
      continue;
    }
    for (int rep = 0; rep < reps; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      lm::gaussian_laplace_ep_tangent(k, w.data(), r.data(), c.data(), M.data(), dmu.data(), dV.data());
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (dt < best_tan) best_tan = dt;
    }
    for (int rep = 0; rep < reps; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      lm::gaussian_laplace_ep_adjoint(k, w.data(), r.data(), g_mu.data(), g_V.data(), g_c.data(), g_M.data());
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (dt < best_adj) best_adj = dt;
    }

    double lhs = 0.0, rhs = 0.0, norm_term = 0.0;
    for (int i = 0; i < k; ++i) {
      lhs += g_mu[i] * dmu[i];
      rhs += g_c[i] * c[i];
      norm_term += std::fabs(g_mu[i] * dmu[i]);
    }
    for (int i = 0; i < k * k; ++i) {
      lhs += g_V[i] * dV[i];
      rhs += g_M[i] * M[i];
      norm_term += std::fabs(g_V[i] * dV[i]);
    }
    const double dual_err = std::fabs(lhs - rhs) / std::fmax(1e-300, std::fmax(std::fabs(lhs), norm_term));
    std::printf("%4d  %10.4e  %10.4e  %10.4e  %10.4e  %10.3e  %6d\n", k, best_ep, best_scr, best_tan, best_adj,
                dual_err, st.sweeps);
    std::fflush(stdout);
  }
  std::printf("\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  if (argc > 1 && !std::strcmp(argv[1], "grid")) return run_grid(argc > 2 ? std::atoi(argv[2]) : 6);
  if (argc > 1 && !std::strcmp(argv[1], "chain")) return run_chain();
  if (argc > 1 && !std::strcmp(argv[1], "cost")) return run_cost(argc > 2 ? std::atoi(argv[2]) : 5);
  if (argc > 1 && !std::strcmp(argv[1], "floor")) return run_floor();
  if (argc > 1 && !std::strcmp(argv[1], "response")) return run_response(argc > 2 ? std::atoi(argv[2]) : 5);
  if (argc > 1 && !std::strcmp(argv[1], "all")) {
    run_grid(6);
    run_chain();
    run_cost(5);
    run_floor();
    return 0;
  }
  std::fprintf(stderr, "usage: math_gaussian_laplace_ep grid [kmax] | chain | cost [reps] | floor | response [reps] | all\n");
  return 1;
}
