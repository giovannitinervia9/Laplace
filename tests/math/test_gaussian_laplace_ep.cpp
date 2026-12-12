// Expectation Propagation for the Gaussian-lasso integral, gaussian_laplace_ep_cumulants
// (include/laplace/math/gaussian_laplace_ep.hpp), against the mpmath fixed-point references in
// gaussian_laplace_ep.csv (evaluated in a Kokkos kernel on the default execution space, one team
// of one thread per row), against the exact integral gaussian_laplace_cumulants at k = 1, against
// five-point central differences of log Z for the mean and covariance gradient identities, on
// invalid arguments, and for the stall exit of a damping level. The error of log Z is absolute;
// mean and covariance errors are read in units of the reference standard deviations. Bounds: the
// errors measured on the gcc/OpenMP and CUDA builds with a margin.

#include <doctest/doctest.h>

#include <laplace/math/gaussian_laplace.hpp>
#include <laplace/math/gaussian_laplace_ep.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

namespace lm = laplace::math;
namespace dm = laplace::math::detail_mvnormal;
namespace dep = laplace::math::detail_gaussian_laplace_ep;
using Rows = Kokkos::View<double**, Kokkos::LayoutRight>;
using HostRows = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>;
using Team = Kokkos::TeamPolicy<Kokkos::Schedule<Kokkos::Dynamic>>;

constexpr int KM = 20;
constexpr int S_MAX = KM * (KM + 1) / 2;
constexpr int off_m = 1;
constexpr int off_S = 1 + KM;
constexpr int off_lam = 1 + KM + S_MAX;
constexpr int n_x_cols = 1 + KM + S_MAX + KM;
constexpr int n_y_cols = 4 + 1 + KM + S_MAX;

constexpr int n_invalid = 7;

// Bounds: about 1.5 times the worse of gcc and CUDA (worst log Z 1.12e-11, mean 2.06e-10, cov 1.82e-12, all at
// k2_far; k = 1 against the exact integral 4.5e-14; gradient identities 2.65e-11).
constexpr double bound_log_z = 1.7e-11;
constexpr double bound_mean = 3.1e-10;
constexpr double bound_cov = 2.7e-12;
constexpr double bound_k1 = 7e-14;
constexpr double bound_grad = 4e-11;

struct EpRefRow {
  std::string name;
  int k = 0;
  std::vector<double> m;
  std::vector<double> S;    // packed lower by rows
  std::vector<double> lam;
  double hi = 0.0;
  double lo = 0.0;
  std::vector<double> mu;
  std::vector<double> V;    // packed upper by rows
  int sweeps = 0;
};

std::string trim_token(const std::string& s) {
  const std::size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return {};
  const std::size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

// Reference rows from gaussian_laplace_ep.csv: first line is a '#' comment.
std::vector<EpRefRow> read_ep_rows() {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/gaussian_laplace_ep.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);  // skip '#' header comment
  std::vector<EpRefRow> rows;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> tok;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) tok.push_back(cell);
    if (tok.empty()) continue;
    REQUIRE(tok.size() >= 2);
    EpRefRow r;
    r.name = trim_token(tok[0]);
    r.k = std::atoi(tok[1].c_str());
    REQUIRE(r.k >= 1);
    REQUIRE(r.k <= KM);
    const int ns = r.k * (r.k + 1) / 2;
    REQUIRE(tok.size() == std::size_t(5 + 3 * r.k + 2 * ns));
    std::size_t pos = 2;
    r.m.resize(r.k);
    for (int i = 0; i < r.k; ++i) r.m[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.S.resize(ns);
    for (int i = 0; i < ns; ++i) r.S[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.lam.resize(r.k);
    for (int i = 0; i < r.k; ++i) r.lam[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.hi = std::strtod(tok[pos++].c_str(), nullptr);
    r.lo = std::strtod(tok[pos++].c_str(), nullptr);
    r.mu.resize(r.k);
    for (int i = 0; i < r.k; ++i) r.mu[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.V.resize(ns);
    for (int i = 0; i < ns; ++i) r.V[i] = std::strtod(tok[pos++].c_str(), nullptr);
    r.sweeps = std::atoi(tok[pos++].c_str());
    rows.push_back(std::move(r));
  }
  REQUIRE(!rows.empty());
  return rows;
}

// Reference rows packed at fixed offsets: x(i, 0) = k, m at off_m, S at off_S, lam at off_lam.
// y(i, 0) log Z, y(i, 1) sweeps, y(i, 2) damping, y(i, 3) converged, y(i, 4..) kap.
struct GaussianLaplaceEpRows {
  Rows x, y, w;
  KOKKOS_INLINE_FUNCTION void operator()(const Team::member_type& t) const {
    const int i = t.league_rank();
    const int k = int(x(i, 0));
    lm::gaussian_laplace_ep_status st;
    y(i, 0) = lm::gaussian_laplace_ep_cumulants(k, &x(i, off_m), &x(i, off_S), &x(i, off_lam), &y(i, 4), &w(i, 0), &st);
    y(i, 1) = double(st.sweeps);
    y(i, 2) = st.damping;
    y(i, 3) = st.converged ? 1.0 : 0.0;
  }
};

// k = 1: x(i, 0..2) = (m, S, lam). y(i, 0..3) = EP (log Z, kap[0..2]), y(i, 4..7) = exact (log I, kap[0..2]).
struct GaussianLaplaceEpK1 {
  Rows x, y, w;
  KOKKOS_INLINE_FUNCTION void operator()(const int i) const {
    const double m[1] = {x(i, 0)};
    const double S[1] = {x(i, 1)};
    const double lam[1] = {x(i, 2)};
    y(i, 0) = lm::gaussian_laplace_ep_cumulants(1, m, S, lam, &y(i, 1), &w(i, 0));
    y(i, 4) = lm::gaussian_laplace_cumulants(1, 2, m, S, lam, &y(i, 5), &w(i, 0));
  }
};

// Five-point central-difference stencil around one base case (k <= 6).
// base(0, 0..k-1) = m, base(0, k..k+ns-1) = S (packed lower), base(0, k+ns..2k+ns-1) = lam.
// Thread 0 evaluates the base point; thread 1 + 4 * p + s perturbs parameter p by (-2, -1, +1, +2) * h.
// y(idx, 0) = log Z, y(idx, 1..) = kap.
struct GaussianLaplaceEpStencil {
  Rows base, y, w;
  int k;
  double h;
  KOKKOS_INLINE_FUNCTION void operator()(const int idx) const {
    const int ns = k * (k + 1) / 2;
    double m[6], S[21], lam[6];
    for (int i = 0; i < k; ++i) m[i] = base(0, i);
    for (int q = 0; q < ns; ++q) S[q] = base(0, k + q);
    for (int i = 0; i < k; ++i) lam[i] = base(0, k + ns + i);
    if (idx > 0) {
      const int p = (idx - 1) / 4;
      const int s = (idx - 1) % 4;
      const double step = (s == 0 ? -2.0 : s == 1 ? -1.0 : s == 2 ? 1.0 : 2.0) * h;
      if (p < k) m[p] += step;
      else S[p - k] += step;
    }
    y(idx, 0) = lm::gaussian_laplace_ep_cumulants(k, m, S, lam, &y(idx, 1), &w(idx, 0));
  }
};

// Invalid arguments: y(c, 0) return, y(c, 1) sweeps, y(c, 2) damping, y(c, 3) converged, y(c, 4..13) kap (preset to 7).
struct GaussianLaplaceEpInvalid {
  Rows y, w;
  KOKKOS_INLINE_FUNCTION void operator()(const int c) const {
    double m[3] = {0.1, -0.2, 0.3};
    double S[6] = {};
    double lam[3] = {1.0, 2.0, 0.5};
    for (int p = 0; p < 3; ++p)
      for (int q = 0; q <= p; ++q) S[p * (p + 1) / 2 + q] = (p == q ? 1.0 : 0.3);
    int k = 3;
    if (c == 0) k = 0;
    if (c == 1) m[1] = dm::nan();
    if (c == 2) m[1] = dm::inf();
    if (c == 3) lam[2] = -1.0;
    if (c == 4) lam[2] = dm::inf();
    if (c == 5) {
      for (int p = 0; p < 3; ++p)
        for (int q = 0; q < p; ++q) S[p * (p + 1) / 2 + q] = 1.5;
    }
    if (c == 6) S[0] = dm::nan();
    lm::gaussian_laplace_ep_status st;
    y(c, 0) = lm::gaussian_laplace_ep_cumulants(k, m, S, lam, &y(c, 4), &w(c, 0), &st);
    y(c, 1) = double(st.sweeps);
    y(c, 2) = st.damping;
    y(c, 3) = st.converged ? 1.0 : 0.0;
  }
};

// Stall exit of detail_gaussian_laplace_ep::level on case (b) of the gradient test with tol = -1.
// y(0, 0) = return value, y(0, 1..ep_max_sweeps) = trace (preset to -1).
struct GaussianLaplaceEpStall {
  Rows y, w;
  KOKKOS_INLINE_FUNCTION void operator()(const int) const {
    constexpr int k = 4;
    const double m[k] = {2.0, -2.0, 2.0, -2.0};
    const double lam[k] = {3.0, 3.0, 3.0, 3.0};
    double S[k * k] = {};
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j)
        S[i * k + j] = (i == j ? 1.0 : (i - j == 1 || j - i == 1 ? -0.5 : 0.0));
    double* V = &w(0, 0);
    double* mu = V + k * k;
    double* tau = mu + k;
    double* nu = tau + k;
    double* col = nu + k;
    const int ret = dep::level(k, m, S, lam, 1.0, -1.0, dep::ep_max_sweeps, dep::ep_stall_sweeps,
                               V, mu, tau, nu, col, &y(0, 1));
    y(0, 0) = double(ret);
  }
};

}  // namespace

// Kernel launchers have external linkage for nvcc.
HostRows gaussian_laplace_ep_rows_run(const HostRows& hx) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, n_x_cols);
  Kokkos::deep_copy(x, hx);
  Rows y("y", n, n_y_cols);
  Rows w("w", n, lm::gaussian_laplace_ep_scratch(KM));
  Kokkos::parallel_for("gaussian_laplace_ep_rows", Team(int(n), 1), GaussianLaplaceEpRows{x, y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

HostRows gaussian_laplace_ep_k1_run(const HostRows& hx) {
  const std::size_t n = hx.extent(0);
  Rows x("x", n, 3);
  Kokkos::deep_copy(x, hx);
  Rows y("y", n, 8);
  const int ws = std::max(lm::gaussian_laplace_ep_scratch(1), lm::gaussian_laplace_scratch(1, 2));
  Rows w("w", n, ws);
  Kokkos::parallel_for("gaussian_laplace_ep_k1", Kokkos::RangePolicy<>(0, int(n)), GaussianLaplaceEpK1{x, y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

HostRows gaussian_laplace_ep_stencil_run(const HostRows& hbase, int k, double h) {
  const int ns = k * (k + 1) / 2;
  const int n_eval = 1 + 4 * (k + ns);
  Rows base("base", 1, hbase.extent(1));
  Kokkos::deep_copy(base, hbase);
  Rows y("y", n_eval, 1 + 1 + k + ns);
  Rows w("w", n_eval, lm::gaussian_laplace_ep_scratch(k));
  Kokkos::parallel_for("gaussian_laplace_ep_stencil", Kokkos::RangePolicy<>(0, n_eval),
                       GaussianLaplaceEpStencil{base, y, w, k, h});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

HostRows gaussian_laplace_ep_invalid_run() {
  Rows y("y", n_invalid, 4 + 1 + 3 + 6);
  Rows w("w", n_invalid, lm::gaussian_laplace_ep_scratch(3));
  Kokkos::deep_copy(y, 7.0);
  Kokkos::parallel_for("gaussian_laplace_ep_invalid", Kokkos::RangePolicy<>(0, n_invalid),
                       GaussianLaplaceEpInvalid{y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

HostRows gaussian_laplace_ep_stall_run() {
  Rows y("y", 1, 1 + dep::ep_max_sweeps);
  Rows w("w", 1, 4 * 4 + 4 * 4);
  Kokkos::deep_copy(y, -1.0);
  Kokkos::parallel_for("gaussian_laplace_ep_stall", Kokkos::RangePolicy<>(0, 1), GaussianLaplaceEpStall{y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

namespace {

struct WorstTracker {
  double log_z = 0.0;
  double mean = 0.0;
  double cov = 0.0;
  std::string name_log_z;
  std::string name_mean;
  std::string name_cov;
  int count = 0;

  void update(double ez, double em, double ec, const std::string& name) {
    ++count;
    if (!std::isfinite(ez) || ez > log_z || name_log_z.empty()) {
      log_z = ez;
      name_log_z = name;
    }
    if (!std::isfinite(em) || em > mean || name_mean.empty()) {
      mean = em;
      name_mean = name;
    }
    if (!std::isfinite(ec) || ec > cov || name_cov.empty()) {
      cov = ec;
      name_cov = name;
    }
  }
};

double check_gradient_case(const char* label, int k, const std::vector<double>& m, const std::vector<double>& S,
                           const std::vector<double>& lam) {
  constexpr double h = 1e-3;
  const int ns = k * (k + 1) / 2;
  HostRows hbase("hbase", 1, 2 * k + ns);
  for (int i = 0; i < k; ++i) hbase(0, i) = m[i];
  for (int q = 0; q < ns; ++q) hbase(0, k + q) = S[q];
  for (int i = 0; i < k; ++i) hbase(0, k + ns + i) = lam[i];

  const auto y = gaussian_laplace_ep_stencil_run(hbase, k, h);
  REQUIRE(std::isfinite(y(0, 0)));

  // Full Sigma, its Cholesky factor, and its inverse Q = Sigma^-1.
  std::vector<double> Sf(k * k), L(k * k), Q(k * k);
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) Sf[i * k + j] = S[dm::pk(i, j)];
  L = Sf;
  double log_det = 0.0;
  REQUIRE(dm::chol(k, L.data(), log_det));
  dm::chol_inverse(k, L.data(), Q.data());

  // Base mu and full V from kap at y(0, 1..).
  std::vector<double> d(k), V(k * k);
  for (int i = 0; i < k; ++i) d[i] = y(0, 2 + i) - m[i];
  for (int i = 0, q = 0; i < k; ++i)
    for (int j = i; j < k; ++j, ++q) V[i * k + j] = V[j * k + i] = y(0, 2 + k + q);

  // g_m = Q (mu - m)
  std::vector<double> gm(k, 0.0);
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) gm[i] += Q[i * k + j] * d[j];

  // G = (1/2) Q [(mu - m)(mu - m)' + V - Sigma] Q
  std::vector<double> M(k * k), QM(k * k, 0.0), G(k * k, 0.0);
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) M[i * k + j] = d[i] * d[j] + V[i * k + j] - Sf[i * k + j];
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j)
      for (int p = 0; p < k; ++p) QM[i * k + j] += Q[i * k + p] * M[p * k + j];
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) {
      double s = 0.0;
      for (int p = 0; p < k; ++p) s += QM[i * k + p] * Q[p * k + j];
      G[i * k + j] = 0.5 * s;
    }

  double worst = 0.0;
  int bad = 0;
  auto eval_diff = [&](int p) {
    const int base_idx = 1 + 4 * p;
    const double fm2 = y(base_idx + 0, 0);
    const double fm1 = y(base_idx + 1, 0);
    const double fp1 = y(base_idx + 2, 0);
    const double fp2 = y(base_idx + 3, 0);
    return (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
  };

  for (int i = 0; i < k; ++i) {
    const double diff = eval_diff(i);
    const double id = gm[i];
    const double err = std::fabs(diff - id) / std::fmax(1.0, std::fabs(id));
    if (!std::isfinite(err)) ++bad;
    else worst = std::fmax(worst, err);
  }
  for (int i = 0, q = 0; i < k; ++i)
    for (int j = 0; j <= i; ++j, ++q) {
      const double diff = eval_diff(k + q);
      const double id = (i == j) ? G[i * k + i] : 2.0 * G[i * k + j];
      const double err = std::fabs(diff - id) / std::fmax(1.0, std::fabs(id));
      if (!std::isfinite(err)) ++bad;
      else worst = std::fmax(worst, err);
    }

  CHECK(bad == 0);
  MESSAGE("gradient case ", std::string(label), " (k = ", k, "): worst relative error ", worst);
  return worst;
}

}  // namespace

TEST_CASE("gaussian_laplace_ep_cumulants: log Z, mean and covariance against the mpmath fixed point") {
  const auto rows = read_ep_rows();
  HostRows hx("hx", rows.size(), n_x_cols);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    hx(i, 0) = double(r.k);
    for (int p = 0; p < r.k; ++p) hx(i, off_m + p) = r.m[p];
    for (std::size_t q = 0; q < r.S.size(); ++q) hx(i, off_S + q) = r.S[q];
    for (int p = 0; p < r.k; ++p) hx(i, off_lam + p) = r.lam[p];
  }

  const auto y = gaussian_laplace_ep_rows_run(hx);

  WorstTracker small_k, large_k;
  int bad = 0;
  int max_sweeps = 0;
  std::string max_sweeps_name;

  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    const int k = r.k;
    INFO("row ", r.name, " (k = ", k, ")");
    CHECK(y(i, 3) == 1.0);
    CHECK(y(i, 2) == 1.0);
    const int sweeps = int(y(i, 1));
    CHECK(sweeps >= 1);
    CHECK(sweeps <= 100);
    if (sweeps > max_sweeps) {
      max_sweeps = sweeps;
      max_sweeps_name = r.name;
    }
    CHECK(y(i, 4) == 0.0);

    std::vector<double> sd(k);
    for (int p = 0, q = 0; p < k; ++p) {
      sd[p] = std::sqrt(r.V[q]);
      q += k - p;
    }

    const double err_z = std::fabs((y(i, 0) - r.hi) - r.lo);
    double err_m = 0.0;
    for (int p = 0; p < k; ++p) {
      const double d = std::fabs(y(i, 5 + p) - r.mu[p]) / sd[p];
      err_m = (d == d) ? std::fmax(err_m, d) : d;
    }
    double err_v = 0.0;
    for (int p = 0, q = 0; p < k; ++p)
      for (int l = p; l < k; ++l, ++q) {
        const double d = std::fabs(y(i, 5 + k + q) - r.V[q]) / (sd[p] * sd[l]);
        err_v = (d == d) ? std::fmax(err_v, d) : d;
      }

    if (!std::isfinite(err_z) || !std::isfinite(err_m) || !std::isfinite(err_v)) ++bad;
    if (k <= 4) small_k.update(err_z, err_m, err_v, r.name);
    else if (k >= 6) large_k.update(err_z, err_m, err_v, r.name);
  }

  CHECK(bad == 0);
  MESSAGE("largest sweeps: ", max_sweeps, " (", max_sweeps_name, ")");
  MESSAGE("k <= 4 (", small_k.count, " rows): worst log Z ", small_k.log_z, " (", small_k.name_log_z, "), mean ",
          small_k.mean, " (", small_k.name_mean, "), cov ", small_k.cov, " (", small_k.name_cov, ")");
  MESSAGE("k >= 6 (", large_k.count, " rows): worst log Z ", large_k.log_z, " (", large_k.name_log_z, "), mean ",
          large_k.mean, " (", large_k.name_mean, "), cov ", large_k.cov, " (", large_k.name_cov, ")");

  CHECK(small_k.log_z <= bound_log_z);
  CHECK(small_k.mean <= bound_mean);
  CHECK(small_k.cov <= bound_cov);
  CHECK(large_k.log_z <= bound_log_z);
  CHECK(large_k.mean <= bound_mean);
  CHECK(large_k.cov <= bound_cov);
}

TEST_CASE("gaussian_laplace_ep_cumulants: k = 1 equals the exact integral") {
  const auto all_rows = read_ep_rows();
  std::vector<EpRefRow> rows;
  for (const auto& r : all_rows)
    if (r.k == 1) rows.push_back(r);
  REQUIRE(!rows.empty());

  HostRows hx("hx", rows.size(), 3);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    hx(i, 0) = rows[i].m[0];
    hx(i, 1) = rows[i].S[0];
    hx(i, 2) = rows[i].lam[0];
  }

  const auto y = gaussian_laplace_ep_k1_run(hx);

  WorstTracker worst;
  int bad = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const double var = y(i, 7);
    const double sd = std::sqrt(var);
    const double err_z = std::fabs(y(i, 0) - y(i, 4));
    const double err_m = std::fabs(y(i, 2) - y(i, 6)) / sd;
    const double err_v = std::fabs(y(i, 3) - y(i, 7)) / var;
    if (!std::isfinite(err_z) || !std::isfinite(err_m) || !std::isfinite(err_v)) ++bad;
    worst.update(err_z, err_m, err_v, rows[i].name);
  }

  CHECK(bad == 0);
  MESSAGE("k = 1 vs exact (", worst.count, " rows): worst log Z ", worst.log_z, " (", worst.name_log_z, "), mean ",
          worst.mean, " (", worst.name_mean, "), var ", worst.cov, " (", worst.name_cov, ")");
  CHECK(worst.log_z <= bound_k1);
  CHECK(worst.mean <= bound_k1);
  CHECK(worst.cov <= bound_k1);
}

TEST_CASE("gaussian_laplace_ep_cumulants: the gradient identities against differences of log Z") {
  // (a) k = 3, Sigma_ij = 0.5 (i != j), lam = (0.3, 1, 3), m = (0, 2, 0)
  {
    const int k = 3;
    const std::vector<double> m = {0.0, 2.0, 0.0};
    const std::vector<double> lam = {0.3, 1.0, 3.0};
    std::vector<double> S(k * (k + 1) / 2);
    for (int i = 0; i < k; ++i)
      for (int j = 0; j <= i; ++j) S[i * (i + 1) / 2 + j] = (i == j ? 1.0 : 0.5);
    CHECK(check_gradient_case("a", k, m, S, lam) <= bound_grad);
  }
  // (b) k = 4, tridiagonal 1 / -0.5, lam = 3, m = (2, -2, 2, -2)
  {
    const int k = 4;
    const std::vector<double> m = {2.0, -2.0, 2.0, -2.0};
    const std::vector<double> lam = {3.0, 3.0, 3.0, 3.0};
    std::vector<double> S(k * (k + 1) / 2);
    for (int i = 0; i < k; ++i)
      for (int j = 0; j <= i; ++j) S[i * (i + 1) / 2 + j] = (i == j ? 1.0 : (i - j == 1 ? -0.5 : 0.0));
    CHECK(check_gradient_case("b", k, m, S, lam) <= bound_grad);
  }
  // (c) k = 6, Sigma_ij = 0.9^|i-j|, lam = 1, m = (0, 2, 0, -2, 0, 2)
  {
    const int k = 6;
    const std::vector<double> m = {0.0, 2.0, 0.0, -2.0, 0.0, 2.0};
    const std::vector<double> lam = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    std::vector<double> S(k * (k + 1) / 2);
    for (int i = 0; i < k; ++i)
      for (int j = 0; j <= i; ++j) S[i * (i + 1) / 2 + j] = std::pow(0.9, double(i - j));
    CHECK(check_gradient_case("c", k, m, S, lam) <= bound_grad);
  }
}

TEST_CASE("gaussian_laplace_ep_cumulants: invalid arguments") {
  const auto y = gaussian_laplace_ep_invalid_run();
  for (int c = 0; c < n_invalid; ++c) {
    INFO("case ", c);
    CHECK(std::isnan(y(c, 0)));
    CHECK(y(c, 3) == 0.0);
    CHECK(y(c, 2) == 0.0);
    for (int q = 0; q < 1 + 3 + 6; ++q) CHECK((c == 0 ? y(c, 4 + q) == 7.0 : std::isnan(y(c, 4 + q))));
  }
}

TEST_CASE("gaussian_laplace_ep_cumulants: a damping level stalls when its change stops halving") {
  const auto y = gaussian_laplace_ep_stall_run();
  CHECK(int(y(0, 0)) == -1);
  int count = 0;
  for (int sw = 0; sw < dep::ep_max_sweeps; ++sw)
    if (y(0, 1 + sw) >= 0.0) ++count;
  MESSAGE("stall trace entries written: ", count);
  CHECK(count >= dep::ep_stall_sweeps);
  CHECK(count < dep::ep_max_sweeps);
}
