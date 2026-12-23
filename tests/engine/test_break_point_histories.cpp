// Break-point quadrature nodes and history recursion against mpmath reference values
// (tools/reference/engine_break_point_histories.py), direct host sums, and edge cases.

#include <laplace/engine/break_point_histories.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace le = laplace::engine;

namespace break_point_histories_test {

constexpr double bound_one = 1e-14;
constexpr double bound_sum = 2e-14;
constexpr double bound_two = 3e-5;
constexpr double bound_merge = 2e-3;

struct case_data {
  std::string name;
  le::break_point_kind kind = le::break_point_kind::slope;
  int K = 0;
  int n = 0;
  double z0 = 0.0;
  double lo = 0.0;
  double hi = 0.0;
  std::vector<double> z;
  std::vector<double> y;
  std::vector<double> variance;
  std::vector<double> mean;
  std::vector<double> covariance;
  double ref_log_density = 0.0;
  double ref_log_order_prob = 0.0;
};

struct eval_result {
  std::vector<double> log_density;
  std::vector<double> log_order_prob;
};

std::vector<case_data> read_reference() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_break_point_histories.csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  std::vector<case_data> cases;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string field;
    std::vector<std::string> cols;
    while (std::getline(ss, field, ',')) cols.push_back(field);
    REQUIRE(cols.size() >= 11);

    case_data c;
    c.name = cols[0];
    c.kind = static_cast<le::break_point_kind>(std::stoi(cols[1]));
    c.K = std::stoi(cols[2]);
    c.n = std::stoi(cols[3]);

    const int nd = le::break_point_effect_count(c.kind);
    const int p0 = 2 + (nd + 1) * c.K;
    const int packed = p0 * (p0 + 1) / 2;
    REQUIRE(cols.size() == static_cast<std::size_t>(11 + 3 * c.n + p0 + packed));

    std::size_t pos = 4;
    auto next_double = [&]() { return std::strtod(cols[pos++].c_str(), nullptr); };
    c.z0 = next_double();
    c.lo = next_double();
    c.hi = next_double();

    c.z.resize(static_cast<std::size_t>(c.n));
    for (int j = 0; j < c.n; ++j) c.z[static_cast<std::size_t>(j)] = next_double();
    c.y.resize(static_cast<std::size_t>(c.n));
    for (int j = 0; j < c.n; ++j) c.y[static_cast<std::size_t>(j)] = next_double();
    c.variance.resize(static_cast<std::size_t>(c.n));
    for (int j = 0; j < c.n; ++j) c.variance[static_cast<std::size_t>(j)] = next_double();

    c.mean.resize(static_cast<std::size_t>(p0));
    for (int i = 0; i < p0; ++i) c.mean[static_cast<std::size_t>(i)] = next_double();
    c.covariance.resize(static_cast<std::size_t>(packed));
    for (int i = 0; i < packed; ++i) c.covariance[static_cast<std::size_t>(i)] = next_double();

    const double ld_hi = next_double();
    const double ld_lo = next_double();
    const double lp_hi = next_double();
    const double lp_lo = next_double();
    c.ref_log_density = ld_hi + ld_lo;
    c.ref_log_order_prob = lp_hi + lp_lo;
    cases.push_back(std::move(c));
  }
  return cases;
}

std::vector<case_data> filter_by_K(const std::vector<case_data>& all, int K) {
  std::vector<case_data> out;
  for (const auto& c : all) {
    if (c.K == K) out.push_back(c);
  }
  return out;
}

// Evaluates both log_density and log_order_probability for every case in one Kokkos kernel.
// When R < 0, each case uses its own number of quadrature nodes (no merging).
eval_result evaluate(const std::vector<case_data>& cases, double max_width, int m, int R) {
  const int nc = static_cast<int>(cases.size());

  std::vector<int> kind_h(nc), K_h(nc), n_h(nc), n_nodes_h(nc), r_h(nc);
  std::vector<double> z0_h(nc);
  std::vector<std::size_t> row_off_h(nc), mean_off_h(nc), cov_off_h(nc), node_off_h(nc);
  std::vector<std::size_t> work_off_h(nc), idx_off_h(nc);

  std::vector<double> z_flat, y_flat, var_flat, mean_flat, cov_flat, nx_flat, nlw_flat;
  std::vector<int> nint_flat;
  std::size_t total_work = 0;
  std::size_t total_idx = 0;

  for (int i = 0; i < nc; ++i) {
    const auto& c = cases[static_cast<std::size_t>(i)];
    kind_h[i] = static_cast<int>(c.kind);
    K_h[i] = c.K;
    n_h[i] = c.n;
    z0_h[i] = c.z0;

    row_off_h[i] = z_flat.size();
    z_flat.insert(z_flat.end(), c.z.begin(), c.z.end());
    y_flat.insert(y_flat.end(), c.y.begin(), c.y.end());
    var_flat.insert(var_flat.end(), c.variance.begin(), c.variance.end());

    mean_off_h[i] = mean_flat.size();
    mean_flat.insert(mean_flat.end(), c.mean.begin(), c.mean.end());
    cov_off_h[i] = cov_flat.size();
    cov_flat.insert(cov_flat.end(), c.covariance.begin(), c.covariance.end());

    const int n_nodes =
        le::break_point_node_count(c.z.empty() ? nullptr : c.z.data(), c.n, c.lo, c.hi, max_width, m);
    n_nodes_h[i] = n_nodes;
    node_off_h[i] = nx_flat.size();
    if (n_nodes > 0) {
      nx_flat.resize(node_off_h[i] + static_cast<std::size_t>(n_nodes));
      nlw_flat.resize(node_off_h[i] + static_cast<std::size_t>(n_nodes));
      nint_flat.resize(node_off_h[i] + static_cast<std::size_t>(n_nodes));
      le::break_point_make_nodes(c.z.empty() ? nullptr : c.z.data(), c.n, c.lo, c.hi, max_width, m,
                                 nx_flat.data() + node_off_h[i], nlw_flat.data() + node_off_h[i],
                                 nint_flat.data() + node_off_h[i]);
    }

    const int eff_R = R < 0 ? (n_nodes > 0 ? n_nodes : 1) : R;
    r_h[i] = eff_R;

    work_off_h[i] = total_work;
    const std::size_t ws = le::break_point_histories_work_size(c.kind, c.K, n_nodes, eff_R);
    total_work += ws > 0 ? ws : std::size_t{1};

    idx_off_h[i] = total_idx;
    const std::size_t is = le::break_point_histories_index_size(n_nodes);
    total_idx += is > 0 ? is : std::size_t{1};
  }

  auto make_view_d = [](const char* label, const std::vector<double>& src) {
    const std::size_t sz = src.empty() ? std::size_t{1} : src.size();
    Kokkos::View<double*> v(label, sz);
    auto hv = Kokkos::create_mirror_view(v);
    for (std::size_t i = 0; i < src.size(); ++i) hv(i) = src[i];
    Kokkos::deep_copy(v, hv);
    return v;
  };
  auto make_view_i = [](const char* label, const std::vector<int>& src) {
    const std::size_t sz = src.empty() ? std::size_t{1} : src.size();
    Kokkos::View<int*> v(label, sz);
    auto hv = Kokkos::create_mirror_view(v);
    for (std::size_t i = 0; i < src.size(); ++i) hv(i) = src[i];
    Kokkos::deep_copy(v, hv);
    return v;
  };
  auto make_view_s = [](const char* label, const std::vector<std::size_t>& src) {
    const std::size_t sz = src.empty() ? std::size_t{1} : src.size();
    Kokkos::View<std::size_t*> v(label, sz);
    auto hv = Kokkos::create_mirror_view(v);
    for (std::size_t i = 0; i < src.size(); ++i) hv(i) = src[i];
    Kokkos::deep_copy(v, hv);
    return v;
  };

  auto kind_v = make_view_i("bp_kind", kind_h);
  auto K_v = make_view_i("bp_K", K_h);
  auto n_v = make_view_i("bp_n", n_h);
  auto n_nodes_v = make_view_i("bp_n_nodes", n_nodes_h);
  auto r_v = make_view_i("bp_R", r_h);
  auto z0_v = make_view_d("bp_z0", z0_h);

  auto row_off_v = make_view_s("bp_row_off", row_off_h);
  auto mean_off_v = make_view_s("bp_mean_off", mean_off_h);
  auto cov_off_v = make_view_s("bp_cov_off", cov_off_h);
  auto node_off_v = make_view_s("bp_node_off", node_off_h);
  auto work_off_v = make_view_s("bp_work_off", work_off_h);
  auto idx_off_v = make_view_s("bp_idx_off", idx_off_h);

  auto z_v = make_view_d("bp_z", z_flat);
  auto y_v = make_view_d("bp_y", y_flat);
  auto var_v = make_view_d("bp_var", var_flat);
  auto mean_v = make_view_d("bp_mean", mean_flat);
  auto cov_v = make_view_d("bp_cov", cov_flat);
  auto nx_v = make_view_d("bp_nx", nx_flat);
  auto nlw_v = make_view_d("bp_nlw", nlw_flat);
  auto nint_v = make_view_i("bp_nint", nint_flat);

  Kokkos::View<double*> work_v("bp_work", total_work > 0 ? total_work : std::size_t{1});
  Kokkos::View<int*> index_v("bp_index", total_idx > 0 ? total_idx : std::size_t{1});
  Kokkos::View<double*> out_ld("bp_out_ld", nc);
  Kokkos::View<double*> out_lp("bp_out_lp", nc);

  Kokkos::parallel_for(
      "break_point_histories_eval", nc, KOKKOS_LAMBDA(const int i) {
        le::break_point_subject u;
        u.kind = static_cast<le::break_point_kind>(kind_v(i));
        u.n_break_points = K_v(i);
        u.n_rows = n_v(i);
        u.z0 = z0_v(i);
        const std::size_t ro = row_off_v(i);
        u.z = z_v.data() + ro;
        u.y = y_v.data() + ro;
        u.variance = var_v.data() + ro;
        u.mean = mean_v.data() + mean_off_v(i);
        u.covariance = cov_v.data() + cov_off_v(i);

        le::break_point_nodes nd;
        nd.n_nodes = n_nodes_v(i);
        const std::size_t no = node_off_v(i);
        nd.x = nx_v.data() + no;
        nd.log_weight = nlw_v.data() + no;
        nd.interval = nint_v.data() + no;

        double* w_ptr = work_v.data() + work_off_v(i);
        int* idx_ptr = index_v.data() + idx_off_v(i);
        out_ld(i) = le::break_point_histories_log_density(u, nd, r_v(i), w_ptr, idx_ptr);
        out_lp(i) = le::break_point_histories_log_order_probability(u, nd, r_v(i), w_ptr, idx_ptr);
      });

  auto h_ld = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_ld);
  auto h_lp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_lp);

  eval_result res;
  res.log_density.resize(nc);
  res.log_order_prob.resize(nc);
  for (int i = 0; i < nc; ++i) {
    res.log_density[i] = h_ld(i);
    res.log_order_prob[i] = h_lp(i);
  }
  return res;
}

// Small host Cholesky for symmetric positive-definite n x n row-major matrix A.
bool cholesky_factor(const std::vector<double>& A, int n, std::vector<double>& L) {
  L.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[static_cast<std::size_t>(i) * n + j];
      for (int k = 0; k < j; ++k) {
        s -= L[static_cast<std::size_t>(i) * n + k] * L[static_cast<std::size_t>(j) * n + k];
      }
      if (i == j) {
        if (!(s > 0.0)) return false;
        L[static_cast<std::size_t>(i) * n + j] = std::sqrt(s);
      } else {
        L[static_cast<std::size_t>(i) * n + j] = s / L[static_cast<std::size_t>(j) * n + j];
      }
    }
  }
  return true;
}

// Log multivariate normal density N(r; 0, A) via Cholesky.
double mvn_log_density(const std::vector<double>& A, const std::vector<double>& r, int n) {
  constexpr double log_2pi = 1.837877066409345483560659472811235279;
  std::vector<double> L;
  REQUIRE(cholesky_factor(A, n, L));
  double logdet = 0.0;
  std::vector<double> w(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    const double lii = L[static_cast<std::size_t>(i) * n + i];
    logdet += 2.0 * std::log(lii);
    double s = r[i];
    for (int j = 0; j < i; ++j) s -= L[static_cast<std::size_t>(i) * n + j] * w[j];
    w[i] = s / lii;
  }
  double quad = 0.0;
  for (int i = 0; i < n; ++i) quad += w[i] * w[i];
  return -0.5 * (static_cast<double>(n) * log_2pi + logdet + quad);
}

double log_sum_exp(const std::vector<double>& vals) {
  double mx = vals[0];
  for (double v : vals) mx = std::max(mx, v);
  double s = 0.0;
  for (double v : vals) s += std::exp(v - mx);
  return mx + std::log(s);
}

// Direct double-precision sum over q1 <= q2 on the same quadrature nodes for K = 2.
std::pair<double, double> direct_sum_K2(const case_data& c, double max_width, int m) {
  constexpr double log_half = -0.693147180559945309417232121458176568;
  const int n_nodes = le::break_point_node_count(c.z.data(), c.n, c.lo, c.hi, max_width, m);
  std::vector<double> nx(static_cast<std::size_t>(n_nodes));
  std::vector<double> nlw(static_cast<std::size_t>(n_nodes));
  std::vector<int> nint(static_cast<std::size_t>(n_nodes));
  le::break_point_make_nodes(c.z.data(), c.n, c.lo, c.hi, max_width, m, nx.data(), nlw.data(), nint.data());

  const int nd = le::break_point_effect_count(c.kind);
  auto cov_at = [&](int i, int j) {
    return i >= j ? c.covariance[static_cast<std::size_t>(i * (i + 1) / 2 + j)]
                  : c.covariance[static_cast<std::size_t>(j * (j + 1) / 2 + i)];
  };

  std::vector<int> theta_idx = {0, 1};
  std::vector<int> psi_idx;
  for (int k = 0; k < 2; ++k) {
    const int base = 2 + k * (nd + 1);
    for (int d = 0; d < nd; ++d) theta_idx.push_back(base + d);
    psi_idx.push_back(base + nd);
  }
  const int pt = static_cast<int>(theta_idx.size());

  std::vector<double> S_pp = {
      cov_at(psi_idx[0], psi_idx[0]), cov_at(psi_idx[0], psi_idx[1]),
      cov_at(psi_idx[1], psi_idx[0]), cov_at(psi_idx[1], psi_idx[1])};
  const double det_pp = S_pp[0] * S_pp[3] - S_pp[1] * S_pp[2];
  const double inv_pp[4] = {S_pp[3] / det_pp, -S_pp[1] / det_pp, -S_pp[2] / det_pp, S_pp[0] / det_pp};

  // K_gain = S_tp * S_pp^{-1}, shape pt x 2
  std::vector<double> K_gain(static_cast<std::size_t>(pt) * 2, 0.0);
  for (int i = 0; i < pt; ++i) {
    const double s0 = cov_at(theta_idx[i], psi_idx[0]);
    const double s1 = cov_at(theta_idx[i], psi_idx[1]);
    K_gain[static_cast<std::size_t>(i) * 2 + 0] = s0 * inv_pp[0] + s1 * inv_pp[2];
    K_gain[static_cast<std::size_t>(i) * 2 + 1] = s0 * inv_pp[1] + s1 * inv_pp[3];
  }

  // C = S_tt - K_gain * S_tp^T, shape pt x pt
  std::vector<double> C(static_cast<std::size_t>(pt) * static_cast<std::size_t>(pt), 0.0);
  for (int i = 0; i < pt; ++i) {
    for (int j = 0; j < pt; ++j) {
      const double stp_j0 = cov_at(theta_idx[j], psi_idx[0]);
      const double stp_j1 = cov_at(theta_idx[j], psi_idx[1]);
      C[static_cast<std::size_t>(i) * pt + j] =
          cov_at(theta_idx[i], theta_idx[j]) -
          (K_gain[static_cast<std::size_t>(i) * 2 + 0] * stp_j0 +
           K_gain[static_cast<std::size_t>(i) * 2 + 1] * stp_j1);
    }
  }

  std::vector<double> terms_ld;
  std::vector<double> terms_lp;
  const std::size_t n_pairs = static_cast<std::size_t>(n_nodes) * static_cast<std::size_t>(n_nodes + 1) / 2;
  terms_ld.reserve(n_pairs);
  terms_lp.reserve(n_pairs);

  std::vector<double> X(static_cast<std::size_t>(c.n) * static_cast<std::size_t>(pt));
  std::vector<double> XC(static_cast<std::size_t>(c.n) * static_cast<std::size_t>(pt));
  std::vector<double> Cov_y(static_cast<std::size_t>(c.n) * static_cast<std::size_t>(c.n));
  std::vector<double> E(static_cast<std::size_t>(pt));
  std::vector<double> r_y(static_cast<std::size_t>(c.n));
  std::vector<double> dpsi(2);

  for (int q1 = 0; q1 < n_nodes; ++q1) {
    for (int q2 = q1; q2 < n_nodes; ++q2) {
      const double lw = nlw[q1] + nlw[q2] + (q1 == q2 ? log_half : 0.0);
      dpsi[0] = nx[q1] - c.mean[psi_idx[0]];
      dpsi[1] = nx[q2] - c.mean[psi_idx[1]];
      const double lp_psi = mvn_log_density(S_pp, dpsi, 2);
      terms_lp.push_back(lw + lp_psi);

      for (int i = 0; i < pt; ++i) {
        E[i] = c.mean[theta_idx[i]] + K_gain[static_cast<std::size_t>(i) * 2 + 0] * dpsi[0] +
               K_gain[static_cast<std::size_t>(i) * 2 + 1] * dpsi[1];
      }

      const double psis[2] = {nx[q1], nx[q2]};
      for (int j = 0; j < c.n; ++j) {
        double* row = X.data() + static_cast<std::size_t>(j) * pt;
        row[0] = 1.0;
        row[1] = c.z[j] - c.z0;
        int col = 2;
        for (int k = 0; k < 2; ++k) {
          const bool after = c.z[j] > psis[k];
          if (c.kind == le::break_point_kind::slope) {
            row[col++] = after ? (c.z[j] - psis[k]) : 0.0;
          } else if (c.kind == le::break_point_kind::jump) {
            row[col++] = after ? 1.0 : 0.0;
          } else {
            row[col++] = after ? (c.z[j] - psis[k]) : 0.0;
            row[col++] = after ? 1.0 : 0.0;
          }
        }
      }

      for (int j = 0; j < c.n; ++j) {
        double mean_j = 0.0;
        for (int col = 0; col < pt; ++col) mean_j += X[static_cast<std::size_t>(j) * pt + col] * E[col];
        r_y[j] = c.y[j] - mean_j;
      }

      for (int j = 0; j < c.n; ++j) {
        for (int b = 0; b < pt; ++b) {
          double s = 0.0;
          for (int a = 0; a < pt; ++a) {
            s += X[static_cast<std::size_t>(j) * pt + a] * C[static_cast<std::size_t>(a) * pt + b];
          }
          XC[static_cast<std::size_t>(j) * pt + b] = s;
        }
      }

      for (int i = 0; i < c.n; ++i) {
        for (int j = 0; j <= i; ++j) {
          double s = 0.0;
          for (int b = 0; b < pt; ++b) {
            s += XC[static_cast<std::size_t>(i) * pt + b] * X[static_cast<std::size_t>(j) * pt + b];
          }
          if (i == j) s += c.variance[i];
          Cov_y[static_cast<std::size_t>(i) * c.n + j] = s;
          Cov_y[static_cast<std::size_t>(j) * c.n + i] = s;
        }
      }

      const double lp_y = mvn_log_density(Cov_y, r_y, c.n);
      terms_ld.push_back(lw + lp_psi + lp_y);
    }
  }

  return {log_sum_exp(terms_ld), log_sum_exp(terms_lp)};
}

}  // namespace break_point_histories_test

TEST_CASE("break_point histories: Gauss-Legendre rule") {
  double worst = 0.0;
  for (int m = 1; m <= 16; ++m) {
    double x[16], w[16];
    le::detail::break_point_gauss_legendre_rule(m, x, w);
    for (int i = 1; i < m; ++i) CHECK(x[i] > x[i - 1]);
    for (int k = 0; k < 2 * m; ++k) {
      double approx = 0.0;
      for (int i = 0; i < m; ++i) approx += w[i] * std::pow(x[i], k);
      const double exact = (k % 2 == 0) ? (2.0 / static_cast<double>(k + 1)) : 0.0;
      const double err = std::abs(approx - exact);
      worst = std::max(worst, err);
      CHECK(err <= 4e-15);
    }
  }
  MESSAGE("MEASURE Gauss-Legendre worst error: " << worst);
}

TEST_CASE("break_point histories: nodes") {
  const double z[4] = {1.0, 2.0, 2.0, 4.0};
  const int count = le::break_point_node_count(z, 4, 0.0, 5.0, 1.0, 3);
  REQUIRE(count == 15);

  double x[15], lw[15];
  int interval[15];
  const int made = le::break_point_make_nodes(z, 4, 0.0, 5.0, 1.0, 3, x, lw, interval);
  REQUIRE(made == 15);

  double weight_sum = 0.0;
  for (int q = 0; q < 15; ++q) {
    if (q > 0) CHECK(x[q] > x[q - 1]);
    CHECK(x[q] > 0.0);
    CHECK(x[q] < 5.0);
    if (x[q] < 1.0) CHECK(interval[q] == 0);
    else if (x[q] < 2.0) CHECK(interval[q] == 1);
    else if (x[q] < 4.0) CHECK(interval[q] == 3);
    else CHECK(interval[q] == 4);
    weight_sum += std::exp(lw[q]);
  }
  const double w_err = std::abs(weight_sum - 5.0);
  CHECK(w_err <= 1e-14);
  MESSAGE("MEASURE nodes weight sum error: " << w_err);

  CHECK(le::break_point_node_count(z, 4, 5.0, 5.0, 1.0, 3) == 0);
  CHECK(le::break_point_node_count(z, 4, 6.0, 5.0, 1.0, 3) == 0);
  CHECK(le::break_point_node_count(z, 4, 0.0, 5.0, 1.0, 17) == 0);
  CHECK(le::break_point_node_count(z, 4, 0.0, 5.0, 1.0, 0) == 0);
  CHECK(le::break_point_node_count(z, 4, 0.0, 5.0, 0.0, 3) == 0);
}

TEST_CASE("break_point histories: one break-point against the reference") {
  namespace bpt = break_point_histories_test;
  const auto cases = bpt::filter_by_K(bpt::read_reference(), 1);
  REQUIRE(cases.size() == 6);

  const auto res = bpt::evaluate(cases, 0.45, 8, 4);
  double worst_ld = 0.0;
  double worst_lp = 0.0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const double eld = std::abs(res.log_density[i] - cases[i].ref_log_density);
    const double elp = std::abs(res.log_order_prob[i] - cases[i].ref_log_order_prob);
    worst_ld = std::max(worst_ld, eld);
    worst_lp = std::max(worst_lp, elp);
    CHECK(eld <= bpt::bound_one);
    CHECK(elp <= bpt::bound_one);
  }
  MESSAGE("MEASURE K=1 against reference worst: log_density " << worst_ld << ", log_order_prob " << worst_lp);
}

TEST_CASE("break_point histories: two break-points against a direct sum on the same nodes") {
  namespace bpt = break_point_histories_test;
  const auto cases = bpt::filter_by_K(bpt::read_reference(), 2);
  REQUIRE(cases.size() == 3);

  const auto res = bpt::evaluate(cases, 0.9, 4, -1);
  double worst_ld = 0.0;
  double worst_lp = 0.0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto [ref_ld, ref_lp] = bpt::direct_sum_K2(cases[i], 0.9, 4);
    const double eld = std::abs(res.log_density[i] - ref_ld);
    const double elp = std::abs(res.log_order_prob[i] - ref_lp);
    worst_ld = std::max(worst_ld, eld);
    worst_lp = std::max(worst_lp, elp);
    CHECK(eld <= bpt::bound_sum);
    CHECK(elp <= bpt::bound_sum);
  }
  MESSAGE("MEASURE K=2 against direct sum worst: log_density " << worst_ld << ", log_order_prob " << worst_lp);
}

TEST_CASE("break_point histories: two break-points against the reference") {
  namespace bpt = break_point_histories_test;
  const auto cases = bpt::filter_by_K(bpt::read_reference(), 2);
  REQUIRE(cases.size() == 3);

  const auto res = bpt::evaluate(cases, 0.3, 8, -1);
  double worst_ld = 0.0;
  double worst_lp = 0.0;
  double worst_diff = 0.0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const double eld = std::abs(res.log_density[i] - cases[i].ref_log_density);
    const double elp = std::abs(res.log_order_prob[i] - cases[i].ref_log_order_prob);
    const double ediff = std::abs((res.log_density[i] - res.log_order_prob[i]) -
                                  (cases[i].ref_log_density - cases[i].ref_log_order_prob));
    worst_ld = std::max(worst_ld, eld);
    worst_lp = std::max(worst_lp, elp);
    worst_diff = std::max(worst_diff, ediff);
    CHECK(eld <= bpt::bound_two);
    CHECK(elp <= bpt::bound_two);
    CHECK(ediff <= bpt::bound_two);
  }
  MESSAGE("MEASURE K=2 against reference worst: log_density " << worst_ld << ", log_order_prob " << worst_lp
                                                              << ", difference " << worst_diff);
}

TEST_CASE("break_point histories: merging") {
  namespace bpt = break_point_histories_test;
  const auto cases = bpt::filter_by_K(bpt::read_reference(), 2);
  REQUIRE(cases.size() == 3);

  const auto exact = bpt::evaluate(cases, 0.9, 4, -1);
  const int r_vals[4] = {1, 2, 4, 8};
  double worst_ld[4] = {0.0, 0.0, 0.0, 0.0};
  double worst_lp[4] = {0.0, 0.0, 0.0, 0.0};

  for (int ri = 0; ri < 4; ++ri) {
    const auto res = bpt::evaluate(cases, 0.9, 4, r_vals[ri]);
    for (std::size_t i = 0; i < cases.size(); ++i) {
      worst_ld[ri] = std::max(worst_ld[ri], std::abs(res.log_density[i] - exact.log_density[i]));
      worst_lp[ri] = std::max(worst_lp[ri], std::abs(res.log_order_prob[i] - exact.log_order_prob[i]));
    }
  }
  MESSAGE("MEASURE merging worst log_density for R=1,2,4,8: " << worst_ld[0] << " " << worst_ld[1] << " "
                                                              << worst_ld[2] << " " << worst_ld[3]
                                                              << "; log_order_prob: " << worst_lp[0] << " "
                                                              << worst_lp[1] << " " << worst_lp[2] << " "
                                                              << worst_lp[3]);
  CHECK(worst_ld[3] <= bpt::bound_merge);
  CHECK(worst_lp[3] <= bpt::bound_merge);
}

TEST_CASE("break_point histories: no break-point") {
  namespace bpt = break_point_histories_test;
  bpt::case_data c;
  c.name = "K0";
  c.kind = le::break_point_kind::slope;
  c.K = 0;
  c.n = 6;
  c.z0 = 2.5;
  c.lo = 0.0;
  c.hi = 0.0;
  c.z = {0.4, 1.1, 2.0, 3.2, 4.0, 4.8};
  c.y = {0.8, 1.5, 1.3, 2.4, 2.1, 3.0};
  c.variance = {0.25, 0.375, 0.5, 0.25, 0.375, 0.5};
  c.mean = {1.2, 0.4};
  // Packed 2x2 covariance: (0,0)=0.64, (1,0)=0.08, (1,1)=0.09
  c.covariance = {0.64, 0.08, 0.09};

  const auto res = bpt::evaluate({c}, 1.0, 4, 1);

  std::vector<double> Cov_y(36, 0.0);
  std::vector<double> r_y(6, 0.0);
  for (int i = 0; i < 6; ++i) {
    const double ai = c.z[i] - c.z0;
    r_y[i] = c.y[i] - (c.mean[0] + ai * c.mean[1]);
    for (int j = 0; j < 6; ++j) {
      const double aj = c.z[j] - c.z0;
      double v = c.covariance[0] + (ai + aj) * c.covariance[1] + ai * aj * c.covariance[2];
      if (i == j) v += c.variance[i];
      Cov_y[static_cast<std::size_t>(i) * 6 + j] = v;
    }
  }
  const double ref_ld = bpt::mvn_log_density(Cov_y, r_y, 6);
  const double eld = std::abs(res.log_density[0] - ref_ld);
  const double elp = std::abs(res.log_order_prob[0] - 0.0);
  CHECK(eld <= 1e-12);
  CHECK(elp <= 1e-12);
  MESSAGE("MEASURE K=0 worst error: log_density " << eld << ", log_order_prob " << elp);
}

TEST_CASE("break_point histories: refusals") {
  namespace bpt = break_point_histories_test;
  bpt::case_data c;
  c.name = "refusal";
  c.kind = le::break_point_kind::slope;
  c.K = 1;
  c.n = 3;
  c.z0 = 2.0;
  c.lo = 0.0;
  c.hi = 4.0;
  c.z = {1.0, 2.0, 3.0};
  c.y = {1.0, 1.5, 1.8};
  c.variance = {0.25, 0.25, 0.25};
  c.mean = {1.0, 0.2, -0.5, 2.0};
  // p0 = 4, packed length 10: diagonal (0,0)=0.64, (1,1)=0.04, (2,2)=0.16, (3,3)=0.81
  c.covariance = {
      0.64,
      0.0, 0.04,
      0.0, 0.0, 0.16,
      0.0, 0.0, 0.0, 0.81};

  const auto res_r0 = bpt::evaluate({c}, 1.0, 4, 0);
  CHECK(std::isnan(res_r0.log_density[0]));
  CHECK(std::isnan(res_r0.log_order_prob[0]));

  c.covariance[9] = 0.0;  // variance of psi_1 is 0
  const auto res_v0 = bpt::evaluate({c}, 1.0, 4, 4);
  CHECK(std::isnan(res_v0.log_density[0]));
  CHECK(std::isnan(res_v0.log_order_prob[0]));
}
