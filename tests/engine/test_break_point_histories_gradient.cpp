// Gradient of the merged histories of one subject: central differences of the value, exact identities, and a
// direct sum over the node triples for three break-points.

#include <laplace/engine/break_point_histories_gradient.hpp>

#include <Kokkos_Core.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

namespace le = laplace::engine;

namespace break_point_gradient_test {

constexpr double bound_value = 1e-14;
constexpr double bound_diff = 5e-8;
constexpr double bound_identity = 1e-14;
constexpr double bound_sum = 1e-14;

using host_vector = std::vector<double>;

// One subject; `x` holds mean, packed covariance, y and variance one after the other.
struct subject_case {
  le::break_point_kind kind = le::break_point_kind::slope;
  int K = 0;
  int n = 0;
  int p0 = 0;
  double z0 = 3.0;
  host_vector z, x, node_x, node_lw;
  std::vector<int> node_interval;
  int packed() const { return p0 * (p0 + 1) / 2; }
  int n_nodes() const { return static_cast<int>(node_x.size()); }
  // Largest number of arrivals at a node, the number of normals that needs no merging.
  int unmerged() const { return std::max(1, K >= 3 ? n_nodes() * (n_nodes() + 1) / 2 : n_nodes()); }
};

struct normal_draws {
  std::mt19937_64 gen;
  double uniform() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53; }
  double normal() { return std::sqrt(-2.0 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()); }
};

subject_case make_case(le::break_point_kind kind, int K) {
  subject_case c;
  c.kind = kind;
  c.K = K;
  c.n = K == 3 ? 5 : 7;
  const int nd = le::break_point_effect_count(kind);
  c.p0 = 2 + (nd + 1) * K;
  normal_draws r{std::mt19937_64(100 * K + static_cast<int>(kind) + 7)};
  for (int j = 0; j < c.n; ++j) c.z.push_back(6.0 * r.uniform());
  std::sort(c.z.begin(), c.z.end());
  host_vector mean{1.0, 0.2};
  for (int k = 0; k < K; ++k) {
    for (int e = 0; e < nd; ++e) mean.push_back(k % 2 == 0 ? -0.8 : 0.8);
    mean.push_back(6.0 * (k + 1) / (K + 1));
  }
  host_vector B(static_cast<std::size_t>(c.p0 * c.p0));
  for (double& b : B) b = 0.35 * r.normal();
  c.x = mean;
  for (int i = 0; i < c.p0; ++i) {
    for (int h = 0; h <= i; ++h) {
      double s = i == h ? 0.05 : 0.0;
      for (int a = 0; a < c.p0; ++a) s += B[i * c.p0 + a] * B[h * c.p0 + a];
      c.x.push_back(s);
    }
  }
  for (int j = 0; j < c.n; ++j) {
    double eta = mean[0] + mean[1] * (c.z[j] - c.z0);
    for (int k = 0; k < K; ++k) {
      const double* block = mean.data() + 2 + (nd + 1) * k;
      if (c.z[j] <= block[nd]) continue;
      if (kind != le::break_point_kind::jump) eta += block[0] * (c.z[j] - block[nd]);
      if (kind != le::break_point_kind::slope) eta += block[nd - 1];
    }
    c.x.push_back(eta + 0.7 * r.normal());
  }
  for (int j = 0; j < c.n; ++j) c.x.push_back(0.3 + 0.5 * r.uniform());
  if (K > 0) {
    const double width = K == 3 ? 2.0 : 1.0;
    const int m = K == 3 ? 2 : 3;
    const int Q = le::break_point_node_count(c.z.data(), c.n, 0.0, 6.0, width, m);
    c.node_x.resize(Q);
    c.node_lw.resize(Q);
    c.node_interval.resize(Q);
    le::break_point_make_nodes(c.z.data(), c.n, 0.0, 6.0, width, m, c.node_x.data(), c.node_lw.data(),
                               c.node_interval.data());
  }
  return c;
}

template <class T>
Kokkos::View<T*> to_view(const std::vector<T>& v) {
  Kokkos::View<T*> out("bpg_data", std::max<std::size_t>(v.size(), 1));
  auto h = Kokkos::create_mirror_view(out);
  for (std::size_t i = 0; i < v.size(); ++i) h(i) = v[i];
  Kokkos::deep_copy(out, h);
  return out;
}

// For each row of x in `points` (each of the length of c.x): the value and, if `gradient`, the derivatives in x,
// in rows of 1 + length numbers.
host_vector evaluate(const subject_case& c, const host_vector& points, int R, bool order, bool gradient) {
  const std::size_t len = c.x.size();
  const int total = static_cast<int>(points.size() / len);
  const int n = c.n, K = c.K, p0 = c.p0, packed = c.packed(), Q = c.n_nodes();
  const double z0 = c.z0;
  const le::break_point_kind kind = c.kind;
  const std::size_t nw = std::max<std::size_t>(
      1, gradient ? le::break_point_histories_gradient_work_size(kind, K, n, Q, R)
                  : le::break_point_histories_work_size(kind, K, Q, R));
  const std::size_t ni = std::max<std::size_t>(1, gradient ? le::break_point_histories_gradient_index_size(K, Q, R)
                                                           : le::break_point_histories_index_size(Q));
  const auto z = to_view(c.z), x = to_view(points), node_x = to_view(c.node_x), node_lw = to_view(c.node_lw);
  const auto node_interval = to_view(c.node_interval);
  constexpr int batch = 16;
  Kokkos::View<double*> work("bpg_work", nw * batch), out("bpg_out", total * (1 + len));
  Kokkos::View<int*> index("bpg_index", ni * batch);
  for (int first = 0; first < total; first += batch) {
    Kokkos::parallel_for(
        "break_point_gradient_eval", std::min(batch, total - first), KOKKOS_LAMBDA(const int b) {
          const double* xb = x.data() + (first + b) * len;
          double* res = out.data() + (first + b) * (1 + len);
          le::break_point_subject u;
          u.kind = kind;
          u.n_break_points = K;
          u.n_rows = n;
          u.z0 = z0;
          u.z = z.data();
          u.mean = xb;
          u.covariance = xb + p0;
          u.y = xb + p0 + packed;
          u.variance = xb + p0 + packed + n;
          le::break_point_nodes nodes;
          nodes.n_nodes = Q;
          nodes.x = node_x.data();
          nodes.log_weight = node_lw.data();
          nodes.interval = node_interval.data();
          double* w = work.data() + b * nw;
          int* ix = index.data() + b * ni;
          if (gradient) {
            le::break_point_gradient g;
            g.mean = res + 1;
            g.covariance = res + 1 + p0;
            g.y = res + 1 + p0 + packed;
            g.variance = res + 1 + p0 + packed + n;
            if (order) {
              g.y = g.variance = nullptr;
              res[0] = le::break_point_histories_log_order_probability_gradient(u, nodes, R, w, ix, g);
            } else {
              res[0] = le::break_point_histories_log_density_gradient(u, nodes, R, w, ix, g);
            }
          } else {
            res[0] = order ? le::break_point_histories_log_order_probability(u, nodes, R, w, ix)
                           : le::break_point_histories_log_density(u, nodes, R, w, ix);
          }
        });
  }
  auto h = Kokkos::create_mirror_view(out);
  Kokkos::deep_copy(h, out);
  host_vector res(total * (1 + len));
  for (std::size_t i = 0; i < res.size(); ++i) res[i] = h(i);
  return res;
}

// Largest difference between the gradient and central differences of the value, each output (mean, covariance,
// y, variance) divided by max(1, its largest entry).
double difference_error(const subject_case& c, int R, bool order, double step) {
  const std::size_t len = c.x.size();
  const std::size_t used = order ? static_cast<std::size_t>(c.p0 + c.packed()) : len;
  host_vector points;
  for (std::size_t i = 0; i < used; ++i) {
    for (double s : {step, -step}) {
      points.insert(points.end(), c.x.begin(), c.x.end());
      points[points.size() - len + i] += s;
    }
  }
  const host_vector v = evaluate(c, points, R, order, false);
  const host_vector g = evaluate(c, c.x, R, order, true);
  const std::size_t ends[4] = {static_cast<std::size_t>(c.p0), static_cast<std::size_t>(c.p0 + c.packed()),
                               static_cast<std::size_t>(c.p0 + c.packed() + c.n), len};
  double worst = 0.0;
  std::size_t i = 0;
  for (std::size_t end : ends) {
    double scale = 1.0, err = 0.0;
    for (; i < std::min(end, used); ++i) {
      const double d = (v[2 * i * (1 + len)] - v[(2 * i + 1) * (1 + len)]) / (2.0 * step);
      scale = std::max(scale, std::abs(g[1 + i]));
      err = std::max(err, std::isfinite(g[1 + i]) ? std::abs(g[1 + i] - d) : std::numeric_limits<double>::infinity());
    }
    worst = std::max(worst, err / scale);
  }
  return worst;
}

// Cholesky factor in place (row-major); returns log det.
double cholesky(host_vector& A, int d) {
  double log_det = 0.0;
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[i * d + j];
      for (int k = 0; k < j; ++k) s -= A[i * d + k] * A[j * d + k];
      A[i * d + j] = i == j ? std::sqrt(s) : s / A[j * d + j];
    }
    log_det += 2.0 * std::log(A[i * d + i]);
  }
  return log_det;
}

void solve(const host_vector& L, int d, host_vector& b, bool both) {
  for (int i = 0; i < d; ++i) {
    for (int k = 0; k < i; ++k) b[i] -= L[i * d + k] * b[k];
    b[i] /= L[i * d + i];
  }
  if (!both) return;
  for (int i = d - 1; i >= 0; --i) {
    for (int k = i + 1; k < d; ++k) b[i] -= L[k * d + i] * b[k];
    b[i] /= L[i * d + i];
  }
}

double normal_log_density(host_vector S, host_vector r, int d) {
  const double log_det = cholesky(S, d);
  solve(S, d, r, false);
  double q = 0.0;
  for (int i = 0; i < d; ++i) q += r[i] * r[i];
  return -0.5 * (q + log_det + d * std::log(6.283185307179586));
}

// Sums over all q_1 <= ... <= q_K of the weights, the density of the break-points at the nodes and (if `rows`)
// the density of y given them; a half for each pair of equal neighbours.
double direct_sum(const subject_case& c, bool rows) {
  const int nd = le::break_point_effect_count(c.kind), p0 = c.p0, K = c.K, n = c.n, Q = c.n_nodes();
  const auto cov = [&](int i, int h) { return c.x[p0 + le::detail::break_point_sym_index(i, h)]; };
  std::vector<int> at, other{0, 1};
  for (int k = 0; k < K; ++k) {
    for (int e = 0; e < nd; ++e) other.push_back(2 + (nd + 1) * k + e);
    at.push_back(2 + (nd + 1) * k + nd);
  }
  const int o = static_cast<int>(other.size());
  host_vector S(K * K), G(o * K), Cc(o * o);
  for (int a = 0; a < K; ++a) {
    for (int b = 0; b < K; ++b) S[a * K + b] = cov(at[a], at[b]);
  }
  host_vector L = S;
  cholesky(L, K);
  for (int i = 0; i < o; ++i) {
    host_vector b(K);
    for (int a = 0; a < K; ++a) b[a] = cov(other[i], at[a]);
    solve(L, K, b, true);
    for (int a = 0; a < K; ++a) G[i * K + a] = b[a];
  }
  for (int i = 0; i < o; ++i) {
    for (int h = 0; h < o; ++h) {
      Cc[i * o + h] = cov(other[i], other[h]);
      for (int a = 0; a < K; ++a) Cc[i * o + h] -= G[i * K + a] * cov(at[a], other[h]);
    }
  }
  std::vector<int> q(K, 0);
  host_vector terms;
  for (;;) {
    double t = 0.0;
    host_vector d(K);
    for (int k = 0; k < K; ++k) {
      t += c.node_lw[q[k]] + (k > 0 && q[k] == q[k - 1] ? std::log(0.5) : 0.0);
      d[k] = c.node_x[q[k]] - c.x[at[k]];
    }
    t += normal_log_density(S, d, K);
    if (rows) {
      host_vector X(n * o, 0.0), V(n * n), r(n);
      for (int j = 0; j < n; ++j) {
        X[j * o] = 1.0;
        X[j * o + 1] = c.z[j] - c.z0;
        for (int k = 0; k < K; ++k) {
          const double s = c.z[j] - c.node_x[q[k]];
          if (s <= 0.0) continue;
          if (c.kind != le::break_point_kind::jump) X[j * o + 2 + nd * k] = s;
          if (c.kind != le::break_point_kind::slope) X[j * o + 2 + nd * k + nd - 1] = 1.0;
        }
        r[j] = c.x[p0 + c.packed() + j];
        for (int i = 0; i < o; ++i) {
          double m = c.x[other[i]];
          for (int a = 0; a < K; ++a) m += G[i * K + a] * d[a];
          r[j] -= X[j * o + i] * m;
        }
      }
      for (int j = 0; j < n; ++j) {
        for (int l = 0; l < n; ++l) {
          double s = j == l ? c.x[p0 + c.packed() + n + j] : 0.0;
          for (int i = 0; i < o; ++i) {
            for (int h = 0; h < o; ++h) s += X[j * o + i] * Cc[i * o + h] * X[l * o + h];
          }
          V[j * n + l] = s;
        }
      }
      t += normal_log_density(V, r, n);
    }
    terms.push_back(t);
    int k = K - 1;
    while (k >= 0 && q[k] == Q - 1) --k;
    if (k < 0) break;
    const int next = q[k] + 1;
    for (; k < K; ++k) q[k] = next;
  }
  const double top = *std::max_element(terms.begin(), terms.end());
  double s = 0.0;
  for (double t : terms) s += std::exp(t - top);
  return top + std::log(s);
}

constexpr le::break_point_kind kinds[3] = {le::break_point_kind::slope, le::break_point_kind::jump,
                                           le::break_point_kind::slope_and_jump};

}  // namespace break_point_gradient_test

namespace bpg = break_point_gradient_test;

TEST_CASE("break_point gradient: value") {
  double worst = 0.0;
  for (auto kind : bpg::kinds) {
    for (int K = 0; K <= 3; ++K) {
      const auto c = bpg::make_case(kind, K);
      for (int R : {c.unmerged(), 2, 4}) {
        for (bool order : {false, true}) {
          const double err = std::abs(bpg::evaluate(c, c.x, R, order, true)[0] -
                                      bpg::evaluate(c, c.x, R, order, false)[0]);
          CHECK(err <= bpg::bound_value);
          worst = std::max(worst, err);
        }
      }
    }
  }
  MESSAGE("MEASURE value with and without gradient: " << worst);
}

TEST_CASE("break_point gradient: differences without merging") {
  for (int K = 1; K <= 3; ++K) {
    double worst = 0.0;
    for (auto kind : bpg::kinds) {
      const auto c = bpg::make_case(kind, K);
      const double err = bpg::difference_error(c, c.unmerged(), false, 1e-5);
      CHECK(err <= bpg::bound_diff);
      worst = std::max(worst, err);
    }
    MESSAGE("MEASURE density, no merging, K = " << K << ": " << worst);
  }
}

TEST_CASE("break_point gradient: differences with merging") {
  for (int K = 2; K <= 3; ++K) {
    for (int R : {2, 4}) {
      double worst = 0.0;
      for (auto kind : bpg::kinds) {
        const double err = bpg::difference_error(bpg::make_case(kind, K), R, false, 1e-6);
        CHECK(err <= bpg::bound_diff);
        worst = std::max(worst, err);
      }
      MESSAGE("MEASURE density, K = " << K << ", R = " << R << ": " << worst);
    }
  }
}

TEST_CASE("break_point gradient: order probability") {
  double worst = 0.0;
  for (auto kind : bpg::kinds) {
    for (int K = 1; K <= 3; ++K) {
      const auto c = bpg::make_case(kind, K);
      for (int R : {c.unmerged(), 4}) {
        const double err = bpg::difference_error(c, R, true, R == 4 ? 1e-6 : 1e-5);
        CHECK(err <= bpg::bound_diff);
        worst = std::max(worst, err);
      }
    }
  }
  MESSAGE("MEASURE order probability: " << worst);
}

// Moving the mean of the level (of the slope) by t is moving every y_j by -t (by -t (z_j - z0)).
TEST_CASE("break_point gradient: identities") {
  double worst = 0.0;
  for (auto kind : bpg::kinds) {
    for (int K = 0; K <= 3; ++K) {
      const auto c = bpg::make_case(kind, K);
      for (int R : {c.unmerged(), 2}) {
        const auto g = bpg::evaluate(c, c.x, R, false, true);
        double level = g[1], slope = g[2];
        for (int j = 0; j < c.n; ++j) {
          const double gy = g[1 + c.p0 + c.packed() + j];
          level += gy;
          slope += (c.z[j] - c.z0) * gy;
        }
        CHECK(std::abs(level) <= bpg::bound_identity);
        CHECK(std::abs(slope) <= bpg::bound_identity);
        worst = std::max({worst, std::abs(level), std::abs(slope)});
      }
    }
  }
  MESSAGE("MEASURE identities: " << worst);
}

TEST_CASE("break_point gradient: three break-points against a direct sum") {
  double worst = 0.0;
  double merged[2] = {0.0, 0.0};
  for (auto kind : bpg::kinds) {
    const auto c = bpg::make_case(kind, 3);
    for (bool order : {false, true}) {
      const double ref = bpg::direct_sum(c, !order);
      const double err = std::abs(bpg::evaluate(c, c.x, c.unmerged(), order, false)[0] - ref);
      CHECK(err <= bpg::bound_sum);
      worst = std::max(worst, err);
      merged[order] = std::max(merged[order], std::abs(bpg::evaluate(c, c.x, 8, order, false)[0] - ref));
    }
  }
  MESSAGE("MEASURE K = 3 against the direct sum: " << worst << "; with 8 normals: density " << merged[0]
                                                   << ", order probability " << merged[1]);
}

TEST_CASE("break_point gradient: no break-point") {
  const auto c = bpg::make_case(le::break_point_kind::slope, 0);
  const auto g = bpg::evaluate(c, c.x, 1, false, true);
  bpg::host_vector V(c.n * c.n), r(c.n);
  for (int j = 0; j < c.n; ++j) {
    const double a = c.z[j] - c.z0;
    r[j] = c.x[5 + j] - c.x[0] - a * c.x[1];
    for (int l = 0; l < c.n; ++l) {
      const double b = c.z[l] - c.z0;
      V[j * c.n + l] = c.x[2] + (a + b) * c.x[3] + a * b * c.x[4] + (j == l ? c.x[5 + c.n + j] : 0.0);
    }
  }
  bpg::cholesky(V, c.n);
  bpg::solve(V, c.n, r, true);
  double worst = 0.0;
  for (int j = 0; j < c.n; ++j) worst = std::max(worst, std::abs(g[1 + 5 + j] + r[j]));
  CHECK(worst <= bpg::bound_sum);
  CHECK(bpg::difference_error(c, 1, false, 1e-5) <= bpg::bound_diff);
  MESSAGE("MEASURE K = 0, derivative in y: " << worst);
}

TEST_CASE("break_point gradient: refusals") {
  const auto all_nan = [](const bpg::host_vector& g) {
    return std::all_of(g.begin(), g.end(), [](double v) { return std::isnan(v); });
  };
  const auto c = bpg::make_case(le::break_point_kind::jump, 1);
  CHECK(all_nan(bpg::evaluate(c, c.x, 0, false, true)));
  auto no_nodes = c;
  no_nodes.node_x.clear();
  no_nodes.node_lw.clear();
  no_nodes.node_interval.clear();
  CHECK(all_nan(bpg::evaluate(no_nodes, c.x, 2, false, true)));
  auto x = c.x;
  x[c.p0 + le::detail::break_point_sym_index(3, 3)] = 0.0;
  for (int h = 0; h < 3; ++h) x[c.p0 + le::detail::break_point_sym_index(3, h)] = 0.0;
  CHECK(all_nan(bpg::evaluate(c, x, 2, false, true)));
}
