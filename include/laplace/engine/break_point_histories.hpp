#pragma once

// Exact and merged-history quadrature for the marginal log-density and order
// probability of one subject with Gaussian rows and random break-points
// (laplace::engine).

#include <laplace/core/config.hpp>
#include <laplace/engine/break_point_nodes.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>

namespace laplace::engine {

/**
 * \ingroup engine_break_point
 * \brief Kind of change occurring at each break-point.
 *
 * `slope` changes the slope by \f$d_k\f$ (\f$n_d = 1\f$), `jump` adds a level jump \f$g_k\f$
 * (\f$n_d = 1\f$), and `slope_and_jump` includes both \f$d_k\f$ and \f$g_k\f$ (\f$n_d = 2\f$).
 *
 * \see break_point_effect_count(), break_point_subject
 */
enum class break_point_kind : int { slope = 0, jump = 1, slope_and_jump = 2 };

/**
 * \ingroup engine_break_point
 * \brief Returns the number of linear effects \f$n_d\f$ per break-point for `kind`.
 * \param kind Break-point kind.
 * \return `1` for `slope` or `jump`, `2` for `slope_and_jump`.
 */
LAPLACE_HD int break_point_effect_count(break_point_kind kind) {
  return kind == break_point_kind::slope_and_jump ? 2 : 1;
}

/**
 * \ingroup engine_break_point
 * \brief Data and Gaussian prior of one subject with random break-points.
 *
 * The rows `z[0..n_rows-1]`, `y[0..n_rows-1]`, and `variance[0..n_rows-1]` are ordered by
 * non-decreasing `z`. The prior vector \f$x = (v, s, \mathrm{block}_1, \dots, \mathrm{block}_K)\f$
 * has dimension \f$p_0 = 2 + (n_d + 1) K\f$, with `mean` of length \f$p_0\f$ and `covariance`
 * packed by rows of the lower triangle (\f$(i, j)\f$ with \f$i \ge j\f$ at \f$i(i+1)/2 + j\f$).
 *
 * \see break_point_kind, break_point_histories_log_density(), break_point_histories_log_order_probability()
 */
struct break_point_subject {
  /// Kind of break-point effect.
  break_point_kind kind = break_point_kind::slope;
  /// Number of break-points \f$K \ge 0\f$.
  int n_break_points = 0;
  /// Number of observation rows \f$n \ge 0\f$.
  int n_rows = 0;
  /// Centering point \f$z_0\f$ for the baseline level and slope.
  double z0 = 0.0;
  /// Sorted values of the explanatory variable (length `n_rows`).
  const double* z = nullptr;
  /// Observed responses (length `n_rows`).
  const double* y = nullptr;
  /// Observation variances (length `n_rows`).
  const double* variance = nullptr;
  /// Prior mean of \f$x\f$ (length \f$p_0\f$).
  const double* mean = nullptr;
  /// Prior covariance of \f$x\f$, packed lower triangle (length \f$p_0(p_0+1)/2\f$).
  const double* covariance = nullptr;
};

namespace detail {

LAPLACE_HD double break_point_quiet_nan() { return Kokkos::bit_cast<double>(std::uint64_t{0x7ff8000000000000ULL}); }

LAPLACE_HD double break_point_neg_inf() { return Kokkos::bit_cast<double>(std::uint64_t{0xfff0000000000000ULL}); }

LAPLACE_HD int break_point_sym_index(int i, int j) {
  return i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i;
}

LAPLACE_HD int break_point_packed_size(int p) { return p * (p + 1) / 2; }

LAPLACE_HD std::size_t break_point_component_stride(int p0) {
  return static_cast<std::size_t>(1 + p0 + break_point_packed_size(p0));
}

// Updates one component (l, m, V) of dimension p with observation row j.
// Returns false if the predictive variance S is not positive.
LAPLACE_HD bool break_point_row_step(double* comp, int p, double z_j, double y_j, double var_j, double z0,
                                     double* vec) {
  constexpr double log_2pi = 1.837877066409345483560659472811235279;
  double* m = comp + 1;
  double* V = comp + 1 + p;
  const double a = z_j - z0;

  for (int i = 0; i < p; ++i) {
    vec[i] = V[break_point_sym_index(i, 0)] + a * V[break_point_sym_index(i, 1)];
  }
  const double t = vec[0] + a * vec[1];
  const double e = y_j - m[0] - a * m[1];
  const double S = var_j + t;
  if (!(S > 0.0)) return false;

  comp[0] -= 0.5 * (e * e / S + Kokkos::log(S) + log_2pi);
  const double e_over_S = e / S;
  const double inv_S = 1.0 / S;
  for (int i = 0; i < p; ++i) m[i] += vec[i] * e_over_S;
  for (int i = 0; i < p; ++i) {
    const int row_off = i * (i + 1) / 2;
    const double ui = vec[i] * inv_S;
    for (int h = 0; h <= i; ++h) V[row_off + h] -= ui * vec[h];
  }
  return true;
}

// Computes only the updated log weight of an arrival of psi_{k+1} at x_q with log weight lw.
// Returns false if the variance of psi_{k+1} is not positive.
LAPLACE_HD bool break_point_arrival_log_weight(const double* src, int p, int nd, double x_q, double lw,
                                               double& out_l) {
  constexpr double log_2pi = 1.837877066409345483560659472811235279;
  const double* m = src + 1;
  const double* V = src + 1 + p;
  const int c = 2 + nd;
  const double s2 = V[break_point_sym_index(c, c)];
  if (!(s2 > 0.0)) return false;
  const double e = x_q - m[c];
  out_l = src[0] + lw - 0.5 * (e * e / s2 + Kokkos::log(s2) + log_2pi);
  return true;
}

// Linear combination defining new index i in terms of old indices (at most 3) after dropping block_{k+1}.
LAPLACE_HD int break_point_arrival_terms(break_point_kind kind, int nd, double alpha, int i, int* idx, double* coef) {
  if (i == 0) {
    if (kind == break_point_kind::slope) {
      idx[0] = 0;
      coef[0] = 1.0;
      idx[1] = 2;
      coef[1] = alpha;
      return 2;
    }
    if (kind == break_point_kind::jump) {
      idx[0] = 0;
      coef[0] = 1.0;
      idx[1] = 2;
      coef[1] = 1.0;
      return 2;
    }
    idx[0] = 0;
    coef[0] = 1.0;
    idx[1] = 2;
    coef[1] = alpha;
    idx[2] = 3;
    coef[2] = 1.0;
    return 3;
  }
  if (i == 1) {
    if (kind == break_point_kind::jump) {
      idx[0] = 1;
      coef[0] = 1.0;
      return 1;
    }
    idx[0] = 1;
    coef[0] = 1.0;
    idx[1] = 2;
    coef[1] = 1.0;
    return 2;
  }
  idx[0] = i + nd + 1;
  coef[0] = 1.0;
  return 1;
}

// Full arrival step: conditions src (dimension p) on psi_{k+1} = x_q, applies the line change,
// drops block_{k+1}, and writes the resulting component (dimension p - nd - 1) into dst.
LAPLACE_HD bool break_point_arrival(const double* src, int p, break_point_kind kind, int nd, double z0, double x_q,
                                    double lw, double* dst, double* vec) {
  constexpr double log_2pi = 1.837877066409345483560659472811235279;
  const double* m = src + 1;
  const double* V = src + 1 + p;
  const int c = 2 + nd;
  const double s2 = V[break_point_sym_index(c, c)];
  if (!(s2 > 0.0)) return false;

  const double e = x_q - m[c];
  const double inv_s2 = 1.0 / s2;
  dst[0] = src[0] + lw - 0.5 * (e * e * inv_s2 + Kokkos::log(s2) + log_2pi);

  // Store V(r, c) / s2 in vec[r] for reuse in conditional mean and covariance.
  for (int r = 0; r < p; ++r) vec[r] = V[break_point_sym_index(r, c)] * inv_s2;

  const int p_next = p - (nd + 1);
  double* m_dst = dst + 1;
  double* V_dst = dst + 1 + p_next;
  const double alpha = z0 - x_q;

  int idx_i[3];
  double coef_i[3];
  int idx_j[3];
  double coef_j[3];

  for (int i = 0; i < p_next; ++i) {
    const int li = break_point_arrival_terms(kind, nd, alpha, i, idx_i, coef_i);
    double mi = 0.0;
    for (int a = 0; a < li; ++a) {
      const int r = idx_i[a];
      mi += coef_i[a] * (m[r] + vec[r] * e);
    }
    m_dst[i] = mi;

    const int row_off = i * (i + 1) / 2;
    for (int j = 0; j <= i; ++j) {
      const int lj = break_point_arrival_terms(kind, nd, alpha, j, idx_j, coef_j);
      double vij = 0.0;
      for (int a = 0; a < li; ++a) {
        const int r1 = idx_i[a];
        const double ca = coef_i[a];
        const double v1c = vec[r1];
        for (int b = 0; b < lj; ++b) {
          const int r2 = idx_j[b];
          const double C12 = V[break_point_sym_index(r1, r2)] - v1c * V[break_point_sym_index(r2, c)];
          vij += ca * coef_j[b] * C12;
        }
      }
      V_dst[row_off + j] = vij;
    }
  }
  return true;
}

template <bool WithRows>
LAPLACE_HD double break_point_histories_run(const break_point_subject& u, const break_point_nodes& nodes,
                                            int n_normals, double* work, int* index) {
  constexpr double log_half = -0.693147180559945309417232121458176568;
  const int K = u.n_break_points;
  const int n = u.n_rows;
  const int n_nodes = nodes.n_nodes;
  if (n_normals < 1 || K < 0 || n < 0 || (K > 0 && n_nodes < 1)) return break_point_quiet_nan();

  const int nd = break_point_effect_count(u.kind);
  const int p0 = 2 + (nd + 1) * K;
  const std::size_t stride = break_point_component_stride(p0);
  const std::size_t n_hist = n_nodes > 0 ? static_cast<std::size_t>(n_nodes) : std::size_t{1};
  const std::size_t layer_comps = n_hist * static_cast<std::size_t>(n_normals);

  double* cur = work;
  double* nxt = cur + layer_comps * stride;
  double* logs = nxt + layer_comps * stride;
  double* vec = logs + layer_comps;
  double* scratch = vec + static_cast<std::size_t>(p0);

  int* cur_count = index;
  int* nxt_count = index + n_hist;

  // Stage 0: one history at slot 0 with one component from the prior.
  cur[0] = 0.0;
  for (int i = 0; i < p0; ++i) cur[1 + i] = u.mean[i];
  const int packed0 = break_point_packed_size(p0);
  for (int i = 0; i < packed0; ++i) cur[1 + p0 + i] = u.covariance[i];

  for (int k = 0; k <= K; ++k) {
    const int p = 2 + (nd + 1) * (K - k);
    const int p_next = p - (nd + 1);

    if (k < K) {
      for (int q = 0; q < n_nodes; ++q) nxt_count[q] = 0;
    }

    int q = 0;
    for (int j = 0; j <= n; ++j) {
      if (k < K) {
        while (q < n_nodes && nodes.interval[q] == j) {
          // First pass: collect arrival log weights across all live source components.
          int N = 0;
          if (k == 0) {
            double l_new = 0.0;
            if (!break_point_arrival_log_weight(cur, p, nd, nodes.x[q], nodes.log_weight[q], l_new)) {
              return break_point_quiet_nan();
            }
            logs[N++] = l_new;
          } else {
            for (int h = 0; h <= q; ++h) {
              const int cnt = cur_count[h];
              if (cnt <= 0) continue;
              const double lw = nodes.log_weight[q] + (h == q ? log_half : 0.0);
              const double* h_base = cur + static_cast<std::size_t>(h) * static_cast<std::size_t>(n_normals) * stride;
              for (int r = 0; r < cnt; ++r) {
                double l_new = 0.0;
                if (!break_point_arrival_log_weight(h_base + static_cast<std::size_t>(r) * stride, p, nd, nodes.x[q],
                                                    lw, l_new)) {
                  return break_point_quiet_nan();
                }
                logs[N++] = l_new;
              }
            }
          }

          double* q_dst_base = nxt + static_cast<std::size_t>(q) * static_cast<std::size_t>(n_normals) * stride;
          if (N == 0) {
            nxt_count[q] = 0;
          } else if (N <= n_normals) {
            int out_r = 0;
            if (k == 0) {
              if (!break_point_arrival(cur, p, u.kind, nd, u.z0, nodes.x[q], nodes.log_weight[q], q_dst_base, vec)) {
                return break_point_quiet_nan();
              }
              out_r = 1;
            } else {
              for (int h = 0; h <= q; ++h) {
                const int cnt = cur_count[h];
                if (cnt <= 0) continue;
                const double lw = nodes.log_weight[q] + (h == q ? log_half : 0.0);
                const double* h_base =
                    cur + static_cast<std::size_t>(h) * static_cast<std::size_t>(n_normals) * stride;
                for (int r = 0; r < cnt; ++r) {
                  if (!break_point_arrival(h_base + static_cast<std::size_t>(r) * stride, p, u.kind, nd, u.z0,
                                           nodes.x[q], lw, q_dst_base + static_cast<std::size_t>(out_r) * stride,
                                           vec)) {
                    return break_point_quiet_nan();
                  }
                  ++out_r;
                }
              }
            }
            nxt_count[q] = out_r;
          } else {
            // Merge N > R components into at most R groups by equal-mass quantile labels.
            double top = logs[0];
            if (!(top == top)) return break_point_quiet_nan();
            for (int t = 1; t < N; ++t) {
              if (!(logs[t] == logs[t])) return break_point_quiet_nan();
              if (logs[t] > top) top = logs[t];
            }
            double T = 0.0;
            for (int t = 0; t < N; ++t) T += Kokkos::exp(logs[t] - top);

            if (!(T > 0.0)) {
              nxt_count[q] = 0;
            } else {
              double running = 0.0;
              double W = 0.0;
              int open_label = -1;
              int written = 0;
              double* dst_comp = nullptr;
              int t = 0;

              for (int h = 0; h <= q; ++h) {
                const int cnt = cur_count[h];
                if (cnt <= 0) continue;
                const double lw = nodes.log_weight[q] + (h == q ? log_half : 0.0);
                const double* h_base =
                    cur + static_cast<std::size_t>(h) * static_cast<std::size_t>(n_normals) * stride;
                for (int r = 0; r < cnt; ++r) {
                  const double w = Kokkos::exp(logs[t] - top);
                  ++t;
                  running += w;
                  int label = static_cast<int>(running / T * static_cast<double>(n_normals) - 1e-9);
                  if (label < 0) label = 0;
                  if (label >= n_normals) label = n_normals - 1;
                  if (w == 0.0) continue;

                  const double* src_comp = h_base + static_cast<std::size_t>(r) * stride;
                  if (label != open_label) {
                    if (open_label != -1) {
                      dst_comp[0] = top + Kokkos::log(W);
                    }
                    open_label = label;
                    dst_comp = q_dst_base + static_cast<std::size_t>(written) * stride;
                    ++written;
                    if (!break_point_arrival(src_comp, p, u.kind, nd, u.z0, nodes.x[q], lw, dst_comp, vec)) {
                      return break_point_quiet_nan();
                    }
                    W = w;
                  } else {
                    if (!break_point_arrival(src_comp, p, u.kind, nd, u.z0, nodes.x[q], lw, scratch, vec)) {
                      return break_point_quiet_nan();
                    }
                    W += w;
                    const double a = w / W;
                    const double b = a * (1.0 - a);
                    double* m_dst = dst_comp + 1;
                    double* V_dst = dst_comp + 1 + p_next;
                    const double* m_new = scratch + 1;
                    const double* V_new = scratch + 1 + p_next;
                    for (int i = 0; i < p_next; ++i) {
                      vec[i] = m_new[i] - m_dst[i];
                      m_dst[i] += a * vec[i];
                    }
                    for (int i = 0; i < p_next; ++i) {
                      const int row_off = i * (i + 1) / 2;
                      const double di = vec[i];
                      for (int col = 0; col <= i; ++col) {
                        const int pos = row_off + col;
                        V_dst[pos] += a * (V_new[pos] - V_dst[pos]) + b * di * vec[col];
                      }
                    }
                  }
                }
              }
              if (open_label != -1) {
                dst_comp[0] = top + Kokkos::log(W);
              }
              nxt_count[q] = written;
            }
          }
          ++q;
        }
      }

      if constexpr (WithRows) {
        if (j < n) {
          if (k == 0) {
            if (!break_point_row_step(cur, p, u.z[j], u.y[j], u.variance[j], u.z0, vec)) {
              return break_point_quiet_nan();
            }
          } else {
            for (int h = 0; h < n_nodes && nodes.interval[h] <= j; ++h) {
              const int cnt = cur_count[h];
              if (cnt <= 0) continue;
              double* h_base = cur + static_cast<std::size_t>(h) * static_cast<std::size_t>(n_normals) * stride;
              for (int r = 0; r < cnt; ++r) {
                if (!break_point_row_step(h_base + static_cast<std::size_t>(r) * stride, p, u.z[j], u.y[j],
                                          u.variance[j], u.z0, vec)) {
                  return break_point_quiet_nan();
                }
              }
            }
          }
        }
      }
    }

    if (k < K) {
      double* tmp_w = cur;
      cur = nxt;
      nxt = tmp_w;
      int* tmp_i = cur_count;
      cur_count = nxt_count;
      nxt_count = tmp_i;
    }
  }

  // Final log-sum-exp over all live components of stage K.
  if (K == 0) return cur[0];

  double max_l = break_point_neg_inf();
  bool any = false;
  for (int h = 0; h < n_nodes; ++h) {
    const int cnt = cur_count[h];
    if (cnt <= 0) continue;
    const double* h_base = cur + static_cast<std::size_t>(h) * static_cast<std::size_t>(n_normals) * stride;
    for (int r = 0; r < cnt; ++r) {
      const double lv = h_base[static_cast<std::size_t>(r) * stride];
      if (!(lv == lv)) return break_point_quiet_nan();
      if (!any || lv > max_l) {
        max_l = lv;
        any = true;
      }
    }
  }
  if (!any || max_l == break_point_neg_inf()) return break_point_neg_inf();

  double sum = 0.0;
  for (int h = 0; h < n_nodes; ++h) {
    const int cnt = cur_count[h];
    if (cnt <= 0) continue;
    const double* h_base = cur + static_cast<std::size_t>(h) * static_cast<std::size_t>(n_normals) * stride;
    for (int r = 0; r < cnt; ++r) {
      sum += Kokkos::exp(h_base[static_cast<std::size_t>(r) * stride] - max_l);
    }
  }
  return max_l + Kokkos::log(sum);
}

}  // namespace detail

/**
 * \ingroup engine_break_point
 * \brief Returns the required `work` buffer length in `double` elements for the break-point histories recursion.
 *
 * Reserves two layers of `n_nodes * n_normals` components (at least one history slot when `n_nodes == 0`),
 * `n_nodes * n_normals` log weights, a vector of length \f$p_0\f$, and one scratch component for merges.
 *
 * \param kind Break-point kind.
 * \param n_break_points Number of break-points \f$K \ge 0\f$.
 * \param n_nodes Number of quadrature nodes.
 * \param n_normals Maximum number of normal components retained per history (\f$R \ge 1\f$).
 * \return Number of `double` elements required in `work`.
 */
LAPLACE_HD std::size_t break_point_histories_work_size(break_point_kind kind, int n_break_points, int n_nodes,
                                                       int n_normals) {
  if (n_break_points < 0 || n_normals < 1 || (n_break_points > 0 && n_nodes < 1)) return 0;
  const int nd = break_point_effect_count(kind);
  const int p0 = 2 + (nd + 1) * n_break_points;
  const std::size_t stride = detail::break_point_component_stride(p0);
  const std::size_t n_hist = n_nodes > 0 ? static_cast<std::size_t>(n_nodes) : std::size_t{1};
  const std::size_t layer_comps = n_hist * static_cast<std::size_t>(n_normals);
  return (2 * layer_comps + 1) * stride + layer_comps + static_cast<std::size_t>(p0);
}

/**
 * \ingroup engine_break_point
 * \brief Returns the required `index` buffer length in `int` elements for the break-point histories recursion.
 * \param n_nodes Number of quadrature nodes.
 * \return Number of `int` elements required in `index`.
 */
LAPLACE_HD std::size_t break_point_histories_index_size(int n_nodes) {
  const std::size_t n_hist = n_nodes > 0 ? static_cast<std::size_t>(n_nodes) : std::size_t{1};
  return 2 * n_hist;
}

/**
 * \ingroup engine_break_point
 * \brief Evaluates the marginal log-density of one subject with random break-points by history quadrature.
 *
 * Integrates the linear Gaussian effects in closed form along the sorted rows and the ordered break-points
 * \f$\psi_1 < \dots < \psi_K\f$ over the quadrature nodes, merging histories when more than `n_normals`
 * components reach a node. Returns quiet NaN if `n_normals < 1`, `nodes.n_nodes < 1` while \f$K > 0\f$,
 * or a break-point variance encountered at an arrival is not positive.
 *
 * \param u Subject data and Gaussian prior.
 * \param nodes Quadrature nodes on the integration range.
 * \param n_normals Maximum number of normal components per history (\f$R \ge 1\f$).
 * \param work Caller-supplied scratch array of length at least break_point_histories_work_size().
 * \param index Caller-supplied scratch array of length at least break_point_histories_index_size().
 * \return Log of the integrated joint density over \f$\psi_1 < \dots < \psi_K\f$.
 */
LAPLACE_HD double break_point_histories_log_density(const break_point_subject& u, const break_point_nodes& nodes,
                                                    int n_normals, double* work, int* index) {
  return detail::break_point_histories_run<true>(u, nodes, n_normals, work, index);
}

/**
 * \ingroup engine_break_point
 * \brief Evaluates the log probability that \f$\mathrm{lo} < \psi_1 < \dots < \psi_K < \mathrm{hi}\f$.
 *
 * Runs the same history recursion as break_point_histories_log_density() without the observation row steps.
 * Returns quiet NaN under the same invalid-input conditions.
 *
 * \param u Subject prior specification.
 * \param nodes Quadrature nodes on the integration range.
 * \param n_normals Maximum number of normal components per history (\f$R \ge 1\f$).
 * \param work Caller-supplied scratch array of length at least break_point_histories_work_size().
 * \param index Caller-supplied scratch array of length at least break_point_histories_index_size().
 * \return Log of the prior order probability on the integration range.
 */
LAPLACE_HD double break_point_histories_log_order_probability(const break_point_subject& u,
                                                              const break_point_nodes& nodes, int n_normals,
                                                              double* work, int* index) {
  return detail::break_point_histories_run<false>(u, nodes, n_normals, work, index);
}

}  // namespace laplace::engine
