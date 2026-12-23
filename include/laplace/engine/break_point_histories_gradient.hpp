#pragma once

// Gradient of the merged-history log-density and order probability of one
// subject with random break-points, by an adjoint pass (laplace::engine).

#include <laplace/core/config.hpp>
#include <laplace/engine/break_point_histories.hpp>
#include <laplace/engine/break_point_nodes.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace laplace::engine {

/**
 * \ingroup engine_break_point
 * \brief Outputs of the gradient functions of one subject, in arrays given by the caller.
 *
 * With \f$p_0 = 2 + (n_d + 1) K\f$ the dimension of the effects and \f$n\f$ the number of rows.
 *
 * \see break_point_histories_log_density_gradient(), break_point_histories_log_order_probability_gradient()
 */
struct break_point_gradient {
  /// Derivative in `break_point_subject::mean` (length \f$p_0\f$).
  double* mean = nullptr;
  /// Derivative in the packed entries of `break_point_subject::covariance` (length \f$p_0(p_0+1)/2\f$). An
  /// entry off the diagonal stands for the two symmetric entries of the matrix, which move together.
  double* covariance = nullptr;
  /// Derivative in the responses `y` (length \f$n\f$); not written for the order probability.
  double* y = nullptr;
  /// Derivative in the observation variances (length \f$n\f$); not written for the order probability.
  double* variance = nullptr;
};

namespace detail {

// Undoes row j on one component and carries its adjoint (lb, mb, Vb) back through the row.
// Vb is symmetric, stored as its lower triangle: dF = sum over all (i, h) of Vb(i, h) dV(i, h).
LAPLACE_HD void break_point_row_adjoint(double* comp, double* adj, int p, double z_j, double z0, const double* tape,
                                        double* vec, double& y_bar, double& variance_bar) {
  constexpr double log_2pi = 1.837877066409345483560659472811235279;
  const double* u = tape;
  const double e = tape[p];
  const double S = tape[p + 1];
  const double a[2] = {1.0, z_j - z0};
  double* mb = adj + 1;
  double* Vb = adj + 1 + p;
  double* ub = vec;

  double q1 = 0.0;
  double q2 = 0.0;
  for (int i = 0; i < p; ++i) {
    double ci = 0.0;
    for (int h = 0; h < p; ++h) ci += Vb[break_point_sym_index(i, h)] * u[h];
    ub[i] = (mb[i] * e - 2.0 * ci) / S;
    q1 += mb[i] * u[i];
    q2 += u[i] * ci;
  }
  const double r = e / S;
  const double S_bar = 0.5 * adj[0] * (r * r - 1.0 / S) + (q2 / S - q1 * r) / S;
  const double e_bar = q1 / S - adj[0] * r;
  y_bar += e_bar;
  variance_bar += S_bar;
  mb[0] -= e_bar * a[0];
  mb[1] -= e_bar * a[1];
  for (int h = 0; h < 2; ++h) {
    for (int i = h; i < p; ++i) {
      double add = 0.5 * ub[i] * a[h];
      if (i < 2) add += (0.5 * ub[h] + S_bar * a[h]) * a[i];
      Vb[break_point_sym_index(i, h)] += add;
    }
  }

  double* m = comp + 1;
  double* V = comp + 1 + p;
  comp[0] += 0.5 * (e * r + Kokkos::log(S) + log_2pi);
  for (int i = 0; i < p; ++i) {
    m[i] -= u[i] * r;
    const double ui = u[i] / S;
    for (int h = 0; h <= i; ++h) V[break_point_sym_index(i, h)] += ui * u[h];
  }
}

// Carries the adjoint of a merged group back to one of its arrivals and through that arrival's conditioning.
// `vec` holds 8 vectors of length p; `scratch` one component.
LAPLACE_HD void break_point_arrival_adjoint(const double* src, int p, break_point_kind kind, int nd, double z0,
                                            double x_q, double lw, const double* group, const double* group_adj,
                                            double* src_adj, double* scratch, double* vec) {
  double* kap = vec;
  if (!break_point_arrival(src, p, kind, nd, z0, x_q, lw, scratch, kap)) return;
  const double w = Kokkos::exp(scratch[0] - group[0]);
  if (!(w > 0.0)) return;

  const int c = 2 + nd;
  const int p_next = p - (nd + 1);
  const double alpha = z0 - x_q;
  const double* m = src + 1;
  const double s2 = (src + 1 + p)[break_point_sym_index(c, c)];
  const double e = x_q - m[c];
  const double* Mb = group_adj + 1;
  const double* Cb = group_adj + 1 + p_next;
  double* mh = vec + p;
  double* g = vec + 2 * p;
  double* d = vec + 3 * p;
  double* Cd = vec + 4 * p;
  double* ak = vec + 5 * p;

  // Merging: log weight, mean and covariance of the group as functions of this arrival.
  for (int i = 0; i < p_next; ++i) d[i] = scratch[1 + i] - group[1 + i];
  double lb = group_adj[0];
  for (int i = 0; i < p_next; ++i) {
    double s = 0.0;
    for (int h = 0; h < p_next; ++h) {
      const int at = break_point_sym_index(i, h);
      s += Cb[at] * d[h];
      lb += Cb[at] * (scratch[1 + p_next + at] - group[1 + p_next + at]);
    }
    Cd[i] = s;
    lb += (Mb[i] + s) * d[i];
  }
  lb *= w;

  // Conditioning on the break-point and change of the line, a linear map A with at most 3 entries a row.
  double* mb_src = src_adj + 1;
  double* Vb_src = src_adj + 1 + p;
  int idx_i[3];
  int idx_h[3];
  double coef_i[3];
  double coef_h[3];
  for (int i = 0; i < p; ++i) mh[i] = g[i] = 0.0;
  for (int i = 0; i < p_next; ++i) {
    const int li = break_point_arrival_terms(kind, nd, alpha, i, idx_i, coef_i);
    double s = 0.0;
    for (int t = 0; t < li; ++t) s += coef_i[t] * kap[idx_i[t]];
    ak[i] = s;
  }
  for (int i = 0; i < p_next; ++i) {
    const int li = break_point_arrival_terms(kind, nd, alpha, i, idx_i, coef_i);
    const double mbi = w * (Mb[i] + 2.0 * Cd[i]);
    double s = 0.0;
    for (int h = 0; h < p_next; ++h) {
      const double cb = w * Cb[break_point_sym_index(i, h)];
      s += cb * ak[h];
      const int lh = break_point_arrival_terms(kind, nd, alpha, h, idx_h, coef_h);
      for (int t = 0; t < li; ++t) {
        for (int r = 0; r < lh; ++r) {
          if (idx_i[t] >= idx_h[r]) Vb_src[break_point_sym_index(idx_i[t], idx_h[r])] += coef_i[t] * coef_h[r] * cb;
        }
      }
    }
    for (int t = 0; t < li; ++t) {
      mh[idx_i[t]] += coef_i[t] * mbi;
      g[idx_i[t]] += coef_i[t] * s;
    }
  }

  double kap_g = 0.0;
  double kap_kapb = 0.0;
  double mh_kap = 0.0;
  for (int r = 0; r < p; ++r) {
    mb_src[r] += mh[r];
    if (r == c) continue;
    const double kapb = mh[r] * e - 2.0 * s2 * g[r];
    kap_g += kap[r] * g[r];
    kap_kapb += kap[r] * kapb;
    mh_kap += mh[r] * kap[r];
    Vb_src[break_point_sym_index(r, c)] += 0.5 * kapb / s2;
  }
  const double v = e / s2;
  src_adj[0] += lb;
  mb_src[c] += lb * v - mh_kap;
  Vb_src[break_point_sym_index(c, c)] += 0.5 * lb * (v * v - 1.0 / s2) - kap_g - kap_kapb / s2;
}

LAPLACE_HD double break_point_gradient_fill(const break_point_gradient& out, int p0, int n, bool with_rows,
                                            double value, double fill) {
  const int packed = break_point_packed_size(p0);
  for (int i = 0; i < p0; ++i) out.mean[i] = fill;
  for (int i = 0; i < packed; ++i) out.covariance[i] = fill;
  if (with_rows) {
    for (int j = 0; j < n; ++j) out.y[j] = out.variance[j] = fill;
  }
  return value;
}

template <bool WithRows>
LAPLACE_HD double break_point_gradient_run(const break_point_subject& u, const break_point_nodes& nodes,
                                           int n_normals, double* work, int* index,
                                           const break_point_gradient& out) {
  constexpr double log_half = -0.693147180559945309417232121458176568;
  constexpr double log_2pi = 1.837877066409345483560659472811235279;
  const int K = u.n_break_points;
  const int n = u.n_rows;
  const int R = n_normals;
  if (K < 0 || n < 0) return break_point_quiet_nan();
  const int nd = break_point_effect_count(u.kind);
  const int p0 = 2 + (nd + 1) * K;
  const auto refuse = [&]() {
    return break_point_gradient_fill(out, p0, n, WithRows, break_point_quiet_nan(), break_point_quiet_nan());
  };
  if (R < 1 || (K > 0 && nodes.n_nodes < 1)) return refuse();

  const int Q = nodes.n_nodes > 0 ? nodes.n_nodes : 1;
  const std::size_t stride = break_point_component_stride(p0);
  const std::size_t layer = static_cast<std::size_t>(Q) * static_cast<std::size_t>(R);
  const std::size_t stages = static_cast<std::size_t>(K) + 1;
  const std::size_t tape_block = static_cast<std::size_t>(p0) + 2;
  double* state = work;
  double* adj = state + stages * layer * stride;
  double* logs = adj + 2 * layer * stride;
  double* vec = logs + layer;
  double* scratch = vec + 8 * static_cast<std::size_t>(p0);
  double* tape = scratch + stride;
  int* count = index;
  int* start = index + stages * static_cast<std::size_t>(Q);

  const auto slot = [&](int q, int r) { return static_cast<std::size_t>(q) * static_cast<std::size_t>(R) + r; };
  const auto component = [&](int k, int q, int r) { return state + (k * layer + slot(q, r)) * stride; };
  const auto adjoint = [&](int k, int q, int r) { return adj + ((k % 2) * layer + slot(q, r)) * stride; };
  const auto row_tape = [&](int k, int q, int r, int j) {
    return tape + ((k * layer + slot(q, r)) * static_cast<std::size_t>(n) + j) * tape_block;
  };
  const auto arrival_log_weight = [&](int k, int q, int h) {
    return nodes.log_weight[q] + (k > 0 && h == q ? log_half : 0.0);
  };
  // Nodes whose histories have seen row j at stage k are 0..active - 1.
  const auto active_nodes = [&](int k, int j) {
    if (k == 0) return 1;
    int h = 0;
    while (h < Q && nodes.interval[h] <= j) ++h;
    return h;
  };

  for (std::size_t i = 0; i < stages * static_cast<std::size_t>(Q); ++i) count[i] = 0;
  count[0] = 1;
  state[0] = 0.0;
  for (int i = 0; i < p0; ++i) state[1 + i] = u.mean[i];
  for (int i = 0; i < break_point_packed_size(p0); ++i) state[1 + p0 + i] = u.covariance[i];

  // Forward pass: the arithmetic of break_point_histories_run, keeping every stage, the rows and the groups.
  for (int k = 0; k <= K; ++k) {
    const int p = 2 + (nd + 1) * (K - k);
    const int p_next = p - (nd + 1);
    const int* count_k = count + static_cast<std::size_t>(k) * Q;
    int q = 0;
    for (int j = 0; j <= n; ++j) {
      while (k < K && q < Q && nodes.interval[q] == j) {
        const int h_last = k == 0 ? 0 : q;
        int N = 0;
        for (int h = 0; h <= h_last; ++h) {
          for (int r = 0; r < count_k[h]; ++r) {
            if (!break_point_arrival_log_weight(component(k, h, r), p, nd, nodes.x[q], arrival_log_weight(k, q, h),
                                                logs[N])) {
              return refuse();
            }
            if (!(logs[N] == logs[N])) return refuse();
            ++N;
          }
        }
        double top = break_point_neg_inf();
        for (int t = 0; t < N; ++t) top = logs[t] > top ? logs[t] : top;
        const bool merge = N > R;
        double T = 0.0;
        if (merge) {
          for (int t = 0; t < N; ++t) T += Kokkos::exp(logs[t] - top);
        }
        int* group_start = start + (static_cast<std::size_t>(k) * Q + q) * (static_cast<std::size_t>(R) + 1);
        int written = 0;
        if (!merge || T > 0.0) {
          double running = 0.0;
          double W = 0.0;
          int open_label = -1;
          int t = 0;
          double* dst = nullptr;
          for (int h = 0; h <= h_last; ++h) {
            const double lw = arrival_log_weight(k, q, h);
            for (int r = 0; r < count_k[h]; ++r, ++t) {
              const double* src = component(k, h, r);
              const double w = merge ? Kokkos::exp(logs[t] - top) : 1.0;
              int label = t;
              if (merge) {
                running += w;
                label = static_cast<int>(running / T * static_cast<double>(R) - 1e-9);
                label = label < 0 ? 0 : (label >= R ? R - 1 : label);
                if (w == 0.0) continue;
              }
              if (label != open_label) {
                if (merge && open_label != -1) dst[0] = top + Kokkos::log(W);
                open_label = label;
                group_start[written] = t;
                dst = component(k + 1, q, written);
                ++written;
                if (!break_point_arrival(src, p, u.kind, nd, u.z0, nodes.x[q], lw, dst, vec)) return refuse();
                W = w;
              } else {
                if (!break_point_arrival(src, p, u.kind, nd, u.z0, nodes.x[q], lw, scratch, vec)) return refuse();
                W += w;
                const double a = w / W;
                const double b = a * (1.0 - a);
                for (int i = 0; i < p_next; ++i) {
                  vec[i] = scratch[1 + i] - dst[1 + i];
                  dst[1 + i] += a * vec[i];
                }
                for (int i = 0; i < p_next; ++i) {
                  for (int h2 = 0; h2 <= i; ++h2) {
                    const int at = 1 + p_next + break_point_sym_index(i, h2);
                    dst[at] += a * (scratch[at] - dst[at]) + b * vec[i] * vec[h2];
                  }
                }
              }
            }
          }
          if (merge && open_label != -1) dst[0] = top + Kokkos::log(W);
        }
        group_start[written] = N;
        count[(static_cast<std::size_t>(k) + 1) * Q + q] = written;
        ++q;
      }

      if constexpr (WithRows) {
        if (j < n) {
          const double a = u.z[j] - u.z0;
          const int active = active_nodes(k, j);
          for (int h = 0; h < active; ++h) {
            for (int r = 0; r < count_k[h]; ++r) {
              double* comp = component(k, h, r);
              double* m = comp + 1;
              double* V = comp + 1 + p;
              double* rec = row_tape(k, h, r, j);
              for (int i = 0; i < p; ++i) rec[i] = V[break_point_sym_index(i, 0)] + a * V[break_point_sym_index(i, 1)];
              const double e = u.y[j] - m[0] - a * m[1];
              const double S = u.variance[j] + (rec[0] + a * rec[1]);
              if (!(S > 0.0)) return refuse();
              rec[p] = e;
              rec[p + 1] = S;
              comp[0] -= 0.5 * (e * e / S + Kokkos::log(S) + log_2pi);
              const double e_over_S = e / S;
              const double inv_S = 1.0 / S;
              for (int i = 0; i < p; ++i) {
                m[i] += rec[i] * e_over_S;
                const double ui = rec[i] * inv_S;
                for (int h2 = 0; h2 <= i; ++h2) V[break_point_sym_index(i, h2)] -= ui * rec[h2];
              }
            }
          }
        }
      }
    }
  }

  // Value: log-sum-exp over the last stage.
  const int* count_K = count + static_cast<std::size_t>(K) * Q;
  double top = break_point_neg_inf();
  for (int h = 0; h < Q; ++h) {
    for (int r = 0; r < count_K[h]; ++r) {
      const double l = component(K, h, r)[0];
      if (!(l == l)) return refuse();
      top = l > top ? l : top;
    }
  }
  if (top == break_point_neg_inf()) return break_point_gradient_fill(out, p0, n, WithRows, top, 0.0);
  double sum = 0.0;
  for (int h = 0; h < Q; ++h) {
    for (int r = 0; r < count_K[h]; ++r) sum += Kokkos::exp(component(K, h, r)[0] - top);
  }
  const double value = K == 0 ? top : top + Kokkos::log(sum);
  break_point_gradient_fill(out, p0, n, WithRows, 0.0, 0.0);

  // Backward pass: the components of a stage return to their state at arrival while their adjoints are formed.
  for (int k = K; k >= 0; --k) {
    const int p = 2 + (nd + 1) * (K - k);
    const int* count_k = count + static_cast<std::size_t>(k) * Q;
    double* layer_adj = adjoint(k, 0, 0);
    for (std::size_t i = 0; i < layer * stride; ++i) layer_adj[i] = 0.0;
    if (k == K) {
      for (int h = 0; h < Q; ++h) {
        for (int r = 0; r < count_k[h]; ++r) adjoint(k, h, r)[0] = Kokkos::exp(component(k, h, r)[0] - top) / sum;
      }
    }
    int q = Q - 1;
    for (int j = n; j >= 0; --j) {
      if constexpr (WithRows) {
        if (j < n) {
          const int active = active_nodes(k, j);
          for (int h = 0; h < active; ++h) {
            for (int r = 0; r < count_k[h]; ++r) {
              break_point_row_adjoint(component(k, h, r), adjoint(k, h, r), p, u.z[j], u.z0, row_tape(k, h, r, j),
                                      vec, out.y[j], out.variance[j]);
            }
          }
        }
      }
      for (; k < K && q >= 0 && nodes.interval[q] == j; --q) {
        const int groups = count[(static_cast<std::size_t>(k) + 1) * Q + q];
        if (groups == 0) continue;
        const int* group_start = start + (static_cast<std::size_t>(k) * Q + q) * (static_cast<std::size_t>(R) + 1);
        const int h_last = k == 0 ? 0 : q;
        int t = 0;
        int g = 0;
        for (int h = 0; h <= h_last; ++h) {
          for (int r = 0; r < count_k[h]; ++r, ++t) {
            if (t < group_start[0]) continue;
            while (g + 1 < groups && t >= group_start[g + 1]) ++g;
            break_point_arrival_adjoint(component(k, h, r), p, u.kind, nd, u.z0, nodes.x[q],
                                        arrival_log_weight(k, q, h), component(k + 1, q, g), adjoint(k + 1, q, g),
                                        adjoint(k, h, r), scratch, vec);
          }
        }
      }
    }
  }

  const double* first = adjoint(0, 0, 0);
  for (int i = 0; i < p0; ++i) {
    out.mean[i] = first[1 + i];
    for (int h = 0; h <= i; ++h) {
      const int at = break_point_sym_index(i, h);
      out.covariance[at] = (h == i ? 1.0 : 2.0) * first[1 + p0 + at];
    }
  }
  return value;
}

}  // namespace detail

/**
 * \ingroup engine_break_point
 * \brief Length in `double` elements of the `work` array of the gradient functions.
 *
 * The pass keeps the components of every stage and, for each of them and each row, a vector and two numbers:
 * the length grows as \f$(K + 1)\, Q\, R\, (n\, p_0 + p_0^2 / 2)\f$, with \f$Q\f$ nodes and \f$R\f$ normals.
 *
 * \param kind Break-point kind.
 * \param n_break_points Number of break-points \f$K \ge 0\f$.
 * \param n_rows Number of rows \f$n \ge 0\f$.
 * \param n_nodes Number of quadrature nodes.
 * \param n_normals Maximum number of normal components per history.
 * \return Number of elements, `0` for arguments that the gradient functions refuse.
 */
LAPLACE_HD std::size_t break_point_histories_gradient_work_size(break_point_kind kind, int n_break_points, int n_rows,
                                                                int n_nodes, int n_normals) {
  if (n_break_points < 0 || n_rows < 0 || n_normals < 1 || (n_break_points > 0 && n_nodes < 1)) return 0;
  const std::size_t p0 = 2 + (static_cast<std::size_t>(break_point_effect_count(kind)) + 1) * n_break_points;
  const std::size_t stride = detail::break_point_component_stride(static_cast<int>(p0));
  const std::size_t layer = static_cast<std::size_t>(n_nodes > 0 ? n_nodes : 1) * n_normals;
  const std::size_t stages = static_cast<std::size_t>(n_break_points) + 1;
  return ((stages + 2) * layer + 1) * stride + layer + 8 * p0 + stages * layer * n_rows * (p0 + 2);
}

/**
 * \ingroup engine_break_point
 * \brief Length in `int` elements of the `index` array of the gradient functions.
 * \param n_break_points Number of break-points \f$K \ge 0\f$.
 * \param n_nodes Number of quadrature nodes.
 * \param n_normals Maximum number of normal components per history.
 * \return Number of elements, `0` for negative `n_break_points` or `n_normals < 1`.
 */
LAPLACE_HD std::size_t break_point_histories_gradient_index_size(int n_break_points, int n_nodes, int n_normals) {
  if (n_break_points < 0 || n_normals < 1) return 0;
  const std::size_t Q = n_nodes > 0 ? n_nodes : 1;
  const std::size_t K = n_break_points;
  return (K + 1) * Q + K * Q * (static_cast<std::size_t>(n_normals) + 1);
}

/**
 * \ingroup engine_break_point
 * \brief Value of break_point_histories_log_density() with its gradient in the prior and in the rows.
 *
 * One pass forward and one backward; the cost does not depend on the number of derivatives. The assignment of
 * the components to the merged groups is held fixed in the derivative: the value itself has small jumps where
 * that assignment changes. Without merging the gradient is that of the quadrature sum. Where the value is quiet
 * NaN the outputs are too (they are not written for a negative number of rows or break-points); where it is
 * minus infinity they are zero.
 *
 * \param u Subject data and Gaussian prior.
 * \param nodes Quadrature nodes on the integration range.
 * \param n_normals Maximum number of normal components per history (\f$R \ge 1\f$).
 * \param work Scratch array of length at least break_point_histories_gradient_work_size().
 * \param index Scratch array of length at least break_point_histories_gradient_index_size().
 * \param out Output arrays, all four required.
 * \return The value of break_point_histories_log_density().
 */
LAPLACE_HD double break_point_histories_log_density_gradient(const break_point_subject& u,
                                                             const break_point_nodes& nodes, int n_normals,
                                                             double* work, int* index,
                                                             const break_point_gradient& out) {
  return detail::break_point_gradient_run<true>(u, nodes, n_normals, work, index, out);
}

/**
 * \ingroup engine_break_point
 * \brief Value of break_point_histories_log_order_probability() with its gradient in the mean and the covariance.
 *
 * As break_point_histories_log_density_gradient(), without the rows.
 *
 * \param u Subject prior specification.
 * \param nodes Quadrature nodes on the integration range.
 * \param n_normals Maximum number of normal components per history (\f$R \ge 1\f$).
 * \param work Scratch array of length at least break_point_histories_gradient_work_size().
 * \param index Scratch array of length at least break_point_histories_gradient_index_size().
 * \param out Output arrays; `mean` and `covariance` are required, `y` and `variance` are not used.
 * \return The value of break_point_histories_log_order_probability().
 */
LAPLACE_HD double break_point_histories_log_order_probability_gradient(const break_point_subject& u,
                                                                       const break_point_nodes& nodes, int n_normals,
                                                                       double* work, int* index,
                                                                       const break_point_gradient& out) {
  return detail::break_point_gradient_run<false>(u, nodes, n_normals, work, index, out);
}

}  // namespace laplace::engine
