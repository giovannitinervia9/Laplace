#pragma once

// Law-independent value tables, layout, evaluation, and general row/outer
// accumulation for vector-response units whose parameters read arbitrary
// pointwise nodes (formulas, nested nodes, and smooth_of_value nodes).

#include <laplace/core/config.hpp>
#include <laplace/engine/row_kernels.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace laplace::engine {

namespace detail_vector {

inline constexpr int vector_unit_direction_capacity = 12;

struct unit_value_layout {
  int K = 0;         // derivative order of the pass
  int NB = 0;        // directions of the unit: R predictors, then K channels when the smooth is used
  int n_values = 0;  // R + M.n_nodes
  int n_leaves = 0;  // design entries, then K * row width channel entries
  bool smooth = false;                     // a parameter depends on the smooth node
  bool used[row_value_capacity] = {};      // the value's derivatives are needed
  bool identity[row_value_capacity] = {};  // a node whose inputs are distinct linear predictors
  int size[row_value_capacity] = {};       // number of directions m of the value
  int offset[row_value_capacity] = {};     // start of its table in the table buffer
  signed char dir[row_value_capacity][vector_unit_direction_capacity] = {};
  int table_doubles = 0, work_doubles = 0;
  int sum1[row_param_capacity + 1] = {}, sum2[row_param_capacity + 1] = {};  // running sums of m and m^2 over parameters
};

inline detail_formula_node::formula_data host_formula_data(const row_model_view& M, int index) {
  Kokkos::View<const detail_formula_node::formula_set*, row_model_view::mem, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      d_set(M.formulas, 1);
  Kokkos::View<detail_formula_node::formula_set*, Kokkos::HostSpace> h_set("laplace::engine::host_formula_set", 1);
  Kokkos::deep_copy(h_set, d_set);
  Kokkos::View<const detail_formula_node::formula_data*, row_model_view::mem, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      d_fd(h_set(0).formula + index, 1);
  Kokkos::View<detail_formula_node::formula_data*, Kokkos::HostSpace> h_fd("laplace::engine::host_formula_data", 1);
  Kokkos::deep_copy(h_fd, d_fd);
  return h_fd(0);
}

inline unit_value_layout build_unit_value_layout(const char* who, const row_model_view& M, int P, int K) {
  unit_value_layout Y;
  Y.K = K;
  const int R = M.R;
  Y.n_values = R + M.n_nodes;

  if (M.smooths)
    throw std::invalid_argument(std::string(who) + ": several smooth_of_value nodes with a multivariate distrib are not in this version");
  int node_n_in[row_node_capacity] = {};
  int node_in[row_node_capacity][formula_node_input_capacity] = {};
  for (int k = 0; k < M.n_nodes; ++k) {
    const pointwise_node& nd = M.nodes[k];
    if (nd.kind == pointwise_node_kind::formula) {
      const auto fd = host_formula_data(M, nd.formula);
      node_n_in[k] = fd.n_inputs;
      for (int j = 0; j < fd.n_inputs; ++j) node_in[k][j] = fd.input[j];
    } else {
      const int ni = nd.n_inputs();
      node_n_in[k] = ni;
      for (int j = 0; j < ni; ++j) node_in[k][j] = nd.input[j];
    }
    for (int j = 0; j < node_n_in[k]; ++j) {
      if (node_in[k][j] < 0 || node_in[k][j] >= R + k) {
        throw std::invalid_argument(std::string(who) + ": node " + std::to_string(k) + " input[" + std::to_string(j) +
                                    "] (" + std::to_string(node_in[k][j]) + ") is outside [0, " +
                                    std::to_string(R + k) + ")");
      }
    }
  }

  for (int j = 0; j < P; ++j) {
    const int v = static_cast<int>(M.param_value[j]);
    if (v >= 0 && v < Y.n_values) Y.used[v] = true;
  }
  for (int k = M.n_nodes - 1; k >= 0; --k) {
    if (!Y.used[R + k]) continue;
    for (int j = 0; j < node_n_in[k]; ++j) Y.used[node_in[k][j]] = true;
  }
  Y.smooth = M.smooth_node >= 0 && Y.used[R + M.smooth_node];

  for (int r = 0; r < R; ++r) {
    Y.size[r] = 1;
    Y.dir[r][0] = static_cast<signed char>(r);
  }

  for (int k = 0; k < M.n_nodes; ++k) {
    const int v = R + k;
    if (!Y.used[v]) continue;
    if (k == M.smooth_node) {
      const int u = node_in[k][0];
      const int mu = Y.size[u];
      const int m = mu + K;
      if (m > vector_unit_direction_capacity) {
        throw std::invalid_argument(std::string(who) + ": value " + std::to_string(v) +
                                    " of a vector unit depends on more than " +
                                    std::to_string(vector_unit_direction_capacity) +
                                    " directions (linear predictors and channels of the smooth)");
      }
      for (int a = 0; a < mu; ++a) Y.dir[v][a] = Y.dir[u][a];
      for (int q = 0; q < K; ++q) Y.dir[v][mu + q] = static_cast<signed char>(R + q);
      Y.size[v] = m;
    } else {
      const int n_in = node_n_in[k];
      bool is_id = true;
      for (int a = 0; a < n_in && is_id; ++a) {
        if (node_in[k][a] < 0 || node_in[k][a] >= R) is_id = false;
        for (int b = 0; b < a && is_id; ++b) {
          if (node_in[k][a] == node_in[k][b]) is_id = false;
        }
      }
      if (is_id) {
        if (n_in > vector_unit_direction_capacity) {
          throw std::invalid_argument(std::string(who) + ": value " + std::to_string(v) +
                                      " of a vector unit depends on more than " +
                                      std::to_string(vector_unit_direction_capacity) +
                                      " directions (linear predictors and channels of the smooth)");
        }
        Y.identity[v] = true;
        Y.size[v] = n_in;
        for (int a = 0; a < n_in; ++a) Y.dir[v][a] = static_cast<signed char>(node_in[k][a]);
      } else {
        int m = 0;
        for (int a = 0; a < n_in; ++a) {
          const int u = node_in[k][a];
          for (int b = 0; b < Y.size[u]; ++b) {
            const signed char d = Y.dir[u][b];
            bool seen = false;
            for (int c = 0; c < m; ++c) {
              if (Y.dir[v][c] == d) {
                seen = true;
                break;
              }
            }
            if (!seen) {
              if (m >= vector_unit_direction_capacity) {
                throw std::invalid_argument(std::string(who) + ": value " + std::to_string(v) +
                                            " of a vector unit depends on more than " +
                                            std::to_string(vector_unit_direction_capacity) +
                                            " directions (linear predictors and channels of the smooth)");
              }
              Y.dir[v][m++] = d;
            }
          }
        }
        Y.size[v] = m;
      }
    }
  }

  Y.NB = R + (Y.smooth ? K : 0);
  Y.n_leaves = M.width + (Y.smooth ? K * smooth_of_value_node_type::row_width(M.smooth) : 0);

  int off = 0;
  for (int v = 0; v < Y.n_values; ++v) {
    if (v < R || Y.used[v]) {
      Y.offset[v] = off;
      off += detail_runtime::rt_value_stride(Y.size[v], K);
    } else {
      Y.offset[v] = 0;
    }
  }
  Y.table_doubles = off;

  int max_work = 0;
  for (int k = 0; k < M.n_nodes; ++k) {
    const int v = R + k;
    if (!Y.used[v]) continue;
    int w = 0;
    if (k == M.smooth_node) {
      const int mu = Y.size[node_in[k][0]];
      w = (K + 1) * detail_runtime::rt_value_stride(mu, K) + detail_runtime::rt_chain_work_doubles(3);
    } else {
      const int n = node_n_in[k];
      const int n3 = n > 3 ? n : 3;
      const int m = Y.size[v];
      w = detail_runtime::rt_value_stride(n3, K) + n * detail_runtime::rt_value_stride(m, K) +
          detail_runtime::rt_chain_work_doubles(n3) + detail_node::packed_size(3, 5);
    }
    if (w > max_work) max_work = w;
  }
  Y.work_doubles = max_work;

  Y.sum1[0] = 0;
  Y.sum2[0] = 0;
  for (int j = 0; j < P; ++j) {
    const int mj = Y.size[static_cast<int>(M.param_value[j])];
    Y.sum1[j + 1] = Y.sum1[j] + mj;
    Y.sum2[j + 1] = Y.sum2[j] + mj * mj;
  }
  return Y;
}

inline bool needs_general_route(const row_model_view& M, int P) {
  for (int j = 0; j < P; ++j) {
    const int v = static_cast<int>(M.param_value[j]);
    if (v < M.R) continue;
    const int k = v - M.R;
    if (k >= M.n_nodes) return true;
    const pointwise_node& nd = M.nodes[k];
    if (nd.kind != pointwise_node_kind::link || nd.input[0] < 0 || nd.input[0] >= M.R) return true;
  }
  return false;
}

struct unit_leaves {
  int n;
  int* slot;
  int* base;
  double* value;
};  // slot -1: absent

template <int K>
LAPLACE_HD_NOINLINE void eval_unit_values(const row_model_view& M, const unit_value_layout& Y, int i, const double* xl,
                                          double* val, double* T, double* work, const unit_leaves& lv) {
  const int R = M.R;
  for (int e = 0; e < M.width; ++e) {
    lv.slot[e] = M.design_slot(i, e);
    lv.value[e] = M.design_value(i, e);
    lv.base[e] = M.entry_predictor(e);
  }
  for (int r = 0; r < R; ++r) val[r] = M.has_offset ? M.offset(i, r) : 0.0;
  for (int e = 0; e < M.width; ++e) {
    const int s = lv.slot[e];
    if (s >= 0) val[lv.base[e]] += lv.value[e] * xl[s];
  }
  const int s1 = detail_runtime::rt_value_stride(1, K);
  for (int r = 0; r < R; ++r) {
    double* const tr = T + Y.offset[r];
    tr[0] = val[r];
    if constexpr (K >= 1) {
      tr[1] = 1.0;
      for (int q = 2; q < s1; ++q) tr[q] = 0.0;
    }
  }

  for (int k = 0; k < M.n_nodes; ++k) {
    const int v = R + k;
    const pointwise_node& nd = M.nodes[k];
    if (!Y.used[v]) {
      if (k == M.smooth_node) {
        val[v] = smooth_of_value_node_type::value_at(M.smooth, val[nd.input[0]], xl);
      } else {
        val[v] = detail_rows::node_value_in(library_node_types{}, M, i, nd, val);
      }
      continue;
    }
    if (k == M.smooth_node) {
      if constexpr (K == 0) {
        val[v] = smooth_of_value_node_type::value_at(M.smooth, val[nd.input[0]], xl);
        T[Y.offset[v]] = val[v];
      } else {
        const int u_idx = nd.input[0];
        const double u0 = val[u_idx];
        const double* const U = T + Y.offset[u_idx];
        const int mu = Y.size[u_idx];
        const int m = Y.size[v];
        detail_rows::smooth_unit_rows<K> SU;
        detail_rows::smooth_unit_rows_at<K>(M, i, R, u0, xl, SU);
        val[v] = SU.rho[0];
        double* const table = T + Y.offset[v];
        table[0] = SU.rho[0];
        for (int q = 0; q < K; ++q) {
          for (int c = 0; c < SU.w; ++c) {
            const int e = M.width + q * SU.w + c;
            lv.slot[e] = SU.slot(e);
            lv.value[e] = SU.value(e);
            lv.base[e] = R + q;
          }
        }
        const int smu = detail_runtime::rt_value_stride(mu, K);
        double* const gh = work;
        double* const chainwork = work + (K + 1) * smu;
        if (mu > 0) {
          const double* const in1[1] = {U};
          double fa[5][1];
          const double* const fptr[5] = {fa[0], fa[1], fa[2], fa[3], fa[4]};
          for (int s = 0; s < 5; ++s) fa[s][0] = s < K ? SU.rho[s + 1] : 0.0;
          for (int o = 1; o <= K; ++o) {
            detail_runtime::rt_chain_rule_order(o, mu, 1, in1, fptr, gh + detail_runtime::rt_block_offset(mu, o),
                                                chainwork);
          }
          for (int q = 1; q < K; ++q) {
            double* const hq = gh + q * smu;
            for (int s = 0; s < 5; ++s) fa[s][0] = (s + 1 == q) ? 1.0 : 0.0;
            for (int o = 1; o < K; ++o) {
              detail_runtime::rt_chain_rule_order(o, mu, 1, in1, fptr, hq + detail_runtime::rt_block_offset(mu, o),
                                                  chainwork);
            }
          }
        }
        for (int o = 1; o <= K; ++o) {
          const int off_m = detail_runtime::rt_block_offset(m, o);
          const int off_mu = mu > 0 ? detail_runtime::rt_block_offset(mu, o) : 0;
          const int off_mu_prev = (mu > 0 && o > 1) ? detail_runtime::rt_block_offset(mu, o - 1) : 0;
          int x[5] = {0, 0, 0, 0, 0};
          for (int pos = 0;; ++pos) {
            int nch = 0;
            for (int j = 0; j < o; ++j) nch += x[j] >= mu ? 1 : 0;
            double val_o = 0.0;
            if (nch == 0) {
              if (mu > 0) val_o = gh[off_mu + detail_runtime::rt_packed_position(x, o, mu)];
            } else if (nch == 1) {
              const int q = x[o - 1] - mu;
              if (o == 1) {
                val_o = q == 0 ? 1.0 : 0.0;
              } else if (q > 0 && mu > 0) {
                val_o = (gh + q * smu)[off_mu_prev + detail_runtime::rt_packed_position(x, o - 1, mu)];
              }
            }
            table[off_m + pos] = val_o;
            int j = o - 1;
            while (j >= 0 && x[j] == m - 1) --j;
            if (j < 0) break;
            ++x[j];
            for (int l = j + 1; l < o; ++l) x[l] = x[j];
          }
        }
      }
      continue;
    }

    int n = 0;
    int inputs[formula_node_input_capacity] = {};
    double* const f = work;
    const int m = Y.size[v];
    if (nd.kind == pointwise_node_kind::formula) {
      const auto& fd = M.formulas->formula[nd.formula];
      n = fd.n_inputs;
      for (int p = 0; p < n; ++p) inputs[p] = fd.input[p];
      detail_rows::formula_input_derivatives(M, i, fd, val, K, f);
    } else {
      n = nd.n_inputs();
      double lx[pointwise_node_input_capacity];
      for (int p = 0; p < n; ++p) {
        inputs[p] = nd.input[p];
        lx[p] = val[inputs[p]];
      }
      const int n3 = n > 3 ? n : 3;
      double* const block = work + detail_runtime::rt_value_stride(n3, K) + n * detail_runtime::rt_value_stride(m, K) +
                            detail_runtime::rt_chain_work_doubles(n3);
      detail_rows::library_node_derivatives(M, i, nd, lx, 0, block);
      f[0] = block[0];
      for (int o = 1; o <= K; ++o) {
        detail_rows::library_node_derivatives(M, i, nd, lx, o, block);
        const int sz = detail_runtime::rt_tensor_size(n, o);
        const int off = detail_runtime::rt_block_offset(n, o);
        for (int q = 0; q < sz; ++q) f[off + q] = block[q];
      }
    }
    val[v] = f[0];
    double* const table = T + Y.offset[v];
    if (K == 0 || m == 0) {
      table[0] = f[0];
    } else if (Y.identity[v]) {
      const int sz = detail_runtime::rt_value_stride(m, K);
      for (int q = 0; q < sz; ++q) table[q] = f[q];
    } else {
      const int n3 = n > 3 ? n : 3;
      const int sm = detail_runtime::rt_value_stride(m, K);
      double* const in_buf = work + detail_runtime::rt_value_stride(n3, K);
      double* const chainwork = in_buf + n * sm;
      const double* in_ptr[formula_node_input_capacity];
      for (int p = 0; p < n; ++p) {
        double* const dst = in_buf + p * sm;
        in_ptr[p] = dst;
        for (int q = 0; q < sm; ++q) dst[q] = 0.0;
        const int u = inputs[p];
        const double* const src = T + Y.offset[u];
        dst[0] = src[0];
        const int mu = Y.size[u];
        if (mu == 0) continue;
        int map[vector_unit_direction_capacity];
        for (int a = 0; a < mu; ++a) {
          const signed char da = Y.dir[u][a];
          int pos_m = 0;
          for (int b = 0; b < m; ++b) {
            if (Y.dir[v][b] == da) {
              pos_m = b;
              break;
            }
          }
          map[a] = pos_m;
        }
        for (int o = 1; o <= K; ++o) {
          const int off_u = detail_runtime::rt_block_offset(mu, o);
          const int off_m = detail_runtime::rt_block_offset(m, o);
          int t[5] = {0, 0, 0, 0, 0};
          for (int pos = 0;; ++pos) {
            int mt[5];
            for (int j = 0; j < o; ++j) mt[j] = map[t[j]];
            dst[off_m + detail_runtime::rt_any_position(mt, o, m)] = src[off_u + pos];
            int j = o - 1;
            while (j >= 0 && t[j] == mu - 1) --j;
            if (j < 0) break;
            ++t[j];
            for (int l = j + 1; l < o; ++l) t[l] = t[j];
          }
        }
      }
      table[0] = f[0];
      const double* fb[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
      for (int o = 1; o <= K; ++o) fb[o - 1] = f + detail_runtime::rt_block_offset(n, o);
      for (int o = 1; o <= K; ++o) {
        detail_runtime::rt_chain_rule_order(o, m, n, in_ptr, fb, table + detail_runtime::rt_block_offset(m, o),
                                            chainwork);
      }
    }
  }
}

inline LAPLACE_HD_NOINLINE void general_add_gradient(const row_model_view& M, const unit_value_layout& Y, int P,
                                                     double wi, const double* l1, const double* T,
                                                     const unit_leaves& lv, double* G, double* gl) {
  const int NB = Y.NB;
  for (int q = 0; q < NB; ++q) G[q] = 0.0;
  for (int j = 0; j < P; ++j) {
    const int vj = static_cast<int>(M.param_value[j]);
    const int mj = Y.size[vj];
    const double* const T1 = T + Y.offset[vj] + 1;
    const double l1j = l1[j];
    for (int a = 0; a < mj; ++a) G[Y.dir[vj][a]] += T1[a] * l1j;
  }
  for (int e = 0; e < lv.n; ++e) {
    const int s = lv.slot[e];
    if (s >= 0) gl[s] -= wi * lv.value[e] * G[lv.base[e]];
  }
}

inline LAPLACE_HD_NOINLINE void general_add_information(const row_model_view& M, const unit_value_layout& Y, int P,
                                                        double wi, bool observed, const double* l1, const double* H,
                                                        const double* T, const unit_leaves& lv, double* I, double* Hl) {
  const int NB = Y.NB;
  for (int q = 0; q < NB * NB; ++q) I[q] = 0.0;
  const double sign = observed ? -wi : wi;
  for (int j = 0; j < P; ++j) {
    const int vj = static_cast<int>(M.param_value[j]);
    const int mj = Y.size[vj];
    const double* const T1j = T + Y.offset[vj] + 1;
    for (int k = 0; k < P; ++k) {
      const int vk = static_cast<int>(M.param_value[k]);
      const int mk = Y.size[vk];
      const double* const T1k = T + Y.offset[vk] + 1;
      const double wH = sign * H[j * P + k];
      for (int a = 0; a < mj; ++a) {
        const int da = Y.dir[vj][a];
        const double c = wH * T1j[a];
        for (int b = 0; b < mk; ++b) I[da * NB + Y.dir[vk][b]] += c * T1k[b];
      }
    }
    if (observed && vj >= M.R && mj > 0) {
      const double* const T2j = T + Y.offset[vj] + detail_runtime::rt_block_offset(mj, 2);
      const double wl = -wi * l1[j];
      for (int a = 0; a < mj; ++a) {
        const int da = Y.dir[vj][a];
        for (int b = 0; b < mj; ++b) {
          const int pair[2] = {a, b};
          I[da * NB + Y.dir[vj][b]] += wl * T2j[detail_runtime::rt_any_position(pair, 2, mj)];
        }
      }
    }
  }
  for (int e1 = 0; e1 < lv.n; ++e1) {
    const int s1 = lv.slot[e1];
    if (s1 < 0) continue;
    const double v1 = lv.value[e1];
    const int p1 = lv.base[e1];
    for (int e2 = 0; e2 <= e1; ++e2) {
      const int s2 = lv.slot[e2];
      if (s2 < 0) continue;
      const int p2 = lv.base[e2];
      double c = v1 * lv.value[e2] * I[p1 * NB + p2];
      if (e1 != e2 && s1 == s2) c *= 2.0;  // both orders of the pair fall on the diagonal
      Hl[s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
    }
  }
}

struct general_outer_layout {
  int val = 0;
  int T = 0;
  int work = 0;
  int leaf_value = 0;
  int leaf_ints = 0;  // 2 * n_leaves ints (slot, then base) stored in n_leaves doubles
  int theta = 0;
  int M_ = 0;
  int JM = 0;
  int Mt = 0;
  int l = 0;
  int H = 0;
  int c3t = 0;
  int s = 0;
  int Hs = 0;
  int U = 0;
  int t3M = 0;
  int c3 = 0;
  // Order 4 only:
  int xi = 0;
  int xt = 0;
  int Ct = 0;
  int nt = 0;
  int A = 0;
  int Ybuf = 0;
  int Hxt = 0;
  int t3x = 0;
  int B = 0;
  int Kmat = 0;
  int C = 0;
  int z = 0;
  int total = 0;
};

inline general_outer_layout build_general_outer_layout(const unit_value_layout& Y, int P, int nA, int Order) {
  general_outer_layout L;
  int off = 0;
  const int NB = Y.NB;
  const int sum1P = Y.sum1[P];
  const int sum2P = Y.sum2[P];
  const int nAA = nA * (nA + 1) / 2;

  L.val = off;
  off += Y.n_values;
  L.T = off;
  off += Y.table_doubles;
  L.work = off;
  off += Y.work_doubles;
  L.leaf_value = off;
  off += Y.n_leaves;
  L.leaf_ints = off;
  off += Y.n_leaves;
  L.theta = off;
  off += P;
  L.M_ = off;
  off += NB * NB;
  L.JM = off;
  off += P * NB;
  L.Mt = off;
  off += P * P;
  L.l = off;
  off += P;
  L.H = off;
  off += P * P;
  L.c3t = off;
  off += P;
  L.s = off;
  off += P;
  L.Hs = off;
  off += P;
  L.U = off;
  off += sum1P;
  L.t3M = off;
  off += sum1P;
  L.c3 = off;
  off += NB;

  if (Order == 4) {
    L.xi = off;
    off += nA * NB;
    L.xt = off;
    off += nA * P;
    L.Ct = off;
    off += nA * P * P;
    L.nt = off;
    off += nAA;
    L.A = off;
    off += nA * sum1P;
    L.Ybuf = off;
    off += nA * sum1P;
    L.Hxt = off;
    off += nA * P;
    L.t3x = off;
    off += nA * P;
    L.B = off;
    off += nA * P * P;
    L.Kmat = off;
    off += sum2P;
    L.C = off;
    off += NB * NB;
    L.z = off;
    off += NB;
  }
  L.total = off;
  return L;
}

inline LAPLACE_HD_NOINLINE void general_prepare_outer(const row_model_view& M, const unit_value_layout& Y,
                                                      const general_outer_layout& L, int b, int P, int nA,
                                                      const Kokkos::View<const double*, row_model_view::mem>& Hi,
                                                      const detail_rows::scratch_rows& vl, const unit_leaves& lv,
                                                      double* base) {
  const int NB = Y.NB;
  const double* const T = base + L.T;
  double* const M_ = base + L.M_;
  double* const JM = base + L.JM;
  double* const Mt = base + L.Mt;

  for (int q = 0; q < NB * NB; ++q) M_[q] = 0.0;
  for (int e1 = 0; e1 < lv.n; ++e1) {
    const int s1 = lv.slot[e1];
    if (s1 < 0) continue;
    const double v1 = lv.value[e1];
    const int p1 = lv.base[e1];
    for (int e2 = 0; e2 <= e1; ++e2) {
      const int s2 = lv.slot[e2];
      if (s2 < 0) continue;
      const double h = Hi(s1 >= s2 ? M.information_position(b, s1, s2) : M.information_position(b, s2, s1));
      const double c = v1 * lv.value[e2] * h;
      const int p2 = lv.base[e2];
      M_[p1 * NB + p2] += c;
      if (e2 != e1) M_[p2 * NB + p1] += c;
    }
  }

  for (int j = 0; j < P; ++j) {
    const int vj = static_cast<int>(M.param_value[j]);
    const int mj = Y.size[vj];
    const double* const T1j = T + Y.offset[vj] + 1;
    double* const JMj = JM + j * NB;
    for (int q = 0; q < NB; ++q) {
      double v = 0.0;
      for (int a = 0; a < mj; ++a) v += T1j[a] * M_[Y.dir[vj][a] * NB + q];
      JMj[q] = v;
    }
  }

  for (int j = 0; j < P; ++j) {
    const double* const JMj = JM + j * NB;
    for (int k = 0; k < P; ++k) {
      const int vk = static_cast<int>(M.param_value[k]);
      const int mk = Y.size[vk];
      const double* const T1k = T + Y.offset[vk] + 1;
      double v = 0.0;
      for (int bb = 0; bb < mk; ++bb) v += JMj[Y.dir[vk][bb]] * T1k[bb];
      Mt[j * P + k] = v;
    }
  }

  if (nA > 0) {
    double* const xi = base + L.xi;
    double* const xt = base + L.xt;
    for (int q = 0; q < nA * NB; ++q) xi[q] = 0.0;
    for (int e = 0; e < lv.n; ++e) {
      const int s = lv.slot[e];
      if (s < 0) continue;
      const double v = lv.value[e];
      const int p = lv.base[e];
      for (int dd = 0; dd < nA; ++dd) xi[dd * NB + p] += v * vl[dd][s];
    }
    for (int dd = 0; dd < nA; ++dd) {
      const double* const xid = xi + dd * NB;
      double* const xtd = xt + dd * P;
      for (int j = 0; j < P; ++j) {
        const int vj = static_cast<int>(M.param_value[j]);
        const int mj = Y.size[vj];
        const double* const T1j = T + Y.offset[vj] + 1;
        double v = 0.0;
        for (int a = 0; a < mj; ++a) v += T1j[a] * xid[Y.dir[vj][a]];
        xtd[j] = v;
      }
    }
  }
}

template <int Order>
LAPLACE_HD_NOINLINE void general_accumulate_outer(const row_model_view& M, const unit_value_layout& Y,
                                                  const general_outer_layout& L, int P, int nA, double wi,
                                                  const unit_leaves& lv, double* base, double* tau,
                                                  const detail_rows::scratch_rows& hd,
                                                  const detail_rows::scratch_rows& rh, double* qq) {
  const int NB = Y.NB;
  const double nw = -wi;
  const double* const T = base + L.T;
  const double* const M_ = base + L.M_;
  const double* const JM = base + L.JM;
  const double* const l = base + L.l;
  const double* const H = base + L.H;
  const double* const c3t = base + L.c3t;
  double* const s = base + L.s;
  double* const Hs = base + L.Hs;
  double* const U = base + L.U;
  double* const t3M = base + L.t3M;
  double* const c3 = base + L.c3;

  for (int j = 0; j < P; ++j) {
    const int vj = static_cast<int>(M.param_value[j]);
    const int mj = Y.size[vj];
    if (vj < M.R || mj == 0) {
      s[j] = 0.0;
      continue;
    }
    const double* const T2j = T + Y.offset[vj] + detail_runtime::rt_block_offset(mj, 2);
    double sv = 0.0;
    for (int a = 0; a < mj; ++a) {
      const int da = Y.dir[vj][a];
      for (int b = 0; b < mj; ++b) {
        const int pair[2] = {a, b};
        sv += T2j[detail_runtime::rt_any_position(pair, 2, mj)] * M_[da * NB + Y.dir[vj][b]];
      }
    }
    s[j] = sv;
  }

  for (int j = 0; j < P; ++j) {
    double hsv = 0.0;
    const double* const Hj = H + j * P;
    for (int k = 0; k < P; ++k) hsv += Hj[k] * s[k];
    Hs[j] = hsv;
  }

  for (int j = 0; j < P; ++j) {
    const int vj = static_cast<int>(M.param_value[j]);
    const int mj = Y.size[vj];
    const int o1 = Y.sum1[j];
    if (vj < M.R || mj == 0) {
      for (int a = 0; a < mj; ++a) {
        U[o1 + a] = 0.0;
        t3M[o1 + a] = 0.0;
      }
      continue;
    }
    const double* const Hj = H + j * P;
    const double* const T3j = T + Y.offset[vj] + detail_runtime::rt_block_offset(mj, 3);
    for (int a = 0; a < mj; ++a) {
      const int da = Y.dir[vj][a];
      double uv = 0.0;
      for (int k = 0; k < P; ++k) uv += Hj[k] * JM[k * NB + da];
      U[o1 + a] = uv;

      double t3v = 0.0;
      for (int b = 0; b < mj; ++b) {
        const int db = Y.dir[vj][b];
        for (int c = 0; c < mj; ++c) {
          const int tri[3] = {a, b, c};
          t3v += T3j[detail_runtime::rt_any_position(tri, 3, mj)] * M_[db * NB + Y.dir[vj][c]];
        }
      }
      t3M[o1 + a] = t3v;
    }
  }

  for (int q = 0; q < NB; ++q) c3[q] = 0.0;
  for (int j = 0; j < P; ++j) {
    const int vj = static_cast<int>(M.param_value[j]);
    const int mj = Y.size[vj];
    const double* const T1j = T + Y.offset[vj] + 1;
    const double ch = c3t[j] + Hs[j];
    for (int a = 0; a < mj; ++a) c3[Y.dir[vj][a]] += ch * T1j[a];
    if (vj >= M.R && mj > 0) {
      const double* const T2j = T + Y.offset[vj] + detail_runtime::rt_block_offset(mj, 2);
      const int o1 = Y.sum1[j];
      const double lj = l[j];
      for (int a = 0; a < mj; ++a) {
        double t2u = 0.0;
        for (int b = 0; b < mj; ++b) {
          const int pair[2] = {a, b};
          t2u += T2j[detail_runtime::rt_any_position(pair, 2, mj)] * U[o1 + b];
        }
        c3[Y.dir[vj][a]] += 2.0 * t2u + lj * t3M[o1 + a];
      }
    }
  }

  for (int e = 0; e < lv.n; ++e) {
    const int sl = lv.slot[e];
    if (sl >= 0) tau[sl] += lv.value[e] * (nw * c3[lv.base[e]]);
  }

  if constexpr (Order == 4) {
    if (nA == 0) return;
    const int sum1P = Y.sum1[P];
    const double* const xi = base + L.xi;
    const double* const xt = base + L.xt;
    const double* const Ct = base + L.Ct;
    const double* const nt = base + L.nt;
    double* const A_all = base + L.A;
    double* const Y_all = base + L.Ybuf;
    double* const Hxt = base + L.Hxt;
    double* const t3x = base + L.t3x;
    double* const B_all = base + L.B;
    double* const Kmat = base + L.Kmat;
    double* const C = base + L.C;
    double* const z = base + L.z;

    for (int j = 0; j < P; ++j) {
      const int vj = static_cast<int>(M.param_value[j]);
      const int mj = Y.size[vj];
      const int o2 = Y.sum2[j];
      if (vj < M.R || mj == 0) {
        for (int q = 0; q < mj * mj; ++q) Kmat[o2 + q] = 0.0;
        continue;
      }
      const double* const T2j = T + Y.offset[vj] + detail_runtime::rt_block_offset(mj, 2);
      const double* const T3j = T + Y.offset[vj] + detail_runtime::rt_block_offset(mj, 3);
      const double* const T4j = T + Y.offset[vj] + detail_runtime::rt_block_offset(mj, 4);
      const int o1 = Y.sum1[j];
      const double lj = l[j];
      const double ch = c3t[j] + Hs[j];
      for (int a = 0; a < mj; ++a) {
        for (int b = a; b < mj; ++b) {
          double t4m = 0.0;
          for (int c = 0; c < mj; ++c) {
            const int dc = Y.dir[vj][c];
            for (int d = 0; d < mj; ++d) {
              const int quad[4] = {a, b, c, d};
              t4m += T4j[detail_runtime::rt_any_position(quad, 4, mj)] * M_[dc * NB + Y.dir[vj][d]];
            }
          }
          double t3u = 0.0;
          for (int c = 0; c < mj; ++c) {
            const int tri[3] = {a, b, c};
            t3u += T3j[detail_runtime::rt_any_position(tri, 3, mj)] * U[o1 + c];
          }
          const int pair[2] = {a, b};
          const double kval = lj * t4m + 2.0 * t3u + ch * T2j[detail_runtime::rt_any_position(pair, 2, mj)];
          Kmat[o2 + a * mj + b] = kval;
          Kmat[o2 + b * mj + a] = kval;
        }
      }
    }

    for (int d = 0; d < nA; ++d) {
      const double* const xid = xi + d * NB;
      const double* const xtd = xt + d * P;
      double* const Ad = A_all + d * sum1P;
      double* const Yd = Y_all + d * sum1P;
      double* const Hxtd = Hxt + d * P;
      double* const t3xd = t3x + d * P;
      double* const Bd = B_all + d * P * P;

      for (int j = 0; j < P; ++j) {
        const int vj = static_cast<int>(M.param_value[j]);
        const int mj = Y.size[vj];
        const int o1 = Y.sum1[j];
        double hxtv = 0.0;
        const double* const Hj = H + j * P;
        for (int k = 0; k < P; ++k) hxtv += Hj[k] * xtd[k];
        Hxtd[j] = hxtv;

        if (vj < M.R || mj == 0) {
          for (int a = 0; a < mj; ++a) Ad[o1 + a] = 0.0;
          t3xd[j] = 0.0;
          for (int k = 0; k < P; ++k) Bd[j * P + k] = 0.0;
          continue;
        }
        const double* const T2j = T + Y.offset[vj] + detail_runtime::rt_block_offset(mj, 2);
        double t3xv = 0.0;
        for (int a = 0; a < mj; ++a) {
          double av = 0.0;
          for (int b = 0; b < mj; ++b) {
            const int pair[2] = {a, b};
            av += T2j[detail_runtime::rt_any_position(pair, 2, mj)] * xid[Y.dir[vj][b]];
          }
          Ad[o1 + a] = av;
          t3xv += t3M[o1 + a] * xid[Y.dir[vj][a]];
        }
        t3xd[j] = t3xv;
        for (int k = 0; k < P; ++k) {
          double bv = 0.0;
          for (int a = 0; a < mj; ++a) bv += Ad[o1 + a] * JM[k * NB + Y.dir[vj][a]];
          Bd[j * P + k] = bv;
        }
      }

      for (int j = 0; j < P; ++j) {
        const int vj = static_cast<int>(M.param_value[j]);
        const int mj = Y.size[vj];
        const int o1j = Y.sum1[j];
        if (vj < M.R || mj == 0) {
          for (int a = 0; a < mj; ++a) Yd[o1j + a] = 0.0;
          continue;
        }
        const double* const Hj = H + j * P;
        for (int a = 0; a < mj; ++a) {
          const int da = Y.dir[vj][a];
          double yv = 0.0;
          for (int k = 0; k < P; ++k) {
            const int vk = static_cast<int>(M.param_value[k]);
            if (vk < M.R) continue;
            const int mk = Y.size[vk];
            const int o1k = Y.sum1[k];
            double ma = 0.0;
            for (int b = 0; b < mk; ++b) ma += M_[da * NB + Y.dir[vk][b]] * Ad[o1k + b];
            yv += Hj[k] * ma;
          }
          Yd[o1j + a] = yv;
        }
      }
    }

    int ab = 0;
    for (int d = 0; d < nA; ++d) {
      const double* const xid = xi + d * NB;
      const double* const Ctd = Ct + d * P * P;
      const double* const Ad = A_all + d * sum1P;
      const double* const Hxtd = Hxt + d * P;
      const double* const t3xd = t3x + d * P;
      const double* const Bd = B_all + d * P * P;

      for (int q = 0; q < NB * NB; ++q) C[q] = 0.0;
      for (int j = 0; j < P; ++j) {
        const int vj = static_cast<int>(M.param_value[j]);
        const int mj = Y.size[vj];
        const double* const T1j = T + Y.offset[vj] + 1;
        const int o1j = Y.sum1[j];
        for (int k = 0; k < P; ++k) {
          const int vk = static_cast<int>(M.param_value[k]);
          const int mk = Y.size[vk];
          const double* const T1k = T + Y.offset[vk] + 1;
          const double cjk = Ctd[j * P + k];
          const double hjk = H[j * P + k];
          for (int a = 0; a < mj; ++a) {
            const int da = Y.dir[vj][a];
            const double t1ja = T1j[a];
            const double adja = vj >= M.R ? Ad[o1j + a] : 0.0;
            for (int b = 0; b < mk; ++b) {
              const int db = Y.dir[vk][b];
              const double t1kb = T1k[b];
              C[da * NB + db] += t1ja * cjk * t1kb;
              if (vj >= M.R) {
                const double xval = adja * hjk * t1kb;
                C[da * NB + db] += xval;
                C[db * NB + da] += xval;
              }
            }
          }
        }
        if (vj >= M.R && mj > 0) {
          const double* const T2j = T + Y.offset[vj] + detail_runtime::rt_block_offset(mj, 2);
          const double* const T3j = T + Y.offset[vj] + detail_runtime::rt_block_offset(mj, 3);
          const double hxtj = Hxtd[j];
          const double lj = l[j];
          for (int a = 0; a < mj; ++a) {
            const int da = Y.dir[vj][a];
            for (int b = 0; b < mj; ++b) {
              const int db = Y.dir[vj][b];
              const int pair[2] = {a, b};
              double t3x_ab = 0.0;
              for (int c = 0; c < mj; ++c) {
                const int tri[3] = {a, b, c};
                t3x_ab += T3j[detail_runtime::rt_any_position(tri, 3, mj)] * xid[Y.dir[vj][c]];
              }
              C[da * NB + db] += hxtj * T2j[detail_runtime::rt_any_position(pair, 2, mj)] + lj * t3x_ab;
            }
          }
        }
      }

      for (int e1 = 0; e1 < lv.n; ++e1) {
        const int s1 = lv.slot[e1];
        if (s1 < 0) continue;
        const double v1 = lv.value[e1];
        const int p1 = lv.base[e1];
        for (int e2 = 0; e2 <= e1; ++e2) {
          const int s2 = lv.slot[e2];
          if (s2 < 0) continue;
          double c = v1 * lv.value[e2] * (nw * C[p1 * NB + lv.base[e2]]);
          if (e1 != e2 && s1 == s2) c *= 2.0;
          hd[d][s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
        }
      }

      for (int e = d; e < nA; ++e, ++ab) {
        const double* const xie = xi + e * NB;
        const double* const xte = xt + e * P;
        const double* const Cte = Ct + e * P * P;
        const double* const Ye = Y_all + e * sum1P;
        const double* const Hxte = Hxt + e * P;
        const double* const t3xe = t3x + e * P;
        const double* const Be = B_all + e * P * P;

        for (int p = 0; p < NB; ++p) {
          double zv = 0.0;
          const double* const Cp = C + p * NB;
          for (int q = 0; q < NB; ++q) zv += Cp[q] * xie[q];
          z[p] = zv;
        }
        for (int el = 0; el < lv.n; ++el) {
          const int sl = lv.slot[el];
          if (sl >= 0) rh[ab][sl] += lv.value[el] * (nw * z[lv.base[el]]);
        }

        double nval = nt[ab];
        for (int j = 0; j < P; ++j) {
          const double sj = s[j];
          const double* const Ctdj = Ctd + j * P;
          const double* const Ctej = Cte + j * P;
          const double* const Bdj = Bd + j * P;
          const double* const Bej = Be + j * P;
          double s_ct_xt = 0.0;
          double ct_b = 0.0;
          for (int k = 0; k < P; ++k) {
            s_ct_xt += Ctdj[k] * xte[k];
            ct_b += Ctej[k] * Bdj[k] + Ctdj[k] * Bej[k];
          }
          nval += sj * s_ct_xt + 2.0 * ct_b + t3xd[j] * Hxte[j] + t3xe[j] * Hxtd[j];

          const int vj = static_cast<int>(M.param_value[j]);
          const int mj = Y.size[vj];
          if (vj >= M.R && mj > 0) {
            const int o1 = Y.sum1[j];
            const int o2 = Y.sum2[j];
            double ay = 0.0;
            double xkx = 0.0;
            for (int a = 0; a < mj; ++a) {
              ay += Ad[o1 + a] * Ye[o1 + a];
              const double xda = xid[Y.dir[vj][a]];
              for (int b = 0; b < mj; ++b) {
                xkx += xda * Kmat[o2 + a * mj + b] * xie[Y.dir[vj][b]];
              }
            }
            nval += 2.0 * ay + xkx;
          }
        }
        qq[ab] += nw * nval;
      }
    }
  } else {
    (void)nA;
    (void)hd;
    (void)rh;
    (void)qq;
  }
}

}  // namespace detail_vector

}  // namespace laplace::engine
