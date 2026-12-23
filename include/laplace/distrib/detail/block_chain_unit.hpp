// Derivatives of a composed unit log-density l(par) = f(s(par)) + sum_b t_b(par_b), where
// f is an inner unit kernel of N parameters s with the interface of mv_unit_kernel, and the
// P outer parameters divide into B blocks: the n_b inner parameters of block b, rows r_b ..
// r_b + n_b - 1, depend on the p_b outer parameters o_b .. o_b + p_b - 1 of that block only.
//
// The caller fills, for each block and each order K = 1..order,
//   G_b^(K): the derivatives of the rows of s, entry [rank * n_b + row], rank the lexicographic
//            rank of the sorted K-tuple of the block's parameters;
//   W_b^(K): sum_row (df/ds_row) G_b^(K)[row] plus the derivative of t_b, entry [rank];
// and l1, l2, the gradient and the Hessian of f. With J = diag_b(G_b^(1)):
//   d1: g[o_b + p] = W_b^(1)[p].
//   d2: H = sum_{b,c} G1_b' l2[b,c] G1_c + diag_b(W_b^(2)), full symmetric P x P.
//
// Contracted orders 3 and 4 (symmetric P x P matrix M, A outer directions x_a):
//   set_directions:
//     xi_i[a] = J x_a,  lx[a] = l2 xi_i[a],
//     K_a[i, p] = sum_r G2_i[p, r] x_a[r] (row i in block b, p in block b),  lK_a = l2 K_a.
//   d3_contracted:
//     JM = J M,  Mi = JM J',  inner.d3_contracted(Mi, c3i, Ci),
//     gM_i = sum_{pq} G2_i[p, q] M_{pq},  h = c3i + l2 gM,  v = l2 JM,
//     c3 = J' h + 2 sum_i (G2_i v_i) + (W^(3) : M),
//     C_a = J' Ci_a J + lK_a' J + (lK_a' J)' + sum_i lx[a]_i G2_i + W^(3) x_a.
//   d4_contracted (precondition: called after d3_contracted with the same M):
//     inner.d4_contracted(Mi, ni),
//     gMt_i[p] = sum_{qr} G3_i[p, q, r] M_{qr},  gMx[a]_i = sum_p gMt_i[p] x_a[p],
//     Q_a = K_a JM',  KM_a = K_a M,
//     Z_b[q, r] = 2 sum_{i in b} sum_p G3_i[p, q, r] v_i[p] + (W_b^(4) : M_bb)[q, r],
//     gab_i = K_a[i, .] . x_b,
//     n_ab = ni_ab + gM' Ci_a xi_i[b] + h' gab + 2 <Ci_b, Q_a> + 2 <Ci_a, Q_b>
//            + gMx[a]' lx[b] + gMx[b]' lx[a] + 2 <KM_a, lK_b> + sum_b x_a' Z_b x_b.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>

namespace laplace::distrib {

namespace detail_block_chain {

LAPLACE_HD double* carve_slice(double* w, int& off, int n) {
  double* ptr = w ? w + off : nullptr;
  off += n;
  return ptr;
}

LAPLACE_HD void fill_nan(double* out, int n) {
  const double nan = math::detail::quiet_nan();
  for (int i = 0; i < n; ++i) out[i] = nan;
}

LAPLACE_HD int block_order_offset(int pb, int K) {
  int off = 0;
  for (int r = 1; r < K; ++r) off += pdmat::tuple_count(pb, r);
  return off;
}

// out[row] = sum_{p, q in [0, pb)} G2[rank(p, q) * nb + row] * M[p * stride_M + q].
LAPLACE_HD void contract2_with_matrix(int pb, int nb, const double* G2, const double* M, int stride_M, double* out) {
  for (int row = 0; row < nb; ++row) out[row] = 0.0;
  int rank = 0;
  for (int p = 0; p < pb; ++p) {
    for (int q = p; q < pb; ++q, ++rank) {
      const double c = (p == q) ? M[p * stride_M + q] : 2.0 * M[p * stride_M + q];
      const double* g = G2 + rank * nb;
      for (int row = 0; row < nb; ++row) out[row] += c * g[row];
    }
  }
}

// out[row * stride_out + p] = sum_{q=0}^{pb-1} G2[rank(p, q) * nb + row] * x[q].
LAPLACE_HD void contract2_with_vector(int pb, int nb, const double* G2, const double* x, double* out, int stride_out) {
  for (int row = 0; row < nb; ++row) {
    for (int p = 0; p < pb; ++p) out[row * stride_out + p] = 0.0;
  }
  int rank = 0;
  for (int p = 0; p < pb; ++p) {
    for (int q = p; q < pb; ++q, ++rank) {
      const double* g = G2 + rank * nb;
      const double xp = x[p];
      const double xq = x[q];
      for (int row = 0; row < nb; ++row) {
        const double v = g[row];
        out[row * stride_out + p] += v * xq;
        if (p != q) out[row * stride_out + q] += v * xp;
      }
    }
  }
}

// out[t * nb + row] = sum_{p, q in [0, pb)} T3[rank(p, q, t) * nb + row] * M[p * stride_M + q].
LAPLACE_HD void contract3_with_matrix(int pb, int nb, const double* T3, const double* M, int stride_M, double* out) {
  for (int i = 0; i < pb * nb; ++i) out[i] = 0.0;
  int rank = 0;
  for (int t0 = 0; t0 < pb; ++t0) {
    for (int t1 = t0; t1 < pb; ++t1) {
      for (int t2 = t1; t2 < pb; ++t2, ++rank) {
        double scale = 1.0;
        if (t0 == t2) {
          scale = 1.0 / 6.0;
        } else if (t0 == t1 || t1 == t2) {
          scale = 0.5;
        }
        const int perm[6][3] = {
            {t0, t1, t2}, {t0, t2, t1}, {t1, t0, t2}, {t1, t2, t0}, {t2, t0, t1}, {t2, t1, t0},
        };
        const double* g = T3 + rank * nb;
        for (int s = 0; s < 6; ++s) {
          const int p = perm[s][0], q = perm[s][1], r = perm[s][2];
          const double wm = scale * M[p * stride_M + q];
          double* dst = out + r * nb;
          for (int row = 0; row < nb; ++row) dst[row] += wm * g[row];
        }
      }
    }
  }
}

// out[p * stride_out + q] += sum_{r=0}^{pb-1} W3[rank(p, q, r)] * x[r].
LAPLACE_HD void contract3_with_vector(int pb, const double* W3, const double* x, double* out, int stride_out) {
  int rank = 0;
  for (int t0 = 0; t0 < pb; ++t0) {
    for (int t1 = t0; t1 < pb; ++t1) {
      for (int t2 = t1; t2 < pb; ++t2, ++rank) {
        double scale = 1.0;
        if (t0 == t2) {
          scale = 1.0 / 6.0;
        } else if (t0 == t1 || t1 == t2) {
          scale = 0.5;
        }
        const double w = W3[rank] * scale;
        const int perm[6][3] = {
            {t0, t1, t2}, {t0, t2, t1}, {t1, t0, t2}, {t1, t2, t0}, {t2, t0, t1}, {t2, t1, t0},
        };
        for (int s = 0; s < 6; ++s) {
          const int p = perm[s][0], q = perm[s][1], r = perm[s][2];
          out[p * stride_out + q] += w * x[r];
        }
      }
    }
  }
}

// out[q * stride_out + r] += sum_{p, t in [0, pb)} W4[rank(p, t, q, r)] * M[p * stride_M + t].
LAPLACE_HD void contract4_with_matrix(int pb, const double* W4, const double* M, int stride_M, double* out,
                                      int stride_out) {
  int rank = 0;
  for (int t0 = 0; t0 < pb; ++t0) {
    for (int t1 = t0; t1 < pb; ++t1) {
      for (int t2 = t1; t2 < pb; ++t2) {
        for (int t3 = t2; t3 < pb; ++t3, ++rank) {
          const int t[4] = {t0, t1, t2, t3};
          double denom = 1.0;
          int run = 1;
          for (int k = 1; k < 4; ++k) {
            if (t[k] == t[k - 1]) {
              ++run;
              denom *= run;
            } else {
              run = 1;
            }
          }
          const double w = 2.0 * W4[rank] / denom;
          const int pairs[6][4] = {
              {t0, t1, t2, t3}, {t0, t2, t1, t3}, {t0, t3, t1, t2},
              {t1, t2, t0, t3}, {t1, t3, t0, t2}, {t2, t3, t0, t1},
          };
          for (int s = 0; s < 6; ++s) {
            const int p = pairs[s][0], q = pairs[s][1], r = pairs[s][2], s2 = pairs[s][3];
            const double wm = w * M[p * stride_M + q];
            out[r * stride_out + s2] += wm;
            out[s2 * stride_out + r] += wm;
          }
        }
      }
    }
  }
}

/// Unit derivatives by blocks. Inner: kernel of f. MaxBlocks: capacity of the block arrays.
template <class Inner, int MaxBlocks>
struct block_chain_unit {
  struct unit_type {
    const double* xi = nullptr;
    int A = 0;
    int order = 0;
    int B = 0;
    int N = 0;
    int P = 0;
    bool valid = true;

    int o[MaxBlocks] = {};
    int r[MaxBlocks] = {};
    int n[MaxBlocks] = {};
    int p[MaxBlocks] = {};
    double* G[MaxBlocks] = {};
    int w_off[MaxBlocks] = {};
    int w_total = 0;

    typename Inner::unit_type inner{};

    double* W_buf = nullptr;
    double* l1 = nullptr;
    double* l2 = nullptr;

    double* JM = nullptr;
    double* Mi = nullptr;
    double* c3i = nullptr;
    double* gM = nullptr;
    double* h = nullptr;
    double* v = nullptr;
    double* tmp_NP = nullptr;
    double* xi_i = nullptr;
    double* lx = nullptr;
    double* K_a = nullptr;
    double* lK_a = nullptr;
    double* Ci = nullptr;
    double* gMx = nullptr;
    double* Q_a = nullptr;
    double* KM_a = nullptr;
    double* Z_buf = nullptr;
    double* gab = nullptr;
  };

  /// Append a block of n inner rows and p outer parameters.
  LAPLACE_HD static void add_block(unit_type& u, int n, int p, int order) {
    const int b = u.B++;
    u.o[b] = u.P;
    u.r[b] = u.N;
    u.n[b] = n;
    u.p[b] = p;
    u.w_off[b] = u.w_total;
    u.P += p;
    u.N += n;
    for (int K = 1; K <= order; ++K) u.w_total += pdmat::tuple_count(p, K);
  }

  /// Doubles of the tables G_b^(1), ..., G_b^(order) of one block.
  LAPLACE_HD static int table_size(int n, int p, int order) { return n * block_order_offset(p, order + 1); }

  /// Take the workspace shared by every composed kernel from w + off (sizes only when w is null).
  LAPLACE_HD static void carve(unit_type& u, int order, int A, double* w, int& off) {
    const int N = u.N;
    const int P = u.P;
    u.A = A;
    u.order = order;
    if (order >= 1) {
      u.l1 = carve_slice(w, off, N);
      u.W_buf = carve_slice(w, off, u.w_total);
    }
    if (order >= 2) u.l2 = carve_slice(w, off, N * N);
    if (order >= 3) {
      u.JM = carve_slice(w, off, N * P);
      u.Mi = carve_slice(w, off, N * N);
      u.c3i = carve_slice(w, off, N);
      u.gM = carve_slice(w, off, N);
      u.h = carve_slice(w, off, N);
      u.v = carve_slice(w, off, N * P);
      u.tmp_NP = carve_slice(w, off, N * P);
      if (A > 0) {
        u.xi_i = carve_slice(w, off, A * N);
        u.lx = carve_slice(w, off, A * N);
        u.K_a = carve_slice(w, off, A * N * P);
        u.lK_a = carve_slice(w, off, A * N * P);
        u.Ci = carve_slice(w, off, A * N * N);
      }
    }
    if (order >= 4 && A > 0) {
      u.gMx = carve_slice(w, off, A * N);
      u.Q_a = carve_slice(w, off, A * N * N);
      u.KM_a = carve_slice(w, off, A * N * P);
      u.Z_buf = carve_slice(w, off, P * P);
      u.gab = carve_slice(w, off, N);
    }
  }

  LAPLACE_HD const double* G_ptr(const unit_type& u, int b, int K) const {
    return u.G[b] + u.n[b] * block_order_offset(u.p[b], K);
  }

  LAPLACE_HD double* W_ptr(const unit_type& u, int b, int K) const {
    return u.W_buf + u.w_off[b] + block_order_offset(u.p[b], K);
  }

  /// W_b^(K) = sum_row l1[r_b + row] G_b^(K)[row] for K = 1..order.
  LAPLACE_HD void fill_W(const unit_type& u, int b) const {
    const int nb = u.n[b];
    for (int K = 1; K <= u.order; ++K) {
      const int n_tup = pdmat::tuple_count(u.p[b], K);
      const double* Gb = G_ptr(u, b, K);
      double* Wb = W_ptr(u, b, K);
      for (int rk = 0; rk < n_tup; ++rk) {
        double acc = 0.0;
        const double* col = Gb + rk * nb;
        for (int row = 0; row < nb; ++row) acc += u.l1[u.r[b] + row] * col[row];
        Wb[rk] = acc;
      }
    }
  }

  /// Evaluate the first derivative vector \f$g_p = \partial_p \ell\f$ of length \f$P\f$.
  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    if (!u.valid) {
      fill_nan(g, u.P);
      return;
    }
    for (int b = 0; b < u.B; ++b) {
      const double* W1 = W_ptr(u, b, 1);
      const int ob = u.o[b];
      const int pb = u.p[b];
      for (int p = 0; p < pb; ++p) g[ob + p] = W1[p];
    }
  }

  /// Evaluate the full symmetric Hessian \f$H_{pq} = \partial_{pq} \ell\f$ (\f$P \times P\f$, row-major).
  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    const int P = u.P;
    if (!u.valid) {
      fill_nan(H, P * P);
      return;
    }
    const int B = u.B;
    const int N = u.N;
    for (int i = 0; i < P * P; ++i) H[i] = 0.0;

    // H = sum_{b, c} G1_b' l2[b, c] G1_c, symmetric across blocks.
    for (int b = 0; b < B; ++b) {
      const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
      const double* G1b = G_ptr(u, b, 1);
      for (int c = b; c < B; ++c) {
        const int rc = u.r[c], nc = u.n[c], oc = u.o[c], pc = u.p[c];
        const double* G1c = G_ptr(u, c, 1);
        for (int p = 0; p < pb; ++p) {
          const int q0 = (b == c) ? p : 0;
          for (int q = q0; q < pc; ++q) {
            double acc = 0.0;
            for (int ib = 0; ib < nb; ++ib) {
              const double gbp = G1b[p * nb + ib];
              const double* l2row = u.l2 + (rb + ib) * N + rc;
              double s = 0.0;
              for (int ic = 0; ic < nc; ++ic) s += l2row[ic] * G1c[q * nc + ic];
              acc += gbp * s;
            }
            H[(ob + p) * P + (oc + q)] = acc;
            H[(oc + q) * P + (ob + p)] = acc;
          }
        }
      }
      // Add W_b^(2) on the diagonal block b.
      const double* W2b = W_ptr(u, b, 2);
      int rk = 0;
      for (int p = 0; p < pb; ++p) {
        for (int q = p; q < pb; ++q, ++rk) {
          H[(ob + p) * P + (ob + q)] += W2b[rk];
          if (p != q) H[(ob + q) * P + (ob + p)] += W2b[rk];
        }
      }
    }
  }

  /// Attach the \f$A\f$ outer contraction directions \f$\xi_0, \dots, \xi_{A-1}\f$ (\f$A \times P\f$, row-major).
  LAPLACE_HD void set_directions(const Inner& inner, unit_type& u, const double* xi) const {
    u.xi = xi;
    if (u.A <= 0 || u.order < 3 || !u.valid) return;

    const int B = u.B;
    const int N = u.N;
    const int P = u.P;

    for (int a = 0; a < u.A; ++a) {
      const double* xa = xi + a * P;
      double* xi_ia = u.xi_i + a * N;
      double* Ka = u.K_a + a * N * P;
      for (int i = 0; i < N * P; ++i) Ka[i] = 0.0;

      for (int b = 0; b < B; ++b) {
        const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
        const double* G1b = G_ptr(u, b, 1);
        const double* G2b = G_ptr(u, b, 2);
        for (int row = 0; row < nb; ++row) {
          double s = 0.0;
          for (int p = 0; p < pb; ++p) s += G1b[p * nb + row] * xa[ob + p];
          xi_ia[rb + row] = s;
        }
        contract2_with_vector(pb, nb, G2b, xa + ob, Ka + rb * P + ob, P);
      }
    }

    inner.set_directions(u.inner, u.xi_i);

    for (int a = 0; a < u.A; ++a) {
      const double* xi_ia = u.xi_i + a * N;
      double* lxa = u.lx + a * N;
      const double* Ka = u.K_a + a * N * P;
      double* lKa = u.lK_a + a * N * P;
      for (int i = 0; i < N; ++i) {
        const double* l2i = u.l2 + i * N;
        double sx = 0.0;
        for (int j = 0; j < N; ++j) sx += l2i[j] * xi_ia[j];
        lxa[i] = sx;

        for (int b = 0; b < B; ++b) {
          const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
          for (int p = 0; p < pb; ++p) {
            double s = 0.0;
            for (int row = 0; row < nb; ++row) s += l2i[rb + row] * Ka[(rb + row) * P + (ob + p)];
            lKa[i * P + (ob + p)] = s;
          }
        }
      }
    }
  }

  /// Evaluate contracted third derivatives `c3` (length \f$P\f$) and `C` (\f$A \times P \times P\f$).
  LAPLACE_HD void d3_contracted(const Inner& inner, const unit_type& u, const double* M, double* c3, double* C) const {
    const int P = u.P;
    if (!u.valid) {
      fill_nan(c3, P);
      if (u.A > 0 && C != nullptr) fill_nan(C, u.A * P * P);
      return;
    }

    const int B = u.B;
    const int N = u.N;

    // JM = J M (N x P).
    for (int b = 0; b < B; ++b) {
      const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
      const double* G1b = G_ptr(u, b, 1);
      for (int row = 0; row < nb; ++row) {
        double* dst = u.JM + (rb + row) * P;
        for (int q = 0; q < P; ++q) {
          double s = 0.0;
          for (int p = 0; p < pb; ++p) s += G1b[p * nb + row] * M[(ob + p) * P + q];
          dst[q] = s;
        }
      }
    }

    // Mi = JM J' (N x N, symmetric).
    for (int i = 0; i < N; ++i) {
      const double* JMi = u.JM + i * P;
      for (int c = 0; c < B; ++c) {
        const int rc = u.r[c], nc = u.n[c], oc = u.o[c], pc = u.p[c];
        const double* G1c = G_ptr(u, c, 1);
        for (int row = 0; row < nc; ++row) {
          const int j = rc + row;
          if (j < i) continue;
          double s = 0.0;
          for (int q = 0; q < pc; ++q) s += JMi[oc + q] * G1c[q * nc + row];
          u.Mi[i * N + j] = s;
          u.Mi[j * N + i] = s;
        }
      }
    }

    inner.d3_contracted(u.inner, u.Mi, u.c3i, u.A > 0 ? u.Ci : nullptr);

    // gM_i = sum_{pq} G2_i[p, q] M_{pq}.
    for (int b = 0; b < B; ++b) {
      const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
      contract2_with_matrix(pb, nb, G_ptr(u, b, 2), M + ob * P + ob, P, u.gM + rb);
    }

    // h = c3i + l2 gM (N), v = l2 JM (N x P).
    for (int i = 0; i < N; ++i) {
      const double* l2i = u.l2 + i * N;
      double sh = u.c3i[i];
      for (int j = 0; j < N; ++j) sh += l2i[j] * u.gM[j];
      u.h[i] = sh;

      double* vi = u.v + i * P;
      for (int q = 0; q < P; ++q) {
        double sv = 0.0;
        for (int j = 0; j < N; ++j) sv += l2i[j] * u.JM[j * P + q];
        vi[q] = sv;
      }
    }

    // c3 = J' h + 2 sum_i (G2_i v_i) + (W^(3) : M).
    for (int b = 0; b < B; ++b) {
      const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
      const double* G1b = G_ptr(u, b, 1);
      const double* G2b = G_ptr(u, b, 2);
      const double* W3b = W_ptr(u, b, 3);
      double* c3b = c3 + ob;

      // W3_b : M_bb -> c3b.
      contract3_with_matrix(pb, 1, W3b, M + ob * P + ob, P, c3b);

      // J' h.
      for (int t = 0; t < pb; ++t) {
        double s = 0.0;
        for (int row = 0; row < nb; ++row) s += G1b[t * nb + row] * u.h[rb + row];
        c3b[t] += s;
      }

      // 2 sum_{row} (G2_{b,row} v_{rb+row}).
      int rk = 0;
      for (int p = 0; p < pb; ++p) {
        for (int q = p; q < pb; ++q, ++rk) {
          const double* g = G2b + rk * nb;
          double sp = 0.0;
          double sq = 0.0;
          for (int row = 0; row < nb; ++row) {
            const double gv = g[row];
            const double* vr = u.v + (rb + row) * P + ob;
            sp += gv * vr[q];
            if (p != q) sq += gv * vr[p];
          }
          c3b[p] += 2.0 * sp;
          if (p != q) c3b[q] += 2.0 * sq;
        }
      }
    }

    // C_a = J' Ci_a J + lK_a' J + (lK_a' J)' + sum_i lx[a]_i G2_i + W^(3) x_a.
    for (int a = 0; a < u.A; ++a) {
      double* Ca = C + a * P * P;
      const double* Cia = u.Ci + a * N * N;
      const double* lKa = u.lK_a + a * N * P;
      const double* lxa = u.lx + a * N;
      const double* xa = u.xi + a * P;

      // tmp_NP = Ci_a J (N x P).
      for (int i = 0; i < N; ++i) {
        const double* Ciai = Cia + i * N;
        double* ti = u.tmp_NP + i * P;
        for (int c = 0; c < B; ++c) {
          const int rc = u.r[c], nc = u.n[c], oc = u.o[c], pc = u.p[c];
          const double* G1c = G_ptr(u, c, 1);
          for (int q = 0; q < pc; ++q) {
            double s = 0.0;
            for (int row = 0; row < nc; ++row) s += Ciai[rc + row] * G1c[q * nc + row];
            ti[oc + q] = s;
          }
        }
      }

      // Ca = J' tmp_NP.
      for (int b = 0; b < B; ++b) {
        const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
        const double* G1b = G_ptr(u, b, 1);
        for (int p = 0; p < pb; ++p) {
          double* Cap = Ca + (ob + p) * P;
          for (int q = 0; q < P; ++q) {
            double s = 0.0;
            for (int row = 0; row < nb; ++row) s += G1b[p * nb + row] * u.tmp_NP[(rb + row) * P + q];
            Cap[q] = s;
          }
        }
      }

      // Ca += lK_a' J + (lK_a' J)'.
      for (int p = 0; p < P; ++p) {
        for (int c = 0; c < B; ++c) {
          const int rc = u.r[c], nc = u.n[c], oc = u.o[c], pc = u.p[c];
          const double* G1c = G_ptr(u, c, 1);
          for (int q = 0; q < pc; ++q) {
            double s = 0.0;
            for (int row = 0; row < nc; ++row) s += lKa[(rc + row) * P + p] * G1c[q * nc + row];
            Ca[p * P + (oc + q)] += s;
            Ca[(oc + q) * P + p] += s;
          }
        }
      }

      // Diagonal blocks: sum_i lx[a]_i G2_i + W^(3) x_a.
      for (int b = 0; b < B; ++b) {
        const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
        const double* G2b = G_ptr(u, b, 2);
        const double* W3b = W_ptr(u, b, 3);
        int rk = 0;
        for (int p = 0; p < pb; ++p) {
          for (int q = p; q < pb; ++q, ++rk) {
            double s = 0.0;
            const double* g = G2b + rk * nb;
            for (int row = 0; row < nb; ++row) s += lxa[rb + row] * g[row];
            Ca[(ob + p) * P + (ob + q)] += s;
            if (p != q) Ca[(ob + q) * P + (ob + p)] += s;
          }
        }
        contract3_with_vector(pb, W3b, xa + ob, Ca + ob * P + ob, P);
      }
    }
  }

  /**
   * \brief Evaluate contracted fourth derivatives \f$n_{ab}\f$ for \f$0 \le a \le b < A\f$.
   *
   * Precondition: must be called after `d3_contracted()` with the same matrix `M`, whose
   * intermediate products (`Mi`, `JM`, `gM`, `h`, `v`, `c3i`, `Ci`) are reused from `u`.
   */
  LAPLACE_HD void d4_contracted(const Inner& inner, const unit_type& u, const double* M, double* n) const {
    if (u.A <= 0) return;
    const int nAB = u.A * (u.A + 1) / 2;
    if (!u.valid) {
      fill_nan(n, nAB);
      return;
    }

    const int B = u.B;
    const int N = u.N;
    const int P = u.P;

    inner.d4_contracted(u.inner, u.Mi, n);

    // gMt_i[p] = sum_{qr} G3_i[p, q, r] M_{qr}, then gMx[a]_i = sum_p gMt_i[p] x_a[p].
    for (int i = 0; i < u.A * N; ++i) u.gMx[i] = 0.0;
    for (int b = 0; b < B; ++b) {
      const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
      double* gMtb = u.tmp_NP;
      contract3_with_matrix(pb, nb, G_ptr(u, b, 3), M + ob * P + ob, P, gMtb);
      for (int a = 0; a < u.A; ++a) {
        const double* xa = u.xi + a * P + ob;
        double* gMxa = u.gMx + a * N + rb;
        for (int p = 0; p < pb; ++p) {
          const double xp = xa[p];
          const double* col = gMtb + p * nb;
          for (int row = 0; row < nb; ++row) gMxa[row] += col[row] * xp;
        }
      }
    }

    // Q_a = K_a JM' (N x N) and KM_a = K_a M (N x P).
    for (int a = 0; a < u.A; ++a) {
      const double* Ka = u.K_a + a * N * P;
      double* Qa = u.Q_a + a * N * N;
      double* KMa = u.KM_a + a * N * P;
      for (int b = 0; b < B; ++b) {
        const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
        for (int row = 0; row < nb; ++row) {
          const int i = rb + row;
          const double* Kai = Ka + i * P + ob;
          double* Qai = Qa + i * N;
          for (int j = 0; j < N; ++j) {
            const double* JMj = u.JM + j * P + ob;
            double s = 0.0;
            for (int p = 0; p < pb; ++p) s += Kai[p] * JMj[p];
            Qai[j] = s;
          }
          double* KMai = KMa + i * P;
          for (int q = 0; q < P; ++q) {
            double s = 0.0;
            for (int p = 0; p < pb; ++p) s += Kai[p] * M[(ob + p) * P + q];
            KMai[q] = s;
          }
        }
      }
    }

    // Accumulate sum_b x_a' Z_b x_b into n[ab], with Z_b = 2 Y_b + (W_b^(4) : M_bb).
    for (int b = 0; b < B; ++b) {
      const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
      double* Zb = u.Z_buf;
      for (int i = 0; i < pb * pb; ++i) Zb[i] = 0.0;

      // 2 Y_b[q, r] = 2 sum_{row} sum_p G3_b[p, q, r; row] v[rb + row, ob + p].
      const double* G3b = G_ptr(u, b, 3);
      int rk = 0;
      for (int t0 = 0; t0 < pb; ++t0) {
        for (int t1 = t0; t1 < pb; ++t1) {
          for (int t2 = t1; t2 < pb; ++t2, ++rk) {
            double scale = 1.0;
            if (t0 == t2) {
              scale = 1.0 / 6.0;
            } else if (t0 == t1 || t1 == t2) {
              scale = 0.5;
            }
            const int perm[6][3] = {
                {t0, t1, t2}, {t0, t2, t1}, {t1, t0, t2}, {t1, t2, t0}, {t2, t0, t1}, {t2, t1, t0},
            };
            const double* g = G3b + rk * nb;
            for (int s = 0; s < 6; ++s) {
              const int p = perm[s][0], q = perm[s][1], r = perm[s][2];
              double acc = 0.0;
              for (int row = 0; row < nb; ++row) acc += g[row] * u.v[(rb + row) * P + (ob + p)];
              Zb[q * pb + r] += 2.0 * scale * acc;
            }
          }
        }
      }

      // W_b^(4) : M_bb.
      contract4_with_matrix(pb, W_ptr(u, b, 4), M + ob * P + ob, P, Zb, pb);

      int ab = 0;
      for (int a = 0; a < u.A; ++a) {
        const double* xa = u.xi + a * P + ob;
        for (int b_dir = a; b_dir < u.A; ++b_dir, ++ab) {
          const double* xb = u.xi + b_dir * P + ob;
          double acc = 0.0;
          for (int q = 0; q < pb; ++q) {
            double s = 0.0;
            for (int r = 0; r < pb; ++r) s += Zb[q * pb + r] * xb[r];
            acc += xa[q] * s;
          }
          n[ab] += acc;
        }
      }
    }

    // Remaining inner-coupled terms for a <= b.
    int ab = 0;
    for (int a = 0; a < u.A; ++a) {
      const double* Cia = u.Ci + a * N * N;
      const double* Qa = u.Q_a + a * N * N;
      const double* Ka = u.K_a + a * N * P;
      const double* KMa = u.KM_a + a * N * P;
      const double* gMxa = u.gMx + a * N;
      const double* lxa = u.lx + a * N;
      for (int b_dir = a; b_dir < u.A; ++b_dir, ++ab) {
        const double* Cib = u.Ci + b_dir * N * N;
        const double* Qb = u.Q_a + b_dir * N * N;
        const double* lKb = u.lK_a + b_dir * N * P;
        const double* gMxb = u.gMx + b_dir * N;
        const double* lxb = u.lx + b_dir * N;
        const double* xi_ib = u.xi_i + b_dir * N;
        const double* xb = u.xi + b_dir * P;

        // gab_i = K_a[i, .] . x_b.
        for (int blk = 0; blk < B; ++blk) {
          const int rb = u.r[blk], nb = u.n[blk], ob = u.o[blk], pb = u.p[blk];
          for (int row = 0; row < nb; ++row) {
            const int i = rb + row;
            const double* Kai = Ka + i * P + ob;
            double s = 0.0;
            for (int p = 0; p < pb; ++p) s += Kai[p] * xb[ob + p];
            u.gab[i] = s;
          }
        }

        double t_gMCx = 0.0;
        double t_hgab = 0.0;
        double t_gMxlx = 0.0;
        for (int i = 0; i < N; ++i) {
          double s = 0.0;
          const double* Ciai = Cia + i * N;
          for (int j = 0; j < N; ++j) s += Ciai[j] * xi_ib[j];
          t_gMCx += u.gM[i] * s;
          t_hgab += u.h[i] * u.gab[i];
          t_gMxlx += gMxa[i] * lxb[i] + gMxb[i] * lxa[i];
        }

        double t_CiQ = 0.0;
        for (int idx = 0; idx < N * N; ++idx) t_CiQ += Cib[idx] * Qa[idx] + Cia[idx] * Qb[idx];

        double t_KMlK = 0.0;
        for (int idx = 0; idx < N * P; ++idx) t_KMlK += KMa[idx] * lKb[idx];

        n[ab] += t_gMCx + t_hgab + 2.0 * t_CiQ + t_gMxlx + 2.0 * t_KMlK;
      }
    }
  }
};

}  // namespace detail_block_chain

}  // namespace laplace::distrib
