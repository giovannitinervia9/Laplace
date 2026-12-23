// Unit-level derivative kernel for elliptical_copula_distrib<E, D...>.
//
// Map and block structure:
//   The copula log-density is the Gaussian unit kernel `inner` evaluated at y = 0
//   with N = d + m inner parameters s = (mu, lambda), where mu_k = -z_k(y_k; theta_k)
//   for k = 0..d-1 and lambda = log_cholesky_map<S>(eta) (m = d(d+1)/2), plus the
//   marginal terms sum_k (log f_k(y_k; theta_k) + z_k^2 / 2 + log(2 pi) / 2).
//
//   The P outer parameters (theta_0, ..., theta_{d-1}, eta) partition into d + 1 blocks:
//     - block b = k < d: inner row r_b = k (n_b = 1), outer columns o_b .. o_b + p_b - 1;
//       derivative tables G_k^(K) = -z_k^(K) (lexicographic sym_tensor order).
//     - block b = d: inner rows r_d = d .. d + m - 1 (n_d = m), outer columns o_d .. o_d + q - 1;
//       derivative tables G_d^(K) from log_cholesky_map<S>.
//   Every inner parameter depends on the outer parameters of its own block only.
//
// Weighted tables W_b^(K) (K = 1..order):
//   - for b = d: W_d^(K) = sum_{row} l1[d + row] G_d^(K)[row], l1 = inner gradient;
//   - for b = k < d, with e = z_k - l1[k] and f = log f_k:
//       W_k^(1)_a    = f_a + e z_a
//       W_k^(2)_ab   = f_ab + e z_ab + z_a z_b
//       W_k^(3)_abc  = f_abc + e z_abc + z_ab z_c + z_ac z_b + z_bc z_a
//       W_k^(4)_abcd = f_abcd + e z_abcd + z_abc z_d + z_abd z_c + z_acd z_b + z_bcd z_a
//                      + z_ab z_cd + z_ac z_bd + z_ad z_bc.
//
// Derivatives:
//   value = inner.value + sum_k (f_k + z_k^2 / 2 + log(2 pi) / 2).
//   d1: g[o_b + p] = W_b^(1)[p].
//   d2: H = sum_{b,c} G1_b' l2[b,c] G1_c + diag_b(W_b^(2)), full symmetric P x P.
//
// Contracted orders 3 and 4 (symmetric P x P matrix M, A outer directions x_a, J = diag_b(G1_b)):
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
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>

#include <type_traits>

namespace laplace::distrib {

namespace detail_copula_unit {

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

// Marginal weighted tables W_k^(K), one function per order. Inputs g1..g4 hold -z_k^(1..4).
LAPLACE_HD void fill_margin_W1(int pk, double e, const double* g1, const double* f1, double* w1) {
  for (int a = 0; a < pk; ++a) w1[a] = f1[a] - e * g1[a];
}

LAPLACE_HD void fill_margin_W2(int pk, double e, const double* g1, const double* g2, const double* f2, double* w2) {
  int rank = 0;
  for (int a = 0; a < pk; ++a) {
    for (int b = a; b < pk; ++b, ++rank) {
      w2[rank] = f2[rank] - e * g2[rank] + g1[a] * g1[b];
    }
  }
}

LAPLACE_HD void fill_margin_W3(int pk, double e, const double* g1, const double* g2, const double* g3,
                               const double* f3, double* w3) {
  int rank = 0;
  for (int a = 0; a < pk; ++a) {
    for (int b = a; b < pk; ++b) {
      const int tab[2] = {a, b};
      const int rab = pdmat::sorted_tuple_rank(pk, 2, tab);
      for (int c = b; c < pk; ++c, ++rank) {
        const int tac[2] = {a, c};
        const int tbc[2] = {b, c};
        const int rac = pdmat::sorted_tuple_rank(pk, 2, tac);
        const int rbc = pdmat::sorted_tuple_rank(pk, 2, tbc);
        w3[rank] = f3[rank] - e * g3[rank] + g2[rab] * g1[c] + g2[rac] * g1[b] + g2[rbc] * g1[a];
      }
    }
  }
}

LAPLACE_HD void fill_margin_W4(int pk, double e, const double* g1, const double* g2, const double* g3,
                               const double* g4, const double* f4, double* w4) {
  int rank = 0;
  for (int a = 0; a < pk; ++a) {
    for (int b = a; b < pk; ++b) {
      const int tab[2] = {a, b};
      const int rab = pdmat::sorted_tuple_rank(pk, 2, tab);
      for (int c = b; c < pk; ++c) {
        const int tac[2] = {a, c};
        const int tbc[2] = {b, c};
        const int tabc[3] = {a, b, c};
        const int rac = pdmat::sorted_tuple_rank(pk, 2, tac);
        const int rbc = pdmat::sorted_tuple_rank(pk, 2, tbc);
        const int rabc = pdmat::sorted_tuple_rank(pk, 3, tabc);
        for (int d_ = c; d_ < pk; ++d_, ++rank) {
          const int tad[2] = {a, d_};
          const int tbd[2] = {b, d_};
          const int tcd[2] = {c, d_};
          const int tabd[3] = {a, b, d_};
          const int tacd[3] = {a, c, d_};
          const int tbcd[3] = {b, c, d_};
          const int rad = pdmat::sorted_tuple_rank(pk, 2, tad);
          const int rbd = pdmat::sorted_tuple_rank(pk, 2, tbd);
          const int rcd = pdmat::sorted_tuple_rank(pk, 2, tcd);
          const int rabd = pdmat::sorted_tuple_rank(pk, 3, tabd);
          const int racd = pdmat::sorted_tuple_rank(pk, 3, tacd);
          const int rbcd = pdmat::sorted_tuple_rank(pk, 3, tbcd);
          w4[rank] = f4[rank] - e * g4[rank] + g3[rabc] * g1[d_] + g3[rabd] * g1[c] + g3[racd] * g1[b] +
                     g3[rbcd] * g1[a] + g2[rab] * g2[rcd] + g2[rac] * g2[rbd] + g2[rad] * g2[rbc];
        }
      }
    }
  }
}

}  // namespace detail_copula_unit

/**
 * \ingroup distrib_elliptical_copula
 * \brief Specialized unit-derivative kernel for `elliptical_copula_distrib<E, D...>`.
 *
 * Composes the unstructured log-Cholesky Gaussian unit kernel with the marginal
 * normal-score transformations and `pdmat::log_cholesky_map<S>`.
 *
 * \tparam E Elliptical Gaussian coupling (`mvgaussian1_distrib<S>` or `mvgaussian2_distrib<S>`).
 * \tparam D Univariate continuous margin distribution types.
 */
template <class E, class... D>
struct mv_unit_kernel<elliptical_copula_distrib<E, D...>> {
  using distrib_type = elliptical_copula_distrib<E, D...>;
  using structure_type = typename detail_copula::elliptical_part<E>::structure_type;
  using inner_law_type = typename detail_copula::elliptical_part<E>::inner_law;
  using inner_kernel_type = typename detail_copula::elliptical_part<E>::unit;
  static constexpr int max_dim = distrib_type::max_dim;

  /// Underlying elliptical copula distribution.
  distrib_type law;

  /// Per-unit prepared state referencing caller-owned inputs and workspace.
  struct unit_type {
    const double* y = nullptr;
    const double* par = nullptr;
    const double* xi = nullptr;
    int A = 0;
    int order = 0;
    int d = 0;
    int m = 0;
    int N = 0;
    int P = 0;
    bool valid = true;

    int o[max_dim + 1] = {};
    int r[max_dim + 1] = {};
    int n[max_dim + 1] = {};
    int p[max_dim + 1] = {};
    int g_off[max_dim + 1] = {};
    int w_off[max_dim + 1] = {};

    typename inner_kernel_type::unit_type inner{};

    double* z = nullptr;
    double* fk = nullptr;
    double* zeros = nullptr;
    double* s = nullptr;
    double* G_d = nullptr;
    double* map_w = nullptr;
    double* inner_w = nullptr;

    double* l1 = nullptr;
    double* G_m = nullptr;
    double* W_buf = nullptr;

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

  /// Construct the kernel from a copula distribution instance.
  LAPLACE_HD explicit mv_unit_kernel(const distrib_type& l) : law(l) {}

  /// Total number of scalar parameters \f$P = \sum_k p_k + q\f$.
  LAPLACE_HD int param_size() const { return law.param_size(0); }

  /// Number of workspace `double`s required by `prepare()`.
  LAPLACE_HD int scratch_size(int order, int A) const { return carve(order, A, nullptr, nullptr); }

  /**
   * \brief Prepare per-unit state in caller workspace `w`.
   * \param y Observation vector of length `law.dim()`.
   * \param par Parameter vector \f$(\theta_0, \dots, \theta_{d-1}, \eta)\f$ of length `param_size()`.
   * \param order Highest derivative order to be evaluated (\f$0 \le \text{order} \le 4\f$).
   * \param A Number of directions \f$A \ge 0\f$.
   * \param w Caller workspace of at least `scratch_size(order, A)` doubles.
   * \return Prepared `unit_type` valid while `y`, `par`, and `w` remain alive.
   */
  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w) const {
    unit_type u{};
    u.y = y;
    u.par = par;
    u.xi = nullptr;
    u.A = A;
    u.order = order;
    u.valid = true;
    carve(order, A, w, &u);

    const int d = u.d;
    const int m = u.m;
    const pdmat::log_cholesky_map<structure_type> map{law.structure};
    map.fill(par + u.o[d], order, u.G_d, u.map_w);
    for (int i = 0; i < m; ++i) u.s[d + i] = u.G_d[i];

    for (int k = 0; k < d; ++k) {
      u.zeros[k] = 0.0;
      const double yk = y[k];
      const double* thk = par + u.o[k];
      law.prototypes.visit(law.margin[k], [&](const auto& proto) {
        using Dk = std::remove_cvref_t<decltype(proto)>;
        const Dk dk = detail_copula::make_law(proto, thk);
        const double fk = dk.logpdf(yk);
        const double zk = distrib_normal_score(dk, yk);
        const bool ok = (fk > -distrib_infinity) && (fk < distrib_infinity) && (zk > -distrib_infinity) &&
                        (zk < distrib_infinity);
        if (!ok) {
          u.valid = false;
          u.fk[k] = -distrib_infinity;
          u.z[k] = 0.0;
          u.s[k] = 0.0;
          return;
        }
        u.fk[k] = fk;
        u.z[k] = zk;
        u.s[k] = -zk;
        if (order >= 1) {
          constexpr int Pk = Dk::n_params;
          double* gk = u.G_m + u.g_off[k];
          const sym_tensor<Pk, 1> z1 = distrib_normal_score_d1(dk, yk, zk);
          for (int i = 0; i < sym_tensor_size(Pk, 1); ++i) gk[i] = -z1[i];
          if (order >= 2) {
            const sym_tensor<Pk, 2> z2 = distrib_normal_score_d2(dk, yk, zk, z1);
            double* g2 = gk + detail_copula_unit::block_order_offset(Pk, 2);
            for (int i = 0; i < sym_tensor_size(Pk, 2); ++i) g2[i] = -z2[i];
            if (order >= 3) {
              const sym_tensor<Pk, 3> z3 = distrib_normal_score_d3(dk, yk, zk, z1, z2);
              double* g3 = gk + detail_copula_unit::block_order_offset(Pk, 3);
              for (int i = 0; i < sym_tensor_size(Pk, 3); ++i) g3[i] = -z3[i];
              if (order >= 4) {
                const sym_tensor<Pk, 4> z4 = distrib_normal_score_d4(dk, yk, zk, z1, z2, z3);
                double* g4 = gk + detail_copula_unit::block_order_offset(Pk, 4);
                for (int i = 0; i < sym_tensor_size(Pk, 4); ++i) g4[i] = -z4[i];
              }
            }
          }
        }
      });
    }

    const inner_kernel_type inner{inner_law_type{detail_mv_unit::log_chol{d}}};
    u.inner = inner.prepare(u.zeros, u.s, order, A, u.inner_w);

    if (order >= 1 && u.valid) {
      inner.d1(u.inner, u.l1);

      for (int k = 0; k < d; ++k) {
        const double yk = y[k];
        const double* thk = par + u.o[k];
        const double ek = u.z[k] - u.l1[k];
        law.prototypes.visit(law.margin[k], [&](const auto& proto) {
          using Dk = std::remove_cvref_t<decltype(proto)>;
          constexpr int Pk = Dk::n_params;
          const Dk dk = detail_copula::make_law(proto, thk);
          const double* g1 = G_ptr(u, k, 1);
          const sym_tensor<Pk, 1> f1 = detail_normal_score::eval_logpdf_dy_dk<0, 1>(dk, yk);
          detail_copula_unit::fill_margin_W1(Pk, ek, g1, f1.v, W_ptr(u, k, 1));
          if (order >= 2) {
            const double* g2 = G_ptr(u, k, 2);
            const sym_tensor<Pk, 2> f2 = detail_normal_score::eval_logpdf_dy_dk<0, 2>(dk, yk);
            detail_copula_unit::fill_margin_W2(Pk, ek, g1, g2, f2.v, W_ptr(u, k, 2));
          }
          if (order >= 3) {
            const double* g2 = G_ptr(u, k, 2);
            const double* g3 = G_ptr(u, k, 3);
            const sym_tensor<Pk, 3> f3 = detail_normal_score::eval_logpdf_dy_dk<0, 3>(dk, yk);
            detail_copula_unit::fill_margin_W3(Pk, ek, g1, g2, g3, f3.v, W_ptr(u, k, 3));
          }
          if (order >= 4) {
            const double* g2 = G_ptr(u, k, 2);
            const double* g3 = G_ptr(u, k, 3);
            const double* g4 = G_ptr(u, k, 4);
            const sym_tensor<Pk, 4> f4 = detail_normal_score::eval_logpdf_dy_dk<0, 4>(dk, yk);
            detail_copula_unit::fill_margin_W4(Pk, ek, g1, g2, g3, g4, f4.v, W_ptr(u, k, 4));
          }
        });
      }

      // Weighted tables W_d^(K) for the structure block b = d.
      const int q = u.p[d];
      for (int K = 1; K <= order; ++K) {
        const int n_tup = pdmat::tuple_count(q, K);
        const double* Gd = G_ptr(u, d, K);
        double* Wd = W_ptr(u, d, K);
        for (int rk = 0; rk < n_tup; ++rk) {
          double acc = 0.0;
          const double* col = Gd + rk * m;
          for (int row = 0; row < m; ++row) acc += u.l1[d + row] * col[row];
          Wd[rk] = acc;
        }
      }
    }

    if (order >= 2 && u.valid) {
      inner.d2(u.inner, u.l2);
    }

    return u;
  }

  /// Evaluate the copula log-density \f$\ell(y; \mathrm{par})\f$.
  LAPLACE_HD double value(const unit_type& u) const {
    if (!u.valid) return -distrib_infinity;
    const inner_kernel_type inner{inner_law_type{detail_mv_unit::log_chol{u.d}}};
    double s = inner.value(u.inner);
    for (int k = 0; k < u.d; ++k) {
      s += u.fk[k] + 0.5 * u.z[k] * u.z[k] + detail_normal_score::half_log_2pi;
    }
    return s;
  }

  /// Evaluate the first derivative vector \f$g_p = \partial_p \ell\f$ of length \f$P\f$.
  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    if (!u.valid) {
      detail_copula_unit::fill_nan(g, u.P);
      return;
    }
    for (int b = 0; b <= u.d; ++b) {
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
      detail_copula_unit::fill_nan(H, P * P);
      return;
    }
    const int d = u.d;
    const int N = u.N;
    for (int i = 0; i < P * P; ++i) H[i] = 0.0;

    // H = sum_{b, c} G1_b' l2[b, c] G1_c, symmetric across blocks.
    for (int b = 0; b <= d; ++b) {
      const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
      const double* G1b = G_ptr(u, b, 1);
      for (int c = b; c <= d; ++c) {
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
  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    u.xi = xi;
    if (u.A <= 0 || u.order < 3 || !u.valid) return;

    const int d = u.d;
    const int N = u.N;
    const int P = u.P;

    for (int a = 0; a < u.A; ++a) {
      const double* xa = xi + a * P;
      double* xi_ia = u.xi_i + a * N;
      double* Ka = u.K_a + a * N * P;
      for (int i = 0; i < N * P; ++i) Ka[i] = 0.0;

      for (int b = 0; b <= d; ++b) {
        const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
        const double* G1b = G_ptr(u, b, 1);
        const double* G2b = G_ptr(u, b, 2);
        for (int row = 0; row < nb; ++row) {
          double s = 0.0;
          for (int p = 0; p < pb; ++p) s += G1b[p * nb + row] * xa[ob + p];
          xi_ia[rb + row] = s;
        }
        detail_copula_unit::contract2_with_vector(pb, nb, G2b, xa + ob, Ka + rb * P + ob, P);
      }
    }

    const inner_kernel_type inner{inner_law_type{detail_mv_unit::log_chol{d}}};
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

        for (int b = 0; b <= d; ++b) {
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
  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    const int P = u.P;
    if (!u.valid) {
      detail_copula_unit::fill_nan(c3, P);
      if (u.A > 0 && C != nullptr) detail_copula_unit::fill_nan(C, u.A * P * P);
      return;
    }

    const int d = u.d;
    const int N = u.N;

    // JM = J M (N x P).
    for (int b = 0; b <= d; ++b) {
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
      for (int c = 0; c <= d; ++c) {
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

    const inner_kernel_type inner{inner_law_type{detail_mv_unit::log_chol{d}}};
    inner.d3_contracted(u.inner, u.Mi, u.c3i, u.A > 0 ? u.Ci : nullptr);

    // gM_i = sum_{pq} G2_i[p, q] M_{pq}.
    for (int b = 0; b <= d; ++b) {
      const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
      detail_copula_unit::contract2_with_matrix(pb, nb, G_ptr(u, b, 2), M + ob * P + ob, P, u.gM + rb);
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
    for (int b = 0; b <= d; ++b) {
      const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
      const double* G1b = G_ptr(u, b, 1);
      const double* G2b = G_ptr(u, b, 2);
      const double* W3b = W_ptr(u, b, 3);
      double* c3b = c3 + ob;

      // W3_b : M_bb -> c3b.
      detail_copula_unit::contract3_with_matrix(pb, 1, W3b, M + ob * P + ob, P, c3b);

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
        for (int c = 0; c <= d; ++c) {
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
      for (int b = 0; b <= d; ++b) {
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
        for (int c = 0; c <= d; ++c) {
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
      for (int b = 0; b <= d; ++b) {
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
        detail_copula_unit::contract3_with_vector(pb, W3b, xa + ob, Ca + ob * P + ob, P);
      }
    }
  }

  /**
   * \brief Evaluate contracted fourth derivatives \f$n_{ab}\f$ for \f$0 \le a \le b < A\f$.
   *
   * Precondition: must be called after `d3_contracted()` with the same matrix `M`, whose
   * intermediate products (`Mi`, `JM`, `gM`, `h`, `v`, `c3i`, `Ci`) are reused from `u`.
   */
  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    if (u.A <= 0) return;
    const int nAB = u.A * (u.A + 1) / 2;
    if (!u.valid) {
      detail_copula_unit::fill_nan(n, nAB);
      return;
    }

    const int d = u.d;
    const int N = u.N;
    const int P = u.P;

    const inner_kernel_type inner{inner_law_type{detail_mv_unit::log_chol{d}}};
    inner.d4_contracted(u.inner, u.Mi, n);

    // gMt_i[p] = sum_{qr} G3_i[p, q, r] M_{qr}, then gMx[a]_i = sum_p gMt_i[p] x_a[p].
    for (int i = 0; i < u.A * N; ++i) u.gMx[i] = 0.0;
    for (int b = 0; b <= d; ++b) {
      const int rb = u.r[b], nb = u.n[b], ob = u.o[b], pb = u.p[b];
      double* gMtb = u.tmp_NP;
      detail_copula_unit::contract3_with_matrix(pb, nb, G_ptr(u, b, 3), M + ob * P + ob, P, gMtb);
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
      for (int b = 0; b <= d; ++b) {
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
    for (int b = 0; b <= d; ++b) {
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
      detail_copula_unit::contract4_with_matrix(pb, W_ptr(u, b, 4), M + ob * P + ob, P, Zb, pb);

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
        for (int blk = 0; blk <= d; ++blk) {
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

 private:
  LAPLACE_HD const double* G_ptr(const unit_type& u, int b, int K) const {
    if (b == u.d) {
      const pdmat::log_cholesky_map<structure_type> map{law.structure};
      return u.G_d + map.offset(K);
    }
    return u.G_m + u.g_off[b] + detail_copula_unit::block_order_offset(u.p[b], K);
  }

  LAPLACE_HD double* W_ptr(const unit_type& u, int b, int K) const {
    return u.W_buf + u.w_off[b] + detail_copula_unit::block_order_offset(u.p[b], K);
  }

  LAPLACE_HD int carve(int order, int A, double* w, unit_type* u) const {
    const int d = law.dim();
    const int m = pdmat::packed_size(d);
    const int N = d + m;
    const pdmat::log_cholesky_map<structure_type> map{law.structure};
    const inner_kernel_type inner{inner_law_type{detail_mv_unit::log_chol{d}}};

    int o[max_dim + 1] = {};
    int r[max_dim + 1] = {};
    int n[max_dim + 1] = {};
    int p[max_dim + 1] = {};
    int g_off[max_dim + 1] = {};
    int w_off[max_dim + 1] = {};

    int P = 0;
    int g_m_total = 0;
    int w_total = 0;
    for (int k = 0; k < d; ++k) {
      const int pk = law.margin_param_count(k);
      o[k] = P;
      r[k] = k;
      n[k] = 1;
      p[k] = pk;
      P += pk;
      g_off[k] = g_m_total;
      w_off[k] = w_total;
      int sz = 0;
      for (int ord = 1; ord <= order; ++ord) sz += pdmat::tuple_count(pk, ord);
      g_m_total += sz;
      w_total += sz;
    }
    const int q = law.structure.n_params();
    o[d] = P;
    r[d] = d;
    n[d] = m;
    p[d] = q;
    P += q;
    g_off[d] = 0;
    w_off[d] = w_total;
    for (int ord = 1; ord <= order; ++ord) w_total += pdmat::tuple_count(q, ord);

    int off = 0;
    double* z = detail_copula_unit::carve_slice(w, off, d);
    double* fk = detail_copula_unit::carve_slice(w, off, d);
    double* zeros = detail_copula_unit::carve_slice(w, off, d);
    double* s = detail_copula_unit::carve_slice(w, off, N);
    double* G_d = detail_copula_unit::carve_slice(w, off, map.table_size(order));
    double* map_w = detail_copula_unit::carve_slice(w, off, map.scratch_size(order));
    double* inner_w = detail_copula_unit::carve_slice(w, off, inner.scratch_size(order, A));

    double* l1 = nullptr;
    double* G_m = nullptr;
    double* W_buf = nullptr;
    if (order >= 1) {
      l1 = detail_copula_unit::carve_slice(w, off, N);
      G_m = detail_copula_unit::carve_slice(w, off, g_m_total);
      W_buf = detail_copula_unit::carve_slice(w, off, w_total);
    }

    double* l2 = nullptr;
    if (order >= 2) {
      l2 = detail_copula_unit::carve_slice(w, off, N * N);
    }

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
    if (order >= 3) {
      JM = detail_copula_unit::carve_slice(w, off, N * P);
      Mi = detail_copula_unit::carve_slice(w, off, N * N);
      c3i = detail_copula_unit::carve_slice(w, off, N);
      gM = detail_copula_unit::carve_slice(w, off, N);
      h = detail_copula_unit::carve_slice(w, off, N);
      v = detail_copula_unit::carve_slice(w, off, N * P);
      tmp_NP = detail_copula_unit::carve_slice(w, off, N * P);
      if (A > 0) {
        xi_i = detail_copula_unit::carve_slice(w, off, A * N);
        lx = detail_copula_unit::carve_slice(w, off, A * N);
        K_a = detail_copula_unit::carve_slice(w, off, A * N * P);
        lK_a = detail_copula_unit::carve_slice(w, off, A * N * P);
        Ci = detail_copula_unit::carve_slice(w, off, A * N * N);
      }
    }

    double* gMx = nullptr;
    double* Q_a = nullptr;
    double* KM_a = nullptr;
    double* Z_buf = nullptr;
    double* gab = nullptr;
    if (order >= 4 && A > 0) {
      gMx = detail_copula_unit::carve_slice(w, off, A * N);
      Q_a = detail_copula_unit::carve_slice(w, off, A * N * N);
      KM_a = detail_copula_unit::carve_slice(w, off, A * N * P);
      Z_buf = detail_copula_unit::carve_slice(w, off, P * P);
      gab = detail_copula_unit::carve_slice(w, off, N);
    }

    if (u != nullptr) {
      u->d = d;
      u->m = m;
      u->N = N;
      u->P = P;
      for (int b = 0; b <= d; ++b) {
        u->o[b] = o[b];
        u->r[b] = r[b];
        u->n[b] = n[b];
        u->p[b] = p[b];
        u->g_off[b] = g_off[b];
        u->w_off[b] = w_off[b];
      }
      u->z = z;
      u->fk = fk;
      u->zeros = zeros;
      u->s = s;
      u->G_d = G_d;
      u->map_w = map_w;
      u->inner_w = inner_w;
      u->l1 = l1;
      u->G_m = G_m;
      u->W_buf = W_buf;
      u->l2 = l2;
      u->JM = JM;
      u->Mi = Mi;
      u->c3i = c3i;
      u->gM = gM;
      u->h = h;
      u->v = v;
      u->tmp_NP = tmp_NP;
      u->xi_i = xi_i;
      u->lx = lx;
      u->K_a = K_a;
      u->lK_a = lK_a;
      u->Ci = Ci;
      u->gMx = gMx;
      u->Q_a = Q_a;
      u->KM_a = KM_a;
      u->Z_buf = Z_buf;
      u->gab = gab;
    }
    return off;
  }
};

}  // namespace laplace::distrib
