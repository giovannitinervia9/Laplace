// Fourth and fifth directional derivatives of multivariate distributions along
// weighted triples of directions and A extra directions, with optional scalar
// link functions theta_j = g_j(eta_j).
#pragma once

#include <laplace/distrib/multivariate_unit.hpp>

namespace laplace::distrib {

namespace detail_mv_unit {

// Partial Bell polynomials b[k] = B_{c,k}(g[0], ..., g[4]) for k = 1..c
// (1 <= c <= 5), where g[r] = g^(r+1).
LAPLACE_HD void link_bell(const double g[5], int c, double b[6]) {
  const double g1 = g[0];
  const double g2 = g[1];
  const double g3 = g[2];
  const double g4 = g[3];
  const double g5 = g[4];
  b[0] = 0.0;
  if (c == 1) {
    b[1] = g1;
  } else if (c == 2) {
    b[1] = g2;
    b[2] = g1 * g1;
  } else if (c == 3) {
    b[1] = g3;
    b[2] = 3.0 * g1 * g2;
    b[3] = g1 * g1 * g1;
  } else if (c == 4) {
    const double g1_2 = g1 * g1;
    b[1] = g4;
    b[2] = 4.0 * g1 * g3 + 3.0 * g2 * g2;
    b[3] = 6.0 * g1_2 * g2;
    b[4] = g1_2 * g1_2;
  } else if (c == 5) {
    const double g1_2 = g1 * g1;
    const double g1_3 = g1_2 * g1;
    b[1] = g5;
    b[2] = 5.0 * g1 * g4 + 10.0 * g2 * g3;
    b[3] = 10.0 * g1_2 * g3 + 15.0 * g1 * g2 * g2;
    b[4] = 10.0 * g1_3 * g2;
    b[5] = g1_3 * g1_2;
  }
}

// Sum over the 52 set partitions of {0, 1, 2, 3, 4} of R.h(m, c) * prod delta[B],
// where m is the number of blocks and delta is indexed by 5-bit subset mask.
template <class Radial>
LAPLACE_HD double partition_sum5(const Radial& R, const double* delta, int c) {
  // m = 1 (1 partition).
  const double p1 = delta[31];

  // m = 2 (15 partitions: unique block S containing bit 0, S != 31).
  double p2 = 0.0;
  for (int S = 1; S < 31; S += 2) {
    p2 += delta[S] * delta[31 ^ S];
  }

  // m = 3 (10 partitions of shape 1+1+3 and 15 partitions of shape 1+2+2).
  double p3 = 0.0;
  for (int i = 0; i < 5; ++i) {
    const int bi = 1 << i;
    for (int j = i + 1; j < 5; ++j) {
      const int bj = 1 << j;
      p3 += delta[bi] * delta[bj] * delta[31 ^ bi ^ bj];
    }
    int e[4];
    int k = 0;
    for (int j = 0; j < 5; ++j) {
      if (j != i) e[k++] = 1 << j;
    }
    p3 += delta[bi] * (delta[e[0] | e[1]] * delta[e[2] | e[3]] + delta[e[0] | e[2]] * delta[e[1] | e[3]] +
                       delta[e[0] | e[3]] * delta[e[1] | e[2]]);
  }

  // m = 4 (10 partitions of shape 2+1+1+1).
  double p4 = 0.0;
  for (int i = 0; i < 5; ++i) {
    const int bi = 1 << i;
    for (int j = i + 1; j < 5; ++j) {
      const int bj = 1 << j;
      double singles = 1.0;
      for (int k = 0; k < 5; ++k) {
        if (k != i && k != j) singles *= delta[1 << k];
      }
      p4 += delta[bi | bj] * singles;
    }
  }

  // m = 5 (1 partition of shape 1+1+1+1+1).
  const double p5 = delta[1] * delta[2] * delta[4] * delta[8] * delta[16];

  return R.h(1, c) * p1 + R.h(2, c) * p2 + R.h(3, c) * p3 + R.h(4, c) * p4 + R.h(5, c) * p5;
}

// K-th directional derivative (K = 4 or 5) of h(delta, shape) along K directions
// whose subset delta-derivatives live in delta[mask] and whose shape components
// live in dnu[0..K).
template <int K, class Radial>
LAPLACE_HD double compose_order(const Radial& R, const double* delta, const double* dnu) {
  static_assert(K == 4 || K == 5, "compose_order supports orders 4 and 5");
  if constexpr (K == 4) {
    return compose<4>(R, delta, dnu, 0);
  } else {
    if constexpr (Radial::linear) {
      (void)dnu;
      return R.h(1, 0) * delta[31];
    } else if constexpr (Radial::n_shape == 0) {
      (void)dnu;
      return partition_sum5(R, delta, 0);
    } else {
      double total = 0.0;
      for (int U = 0; U <= 31; ++U) {
        double w = 1.0;
        int c = 0;
        bool skip = false;
        for (int i = 0; i < 5; ++i) {
          if (U & (1 << i)) {
            if (dnu[i] == 0.0) {
              skip = true;
              break;
            }
            w *= dnu[i];
            ++c;
          }
        }
        if (skip) continue;
        if (U == 0) {
          total += partition_sum5(R, delta, 0);
        } else {
          int b[4];
          int r = 0;
          for (int i = 0; i < 5; ++i) {
            if (!(U & (1 << i))) b[r++] = 1 << i;
          }
          total += w * faa_part(R, r, b, delta, c);
        }
      }
      return total;
    }
  }
}

// Number of set bits in a 5-bit subset mask.
LAPLACE_HD int popcount5(int mask) {
  return (mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1) + ((mask >> 3) & 1) + ((mask >> 4) & 1);
}

// Product of x[i][j] over all bits i present in mask S.
LAPLACE_HD double prod_x(int S, const double* const* x, int j) {
  double p = 1.0;
  for (int i = 0; i < 5; ++i) {
    if (S & (1 << i)) p *= x[i][j];
  }
  return p;
}

// Derivative (theta_j)_S = g_j^(n) * prod_{i in S} x_i[j] where n = |S|.
LAPLACE_HD double theta_S(const double* g, int P, int S, int n, const double* const* x, int j) {
  const double gn = g ? g[(n - 1) * P + j] : (n == 1 ? 1.0 : 0.0);
  if (gn == 0.0) return 0.0;
  return gn * prod_x(S, x, j);
}

}  // namespace detail_mv_unit

/**
 * \ingroup distrib_mv_unit
 * \brief Rule providing per-law subset and derivative primitives for `mv_unit_triples`.
 *
 * The primary template marks a distribution as unavailable. Specializations set
 * `available = true` and expose the workspace sizing, preparation, subset, and
 * final derivative operations over 5-bit direction masks.
 *
 * \tparam D Multivariate distribution type.
 */
template <class D>
struct mv_unit_triples_rule {
  static constexpr bool available = false;
};

/**
 * \ingroup distrib_mv_unit
 * \brief Concept satisfied by multivariate distributions with a `mv_unit_triples_rule` specialization.
 *
 * \tparam D Multivariate distribution type to check.
 */
template <class D>
concept mv_unit_has_triples = mv_unit_triples_rule<D>::available;

/**
 * \ingroup distrib_mv_unit
 * \brief Fourth and fifth directional derivative evaluator along weighted triples of directions.
 *
 * Evaluates
 * \f[
 *   d_4[a]  = \sum_{t=0}^{T-1} c_t \, D^4 \ell[U_t, V_t, W_t, \xi_a], \qquad
 *   d_5[ab] = \sum_{t=0}^{T-1} c_t \, D^5 \ell[U_t, V_t, W_t, \xi_a, \xi_b] \quad (a \le b)
 * \f]
 * for a single unit observation \f$y\f$ with scalar parameter links
 * \f$\theta_j = g_j(\eta_j)\f$ supplied by their derivatives \f$g_j^{(1)}, \dots, g_j^{(5)}\f$.
 *
 * \tparam D Multivariate distribution satisfying `mv_unit_has_triples`.
 * \tparam Rule Rule that evaluates the law, by default its own `mv_unit_triples_rule`.
 */
template <class D, class Rule = mv_unit_triples_rule<D>>
  requires mv_unit_has_triples<D>
struct mv_unit_triples {
  /// Per-law derivative rule instance.
  Rule rule;

  /// Per-unit prepared state referencing caller-owned inputs and workspace.
  struct unit_type {
    /// Law-specific prepared unit state.
    typename Rule::unit_type base;
    /// Direction matrix \f$\xi\f$ of shape `A x P` (row-major), set by `set_directions()`.
    const double* xi;
    /// Number of extra directions \f$A \ge 0\f$.
    int A;
    /// Caller workspace starting after the rule's own unit storage.
    double* w;
  };

  /**
   * \brief Construct the triple-derivative evaluator from a distribution instance.
   * \param law Distribution instance.
   */
  LAPLACE_HD explicit mv_unit_triples(const D& law) : rule(law) {}

  /**
   * \brief Return the total number of scalar parameters \f$P\f$.
   * \return Number of scalar parameters.
   */
  LAPLACE_HD int param_size() const { return rule.param_size(); }

  /**
   * \brief Return the number of workspace `double`s required by `prepare()`.
   * \param order Highest derivative order to be evaluated (4 or 5).
   * \param A Number of extra directions \f$A \ge 0\f$.
   * \return Number of `double` elements required in `w`.
   */
  LAPLACE_HD int scratch_size(int order, int A) const {
    const int ds = rule.dir_size();
    const int vs = rule.vec_size();
    const int nAB = A * (A + 1) / 2;
    int off = rule.unit_size(order);
    off += A * ds;                                // dir for each a
    off += A * vs;                                // vec{8} for each a
    if (order == 5) off += nAB * vs;              // vec{24} for each pair a <= b
    off += 3 * ds;                                // three dirs (U, V, W)
    off += 7 * vs;                                // vec of sets 1..7
    off += A * 7 * vs;                            // vec{8|s}, s = 1..7, for each a
    if (order == 5) off += 6 * vs;                // vec{24|s}, s = 1..6
    off += vs;                                    // one tmp vec
    return off;
  }

  /**
   * \brief Prepare per-unit state in caller workspace `w`.
   * \param y Observation vector of length `law.dim()`.
   * \param par Parameter values \f$\theta\f$ of length `param_size()`.
   * \param g Table of \f$5 P\f$ link derivatives `g[(k-1)*P + j]` for \f$k=1..5\f$, or `nullptr` for identity links.
   * \param order Highest derivative order to be evaluated (4 or 5).
   * \param A Number of extra directions \f$A \ge 0\f$.
   * \param w Caller workspace of at least `scratch_size(order, A)` doubles.
   * \return Prepared `unit_type` valid while `y`, `par`, `g`, and `w` remain alive.
   */
  LAPLACE_HD unit_type prepare(const double* y, const double* par, const double* g, int order, int A, double* w) const {
    auto base = rule.prepare(y, par, g, order, w);
    return unit_type{base, nullptr, A, w + rule.unit_size(order)};
  }

  /**
   * \brief Attach the \f$A\f$ extra directions \f$\xi_0, \dots, \xi_{A-1}\f$ and precompute their per-direction and pair data.
   * \param u Prepared unit state from `prepare()`.
   * \param xi Pointer to \f$A \times P\f$ direction values (row-major; may be `nullptr` when `u.A == 0`).
   */
  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    u.xi = xi;
    if (u.A <= 0) return;

    const int P = rule.param_size();
    const int ds = rule.dir_size();
    const int vs = rule.vec_size();
    double* dir_a = u.w;
    double* vec_8 = dir_a + u.A * ds;

    for (int a = 0; a < u.A; ++a) {
      rule.single(u.base, xi + a * P, dir_a + a * ds, vec_8 + a * vs);
    }

    if (u.base.order == 5) {
      double* vec_24 = vec_8 + u.A * vs;
      const double* x[5] = {};
      const double* dir[5] = {};
      const double* v[32] = {};
      int ab = 0;
      for (int a = 0; a < u.A; ++a) {
        x[3] = xi + a * P;
        dir[3] = dir_a + a * ds;
        v[8] = vec_8 + a * vs;
        for (int b = a; b < u.A; ++b, ++ab) {
          x[4] = xi + b * P;
          dir[4] = dir_a + b * ds;
          v[16] = vec_8 + b * vs;
          rule.subset(u.base, 24, x, dir, v, vec_24 + ab * vs);
        }
      }
    }
  }

  /**
   * \brief Evaluate \f$d_4[a] = \sum_{t=0}^{T-1} c_t D^4 \ell[U_t, V_t, W_t, \xi_a]\f$.
   * \param u Prepared unit state with directions set via `set_directions()`.
   * \param T Number of triples.
   * \param c Triple weights of length `T`.
   * \param U First triple directions (`T x P`, row-major).
   * \param V Second triple directions (`T x P`, row-major).
   * \param W Third triple directions (`T x P`, row-major).
   * \param d4 Output array of length `u.A`.
   */
  LAPLACE_HD void d4_triples(const unit_type& u, int T, const double* c, const double* U, const double* V,
                             const double* W, double* d4) const {
    for (int a = 0; a < u.A; ++a) d4[a] = 0.0;
    if (u.A <= 0 || T <= 0) return;

    const int P = rule.param_size();
    const int ds = rule.dir_size();
    const int vs = rule.vec_size();
    const int nAB = u.A * (u.A + 1) / 2;

    double* p = u.w;
    double* dir_a = p;
    p += u.A * ds;
    double* vec_8 = p;
    p += u.A * vs;
    if (u.base.order == 5) p += nAB * vs;
    double* dir_t = p;
    p += 3 * ds;
    double* vec_t = p;
    p += 7 * vs;
    double* vec_8s = p;
    p += u.A * 7 * vs;
    if (u.base.order == 5) p += 6 * vs;
    double* tmp = p;

    const double* x[5] = {};
    const double* dir[5] = {};
    const double* v[32] = {};
    dir[0] = dir_t;
    dir[1] = dir_t + ds;
    dir[2] = dir_t + 2 * ds;
    for (int s = 1; s <= 7; ++s) v[s] = vec_t + (s - 1) * vs;

    for (int t = 0; t < T; ++t) {
      const double ct = c[t];
      if (ct == 0.0) continue;

      x[0] = U + t * P;
      x[1] = V + t * P;
      x[2] = W + t * P;

      rule.single(u.base, x[0], dir_t, vec_t + 0 * vs);
      rule.single(u.base, x[1], dir_t + ds, vec_t + 1 * vs);
      rule.single(u.base, x[2], dir_t + 2 * ds, vec_t + 3 * vs);
      rule.subset(u.base, 3, x, dir, v, vec_t + 2 * vs);
      rule.subset(u.base, 5, x, dir, v, vec_t + 4 * vs);
      rule.subset(u.base, 6, x, dir, v, vec_t + 5 * vs);
      rule.subset(u.base, 7, x, dir, v, vec_t + 6 * vs);

      for (int a = 0; a < u.A; ++a) {
        x[3] = u.xi + a * P;
        dir[3] = dir_a + a * ds;
        v[8] = vec_8 + a * vs;
        double* v8a = vec_8s + a * 7 * vs;
        for (int s = 1; s <= 6; ++s) {
          double* dst = v8a + (s - 1) * vs;
          rule.subset(u.base, 8 | s, x, dir, v, dst);
          v[8 | s] = dst;
        }
        d4[a] += ct * rule.derivative(u.base, 15, x, dir, v, tmp);
      }
    }
  }

  /**
   * \brief Evaluate \f$d_5[ab] = \sum_{t=0}^{T-1} c_t D^5 \ell[U_t, V_t, W_t, \xi_a, \xi_b]\f$ for \f$a \le b\f$.
   * \param u Prepared unit state with directions set via `set_directions()` and `order == 5`.
   * \param T Number of triples.
   * \param c Triple weights of length `T`.
   * \param U First triple directions (`T x P`, row-major).
   * \param V Second triple directions (`T x P`, row-major).
   * \param W Third triple directions (`T x P`, row-major).
   * \param d5 Output array of length `u.A * (u.A + 1) / 2` in row-major upper-triangular order.
   */
  LAPLACE_HD void d5_triples(const unit_type& u, int T, const double* c, const double* U, const double* V,
                             const double* W, double* d5) const {
    const int nAB = u.A * (u.A + 1) / 2;
    for (int ab = 0; ab < nAB; ++ab) d5[ab] = 0.0;
    if (u.A <= 0 || T <= 0) return;

    const int P = rule.param_size();
    const int ds = rule.dir_size();
    const int vs = rule.vec_size();

    double* p = u.w;
    double* dir_a = p;
    p += u.A * ds;
    double* vec_8 = p;
    p += u.A * vs;
    double* vec_24 = p;
    p += nAB * vs;
    double* dir_t = p;
    p += 3 * ds;
    double* vec_t = p;
    p += 7 * vs;
    double* vec_8s = p;
    p += u.A * 7 * vs;
    double* vec_24s = p;
    p += 6 * vs;
    double* tmp = p;

    const double* x[5] = {};
    const double* dir[5] = {};
    const double* v[32] = {};
    dir[0] = dir_t;
    dir[1] = dir_t + ds;
    dir[2] = dir_t + 2 * ds;
    for (int s = 1; s <= 7; ++s) v[s] = vec_t + (s - 1) * vs;
    for (int s = 1; s <= 6; ++s) v[24 | s] = vec_24s + (s - 1) * vs;

    for (int t = 0; t < T; ++t) {
      const double ct = c[t];
      if (ct == 0.0) continue;

      x[0] = U + t * P;
      x[1] = V + t * P;
      x[2] = W + t * P;

      rule.single(u.base, x[0], dir_t, vec_t + 0 * vs);
      rule.single(u.base, x[1], dir_t + ds, vec_t + 1 * vs);
      rule.single(u.base, x[2], dir_t + 2 * ds, vec_t + 3 * vs);
      rule.subset(u.base, 3, x, dir, v, vec_t + 2 * vs);
      rule.subset(u.base, 5, x, dir, v, vec_t + 4 * vs);
      rule.subset(u.base, 6, x, dir, v, vec_t + 5 * vs);
      rule.subset(u.base, 7, x, dir, v, vec_t + 6 * vs);

      for (int a = 0; a < u.A; ++a) {
        x[3] = u.xi + a * P;
        dir[3] = dir_a + a * ds;
        v[8] = vec_8 + a * vs;
        double* v8a = vec_8s + a * 7 * vs;
        for (int s = 1; s <= 7; ++s) {
          double* dst = v8a + (s - 1) * vs;
          rule.subset(u.base, 8 | s, x, dir, v, dst);
          v[8 | s] = dst;
        }
      }

      int ab = 0;
      for (int a = 0; a < u.A; ++a) {
        x[3] = u.xi + a * P;
        dir[3] = dir_a + a * ds;
        v[8] = vec_8 + a * vs;
        const double* v8a = vec_8s + a * 7 * vs;
        for (int s = 1; s <= 7; ++s) v[8 | s] = v8a + (s - 1) * vs;

        for (int b = a; b < u.A; ++b, ++ab) {
          x[4] = u.xi + b * P;
          dir[4] = dir_a + b * ds;
          v[16] = vec_8 + b * vs;
          const double* v8b = vec_8s + b * 7 * vs;
          for (int s = 1; s <= 7; ++s) v[16 | s] = v8b + (s - 1) * vs;
          v[24] = vec_24 + ab * vs;

          for (int s = 1; s <= 6; ++s) {
            rule.subset(u.base, 24 | s, x, dir, v, vec_24s + (s - 1) * vs);
          }
          d5[ab] += ct * rule.derivative(u.base, 31, x, dir, v, tmp);
        }
      }
    }
  }
};

}  // namespace laplace::distrib

#include <laplace/distrib/detail/elliptical_triples.hpp>
#include <laplace/distrib/detail/simplex_triples.hpp>
