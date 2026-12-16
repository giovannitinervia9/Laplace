#pragma once

// A value of the model at one observation unit, with its derivatives in the R
// linear predictors eta_0, ..., eta_{R-1} of the unit (laplace::engine; plan,
// section 7.9, point 3).
//
// The support of a value is the set of predictors it depends on, a bit mask
// that is the same for every unit (it follows from the graph, row_model.hpp).
// Derivatives are packed on the sorted index tuples, as the distribs pack
// theirs (distrib/core.hpp): d1[a], d2 at packed_pair(a, b, R) for a <= b, d3
// at packed_triple<R>(a, b, c) and d4 at packed_quad<R>(a, b, c, d), all
// lexicographic. Entries with an index outside the support are zero; the
// chain rule below skips them. The order K of a value (the highest derivative
// it stores) is a template parameter, so a kernel of order two carries no
// third or fourth derivatives.
//
// The chain rule through a node o = f(i_1, ..., i_M), with p, q, r, s over the
// inputs and a, b, c, d over the predictors, one function per order (one term
// for each partition of the index set into blocks, sums over repeated inputs):
//
//   o_a    = f_p i_p,a
//   o_ab   = f_p i_p,ab + f_pq i_p,a i_q,b
//   o_abc  = f_p i_p,abc + f_pq (i_p,ab i_q,c + i_p,ac i_q,b + i_p,bc i_q,a)
//            + f_pqr i_p,a i_q,b i_r,c
//   o_abcd = f_p i_p,abcd
//            + f_pq (i_p,ab i_q,cd + i_p,ac i_q,bd + i_p,ad i_q,bc
//                    + i_p,abc i_q,d + i_p,abd i_q,c + i_p,acd i_q,b + i_p,bcd i_q,a)
//            + f_pqr (i_p,ab i_q,c i_r,d + i_p,ac i_q,b i_r,d + i_p,ad i_q,b i_r,c
//                     + i_p,bc i_q,a i_r,d + i_p,bd i_q,a i_r,c + i_p,cd i_q,a i_r,b)
//            + f_pqrs i_p,a i_q,b i_r,c i_s,d
//
// where f_p, f_pq, f_pqr and f_pqrs are the node's own derivatives in its
// inputs, packed on the sorted tuples of inputs. Order five (chain_rule_d5) is
// the same sum over the 52 partitions of {a, b, c, d, e} into blocks: for a
// partition into k blocks, f_{p_1 ... p_k} times the product over the blocks of
// the derivative of input p_j in the block's predictors; d5 is packed at
// packed_quint<R>(a, b, c, d, e). Each function writes only its
// own order, so a kernel that needs a lower order never computes a higher one.
// A term is summed only when every block of predictor indices given to an
// input lies in that input's support.

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>

namespace laplace::engine {

/**
 * \ingroup engine_nodes
 * \brief Position of the sorted pair \f$(a, b)\f$, \f$0 \le a \le b < n\f$, in lexicographic order.
 *
 * Evaluates \f$a n - a(a - 1)/2 + (b - a)\f$, matching the packed symmetric storage of \ref distrib_core.
 *
 * \param a First index (\f$0 \le a \le b\f$).
 * \param b Second index (\f$a \le b < n\f$).
 * \param n Total number of variables.
 * \return Zero-based packed offset in \f$[0, n(n + 1)/2)\f$.
 *
 * \see predictor_value, \ref engine
 */
LAPLACE_HD constexpr int packed_pair(int a, int b, int n) { return a * n - a * (a - 1) / 2 + (b - a); }

/**
 * \ingroup engine_nodes
 * \brief Position of the sorted triple \f$(a, b, c)\f$, \f$0 \le a \le b \le c < n\f$, in lexicographic order.
 *
 * Matches the packed symmetric tensor layout `distrib::sym_tensor_position<n, 3>()` of \ref distrib_core "distrib_core".
 *
 * \tparam n Total number of variables.
 * \param a First index (\f$0 \le a \le b\f$).
 * \param b Second index (\f$a \le b \le c\f$).
 * \param c Third index (\f$b \le c < n\f$).
 * \return Zero-based packed offset in \f$[0, n(n + 1)(n + 2)/6)\f$.
 *
 * \see packed_pair(), packed_quad(), predictor_value, \ref engine
 */
template <int n>
LAPLACE_HD constexpr int packed_triple(int a, int b, int c) {
  // the triples that start below a, C(n + 2, 3) - C(n - a + 2, 3), then the pair (b, c) among the
  // n - a values from a on
  const int m = n - a;
  return (n + 2) * (n + 1) * n / 6 - (m + 2) * (m + 1) * m / 6 + packed_pair(b - a, c - a, m);
}

/**
 * \ingroup engine_nodes
 * \brief Position of the sorted quadruple \f$(a, b, c, d)\f$, \f$0 \le a \le b \le c \le d < n\f$, in lexicographic order.
 *
 * Matches the packed symmetric tensor layout `distrib::sym_tensor_position<n, 4>()` of \ref distrib_core "distrib_core".
 *
 * \tparam n Total number of variables.
 * \param a First index (\f$0 \le a \le b\f$).
 * \param b Second index (\f$a \le b \le c\f$).
 * \param c Third index (\f$b \le c \le d\f$).
 * \param d Fourth index (\f$c \le d < n\f$).
 * \return Zero-based packed offset in \f$[0, n(n + 1)(n + 2)(n + 3)/24)\f$.
 *
 * \see packed_pair(), packed_triple(), predictor_value, \ref engine
 */
template <int n>
LAPLACE_HD constexpr int packed_quad(int a, int b, int c, int d) {
  // the quadruples that start below a, C(n + 3, 4) - C(n - a + 3, 4), then the triple (b, c, d)
  // among the n - a values from a on
  const int m = n - a, b0 = b - a, c0 = c - a, d0 = d - a;
  const int m3 = m - b0;
  const int t = (m + 2) * (m + 1) * m / 6 - (m3 + 2) * (m3 + 1) * m3 / 6 + packed_pair(c0 - b0, d0 - b0, m3);
  return (n + 3) * (n + 2) * (n + 1) * n / 24 - (m + 3) * (m + 2) * (m + 1) * m / 24 + t;
}

/**
 * \ingroup engine_nodes
 * \brief Position of the sorted quintuple \f$(a, b, c, d, e)\f$, \f$0 \le a \le \dots \le e < n\f$, in lexicographic order.
 *
 * The position `distrib::sym_tensor_position<n, 5>()` of \ref distrib_core "distrib_core".
 *
 * \tparam n Total number of variables.
 * \param a First index.
 * \param b Second index.
 * \param c Third index.
 * \param d Fourth index.
 * \param e Fifth index (\f$< n\f$).
 * \return Zero-based packed offset in \f$[0, \binom{n + 4}{5})\f$.
 *
 * \see packed_quad(), chain_rule_d5(), \ref engine
 */
template <int n>
LAPLACE_HD constexpr int packed_quint(int a, int b, int c, int d, int e) {
  // the quintuples that start below a, C(n + 4, 5) - C(n - a + 4, 5), then the quadruple (b, c, d, e) among
  // the n - a values from a on, written out as packed_quad() writes its triple
  const int m = n - a, b0 = b - a, c0 = c - a, d0 = d - a, e0 = e - a;
  const int m4 = m - b0, c1 = c0 - b0, d1 = d0 - b0, e1 = e0 - b0;
  const int m3 = m4 - c1;
  const int t3 = (m4 + 2) * (m4 + 1) * m4 / 6 - (m3 + 2) * (m3 + 1) * m3 / 6 + packed_pair(d1 - c1, e1 - c1, m3);
  const int t4 = (m + 3) * (m + 2) * (m + 1) * m / 24 - (m4 + 3) * (m4 + 2) * (m4 + 1) * m4 / 24 + t3;
  return (n + 4) * (n + 3) * (n + 2) * (n + 1) * n / 120 - (m + 4) * (m + 3) * (m + 2) * (m + 1) * m / 120 + t4;
}

namespace detail_tensor {
// the closed forms above against the library's position of a sorted multi-index
template <int n>
constexpr bool packed_positions_agree() {
  for (int a = 0; a < n; ++a)
    for (int b = a; b < n; ++b)
      for (int c = b; c < n; ++c) {
        const int t3[3] = {a, b, c};
        if (packed_triple<n>(a, b, c) != distrib::sym_tensor_position<n, 3>(t3)) return false;
        for (int d = c; d < n; ++d) {
          const int t4[4] = {a, b, c, d};
          if (packed_quad<n>(a, b, c, d) != distrib::sym_tensor_position<n, 4>(t4)) return false;
          for (int e = d; e < n; ++e) {
            const int t5[5] = {a, b, c, d, e};
            if (packed_quint<n>(a, b, c, d, e) != distrib::sym_tensor_position<n, 5>(t5)) return false;
          }
        }
      }
  return true;
}
static_assert(packed_positions_agree<1>() && packed_positions_agree<2>() && packed_positions_agree<3>() &&
                  packed_positions_agree<4>() && packed_positions_agree<6>(),
              "packed_triple, packed_quad and packed_quint must match distrib::sym_tensor_position");
}  // namespace detail_tensor

/**
 * \ingroup engine_nodes
 * \brief A value with its predictor support mask and derivatives in the \f$R\f$ linear predictors.
 *
 * Holds the scalar value `v`, a bit mask `support` whose bit \f$r\f$ is set when the value depends
 * on \f$\eta_r\f$, first derivatives `d1[R]`, second derivatives `d2[n_pairs]` packed on sorted
 * pairs \f$a \le b\f$ via packed_pair(), and, when \f$K \ge 3\f$, \f$K \ge 4\f$ and \f$K \ge 5\f$, third,
 * fourth and fifth derivatives packed via packed_triple(), packed_quad() and packed_quint(). Entries outside
 * `support` remain zero.
 *
 * \tparam R Number of linear predictors (\f$1 \le R \le 4\f$).
 * \tparam K Highest derivative order stored (2 to 5).
 * \see linear_predictor_value(), chain_rule_d1(), chain_rule_d2(), chain_rule_d3(), chain_rule_d4(), chain_rule_d5(), \ref engine
 */
template <int R, int K = 2>
struct predictor_value {
  static constexpr int n_pairs = R * (R + 1) / 2;
  static constexpr int n_triples = R * (R + 1) * (R + 2) / 6;
  static constexpr int n_quads = R * (R + 1) * (R + 2) * (R + 3) / 24;
  static constexpr int n_quints = R * (R + 1) * (R + 2) * (R + 3) * (R + 4) / 120;
  // not initialized: linear_predictor_value and chain_rule_d1 write every member, so the
  // values of a unit that no node uses are never zeroed (a default zeroing of the 12 values
  // of a unit cost a fifth of an assembly on the Gaussian model of lk.cpp)
  double v;
  unsigned support;
  double d1[R];
  double d2[n_pairs];
  double d3[K >= 3 ? n_triples : 1];  ///< used when K >= 3
  double d4[K >= 4 ? n_quads : 1];    ///< used when K >= 4
  double d5[K >= 5 ? n_quints : 1];   ///< used when K >= 5
};

/**
 * \ingroup engine_nodes
 * \brief Initializes a predictor_value representing the linear predictor \f$\eta_r\f$ itself.
 *
 * Sets `v = eta`, `support = 1u << r`, `d1[r] = 1.0`, and all other derivatives to zero.
 *
 * \tparam R Number of linear predictors.
 * \tparam K Highest derivative order stored.
 * \param r Predictor index \f$0 \le r < R\f$.
 * \param eta Scalar value \f$\eta_r\f$.
 * \return Initialized predictor_value\<R, K\>.
 *
 * \see predictor_value, \ref engine, chain_rule_d1()
 */
template <int R, int K = 2>
LAPLACE_HD predictor_value<R, K> linear_predictor_value(int r, double eta) {
  using V = predictor_value<R, K>;
  V o;
  o.v = eta;
  o.support = 1u << r;
  for (int a = 0; a < R; ++a) o.d1[a] = a == r ? 1.0 : 0.0;
  for (int q = 0; q < V::n_pairs; ++q) o.d2[q] = 0.0;
  if constexpr (K >= 3)
    for (int q = 0; q < V::n_triples; ++q) o.d3[q] = 0.0;
  if constexpr (K >= 4)
    for (int q = 0; q < V::n_quads; ++q) o.d4[q] = 0.0;
  if constexpr (K >= 5)
    for (int q = 0; q < V::n_quints; ++q) o.d5[q] = 0.0;
  return o;
}

/**
 * \ingroup engine_nodes
 * \brief Propagates first-order derivatives through a node via the chain rule.
 *
 * Sets `o.support` to the bitwise union of `in[p]->support` for \f$0 \le p < M\f$, zeroes the
 * higher orders of `o`, and computes \f$o_a = \sum_{p=0}^{M-1} f_p\, i_{p, a}\f$ for every predictor
 * index \f$a\f$ in `o.support`.
 *
 * \tparam R Number of linear predictors.
 * \tparam M Number of node inputs.
 * \tparam K Highest derivative order stored.
 * \param in Array of \f$M\f$ pointers to input predictor_value\<R, K\> objects.
 * \param f1 Array of \f$M\f$ first partial derivatives \f$f_p\f$ with respect to the inputs.
 * \param o Output predictor_value\<R, K\> whose `support` and `d1` are written.
 *
 * \see chain_rule_d2(), predictor_value, \ref engine
 */
template <int R, int M, int K>
LAPLACE_HD void chain_rule_d1(const predictor_value<R, K>* const* in, const double* f1, predictor_value<R, K>& o) {
  using V = predictor_value<R, K>;
  unsigned s = 0u;
  for (int p = 0; p < M; ++p) s |= in[p]->support;
  o.support = s;
  for (int q = 0; q < V::n_pairs; ++q) o.d2[q] = 0.0;
  if constexpr (K >= 3)
    for (int q = 0; q < V::n_triples; ++q) o.d3[q] = 0.0;
  if constexpr (K >= 4)
    for (int q = 0; q < V::n_quads; ++q) o.d4[q] = 0.0;
  if constexpr (K >= 5)
    for (int q = 0; q < V::n_quints; ++q) o.d5[q] = 0.0;
  for (int a = 0; a < R; ++a) {
    o.d1[a] = 0.0;
    if (!((s >> a) & 1u)) continue;
    double t = 0.0;
    for (int p = 0; p < M; ++p) t += f1[p] * in[p]->d1[a];
    o.d1[a] = t;
  }
}

/**
 * \ingroup engine_nodes
 * \brief Propagates second-order derivatives through a node via the chain rule.
 *
 * Requires `o.support` to be set (for example by a preceding chain_rule_d1() call) and writes
 * \f$o_{ab} = \sum_{p=0}^{M-1} f_p\, i_{p, ab} + \sum_{p=0}^{M-1} \sum_{q=0}^{M-1} f_{pq}\, i_{p, a}\, i_{q, b}\f$
 * into `o.d2` for sorted pairs \f$a \le b\f$ with both \f$a\f$ and \f$b\f$ in `o.support`.
 *
 * \tparam R Number of linear predictors.
 * \tparam M Number of node inputs.
 * \tparam K Highest derivative order stored.
 * \param in Array of \f$M\f$ pointers to input predictor_value\<R, K\> objects.
 * \param f1 Array of \f$M\f$ first partial derivatives \f$f_p\f$ with respect to the inputs.
 * \param f2 Array of \f$M(M + 1)/2\f$ second partial derivatives \f$f_{pq}\f$ packed on sorted input pairs.
 * \param o Output predictor_value\<R, K\> whose `d2` is written.
 *
 * \see chain_rule_d1(), packed_pair(), \ref engine
 */
template <int R, int M, int K>
LAPLACE_HD void chain_rule_d2(const predictor_value<R, K>* const* in, const double* f1, const double* f2,
                              predictor_value<R, K>& o) {
  const unsigned s = o.support;
  for (int a = 0; a < R; ++a) {
    if (!((s >> a) & 1u)) continue;
    for (int b = a; b < R; ++b) {
      if (!((s >> b) & 1u)) continue;
      const int ab = packed_pair(a, b, R);
      double t = 0.0;
      for (int p = 0; p < M; ++p) {
        t += f1[p] * in[p]->d2[ab];
        for (int q = 0; q < M; ++q) {
          const double fpq = f2[p <= q ? packed_pair(p, q, M) : packed_pair(q, p, M)];
          t += fpq * in[p]->d1[a] * in[q]->d1[b];
        }
      }
      o.d2[ab] = t;
    }
  }
}

namespace detail_tensor {

// a node's packed derivatives of orders two to four unpacked to full arrays over its M inputs
// ponytail: M^4 numbers on the caller's work buffer when it passes one (or on the thread's stack, 1296 for a
// distrib of six parameters); a symmetric sum over the sorted input tuples avoids them if a distrib with many
// parameters is slow here.
template <int M>
LAPLACE_HD void unpack2(const double* f2, double (&F)[M][M]) {
  for (int p = 0; p < M; ++p)
    for (int q = p; q < M; ++q) F[p][q] = F[q][p] = f2[packed_pair(p, q, M)];
}
template <int M>
LAPLACE_HD void unpack3(const double* f3, double (&F)[M][M][M]) {
  int k = 0;
  for (int p = 0; p < M; ++p)
    for (int q = p; q < M; ++q)
      for (int r = q; r < M; ++r, ++k) {
        const double v = f3[k];
        F[p][q][r] = F[p][r][q] = F[q][p][r] = F[q][r][p] = F[r][p][q] = F[r][q][p] = v;
      }
}
template <int M>
LAPLACE_HD void unpack4(const double* f4, double (&F)[M][M][M][M]) {
  int k = 0;
  for (int p = 0; p < M; ++p)
    for (int q = p; q < M; ++q)
      for (int r = q; r < M; ++r)
        for (int u = r; u < M; ++u, ++k) {
          const double v = f4[k];
          const int ix[4] = {p, q, r, u};
          for (int i0 = 0; i0 < 4; ++i0)
            for (int i1 = 0; i1 < 4; ++i1) {
              if (i1 == i0) continue;
              for (int i2 = 0; i2 < 4; ++i2) {
                if (i2 == i0 || i2 == i1) continue;
                F[ix[i0]][ix[i1]][ix[i2]][ix[6 - i0 - i1 - i2]] = v;
              }
            }
        }
}

// Doubles of the work buffer of the order-k chain rule over M inputs: the unpacked F2, F3, then F4 from order 4,
// then F5 at order 5 in the shapes form (M <= 4); chain_rule_d5_partitions unpacks nothing, but chain_rule_d4 runs
// before it, so order 5 above M = 4 needs order 4's buffer.
LAPLACE_HD constexpr int chain_rule_work_doubles(int M, int k) {
  const int m2 = M * M, m3 = m2 * M, m4 = m3 * M;
  return m2 + m3 + (k >= 4 ? m4 : 0) + (k >= 5 && M <= 4 ? m4 * M : 0);
}

}  // namespace detail_tensor

#ifndef LAPLACE_DOXYGEN  // one documented chain_rule_dk per order: the manual's \ref finds it
// The overload with the unpacked arrays in work (detail_tensor::chain_rule_work_doubles(M, 3) doubles).
template <int R, int M, int K>
LAPLACE_HD void chain_rule_d3(const predictor_value<R, K>* const* in, const double* f1, const double* f2,
                              const double* f3, predictor_value<R, K>& o, double* work) {
  static_assert(K >= 3, "chain_rule_d3 needs values of order 3");
  double (&F2)[M][M] = *reinterpret_cast<double (*)[M][M]>(work);
  double (&F3)[M][M][M] = *reinterpret_cast<double (*)[M][M][M]>(work + M * M);
  detail_tensor::unpack2<M>(f2, F2);
  detail_tensor::unpack3<M>(f3, F3);
  unsigned su[M];
  for (int p = 0; p < M; ++p) su[p] = in[p]->support;
  const unsigned os = o.support;
  for (int a = 0; a < R; ++a) {
    if (!((os >> a) & 1u)) continue;
    for (int b = a; b < R; ++b) {
      if (!((os >> b) & 1u)) continue;
      const int ab = packed_pair(a, b, R);
      for (int c = b; c < R; ++c) {
        if (!((os >> c) & 1u)) continue;
        const int ac = packed_pair(a, c, R), bc = packed_pair(b, c, R), abc = packed_triple<R>(a, b, c);
        unsigned k[M];  // bit 0, 1, 2: the input depends on a, b, c
        for (int p = 0; p < M; ++p) k[p] = ((su[p] >> a) & 1u) | (((su[p] >> b) & 1u) << 1) | (((su[p] >> c) & 1u) << 2);
        double s = 0.0;
        for (int p = 0; p < M; ++p) {
          const unsigned kp = k[p];
          if (!kp) continue;
          const predictor_value<R, K>& ip = *in[p];
          if (kp == 7u) s += f1[p] * ip.d3[abc];
          for (int q = 0; q < M; ++q) {
            const unsigned kq = k[q];
            if (!kq) continue;
            const predictor_value<R, K>& iq = *in[q];
            double t2 = 0.0;
            if ((kp & 3u) == 3u && (kq & 4u)) t2 += ip.d2[ab] * iq.d1[c];
            if ((kp & 5u) == 5u && (kq & 2u)) t2 += ip.d2[ac] * iq.d1[b];
            if ((kp & 6u) == 6u && (kq & 1u)) t2 += ip.d2[bc] * iq.d1[a];
            s += F2[p][q] * t2;
            if ((kp & 1u) && (kq & 2u)) {
              const double pq = ip.d1[a] * iq.d1[b];
              for (int r = 0; r < M; ++r)
                if (k[r] & 4u) s += F3[p][q][r] * pq * in[r]->d1[c];
            }
          }
        }
        o.d3[abc] = s;
      }
    }
  }
}
#endif

/**
 * \ingroup engine_nodes
 * \brief Propagates third-order derivatives through a node via the chain rule.
 *
 * Requires `o.support` to be set (chain_rule_d1()) and \f$K \ge 3\f$; writes `o.d3` for the sorted
 * triples \f$a \le b \le c\f$ inside `o.support` by the third-order formula of the header.
 *
 * \tparam R Number of linear predictors.
 * \tparam M Number of node inputs.
 * \tparam K Highest derivative order stored (\f$\ge 3\f$).
 * \param in Array of \f$M\f$ pointers to the inputs.
 * \param f1 \f$f_p\f$, \f$M\f$ numbers.
 * \param f2 \f$f_{pq}\f$ packed on sorted input pairs.
 * \param f3 \f$f_{pqr}\f$ packed on sorted input triples.
 * \param o Output whose `d3` is written.
 *
 * \see chain_rule_d2(), packed_triple(), \ref engine
 */
template <int R, int M, int K>
LAPLACE_HD void chain_rule_d3(const predictor_value<R, K>* const* in, const double* f1, const double* f2,
                              const double* f3, predictor_value<R, K>& o) {
  double w[detail_tensor::chain_rule_work_doubles(M, 3)];
  chain_rule_d3<R, M, K>(in, f1, f2, f3, o, w);
}

#ifndef LAPLACE_DOXYGEN  // one documented chain_rule_dk per order: the manual's \ref finds it
// The overload with the unpacked arrays in work (detail_tensor::chain_rule_work_doubles(M, 4) doubles).
template <int R, int M, int K>
LAPLACE_HD void chain_rule_d4(const predictor_value<R, K>* const* in, const double* f1, const double* f2,
                              const double* f3, const double* f4, predictor_value<R, K>& o, double* work) {
  static_assert(K >= 4, "chain_rule_d4 needs values of order 4");
  double (&F2)[M][M] = *reinterpret_cast<double (*)[M][M]>(work);
  double (&F3)[M][M][M] = *reinterpret_cast<double (*)[M][M][M]>(work + M * M);
  double (&F4)[M][M][M][M] = *reinterpret_cast<double (*)[M][M][M][M]>(work + M * M + M * M * M);
  detail_tensor::unpack2<M>(f2, F2);
  detail_tensor::unpack3<M>(f3, F3);
  detail_tensor::unpack4<M>(f4, F4);
  unsigned su[M];
  for (int p = 0; p < M; ++p) su[p] = in[p]->support;
  const unsigned os = o.support;
  for (int a = 0; a < R; ++a) {
    if (!((os >> a) & 1u)) continue;
    for (int b = a; b < R; ++b) {
      if (!((os >> b) & 1u)) continue;
      for (int c = b; c < R; ++c) {
        if (!((os >> c) & 1u)) continue;
        for (int d = c; d < R; ++d) {
          if (!((os >> d) & 1u)) continue;
          const int ab = packed_pair(a, b, R), ac = packed_pair(a, c, R), ad = packed_pair(a, d, R),
                    bc = packed_pair(b, c, R), bd = packed_pair(b, d, R), cd = packed_pair(c, d, R);
          const int abc = packed_triple<R>(a, b, c), abd = packed_triple<R>(a, b, d), acd = packed_triple<R>(a, c, d),
                    bcd = packed_triple<R>(b, c, d);
          unsigned k[M];  // bit 0, 1, 2, 3: the input depends on a, b, c, d
          for (int p = 0; p < M; ++p)
            k[p] = ((su[p] >> a) & 1u) | (((su[p] >> b) & 1u) << 1) | (((su[p] >> c) & 1u) << 2) |
                   (((su[p] >> d) & 1u) << 3);
          double s = 0.0;
          for (int p = 0; p < M; ++p) {
            const unsigned kp = k[p];
            if (!kp) continue;
            const predictor_value<R, K>& ip = *in[p];
            if (kp == 15u) s += f1[p] * ip.d4[packed_quad<R>(a, b, c, d)];
            for (int q = 0; q < M; ++q) {
              const unsigned kq = k[q];
              if (!kq) continue;
              const predictor_value<R, K>& iq = *in[q];
              double t2 = 0.0;
              if ((kp & 3u) == 3u && (kq & 12u) == 12u) t2 += ip.d2[ab] * iq.d2[cd];
              if ((kp & 5u) == 5u && (kq & 10u) == 10u) t2 += ip.d2[ac] * iq.d2[bd];
              if ((kp & 9u) == 9u && (kq & 6u) == 6u) t2 += ip.d2[ad] * iq.d2[bc];
              if ((kp & 7u) == 7u && (kq & 8u)) t2 += ip.d3[abc] * iq.d1[d];
              if ((kp & 11u) == 11u && (kq & 4u)) t2 += ip.d3[abd] * iq.d1[c];
              if ((kp & 13u) == 13u && (kq & 2u)) t2 += ip.d3[acd] * iq.d1[b];
              if ((kp & 14u) == 14u && (kq & 1u)) t2 += ip.d3[bcd] * iq.d1[a];
              s += F2[p][q] * t2;
              for (int r = 0; r < M; ++r) {
                const unsigned kr = k[r];
                if (!kr) continue;
                const predictor_value<R, K>& ir = *in[r];
                double t3 = 0.0;
                if ((kp & 3u) == 3u && (kq & 4u) && (kr & 8u)) t3 += ip.d2[ab] * iq.d1[c] * ir.d1[d];
                if ((kp & 5u) == 5u && (kq & 2u) && (kr & 8u)) t3 += ip.d2[ac] * iq.d1[b] * ir.d1[d];
                if ((kp & 9u) == 9u && (kq & 2u) && (kr & 4u)) t3 += ip.d2[ad] * iq.d1[b] * ir.d1[c];
                if ((kp & 6u) == 6u && (kq & 1u) && (kr & 8u)) t3 += ip.d2[bc] * iq.d1[a] * ir.d1[d];
                if ((kp & 10u) == 10u && (kq & 1u) && (kr & 4u)) t3 += ip.d2[bd] * iq.d1[a] * ir.d1[c];
                if ((kp & 12u) == 12u && (kq & 1u) && (kr & 2u)) t3 += ip.d2[cd] * iq.d1[a] * ir.d1[b];
                s += F3[p][q][r] * t3;
                if ((kp & 1u) && (kq & 2u) && (kr & 4u)) {
                  const double pqr = ip.d1[a] * iq.d1[b] * ir.d1[c];
                  for (int u = 0; u < M; ++u)
                    if (k[u] & 8u) s += F4[p][q][r][u] * pqr * in[u]->d1[d];
                }
              }
            }
          }
          o.d4[packed_quad<R>(a, b, c, d)] = s;
        }
      }
    }
  }
}
#endif

/**
 * \ingroup engine_nodes
 * \brief Propagates fourth-order derivatives through a node via the chain rule.
 *
 * Requires `o.support` to be set (chain_rule_d1()) and \f$K \ge 4\f$; writes `o.d4` for the sorted
 * quadruples \f$a \le b \le c \le d\f$ inside `o.support` by the fourth-order formula of the header.
 *
 * \tparam R Number of linear predictors.
 * \tparam M Number of node inputs.
 * \tparam K Highest derivative order stored (\f$\ge 4\f$).
 * \param in Array of \f$M\f$ pointers to the inputs.
 * \param f1 \f$f_p\f$, \f$M\f$ numbers.
 * \param f2 \f$f_{pq}\f$ packed on sorted input pairs.
 * \param f3 \f$f_{pqr}\f$ packed on sorted input triples.
 * \param f4 \f$f_{pqrs}\f$ packed on sorted input quadruples.
 * \param o Output whose `d4` is written.
 *
 * \see chain_rule_d3(), packed_quad(), \ref engine
 */
template <int R, int M, int K>
LAPLACE_HD void chain_rule_d4(const predictor_value<R, K>* const* in, const double* f1, const double* f2,
                              const double* f3, const double* f4, predictor_value<R, K>& o) {
  double w[detail_tensor::chain_rule_work_doubles(M, 4)];
  chain_rule_d4<R, M, K>(in, f1, f2, f3, f4, o, w);
}

namespace detail_tensor {

// the derivative of v in the sorted predictor multi-index ix[0..m-1] (m = 1 to 5)
template <int R, int K>
LAPLACE_HD double value_derivative(const predictor_value<R, K>& v, const int* ix, int m) {
  switch (m) {
    case 1: return v.d1[ix[0]];
    case 2: return v.d2[packed_pair(ix[0], ix[1], R)];
    case 3: return v.d3[packed_triple<R>(ix[0], ix[1], ix[2])];
    case 4: return v.d4[packed_quad<R>(ix[0], ix[1], ix[2], ix[3])];
    default: return v.d5[packed_quint<R>(ix[0], ix[1], ix[2], ix[3], ix[4])];
  }
}

// a node's packed derivative of order k (1 to 5) at the input tuple p[0..k-1], in any order
template <int M>
LAPLACE_HD double node_derivative(const double* const* f, const int* p, int k) {
  int t[5];
  for (int j = 0; j < k; ++j) {  // insertion sort
    int v = p[j], i = j;
    for (; i > 0 && t[i - 1] > v; --i) t[i] = t[i - 1];
    t[i] = v;
  }
  switch (k) {
    case 1: return f[0][t[0]];
    case 2: return f[1][packed_pair(t[0], t[1], M)];
    case 3: {
      const int t3[3] = {t[0], t[1], t[2]};
      return f[2][distrib::sym_tensor_position<M, 3>(t3)];
    }
    case 4: {
      const int t4[4] = {t[0], t[1], t[2], t[3]};
      return f[3][distrib::sym_tensor_position<M, 4>(t4)];
    }
    default: {
      const int t5[5] = {t[0], t[1], t[2], t[3], t[4]};
      return f[4][distrib::sym_tensor_position<M, 5>(t5)];
    }
  }
}

}  // namespace detail_tensor

namespace detail_tensor {

// F5 over all M^5 tuples in lexicographic order: a sorted tuple takes the next packed value (the packed order is
// the lexicographic order of the sorted tuples), any other the value of the tuple that swaps its first descent,
// which comes earlier in that order
template <int M>
LAPLACE_HD void unpack5(const double* f5, double (&F)[M][M][M][M][M]) {
  int k = 0;
  int t[5];
  for (t[0] = 0; t[0] < M; ++t[0])
    for (t[1] = 0; t[1] < M; ++t[1])
      for (t[2] = 0; t[2] < M; ++t[2])
        for (t[3] = 0; t[3] < M; ++t[3])
          for (t[4] = 0; t[4] < M; ++t[4]) {
            int j = 0;
            while (j < 4 && t[j] <= t[j + 1]) ++j;
            if (j == 4) {
              F[t[0]][t[1]][t[2]][t[3]][t[4]] = f5[k++];
              continue;
            }
            int s[5] = {t[0], t[1], t[2], t[3], t[4]};
            s[j] = t[j + 1], s[j + 1] = t[j];
            F[t[0]][t[1]][t[2]][t[3]][t[4]] = F[s[0]][s[1]][s[2]][s[3]][s[4]];
          }
}

// chain_rule_d5 by the enumeration of the 52 set partitions of {a, b, c, d, e} (restricted growth strings),
// the node's derivatives read in their packed form: the route for any M, and the reference of the other
template <int R, int M, int K>
LAPLACE_HD void chain_rule_d5_partitions(const predictor_value<R, K>* const* in, const double* f1, const double* f2,
                                         const double* f3, const double* f4, const double* f5,
                                         predictor_value<R, K>& o) {
  // the full M^k loop over input tuples per partition, about 400k operations per row at M = 6
  const double* const f[5] = {f1, f2, f3, f4, f5};
  const unsigned os = o.support;
  int ix[5];
  for (ix[0] = 0; ix[0] < R; ++ix[0]) {
    if (!((os >> ix[0]) & 1u)) continue;
    for (ix[1] = ix[0]; ix[1] < R; ++ix[1]) {
      if (!((os >> ix[1]) & 1u)) continue;
      for (ix[2] = ix[1]; ix[2] < R; ++ix[2]) {
        if (!((os >> ix[2]) & 1u)) continue;
        for (ix[3] = ix[2]; ix[3] < R; ++ix[3]) {
          if (!((os >> ix[3]) & 1u)) continue;
          for (ix[4] = ix[3]; ix[4] < R; ++ix[4]) {
            if (!((os >> ix[4]) & 1u)) continue;
            double s = 0.0;
            int rg[5] = {0, 0, 0, 0, 0};  // restricted growth string: rg[0] = 0, rg[i] <= 1 + max(rg[0..i-1])
            while (true) {
              int nb = 0;
              for (int i = 0; i < 5; ++i) nb = rg[i] + 1 > nb ? rg[i] + 1 : nb;
              // g[j][p]: the derivative of input p in the predictors of block j
              double g[5][M];
              bool any = true;
              for (int j = 0; j < nb && any; ++j) {
                int bix[5], m = 0;
                for (int i = 0; i < 5; ++i)
                  if (rg[i] == j) bix[m++] = ix[i];
                bool nonzero = false;
                for (int p = 0; p < M; ++p) {
                  bool in_support = true;
                  for (int i = 0; i < m; ++i) in_support = in_support && ((in[p]->support >> bix[i]) & 1u);
                  g[j][p] = in_support ? detail_tensor::value_derivative(*in[p], bix, m) : 0.0;
                  nonzero = nonzero || g[j][p] != 0.0;
                }
                any = nonzero;
              }
              if (any) {
                int pp[5] = {0, 0, 0, 0, 0};  // the input tuple (p_1, ..., p_nb), odometer over M^nb
                while (true) {
                  double prod = 1.0;
                  for (int j = 0; j < nb; ++j) prod *= g[j][pp[j]];
                  if (prod != 0.0) s += detail_tensor::node_derivative<M>(f, pp, nb) * prod;
                  int j = 0;
                  while (j < nb && ++pp[j] == M) pp[j++] = 0;
                  if (j == nb) break;
                }
              }
              // the next restricted growth string
              int i = 4;
              for (; i > 0; --i) {
                int mx = 0;
                for (int h = 0; h < i; ++h) mx = rg[h] > mx ? rg[h] : mx;
                if (rg[i] <= mx) {
                  ++rg[i];
                  for (int h = i + 1; h < 5; ++h) rg[h] = 0;
                  break;
                }
              }
              if (i == 0) break;
            }
            o.d5[packed_quint<R>(ix[0], ix[1], ix[2], ix[3], ix[4])] = s;
          }
        }
      }
    }
  }
}

// chain_rule_d5 by the shapes of the partitions, written out (tools/reference/engine_chain_rule_d5.py lists and
// checks them): for the quintuple (a, b, c, d, e), g[p][m] is input p's derivative along the predictors of the
// positions in the bit mask m (bit 0 for a, ..., bit 4 for e), zero when the input's support misses one of them;
// a partition with blocks B_1, ..., B_k in the canonical order of the script adds
// f_{p_1 ... p_k} g[p_1][B_1] ... g[p_k][B_k] over every tuple of inputs. The node's derivatives are unpacked
// to full arrays (M^5 doubles for F5)
template <int R, int M, int K>
LAPLACE_HD void chain_rule_d5_shapes(const predictor_value<R, K>* const* in, const double* f1, const double* f2,
                                     const double* f3, const double* f4, const double* f5,
                                     predictor_value<R, K>& o, double* work) {
  double (&F2)[M][M] = *reinterpret_cast<double (*)[M][M]>(work);
  double (&F3)[M][M][M] = *reinterpret_cast<double (*)[M][M][M]>(work + M * M);
  double (&F4)[M][M][M][M] = *reinterpret_cast<double (*)[M][M][M][M]>(work + M * M + M * M * M);
  double (&F5)[M][M][M][M][M] = *reinterpret_cast<double (*)[M][M][M][M][M]>(work + M * M + M * M * M + M * M * M * M);
  unpack2<M>(f2, F2);
  unpack3<M>(f3, F3);
  unpack4<M>(f4, F4);
  unpack5<M>(f5, F5);
  const unsigned os = o.support;
  int x[5];
  for (x[0] = 0; x[0] < R; ++x[0]) {
    if (!((os >> x[0]) & 1u)) continue;
    for (x[1] = x[0]; x[1] < R; ++x[1]) {
      if (!((os >> x[1]) & 1u)) continue;
      for (x[2] = x[1]; x[2] < R; ++x[2]) {
        if (!((os >> x[2]) & 1u)) continue;
        for (x[3] = x[2]; x[3] < R; ++x[3]) {
          if (!((os >> x[3]) & 1u)) continue;
          for (x[4] = x[3]; x[4] < R; ++x[4]) {
            if (!((os >> x[4]) & 1u)) continue;
            unsigned k[M];  // bit j: input p depends on position j's predictor
            bool live[M];
            for (int p = 0; p < M; ++p) {
              const unsigned su = in[p]->support;
              k[p] = 0;
              for (int j = 0; j < 5; ++j) k[p] |= ((su >> x[j]) & 1u) << j;
              live[p] = k[p] != 0;
            }
            double g[M][32];
            for (int p = 0; p < M; ++p) g[p][0] = 0.0;
            for (int m = 1; m < 32; ++m) {
              const unsigned um = static_cast<unsigned>(m);
              bool needed = false;  // some input depends on every predictor of the block
              for (int p = 0; p < M; ++p) needed = needed || (k[p] & um) == um;
              if (!needed) {
                for (int p = 0; p < M; ++p) g[p][m] = 0.0;
                continue;
              }
              int bix[5], nm = 0;
              for (int j = 0; j < 5; ++j)
                if ((m >> j) & 1) bix[nm++] = x[j];
              for (int p = 0; p < M; ++p) {
                const predictor_value<R, K>& v = *in[p];
                g[p][m] = (k[p] & um) != um ? 0.0
                          : nm == 1         ? v.d1[bix[0]]
                          : nm == 2         ? v.d2[packed_pair(bix[0], bix[1], R)]
                          : nm == 3         ? v.d3[packed_triple<R>(bix[0], bix[1], bix[2])]
                          : nm == 4         ? v.d4[packed_quad<R>(bix[0], bix[1], bix[2], bix[3])]
                                            : v.d5[packed_quint<R>(bix[0], bix[1], bix[2], bix[3], bix[4])];
              }
            }
            double s = 0.0;
            for (int p = 0; p < M; ++p) {
              if (!live[p]) continue;
              const double* gp = g[p];
              // 5
              s += f1[p] * gp[31];
              for (int q = 0; q < M; ++q) {
                if (!live[q]) continue;
                const double* gq = g[q];
                // 4+1: abcd|e abce|d abde|c acde|b bcde|a; 3+2: abc|de abd|ce abe|cd acd|be ace|bd ade|bc
                // bcd|ae bce|ad bde|ac cde|ab
                const double t2 = gp[15] * gq[16] + gp[23] * gq[8] + gp[27] * gq[4] + gp[29] * gq[2] +
                                  gp[30] * gq[1] + gp[7] * gq[24] + gp[11] * gq[20] + gp[19] * gq[12] +
                                  gp[13] * gq[18] + gp[21] * gq[10] + gp[25] * gq[6] + gp[14] * gq[17] +
                                  gp[22] * gq[9] + gp[26] * gq[5] + gp[28] * gq[3];
                s += F2[p][q] * t2;
                for (int r = 0; r < M; ++r) {
                  if (!live[r]) continue;
                  const double* gr = g[r];
                  // 3+1+1: abc|d|e abd|c|e abe|c|d acd|b|e ace|b|d ade|b|c bcd|a|e bce|a|d bde|a|c cde|a|b
                  const double t31 = gp[7] * gq[8] * gr[16] + gp[11] * gq[4] * gr[16] + gp[19] * gq[4] * gr[8] +
                                     gp[13] * gq[2] * gr[16] + gp[21] * gq[2] * gr[8] + gp[25] * gq[2] * gr[4] +
                                     gp[14] * gq[1] * gr[16] + gp[22] * gq[1] * gr[8] + gp[26] * gq[1] * gr[4] +
                                     gp[28] * gq[1] * gr[2];
                  // 2+2+1: ab|cd|e ab|ce|d ab|de|c ac|bd|e ac|be|d ac|de|b ad|bc|e ad|be|c ad|ce|b ae|bc|d
                  // ae|bd|c ae|cd|b bc|de|a bd|ce|a be|cd|a
                  const double t22 = gp[3] * (gq[12] * gr[16] + gq[20] * gr[8] + gq[24] * gr[4]) +
                                     gp[5] * (gq[10] * gr[16] + gq[18] * gr[8] + gq[24] * gr[2]) +
                                     gp[9] * (gq[6] * gr[16] + gq[18] * gr[4] + gq[20] * gr[2]) +
                                     gp[17] * (gq[6] * gr[8] + gq[10] * gr[4] + gq[12] * gr[2]) +
                                     gp[6] * gq[24] * gr[1] + gp[10] * gq[20] * gr[1] + gp[18] * gq[12] * gr[1];
                  s += F3[p][q][r] * (t31 + t22);
                  for (int u = 0; u < M; ++u) {
                    if (!live[u]) continue;
                    const double* gu = g[u];
                    // 2+1+1+1: ab|c|d|e ac|b|d|e ad|b|c|e ae|b|c|d bc|a|d|e bd|a|c|e be|a|c|d cd|a|b|e ce|a|b|d
                    // de|a|b|c
                    const double t4 = gp[3] * gq[4] * gr[8] * gu[16] + gp[5] * gq[2] * gr[8] * gu[16] +
                                      gp[9] * gq[2] * gr[4] * gu[16] + gp[17] * gq[2] * gr[4] * gu[8] +
                                      gp[6] * gq[1] * gr[8] * gu[16] + gp[10] * gq[1] * gr[4] * gu[16] +
                                      gp[18] * gq[1] * gr[4] * gu[8] + gp[12] * gq[1] * gr[2] * gu[16] +
                                      gp[20] * gq[1] * gr[2] * gu[8] + gp[24] * gq[1] * gr[2] * gu[4];
                    s += F4[p][q][r][u] * t4;
                    // 1+1+1+1+1: a|b|c|d|e
                    const double t5 = gp[1] * gq[2] * gr[4] * gu[8];
                    if (t5 != 0.0)
                      for (int v = 0; v < M; ++v) s += F5[p][q][r][u][v] * t5 * g[v][16];
                  }
                }
              }
            }
            o.d5[packed_quint<R>(x[0], x[1], x[2], x[3], x[4])] = s;
          }
        }
      }
    }
  }
}

template <int R, int M, int K>
LAPLACE_HD void chain_rule_d5_shapes(const predictor_value<R, K>* const* in, const double* f1, const double* f2,
                                     const double* f3, const double* f4, const double* f5,
                                     predictor_value<R, K>& o) {
  double w[chain_rule_work_doubles(M, 5)];
  chain_rule_d5_shapes<R, M, K>(in, f1, f2, f3, f4, f5, o, w);
}

}  // namespace detail_tensor

#ifndef LAPLACE_DOXYGEN  // one documented chain_rule_dk per order: the manual's \ref finds it
// The overload with the unpacked arrays in work (detail_tensor::chain_rule_work_doubles(M, 5) doubles).
template <int R, int M, int K>
LAPLACE_HD void chain_rule_d5(const predictor_value<R, K>* const* in, const double* f1, const double* f2,
                              const double* f3, const double* f4, const double* f5, predictor_value<R, K>& o,
                              double* work) {
  static_assert(K >= 5, "chain_rule_d5 needs values of order 5");
  if constexpr (M <= 4) {
    detail_tensor::chain_rule_d5_shapes<R, M, K>(in, f1, f2, f3, f4, f5, o, work);
  } else {
    (void)work;
    detail_tensor::chain_rule_d5_partitions<R, M, K>(in, f1, f2, f3, f4, f5, o);
  }
}
#endif

/**
 * \ingroup engine_nodes
 * \brief Propagates fifth-order derivatives through a node via the chain rule.
 *
 * Requires `o.support` to be set (chain_rule_d1()) and \f$K \ge 5\f$; writes `o.d5` for the sorted
 * quintuples \f$a \le b \le c \le d \le e\f$ inside `o.support` as the sum over the 52 partitions of
 * \f$\{a, b, c, d, e\}\f$ of the header: for a partition into \f$k\f$ blocks
 * \f$B_1, \dots, B_k\f$, \f$\sum_{p_1 \dots p_k} f_{p_1 \dots p_k} \prod_j i_{p_j, B_j}\f$, a block
 * contributing only through the inputs whose support holds all of its predictors. With \f$M \le 4\f$ inputs
 * the sum is written out by the shapes of the partitions (5, 4+1, 3+2, 3+1+1, 2+2+1, 2+1+1+1, 1+1+1+1+1),
 * listed and checked by `tools/reference/engine_chain_rule_d5.py`, with the node's derivatives unpacked to
 * full arrays (\f$M^5\f$ doubles for the fifth); with more inputs the partitions are enumerated and the
 * node's derivatives read in their packed form.
 *
 * \tparam R Number of linear predictors.
 * \tparam M Number of node inputs.
 * \tparam K Highest derivative order stored (\f$\ge 5\f$).
 * \param in Array of \f$M\f$ pointers to the inputs.
 * \param f1 \f$f_p\f$, \f$M\f$ numbers.
 * \param f2 \f$f_{pq}\f$ packed on sorted input pairs.
 * \param f3 \f$f_{pqr}\f$ packed on sorted input triples.
 * \param f4 \f$f_{pqrs}\f$ packed on sorted input quadruples.
 * \param f5 \f$f_{pqrsu}\f$ packed on sorted input quintuples.
 * \param o Output whose `d5` is written.
 *
 * \see chain_rule_d4(), packed_quint(), \ref engine
 */
template <int R, int M, int K>
LAPLACE_HD void chain_rule_d5(const predictor_value<R, K>* const* in, const double* f1, const double* f2,
                              const double* f3, const double* f4, const double* f5, predictor_value<R, K>& o) {
  if constexpr (M <= 4) {
    double w[detail_tensor::chain_rule_work_doubles(M, 5)];
    chain_rule_d5<R, M, K>(in, f1, f2, f3, f4, f5, o, w);
  } else {
    static_assert(K >= 5, "chain_rule_d5 needs values of order 5");
    detail_tensor::chain_rule_d5_partitions<R, M, K>(in, f1, f2, f3, f4, f5, o);  // unpacks nothing
  }
}

}  // namespace laplace::engine
