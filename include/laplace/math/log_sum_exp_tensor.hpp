// The derivatives of a log-sum-exp from the derivatives of its terms (laplace::math; plan,
// piano_laplace.md 7.13, piece 8 point 1).
//
//   F = log sum_{k=0}^{K-1} exp(a_k),   a_k = a_k(x),  x in R^n
//
// is the exact sum over the K values of a discrete latent state: a finite mixture
// (a_k = log pi_k + log f_k), the step of the forward algorithm, a latent class of a group.
// With c* the term of largest a_k, b_k = a_k - a_{c*}, p_k = e^{b_k} / sum_j e^{b_j} (the
// posterior weight of value k), and S a derivative over m index positions,
//
//   d_S F   = d_S a_{c*} + kappa(S),
//   kappa(T) = M(T) - sum_{B : min T in B, B strictly inside T} kappa(B) M(T \ B),
//   M(T)    = sum_k p_k E_k(T),
//   E_k(T)  = sum_{B : min T in B, B inside T} d_B b_k E_k(T \ B),   E_k(empty) = 1,
//
// where E_k(T) = e^{-b_k} d_T e^{b_k} is the complete Bell polynomial of the derivatives of b_k,
// M(T) = d_T f / f for f = sum_k e^{b_k}, and kappa the moments-to-cumulants recursion, so
// kappa(T) = d_T log f. Over the subsets of m <= 6 positions (bit masks) each sum costs O(3^m)
// per term. Shifting by the dominant term keeps the result accurate when the state is nearly
// observed: then every M(T) is O(1 - p_{c*}) and d_S a_{c*} is added exactly.
//
// The caller supplies the terms' derivatives through an accessor
//   double deriv(int k, const int* idx, int m)   d^m a_k / dx_{idx[0]} ... dx_{idx[m-1]}, idx sorted,
// so a law whose terms depend on disjoint blocks of x (a mixture) never builds dense tensors.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/math/elementary.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::math {

/**
 * \ingroup math_log_sum_exp
 * \brief Largest derivative order of log_sum_exp_entry().
 */
inline constexpr int log_sum_exp_max_order = 6;

/**
 * \ingroup math_log_sum_exp
 * \brief Largest number of terms of log_sum_exp_value() and log_sum_exp_entry().
 */
inline constexpr int log_sum_exp_max_terms = 8;

/**
 * \ingroup math_log_sum_exp
 * \brief The value \f$F = \log\sum_k e^{a_k}\f$, the dominant term and the posterior weights.
 *
 * \param n_terms \f$K\f$, at most log_sum_exp_max_terms.
 * \param a The terms \f$a_k\f$.
 * \param dominant Set to the index \f$c^*\f$ of the largest term (0 when every term is \f$-\infty\f$).
 * \param p Set to the weights \f$p_k = e^{a_k - F}\f$, \f$K\f$ numbers.
 * \return \f$F\f$; \f$-\infty\f$ when every term is \f$-\infty\f$, NaN when a term is NaN.
 */
LAPLACE_HD double log_sum_exp_value(int n_terms, const double* a, int& dominant, double* p) {
  dominant = 0;
  for (int k = 0; k < n_terms; ++k) {
    if (a[k] != a[k]) {
      for (int j = 0; j < n_terms; ++j) p[j] = a[k];
      return a[k];
    }
    if (a[k] > a[dominant]) dominant = k;
  }
  const double top = a[dominant];
  if (!(top > -Kokkos::Experimental::infinity_v<double>)) {
    for (int j = 0; j < n_terms; ++j) p[j] = 0.0;
    return top;
  }
  double s = 0.0;  // sum of e^{b_k} over k != c*
  for (int k = 0; k < n_terms; ++k) {
    p[k] = k == dominant ? 1.0 : exp(a[k] - top);
    if (k != dominant) s += p[k];
  }
  for (int k = 0; k < n_terms; ++k) p[k] /= 1.0 + s;
  return top + Kokkos::log1p(s);
}

/**
 * \ingroup math_log_sum_exp
 * \brief One component of the derivative of order \f$m\f$ of \f$F = \log\sum_k e^{a_k}\f$.
 *
 * \param n_terms \f$K\f$.
 * \param p The weights from log_sum_exp_value().
 * \param dominant The dominant term \f$c^*\f$ from log_sum_exp_value().
 * \param idx The sorted indices of the component, \f$m\f$ of them.
 * \param m The order, 1 to log_sum_exp_max_order.
 * \param deriv The accessor `deriv(k, idx, j)` for the derivative of order \f$j\f$ of \f$a_k\f$ over the sorted
 *              indices `idx[0..j-1]`; it is called only for the terms of positive weight.
 * \return \f$\partial^m F / \partial x_{idx[0]} \cdots \partial x_{idx[m-1]}\f$.
 */
template <class Deriv>
LAPLACE_HD double log_sum_exp_entry(int n_terms, const double* p, int dominant, const int* idx, int m,
                                    const Deriv& deriv) {
  constexpr int max_masks = 1 << log_sum_exp_max_order;
  const int full = (1 << m) - 1;
  int sub_idx[max_masks][log_sum_exp_max_order];  // ponytail: 1.5 KB of indices per call, rebuilt for each component
  int sub_len[max_masks];
  for (int B = 1; B <= full; ++B) {
    int j = 0;
    for (int q = 0; q < m; ++q)
      if (B & (1 << q)) sub_idx[B][j++] = idx[q];
    sub_len[B] = j;
  }
  double dstar[max_masks];
  for (int B = 1; B <= full; ++B) dstar[B] = deriv(dominant, sub_idx[B], sub_len[B]);
  double M[max_masks];
  for (int T = 1; T <= full; ++T) M[T] = 0.0;
  double db[max_masks], E[max_masks];
  E[0] = 1.0;
  for (int k = 0; k < n_terms; ++k) {
    if (k == dominant || !(p[k] > 0.0)) continue;
    for (int B = 1; B <= full; ++B) db[B] = deriv(k, sub_idx[B], sub_len[B]) - dstar[B];
    for (int T = 1; T <= full; ++T) {
      const int low = T & -T, rest = T ^ low;
      double s = 0.0;
      for (int sub = rest;; sub = (sub - 1) & rest) {
        const int B = sub | low;
        s += db[B] * E[T ^ B];
        if (sub == 0) break;
      }
      E[T] = s;
      M[T] += p[k] * s;
    }
  }
  double kappa[max_masks];
  for (int T = 1; T <= full; ++T) {
    const int low = T & -T, rest = T ^ low;
    double s = M[T];
    for (int sub = rest; sub != 0; sub = (sub - 1) & rest) {  // B = low | sub, then B = low alone below
      const int B = sub | low;
      if (B != T) s -= kappa[B] * M[T ^ B];
    }
    if (low != T) s -= kappa[low] * M[T ^ low];
    kappa[T] = s;
  }
  return dstar[full] + kappa[full];
}

}  // namespace laplace::math
