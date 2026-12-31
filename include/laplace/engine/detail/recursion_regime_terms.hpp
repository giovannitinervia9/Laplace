#pragma once

// The shifted log terms a_k = z_k + log f_k(y) of a K-state hidden Markov chain at one unit, and the derivatives in
// the E linear predictors of the differences g_j = log f_m(y) - log f_c(y) (j < S = K - 1, c the state of the largest term
// and m = regimek_input_state(j, c)) to order 0..4, for the
// passes of recursion_step_kind::regime and recursion_step_kind::regime2.

#include <laplace/engine/recursion_score.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/math/log_sum_exp_tensor.hpp>

#include <type_traits>

namespace laplace::engine::detail_recursion {

// the number of states K (2 to 4) of a regime chain over D: the mixture's components, 0 when D is not a finite
// mixture of 2 to 4 components (the outer passes compile the regime terms only for K > 0)
template <class D>
LAPLACE_HD constexpr int regime_mixture_states() {
  if constexpr (has_mixture_components<D>) return D::n_components >= 2 && D::n_components <= 4 ? D::n_components : 0;
  else return 0;
}

// The log terms a_k = z_k + log f_k(y) of a chain of K states at one unit, shifted so that the largest is 0, into
// a[0 .. K-1], and the derivatives in the E predictors of g_j = log f_m - log f_c (j < S = K - 1, c = regimek_held(K, a),
// m = regimek_input_state(j, c)) to order Order (0 to 4):
// dg[j * E + r], hg[j * NP + packed_pair], g3[j * ET + packed_triple], g4[j * EQ + packed_quad]. d is the unit's mixture,
// whose coordinates mix_alr are the z_k; pin its parameters' values, component 0 first. The derivatives of log f_k of a
// state whose posterior is 0 are set to 0; when every density is 0 the first state takes the whole posterior, as in
// finite_mixture_distrib. Returns the unit's log-density, by the formula of finite_mixture_distrib.
template <int E, int P, int Order, class D, int WK>
LAPLACE_HD double regime_log_terms(const D& d, double y, const predictor_value<E, WK>* const* pin, double* a, double* dg,
                                   double* hg, double* g3, double* g4) {
  (void)P;
  constexpr int KC = D::n_components;
  constexpr int S = KC - 1;
  using Comp = std::remove_cv_t<std::remove_reference_t<decltype(d.component[0])>>;
  constexpr int Q = Comp::n_params;
  double u[KC], t[KC], p[KC], pu[KC];
  for (int k = 0; k < KC; ++k) {
    u[k] = k < S ? d.mix_alr[k] : 0.0;
    t[k] = u[k] + detail_rows::log_density(d.component[k], y);
  }
  int c = 0, cu = 0;
  const double top = math::log_sum_exp_value(KC, t, c, p);
  const double prior = math::log_sum_exp_value(KC, u, cu, pu);
  const double inf = Kokkos::Experimental::infinity_v<double>;
  const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
  for (int k = 0; k < KC; ++k) {
    if (k == c) a[k] = p[k] != p[k] ? nan : 0.0;
    else if (p[k] > 0.0) a[k] = t[k] - t[c];
    else if (p[k] == 0.0) a[k] = -inf;
    else a[k] = nan;
  }
  if constexpr (Order >= 1) {
    constexpr int NP = E * (E + 1) / 2;
    constexpr int ET = E * (E + 1) * (E + 2) / 6;
    constexpr int EQ = E * (E + 1) * (E + 2) * (E + 3) / 24;
    for (int i = 0; i < S * E; ++i) dg[i] = 0.0;
    if constexpr (Order >= 2) {
      for (int i = 0; i < S * NP; ++i) hg[i] = 0.0;
    }
    if constexpr (Order >= 3) {
      for (int i = 0; i < S * ET; ++i) g3[i] = 0.0;
    }
    if constexpr (Order >= 4) {
      for (int i = 0; i < S * EQ; ++i) g4[i] = 0.0;
    }
    const int held = detail_regime::regimek_held(KC, a);
    for (int k = 0; k < KC; ++k) {
      if (!(p[k] > 0.0 || k == c)) continue;
      predictor_value<E, WK> o;
      const auto l1 = detail_rows::log_density_d1(d.component[k], y);
      chain_rule_d1<E, Q>(pin + k * Q, l1.v, o);
      if constexpr (Order >= 2) {
        const auto l2 = detail_rows::log_density_d2(d.component[k], y);
        chain_rule_d2<E, Q>(pin + k * Q, l1.v, l2.v, o);
        if constexpr (Order >= 3) {
          const auto l3 = detail_rows::log_density_d3(d.component[k], y);
          chain_rule_d3<E, Q>(pin + k * Q, l1.v, l2.v, l3.v, o);
          if constexpr (Order >= 4) {
            const auto l4 = detail_rows::log_density_d4(d.component[k], y);
            chain_rule_d4<E, Q>(pin + k * Q, l1.v, l2.v, l3.v, l4.v, o);
          }
        }
      }
      if (k != held) {
        const int j = k < held ? k : k - 1;
        for (int r = 0; r < E; ++r) dg[j * E + r] += o.d1[r];
        if constexpr (Order >= 2) {
          for (int q = 0; q < NP; ++q) hg[j * NP + q] += o.d2[q];
        }
        if constexpr (Order >= 3) {
          for (int q = 0; q < ET; ++q) g3[j * ET + q] += o.d3[q];
        }
        if constexpr (Order >= 4) {
          for (int q = 0; q < EQ; ++q) g4[j * EQ + q] += o.d4[q];
        }
      } else {
        for (int j = 0; j < S; ++j) {
          for (int r = 0; r < E; ++r) dg[j * E + r] -= o.d1[r];
          if constexpr (Order >= 2) {
            for (int q = 0; q < NP; ++q) hg[j * NP + q] -= o.d2[q];
          }
          if constexpr (Order >= 3) {
            for (int q = 0; q < ET; ++q) g3[j * ET + q] -= o.d3[q];
          }
          if constexpr (Order >= 4) {
            for (int q = 0; q < EQ; ++q) g4[j * EQ + q] -= o.d4[q];
          }
        }
      }
    }
  }
  if constexpr (Order < 1) (void)pin, (void)dg;
  if constexpr (Order < 2) (void)hg;
  if constexpr (Order < 3) (void)g3;
  if constexpr (Order < 4) (void)g4;
  return top - prior;
}

// The same at sorted position i of a recursion, where a unit may give no information (is_silent_unit()): the log-density is
// then 0 and so are the derivatives; a has the log-weights z_k alone, shifted so that the largest is 0, or, at a unit
// added before its series, the marks of the start map. The arrays of the orders above Order may be null.
template <int E, int P, int Order, class D, int WK>
LAPLACE_HD double chain_log_terms(const recursion_view& rv, int i, const D& d, double y,
                                  const predictor_value<E, WK>* const* pin, double* a, double* dg, double* hg, double* g3,
                                  double* g4) {
  if (!is_silent_unit(rv, i)) return regime_log_terms<E, P, Order>(d, y, pin, a, dg, hg, g3, g4);
  constexpr int KC = D::n_components, S = KC - 1;
  if (is_added_unit(rv, i)) {
    detail_regime::regimek_mark_start(KC, a);
  } else {
    int c = 0;
    for (int k = 0; k < KC; ++k) a[k] = k < S ? d.mix_alr[k] : 0.0;
    for (int k = 1; k < KC; ++k)
      if (a[k] > a[c]) c = k;
    const double top = a[c];
    for (int k = 0; k < KC; ++k) a[k] = k == c ? 0.0 : a[k] - top;
  }
  if constexpr (Order >= 1)
    for (int q = 0; q < S * E; ++q) dg[q] = 0.0;
  if constexpr (Order >= 2)
    for (int q = 0; q < S * (E * (E + 1) / 2); ++q) hg[q] = 0.0;
  if constexpr (Order >= 3)
    for (int q = 0; q < S * (E * (E + 1) * (E + 2) / 6); ++q) g3[q] = 0.0;
  if constexpr (Order >= 4)
    for (int q = 0; q < S * (E * (E + 1) * (E + 2) * (E + 3) / 24); ++q) g4[q] = 0.0;
  (void)dg, (void)hg, (void)g3, (void)g4;
  return 0.0;
}

// sets the unit's log-density and its derivatives in the predictors, to the order that `o` stores, to 0
template <int E, int WK>
LAPLACE_HD void clear_unit_value(predictor_value<E, WK>& o) {
  using V = predictor_value<E, WK>;
  o.v = 0.0;
  for (int q = 0; q < E; ++q) o.d1[q] = 0.0;
  for (int q = 0; q < V::n_pairs; ++q) o.d2[q] = 0.0;
  if constexpr (WK >= 3)
    for (int q = 0; q < V::n_triples; ++q) o.d3[q] = 0.0;
  if constexpr (WK >= 4)
    for (int q = 0; q < V::n_quads; ++q) o.d4[q] = 0.0;
  if constexpr (WK >= 5)
    for (int q = 0; q < V::n_quints; ++q) o.d5[q] = 0.0;
}

// The second input of the scalar step that the unit's response gives, and its derivatives in the E predictors to order
// Order (0 to 4; the arrays of higher orders may be null). For regime2 it is g = log f_0 - log f_1, +infinity when only
// f_1 is 0 or both are, -infinity when only f_0 is 0 (then the derivatives of the zero density are left out). z is the
// predicted log-odds. A unit without a response (sorted position i) gives g = 0. Returns the unit's log-density.
template <int E, int P, int Order, class D, int WK>
LAPLACE_HD double regime2_log_ratio(const recursion_view& rv, int i, const D& d, double y, double z,
                                    const predictor_value<E, WK>* const* pin, double& g, double* dg, double* hg,
                                    double* g3, double* g4) {
  double a[2];
  const double l = chain_log_terms<E, P, Order>(rv, i, d, y, pin, a, dg, hg, g3, g4);
  g = is_silent_unit(rv, i) ? 0.0 : (a[0] - a[1]) - z;
  if (Order >= 1 && detail_regime::regimek_held(2, a) == 0) {  // the terms are those of log f_1 - log f_0
    for (int q = 0; q < E; ++q) dg[q] = -dg[q];
    if constexpr (Order >= 2)
      for (int q = 0; q < E * (E + 1) / 2; ++q) hg[q] = -hg[q];
    if constexpr (Order >= 3)
      for (int q = 0; q < E * (E + 1) * (E + 2) / 6; ++q) g3[q] = -g3[q];
    if constexpr (Order >= 4)
      for (int q = 0; q < E * (E + 1) * (E + 2) * (E + 3) / 24; ++q) g4[q] = -g4[q];
  }
  return l;
}

}  // namespace laplace::engine::detail_recursion
