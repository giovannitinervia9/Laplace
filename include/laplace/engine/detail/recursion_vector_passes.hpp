#pragma once

// The inner passes of a vector-state recursive model (row_reduction_kind::recursion with recursion_step_kind::gas_pq
// or gas_joint; a gas_pq(p, q) is run as the joint layout with one level and the p + q terms of its kappa and xi):
// the value, gradient and information of F(x) = -sum_t l_t over the NQ = E + S + n_th leaves
// q_t = (eta_lin_t (E), z_t (S), theta (n_th)) of each unit, with E linear predictors, K levels whose state blocks
// z_{t,o_k} .. z_{t,o_k+S_k-1} sum to S components, z_{t,o_k} entering predictor G_k, and n_th term coefficients
// read from local slots: a coefficient is its slot's coordinate plus its explanatory-variable terms
// (step_coefficient), and its row of K_t (coefficient_row) holds 1 on its slot and the variables on theirs.
// A coefficient read from a value of the model (term_value) has no row and enters through the predictors (joint_coefficient).
//
// The log-density l_t depends only on the leaves that read a predictor: a < E with c(a) = a, and E + o_k with
// c(E + o_k) = G_k. The step Phi_s(w_t) = (LV_s + SH_s) + SC_s (gas_joint_step_type, the levels and exogenous terms
// added to component o_k outside the step) takes w = (z_0 .. z_{S-1}, u_0 .. u_{n_u-1}, theta) with the scores u_j
// of the K filtered then the J driver predictors, and declares its first partials f1 and sparse second partials.
// By the chain rule over the leaves:
//   P[s][a]      = sum_j f1[s][j] dw_j[a]   (S x NQ),
//   Hphi_s[a][b] = sum_i f1[s][S+i] hu_i[a][b] + sum_{(s,j,l,v)} v (dw_j[a] dw_l[b] + dw_l[a] dw_j[b]).
//
// A (one thread per series, in order): z_1 from the start rule (zero except z_{1,o_k} for free/given starts),
//   z_{t+1} = Phi(w_t) plus the level and exogenous terms on components o_k; stores z_t and accumulates F -= l_t.
// B (one thread per unit): stores P_t (S x NQ) and l_z,t (dl_t/deta_{G_k}, one per level).
// C (one thread per series): forward (nested route) carries Z_t (S x L) through P_t, the coefficients' rows and, on rows
//   o_k, the level, exogenous and free-start slots; backward carries lam_t (S) by
//   lam_t[j] = -(l_z,t of level k when j = o_k, else 0) + sum_s P_t[s][E+j] lam_{t+1}[s] and stores lam_{t+1}.
// D (one thread per block on the nested route, or one thread per series over S_s on the crossed route, carrying Z):
//   g_t[a] = -l^(1)_{c(a)} on the predictor leaves (else 0), Mt[a][b] = -l^(2)_{c(a) c(b)}
//   + sum_s lam_{t+1}[s] Hphi_s[a][b] (observed) or the expected information on the predictor leaves (expected
//   given the past), then gl += K_t' g_t and Hl += K_t' Mt K_t over the NQ rows of K_t = (X_t; Z_t; theta rows).

#include <laplace/core/config.hpp>
#include <laplace/engine/detail/recursion_passes.hpp>
#include <laplace/engine/detail/recursion_regime_terms.hpp>

namespace laplace::engine::detail_recursion {

template <int E>
struct vector_caps {
  static constexpr int SC = 4, TC = 8, NQC = E + 12, NQPC = NQC * (NQC + 1) / 2, INC = 13;
};

template <int E>
struct joint_caps {
  static constexpr int SC = 8, TC = 16, UC = 4, NQC = E + 24, NQPC = NQC * (NQC + 1) / 2, INC = SC + UC + TC;
};

// The step's inputs w = (z_0 .. z_{S-1}, u, kappa_1 .. kappa_p, xi_1 .. xi_q) in the order of gas_pq_step_type
template <int E, int K>
LAPLACE_HD void vector_step_inputs(const recursion_view& rv, const double* z, double u, const double* x_theta,
                                   double* w) {
  const int S = rv.n_states;
  const int n_theta = rv.n_step_slots;
  for (int j = 0; j < S; ++j) w[j] = z[j];
  w[S] = u;
  for (int i = 0; i < n_theta; ++i) w[S + 1 + i] = x_theta[i];
}

// First partial derivatives of Phi in the NQ = E + S + n_theta leaves: P[k * NQ + a], k < S, a < NQ
template <int E>
LAPLACE_HD void vector_step_leaf_d1(const recursion_view& rv, const double* f1, const double* du, int G, double* P) {
  const int S = rv.n_states;
  const int n_theta = rv.n_step_slots;
  const int NQ = E + S + n_theta;
  const int n = S + 1 + n_theta;
  for (int k = 0; k < S; ++k) {
    for (int a = 0; a < NQ; ++a) {
      double v = 0.0;
      if (a <= E) v += f1[k * n + S] * du[leaf_predictor(a, E, G)];
      if (a >= E && a < E + S) v += f1[k * n + (a - E)];
      if (a >= E + S) v += f1[k * n + S + 1 + (a - E - S)];
      P[k * NQ + a] = v;
    }
  }
}

// Second partial derivatives of Phi_k in the NQ leaves, packed on sorted leaf pairs (packed_pair(a, b, NQ), a <= b)
template <int E>
LAPLACE_HD void vector_step_leaf_d2(const recursion_view& rv, const double* f1, const double* du, const double* hu,
                                    int G, int k, double* Hk) {
  constexpr int NQC = vector_caps<E>::NQC;
  const int S = rv.n_states;
  const int n_theta = rv.n_step_slots;
  const int NQ = E + S + n_theta;
  const int n = S + 1 + n_theta;
  const int NQP = NQ * (NQ + 1) / 2;
  for (int q = 0; q < NQP; ++q) Hk[q] = 0.0;
  const double f1_u = f1[k * n + S];
  for (int a = 0; a <= E; ++a) {
    const int ca = leaf_predictor(a, E, G);
    for (int b = a; b <= E; ++b) {
      const int cb = leaf_predictor(b, E, G);
      Hk[packed_pair(a, b, NQ)] += f1_u * hu[sorted_pair(ca, cb, E)];
    }
  }
  int dk[gas_pq_step_type::max_d2_entries];
  int dj[gas_pq_step_type::max_d2_entries];
  int dl[gas_pq_step_type::max_d2_entries];
  double dv[gas_pq_step_type::max_d2_entries];
  const int nd2 = gas_pq_step_type::d2_sparse(rv.score_lags, rv.state_lags, dk, dj, dl, dv);
  for (int m = 0; m < nd2; ++m) {
    if (dk[m] != k) continue;
    double dwj[NQC], dwl[NQC];
    const int in_j = dj[m], in_l = dl[m];
    for (int a = 0; a < NQ; ++a) {
      if (in_j < S) dwj[a] = a == E + in_j ? 1.0 : 0.0;
      else if (in_j == S) dwj[a] = a <= E ? du[leaf_predictor(a, E, G)] : 0.0;
      else dwj[a] = a == E + S + (in_j - S - 1) ? 1.0 : 0.0;
      if (in_l < S) dwl[a] = a == E + in_l ? 1.0 : 0.0;
      else if (in_l == S) dwl[a] = a <= E ? du[leaf_predictor(a, E, G)] : 0.0;
      else dwl[a] = a == E + S + (in_l - S - 1) ? 1.0 : 0.0;
    }
    const double v = dv[m];
    for (int a = 0; a < NQ; ++a) {
      for (int b = a; b < NQ; ++b) {
        const double term = dwj[a] * dwl[b] + dwl[a] * dwj[b];
        if (term != 0.0) Hk[packed_pair(a, b, NQ)] += v * term;
      }
    }
  }
}

// The predictor that leaf a reads in a joint recursion: a for a < E, score_predictor[k] for a = E + o_k, else -1
LAPLACE_HD int joint_leaf_predictor(int a, int E, const recursion_view& rv) {
  if (a < E) return a;
  for (int k = 0; k < rv.n_levels; ++k)
    if (a == E + rv.level_offset[k]) return rv.score_predictor[k];
  return -1;
}

// eta of sorted unit i with each level z[o_k] added to its predictor score_predictor[k], the walk of the nodes to
// order K, theta, and the local slots' values xl of the unit's block
template <int E, int P, int K>
LAPLACE_HD void joint_unit_forward(const row_model_view& M, const recursion_view& rv, const xview& x, int i,
                                   const double* z, double* xl, leaf_value<E, K>* val, double* th) {
  const int b = rv.block_of(i);
  const int L = M.n_local();
  for (int s = 0; s < L; ++s) xl[s] = x(M.global_index(s, b));
  double eta[E];
  for (int r = 0; r < E; ++r) eta[r] = M.has_offset ? M.offset(i, r) : 0.0;
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s >= 0) eta[M.entry_predictor(e)] += M.design_value(i, e) * xl[s];
  }
  for (int k = 0; k < rv.n_levels; ++k) eta[rv.score_predictor[k]] += z[rv.level_offset[k]];
  for (int r = 0; r < E; ++r) val[r] = linear_predictor_value<E, detail_rows::value_order<K>>(r, eta[r]);
  detail_rows::walk_nodes<E, K, false>(M, i, val, xl);
  for (int j = 0; j < P; ++j) th[j] = val[M.param_value[j]].v;
}

// The driving scores u[j], their first derivatives du[j * E + a], and packed second derivatives
// hu[j * NP + sorted_pair(a, b, E)] for j < n_scores. Single score delegates to scaled_score (any d);
// multiple scores read the unscaled derivatives at d == 0 and joint_scaled_score otherwise.
template <int E, int P, int Order, class D, class Val>
LAPLACE_HD bool joint_scores(const recursion_view& rv, const D& d, const Val* const* pin, const Val& out, double* u,
                             double* du, double* hu, double* sw) {
  if (E == 1 || rv.n_scores == 1) {  // n_scores <= E: with E = 1 the joint score is not compiled
    return scaled_score<E, P, Order>(rv.score_power, rv.score_predictor[0], d, pin, out, u[0],
                                     Order >= 1 ? du : nullptr, Order >= 2 ? hu : nullptr, sw);
  }
  if (rv.score_power != 0.0) {
    (void)sw;
    return joint_scaled_score<E, P, Order>(rv.score_power, rv.score_predictor, rv.n_scores, d, pin, out, u, du, hu);
  }
  constexpr int NP = E * (E + 1) / 2;
  for (int j = 0; j < rv.n_scores; ++j) {
    const int G = rv.score_predictor[j];
    u[j] = out.d1[G];
    if constexpr (Order >= 1) {
      for (int a = 0; a < E; ++a) du[j * E + a] = out.d2[G <= a ? packed_pair(G, a, E) : packed_pair(a, G, E)];
    } else {
      (void)du;
    }
    if constexpr (Order == 2) {
      for (int a = 0; a < E; ++a)
        for (int b = a; b < E; ++b)
          hu[j * NP + packed_pair(a, b, E)] = out.d3[detail_outer::sorted_triple<E>(G, a, b)];
    } else {
      (void)hu;
    }
  }
  (void)d, (void)pin, (void)sw;
  return true;
}

// The step's inputs that the unit's response gives, and their derivatives in the predictors: the K log terms of a chain
// (chain_log_terms(); K numbers in u and the derivatives of S differences), or the driving scores (joint_scores())
template <int E, int P, int Order, class D, class Val>
LAPLACE_HD bool response_inputs(const recursion_view& rv, int i, const D& d, double y, const Val* const* pin, const Val& out,
                                double* u, double* du, double* hu, double* sw) {
  if (chain_only_v<D> || rv.step == 4) {
    if constexpr (regime_mixture_states<D>() > 0) {
      (void)chain_log_terms<E, P, Order>(rv, i, d, y, pin, u, du, hu, nullptr, nullptr);
      return true;
    }
  }
  if constexpr (!chain_only_v<D>) {
    (void)y, (void)i;
    return joint_scores<E, P, Order>(rv, d, pin, out, u, du, hu, sw);
  } else {
    (void)out, (void)sw;
    return false;  // never reached: a chain returns above
  }
}

// regime: d (input j) / d (state z_l), l < S. Input j of the chain's step is a_m - a_c = (z_m + log f_m) - (z_c + log f_c)
// with m = regimek_input_state(j, c), c the held state and z_S = 0
LAPLACE_HD double regime_input_dz(int j, int l, int held) {
  return (detail_regime::regimek_input_state(j, held) == l ? 1.0 : 0.0) - (l == held ? 1.0 : 0.0);
}

// Coefficient e of the joint step at sorted position i of block b: a value of the model (val, the values that
// joint_unit_forward() wrote) or step_coefficient()
template <class Val>
LAPLACE_HD double joint_coefficient(const row_model_view& M, const recursion_view& rv, const xview& x, const Val* val, int i,
                                    int e, int b) {
  return rv.term_value[e] >= 0 ? val[rv.term_value[e]].v : step_coefficient(M, rv, x, i, e, b);
}

// The step's inputs: for regime, w = (u_0 .. u_S, theta) (K log terms and n_theta coefficients; z is not read);
// otherwise w = (z_0 .. z_{S-1}, u_0 .. u_{n_u-1}, theta_0 .. theta_{n_th-1}) in the order of gas_joint_step_type
template <int E>
LAPLACE_HD void joint_step_inputs(const recursion_view& rv, const double* z, const double* u, const double* x_theta,
                                  double* w) {
  const int S = rv.n_states;
  const int n_theta = rv.n_terms;
  if (rv.step == 4) {
    const int K = S + 1;
    for (int j = 0; j < K; ++j) w[j] = u[j];
    for (int e = 0; e < n_theta; ++e) w[K + e] = x_theta[e];
    return;
  }
  const int n_u = rv.n_scores;
  for (int j = 0; j < S; ++j) w[j] = z[j];
  for (int j = 0; j < n_u; ++j) w[S + j] = u[j];
  for (int e = 0; e < n_theta; ++e) w[S + n_u + e] = x_theta[e];
}

// First partial derivatives of Phi in the NQ = E + S + n_theta leaves: P[s * NQ + a], s < S, a < NQ. A coefficient read
// from a value moves with the predictors, as a score does, and its own leaf has derivative 0; val holds the values.
template <int E, class Val>
LAPLACE_HD void joint_step_leaf_d1(const recursion_view& rv, const double* f1, const double* du, const Val* val, double* P) {
  const int S = rv.n_states;
  const int n_u = rv.n_scores;
  const int n_theta = rv.n_terms;
  const int NQ = E + S + n_theta;
  const int n = S + n_u + n_theta;
  for (int s = 0; s < S; ++s) {
    for (int a = 0; a < NQ; ++a) {
      const int ca = joint_leaf_predictor(a, E, rv);
      double v = 0.0;
      if (ca >= 0) {
        for (int j = 0; j < n_u; ++j) v += f1[s * n + S + j] * du[j * E + ca];
        if (rv.has_term_values) {
          for (int e = 0; e < n_theta; ++e)
            if (rv.term_value[e] >= 0) v += f1[s * n + S + n_u + e] * val[rv.term_value[e]].d1[ca];
        }
      }
      if (a >= E && a < E + S) v += f1[s * n + (a - E)];
      if (a >= E + S && rv.term_value[a - E - S] < 0) v += f1[s * n + S + n_u + (a - E - S)];
      P[s * NQ + a] = v;
    }
  }
}

// Second partial derivatives of Phi_s in the NQ leaves, packed on sorted leaf pairs (packed_pair(a, b, NQ), a <= b)
template <int E, class Val>
LAPLACE_HD void joint_step_leaf_d2(const recursion_view& rv, const double* f1, const double* du, const double* hu,
                                   const Val* val, int s, double* Hk) {
  constexpr int NQC = joint_caps<E>::NQC;
  constexpr int NP = E * (E + 1) / 2;
  const int S = rv.n_states;
  const int n_u = rv.n_scores;
  const int n_theta = rv.n_terms;
  const int NQ = E + S + n_theta;
  const int n = S + n_u + n_theta;
  const int NQP = NQ * (NQ + 1) / 2;
  for (int q = 0; q < NQP; ++q) Hk[q] = 0.0;
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca < 0) continue;
    for (int b = a; b < NQ; ++b) {
      const int cb = joint_leaf_predictor(b, E, rv);
      if (cb < 0) continue;
      const int ab = packed_pair(a, b, NQ);
      const int cab = sorted_pair(ca, cb, E);
      for (int j = 0; j < n_u; ++j) Hk[ab] += f1[s * n + S + j] * hu[j * NP + cab];
      if (rv.has_term_values) {
        for (int e = 0; e < n_theta; ++e)
          if (rv.term_value[e] >= 0) Hk[ab] += f1[s * n + S + n_u + e] * val[rv.term_value[e]].d2[cab];
      }
    }
  }
  int dk[gas_joint_step_type::max_d2_entries];
  int dj[gas_joint_step_type::max_d2_entries];
  int dl[gas_joint_step_type::max_d2_entries];
  double dv[gas_joint_step_type::max_d2_entries];
  const int nd2 = gas_joint_step_type::d2_sparse(joint_layout(rv), dk, dj, dl, dv);
  for (int m = 0; m < nd2; ++m) {
    if (dk[m] != s) continue;
    double dwj[NQC], dwl[NQC];
    const int in_j = dj[m], in_l = dl[m];
    // the derivative of coefficient e of the step in leaf a, which reads predictor ca
    const auto coefficient_d1 = [&](int e, int a, int ca) {
      if (rv.term_value[e] >= 0) return ca >= 0 ? val[rv.term_value[e]].d1[ca] : 0.0;
      return a == E + S + e ? 1.0 : 0.0;
    };
    for (int a = 0; a < NQ; ++a) {
      const int ca = joint_leaf_predictor(a, E, rv);
      if (in_j < S) dwj[a] = a == E + in_j ? 1.0 : 0.0;
      else if (in_j < S + n_u) dwj[a] = ca >= 0 ? du[(in_j - S) * E + ca] : 0.0;
      else dwj[a] = coefficient_d1(in_j - S - n_u, a, ca);
      if (in_l < S) dwl[a] = a == E + in_l ? 1.0 : 0.0;
      else if (in_l < S + n_u) dwl[a] = ca >= 0 ? du[(in_l - S) * E + ca] : 0.0;
      else dwl[a] = coefficient_d1(in_l - S - n_u, a, ca);
    }
    const double v = dv[m];
    for (int a = 0; a < NQ; ++a) {
      for (int b = a; b < NQ; ++b) {
        const double term = dwj[a] * dwl[b] + dwl[a] * dwj[b];
        if (term != 0.0) Hk[packed_pair(a, b, NQ)] += v * term;
      }
    }
  }
}

// The step of the vector route, chosen at run time: gas_joint's (gas_pq runs as the joint layout) or, with
// recursion_step_kind::regime, the K-state chain's (regime_step_type, K = S + 1, taking w = (a_0 .. a_S, theta))
LAPLACE_HD void vector_step_value(const recursion_view& rv, const joint_step_layout& g, const double* w, double* zn) {
  if (rv.step == 4) regime_step_type::value(rv.n_states + 1, w, zn);
  else gas_joint_step_type::value(g, w, zn);
}
LAPLACE_HD void vector_step_d1(const recursion_view& rv, const joint_step_layout& g, const double* w, double* f1) {
  if (rv.step == 4) {
    const int S = rv.n_states, K = S + 1, n = regime_step_type::n_step_inputs(K);
    const int n_theta = rv.n_terms, n_in = 2 * S + n_theta;
    double c[3 * regime_step_type::n_inputs];
    regime_step_type::d1(K, w, c);
    // Expand into the (z, g, theta) layout read by the callers: dPhi_k / dg_j is the derivative in the step's input j,
    // dPhi_k / dz_l sums the inputs that read z_l (regime_input_dz())
    const int held = detail_regime::regimek_held(K, w);
    for (int k = 0; k < S; ++k) {
      for (int l = 0; l < S; ++l) {
        double v = 0.0;
        for (int j = 0; j < S; ++j) v += c[k * n + j] * regime_input_dz(j, l, held);
        f1[k * n_in + l] = v;
        f1[k * n_in + S + l] = c[k * n + l];
      }
      for (int e = 0; e < n_theta; ++e) f1[k * n_in + 2 * S + e] = c[k * n + S + e];
    }
  } else {
    gas_joint_step_type::d1(g, w, f1);
  }
}

// regime: Mt += sum_k lam_k Hphi_k on the NQ leaves (packed pairs), with
// Hphi_k = sum_j f1[k][S + j] hu_j + J' f2_k J, where f1 has the expanded (z, g, theta) layout (n_in = 2S + KS
// per output) and J (n x NQ) is the leaves' derivatives of the n = S + KS compact step inputs (a_m - a_c for
// m != c, gamma): row i < S has regime_input_dz() on the leaves z plus du_i on the predictor leaves, row S + e has 1 on leaf theta_e; f2 is
// dense, so the leaves' second derivative is formed as J' F2 J with F2 = sum_k lam_k f2_k
template <int E>
LAPLACE_HD void regime_add_lambda_d2(const recursion_view& rv, const double* w, const double* f1, const double* du,
                                     const double* hu, const double* lam, double* Mt) {
  constexpr int NQC = joint_caps<E>::NQC;
  constexpr int NP = E * (E + 1) / 2;
  constexpr int IN = regime_step_type::n_inputs;
  constexpr int IN2 = IN * (IN + 1) / 2;
  const int S = rv.n_states, K = S + 1, n = regime_step_type::n_step_inputs(K);
  const int n_theta = rv.n_terms, n_in = 2 * S + n_theta, NQ = E + S + n_theta, nt = n * (n + 1) / 2;
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca < 0) continue;
    for (int b = a; b < NQ; ++b) {
      const int cb = joint_leaf_predictor(b, E, rv);
      if (cb < 0) continue;
      const int cab = sorted_pair(ca, cb, E);
      double v = 0.0;
      for (int k = 0; k < S; ++k)
        for (int j = 0; j < S; ++j) v += lam[k] * f1[k * n_in + S + j] * hu[j * NP + cab];
      Mt[packed_pair(a, b, NQ)] += v;
    }
  }
  double f2[3 * IN2], F2[IN * IN], J[IN * NQC], T[IN * NQC];
  regime_step_type::d2(K, w, f2);
  for (int i = 0; i < n; ++i)
    for (int j = i; j < n; ++j) {
      const int t = packed_pair(i, j, n);
      double v = 0.0;
      for (int k = 0; k < S; ++k) v += lam[k] * f2[k * nt + t];
      F2[i * n + j] = F2[j * n + i] = v;
    }
  for (int q = 0; q < n * NQ; ++q) J[q] = 0.0;
  const int held = detail_regime::regimek_held(K, w);
  for (int i = 0; i < S; ++i) {
    for (int l = 0; l < S; ++l) J[i * NQ + E + l] = regime_input_dz(i, l, held);
    for (int a = 0; a < NQ; ++a) {
      const int ca = joint_leaf_predictor(a, E, rv);
      if (ca >= 0) J[i * NQ + a] += du[i * E + ca];
    }
  }
  for (int e = 0; e < n_theta; ++e) J[(S + e) * NQ + E + S + e] = 1.0;
  for (int i = 0; i < n; ++i)
    for (int b = 0; b < NQ; ++b) {
      double v = 0.0;
      for (int j = 0; j < n; ++j) v += F2[i * n + j] * J[j * NQ + b];
      T[i * NQ + b] = v;
    }
  for (int a = 0; a < NQ; ++a)
    for (int b = a; b < NQ; ++b) {
      double v = 0.0;
      for (int i = 0; i < n; ++i) v += J[i * NQ + a] * T[i * NQ + b];
      Mt[packed_pair(a, b, NQ)] += v;
    }
}

// The gas_pq fast path: passes A and B and the unit terms of gas_pq_step_type on its own fields (state_predictor,
// step_slot, level_slot, start_slot) and the smaller vector_caps arrays, without the joint route's term list and
// level lookups; vector_path_pass, vector_step_gradient_pass and vector_unit_terms send rv.step == 1 here, unless a coefficient is
// read from a value of the model.

// Pass A: the vector path z_t of every series, stored at columns cols.z .. cols.z + S - 1; returns F = -sum_t l_t
template <class D, int E, class Draw = no_draws>
double pq_path_pass(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x,
                    const Draw& draw = {}) {
  constexpr int P = D::n_params;
  constexpr int SC = vector_caps<E>::SC, TC = vector_caps<E>::TC, INC = vector_caps<E>::INC;
  const recursion_store_columns cols(E, rv.n_states, rv.n_step_slots, M.n_local());
  return recursion_reduce_with_xl(
      M, "laplace::engine::recursion_pq_path", rv.n_series,
      LAPLACE_KERNEL_LAMBDA(const int s, double* xl, double& fs) {
        (void)draw;  // as in path_pass()
        double th[P], sw[scaled_score_ws_doubles(E, P)];
        leaf_value<E, 1> val[E + row_node_capacity];
        leaf_value<E, 1> out;
        const int S = rv.n_states, n_theta = rv.n_step_slots;
        double z[SC], zn[SC], x_theta[TC], w[INC];
        // z_1: 0 (stationary), (sum over the start slots, 0, .., 0) (free), or (start_given[s], 0, .., 0) (given)
        for (int j = 0; j < S; ++j) z[j] = 0.0;
        if (rv.start == 1 && rv.series_begin(s) < rv.series_begin(s + 1))
          for_each_start_slot(rv, s, 0, rv.start_slot, [&](int l, double a) {
            z[0] += a * slot_coordinate(M, x, l, rv.block_of(rv.units(rv.series_begin(s))));
          });
        else if (rv.start == 2)
          z[0] = rv.start_given(s);
        for (int k = rv.series_begin(s); k < rv.series_begin(s + 1); ++k) {
          const int i = rv.units(k);
          for (int j = 0; j < S; ++j) rv.store(i, cols.z + j) = z[j];
          unit_forward<E, P, 1>(M, rv, x, i, z[0], xl, val, th);
          const double* rec = &M.unit_record(i, 0);
          const D d = distrib::distrib_at_unit(instance, th, rec + 1);
          if constexpr (Draw::active) {
            if (!is_silent_unit(rv, i)) draw(d, th, i);
          }
          fs -= unit_eta_tensors<E, P, 1>(M, rv, i, d, rec[0], val, out);
          const leaf_value<E, 1>* pin[P];
          for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
          double u;
          const bool ok =
              scaled_score<E, P, 0>(rv.score_power, rv.state_predictor, d, pin, out, u, nullptr, nullptr, sw);
          if (!ok) {
            fs += Kokkos::Experimental::infinity_v<double>;
            break;
          }
          const int bi = rv.block_of(i);
          for (int t = 0; t < n_theta; ++t) x_theta[t] = step_coefficient(M, rv, x, i, t, bi);
          vector_step_inputs<E, 1>(rv, z, u, x_theta, w);
          gas_pq_step_type::value(rv.score_lags, rv.state_lags, w, zn);
          if (rv.level_slot >= 0) zn[0] += slot_coordinate(M, x, rv.level_slot, bi);
          for (int j = 0; j < S; ++j) z[j] = zn[j];
        }
      });
}

// Pass B: P_t = dPhi_t/dq (columns cols.P .. cols.P + S * NQ - 1) and the score l_z,t (column cols.lz) at the stored path
template <class D, int E>
void pq_step_gradient_pass(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x) {
  constexpr int P = D::n_params;
  constexpr int SC = vector_caps<E>::SC, TC = vector_caps<E>::TC;
  constexpr int NQC = vector_caps<E>::NQC, INC = vector_caps<E>::INC;
  const recursion_store_columns cols(E, rv.n_states, rv.n_step_slots, M.n_local());
  recursion_for_with_xl(
      M, "laplace::engine::recursion_pq_step_gradient", M.n, LAPLACE_KERNEL_LAMBDA(const int i, double* xl) {
        double th[P], sw[scaled_score_ws_doubles(E, P)];
        leaf_value<E, 2> val[E + row_node_capacity];
        leaf_value<E, 2> out;
        const int S = rv.n_states, n_theta = rv.n_step_slots, NQ = cols.NQ;
        double z[SC], x_theta[TC], w[INC], f1[SC * INC], Pmat[SC * NQC];
        for (int j = 0; j < S; ++j) z[j] = rv.store(i, cols.z + j);
        unit_forward<E, P, 2>(M, rv, x, i, z[0], xl, val, th);
        const double* rec = &M.unit_record(i, 0);
        const D d = distrib::distrib_at_unit(instance, th, rec + 1);
        (void)unit_eta_tensors<E, P, 2>(M, rv, i, d, rec[0], val, out);
        const leaf_value<E, 2>* pin[P];
        for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
        double u, du[E];
        (void)scaled_score<E, P, 1>(rv.score_power, rv.state_predictor, d, pin, out, u, du, nullptr, sw);
        const int bi = rv.block_of(i);
        for (int t = 0; t < n_theta; ++t) x_theta[t] = step_coefficient(M, rv, x, i, t, bi);
        vector_step_inputs<E, 2>(rv, z, u, x_theta, w);
        gas_pq_step_type::d1(rv.score_lags, rv.state_lags, w, f1);
        vector_step_leaf_d1<E>(rv, f1, du, rv.state_predictor, Pmat);
        for (int k = 0; k < S; ++k)
          for (int a = 0; a < NQ; ++a) rv.store(i, cols.P + k * NQ + a) = Pmat[k * NQ + a];
        rv.store(i, cols.lz) = out.d1[rv.state_predictor];
      });
}

// The contribution of the unit at sorted position i: returns its log-density l_t, writes g (NQ) = -grad_q l_t and,
// with the information, Mt (packed on sorted leaf pairs) = -hess_q l_t + sum_k lambda_{t+1}[k] Hphi_k (observed)
// or the expected information in leaves 0 .. E (expected given the past); xl receives the block's local slots
template <class D, int E, row_quantity Q>
LAPLACE_HD double pq_unit_terms(const row_model_view& M, const recursion_view& rv, const D& instance,
                                const xview& x, int i, double* xl, double* g, double* Mt) {
  constexpr int P = D::n_params;
  constexpr int SC = vector_caps<E>::SC, TC = vector_caps<E>::TC;
  constexpr int INC = vector_caps<E>::INC, NQPC = vector_caps<E>::NQPC;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  constexpr bool observed = Q == row_quantity::observed_information;
  constexpr int K = observed ? 3 : 1;
  const int G = rv.state_predictor, S = rv.n_states, n_theta = rv.n_step_slots, NQ = E + S + n_theta;
  const recursion_store_columns cols(E, S, n_theta, M.n_local());
  double th[P], z[SC];
  leaf_value<E, K> val[E + row_node_capacity];
  leaf_value<E, K> out;
  for (int j = 0; j < S; ++j) z[j] = rv.store(i, cols.z + j);
  unit_forward<E, P, K>(M, rv, x, i, z[0], xl, val, th);
  const double* rec = &M.unit_record(i, 0);
  const D d = distrib::distrib_at_unit(instance, th, rec + 1);
  const double l = unit_eta_tensors<E, P, K>(M, rv, i, d, rec[0], val, out);
  for (int a = 0; a < NQ; ++a) g[a] = a <= E ? -out.d1[leaf_predictor(a, E, G)] : 0.0;
  if constexpr (want_h) {
    const int NQP = NQ * (NQ + 1) / 2;
    for (int q = 0; q < NQP; ++q) Mt[q] = 0.0;
    if constexpr (observed) {
      for (int a = 0; a <= E; ++a) {
        const int ca = leaf_predictor(a, E, G);
        for (int b = a; b <= E; ++b)
          Mt[packed_pair(a, b, NQ)] = -out.d2[sorted_pair(ca, leaf_predictor(b, E, G), E)];
      }
      const leaf_value<E, K>* pin[P];
      for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
      double u, du[E], hu[E * (E + 1) / 2], sw[scaled_score_ws_doubles(E, P)];
      (void)scaled_score<E, P, 2>(rv.score_power, G, d, pin, out, u, du, hu, sw);
      double x_theta[TC], w[INC], f1[SC * INC], Hk[NQPC];
      const int bi = rv.block_of(i);
      for (int t = 0; t < n_theta; ++t) x_theta[t] = step_coefficient(M, rv, x, i, t, bi);
      vector_step_inputs<E, K>(rv, z, u, x_theta, w);
      gas_pq_step_type::d1(rv.score_lags, rv.state_lags, w, f1);
      for (int k = 0; k < S; ++k) {
        const double lamk = rv.store(i, cols.lam + k);
        vector_step_leaf_d2<E>(rv, f1, du, hu, G, k, Hk);
        for (int q = 0; q < NQP; ++q) Mt[q] += lamk * Hk[q];
      }
    } else {
      const auto I = distrib::distrib_expected_info<0>(d);
      const leaf_value<E, K>* pin[P];
      for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
      for (int a = 0; a <= E; ++a) {
        const int ca = leaf_predictor(a, E, G);
        for (int b = a; b <= E; ++b) {
          const int cb = leaf_predictor(b, E, G);
          double t = 0.0;
          for (int j = 0; j < P; ++j)
            for (int k = 0; k < P; ++k) t += I.v[sorted_pair(j, k, P)] * pin[j]->d1[ca] * pin[k]->d1[cb];
          Mt[packed_pair(a, b, NQ)] = is_silent_unit(rv, i) ? 0.0 : t;
        }
      }
    }
  } else {
    (void)Mt;
  }
  return l;
}

// Pass A: the vector path z_t of every series, stored at columns cols.z .. cols.z + S - 1; returns F = -sum_t l_t
template <class D, int E, class Draw = no_draws>
double vector_path_pass(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x,
                        const Draw& draw = {}) {
  if constexpr (!chain_only_v<D>) {
    if (rv.step == 1 && !rv.has_term_values) return pq_path_pass<D, E>(M, rv, instance, x, draw);
  }
  constexpr int P = D::n_params;
  constexpr int SC = joint_caps<E>::SC, TC = joint_caps<E>::TC, UC = joint_caps<E>::UC, INC = joint_caps<E>::INC;
  const recursion_store_columns cols(E, rv.n_states, rv.n_terms, M.n_local(), rv.n_levels);
  return recursion_reduce_with_xl(
      M, "laplace::engine::recursion_vector_path", rv.n_series,
      LAPLACE_KERNEL_LAMBDA(const int s, double* xl, double& fs) {
        (void)draw;  // as in path_pass()
        double th[P], sw[scaled_score_ws_doubles(E, P)];
        leaf_value<E, 1> val[E + row_node_capacity];
        leaf_value<E, 1> out;
        const int S = rv.n_states, n_theta = rv.n_terms;
        const joint_step_layout g = joint_layout(rv);
        double z[SC], zn[SC], u[UC], x_theta[TC], w[INC];
        // z_1: 0 (stationary), the sum over the start slots of level k on its offset o_k (free), or start_given(s*K + k) (given)
        for (int j = 0; j < S; ++j) z[j] = 0.0;
        if (rv.start == 1 && rv.series_begin(s) < rv.series_begin(s + 1)) {
          const int b0 = rv.block_of(rv.units(rv.series_begin(s)));
          for (int lk = 0; lk < rv.n_levels; ++lk)
            for_each_start_slot(rv, s, lk, rv.start_slot_of[lk], [&](int l, double a) {
              z[rv.level_offset[lk]] += a * slot_coordinate(M, x, l, b0);
            });
        } else if (rv.start == 2) {
          for (int lk = 0; lk < rv.n_levels; ++lk) z[rv.level_offset[lk]] = rv.start_given(s * rv.n_levels + lk);
        }
        for (int k = rv.series_begin(s); k < rv.series_begin(s + 1); ++k) {
          const int i = rv.units(k);
          for (int j = 0; j < S; ++j) rv.store(i, cols.z + j) = z[j];
          joint_unit_forward<E, P, 1>(M, rv, x, i, z, xl, val, th);
          const double* rec = &M.unit_record(i, 0);
          const D d = distrib::distrib_at_unit(instance, th, rec + 1);
          if constexpr (Draw::active) {
            if (!is_silent_unit(rv, i)) draw(d, th, i);
          }
          const leaf_value<E, 1>* pin[P];
          for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
          bool ok = true;
          if (chain_only_v<D> || rv.step == 4) {
            if constexpr (regime_mixture_states<D>() > 0) {
              fs -= chain_log_terms<E, P, 0>(rv, i, d, rec[0], pin, u, nullptr, nullptr, nullptr, nullptr);
            }
          } else if constexpr (!chain_only_v<D>) {
            fs -= unit_eta_tensors<E, P, 1>(M, rv, i, d, rec[0], val, out);
            ok = response_inputs<E, P, 0>(rv, i, d, rec[0], pin, out, u, nullptr, nullptr, sw);
          }
          if (!ok) {
            fs += Kokkos::Experimental::infinity_v<double>;
            break;
          }
          const int bi = rv.block_of(i);
          for (int t = 0; t < n_theta; ++t) x_theta[t] = joint_coefficient(M, rv, x, val, i, t, bi);
          joint_step_inputs<E>(rv, z, u, x_theta, w);
          vector_step_value(rv, g, w, zn);
          for (int lk = 0; lk < rv.n_levels; ++lk) {
            if (rv.level_slot_of[lk] >= 0) zn[rv.level_offset[lk]] += slot_coordinate(M, x, rv.level_slot_of[lk], bi);
          }
          for (int t = 0; t < rv.n_exog_terms; ++t) {
            zn[rv.level_offset[rv.exog_level[t]]] +=
                rv.exog(i, rv.exog_covariate[t]) * slot_coordinate(M, x, rv.exog_slot[t], bi);
          }
          for (int j = 0; j < S; ++j) z[j] = zn[j];
        }
      });
}

// Pass B: P_t = dPhi_t/dq (columns cols.P .. cols.P + S * NQ - 1) and the scores l_z,t (columns cols.lz .. cols.lz + K - 1) at the stored path
template <class D, int E>
void vector_step_gradient_pass(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x) {
  if constexpr (!chain_only_v<D>) {
    if (rv.step == 1 && !rv.has_term_values) {
      pq_step_gradient_pass<D, E>(M, rv, instance, x);
      return;
    }
  }
  constexpr int P = D::n_params;
  constexpr int SC = joint_caps<E>::SC, TC = joint_caps<E>::TC, UC = joint_caps<E>::UC;
  constexpr int NQC = joint_caps<E>::NQC, INC = joint_caps<E>::INC;
  const recursion_store_columns cols(E, rv.n_states, rv.n_terms, M.n_local(), rv.n_levels);
  recursion_for_with_xl(
      M, "laplace::engine::recursion_vector_step_gradient", M.n, LAPLACE_KERNEL_LAMBDA(const int i, double* xl) {
        double th[P], sw[scaled_score_ws_doubles(E, P)];
        leaf_value<E, 2> val[E + row_node_capacity];
        leaf_value<E, 2> out;
        const int S = rv.n_states, n_theta = rv.n_terms, NQ = cols.NQ;
        const joint_step_layout g = joint_layout(rv);
        double z[SC], u[UC], du[UC * E], x_theta[TC], w[INC], f1[SC * INC], Pmat[SC * NQC];
        for (int j = 0; j < S; ++j) z[j] = rv.store(i, cols.z + j);
        joint_unit_forward<E, P, 2>(M, rv, x, i, z, xl, val, th);
        const double* rec = &M.unit_record(i, 0);
        const D d = distrib::distrib_at_unit(instance, th, rec + 1);
        if (chain_only_v<D> || rv.step == 4) {
          (void)unit_eta_tensors<E, P, 2, 1>(M, rv, i, d, rec[0], val, out);
        } else if constexpr (!chain_only_v<D>) {
          (void)unit_eta_tensors<E, P, 2>(M, rv, i, d, rec[0], val, out);
        }
        const leaf_value<E, 2>* pin[P];
        for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
        (void)response_inputs<E, P, 1>(rv, i, d, rec[0], pin, out, u, du, nullptr, sw);
        const int bi = rv.block_of(i);
        for (int t = 0; t < n_theta; ++t) x_theta[t] = joint_coefficient(M, rv, x, val, i, t, bi);
        joint_step_inputs<E>(rv, z, u, x_theta, w);
        vector_step_d1(rv, g, w, f1);
        joint_step_leaf_d1<E>(rv, f1, du, val, Pmat);
        for (int k = 0; k < S; ++k)
          for (int a = 0; a < NQ; ++a) rv.store(i, cols.P + k * NQ + a) = Pmat[k * NQ + a];
        for (int lk = 0; lk < rv.n_levels; ++lk) rv.store(i, cols.lz + lk) = out.d1[rv.score_predictor[lk]];
      });
}

// Pass C: with forward, the state's rows Z_t (S x L) forward over the block's slots (the nested route); with backward,
// the adjoint lambda_{t+1} (S numbers) backward
template <int E>
void vector_forward_backward_pass(const row_model_view& M, const recursion_view& rv, bool forward, bool backward) {
  if (!forward && !backward) return;
  constexpr int SC = joint_caps<E>::SC;
  const recursion_store_columns cols(E, rv.n_states, rv.n_terms, M.n_local(), rv.n_levels);
  Kokkos::parallel_for(
      "laplace::engine::recursion_vector_rows", Kokkos::RangePolicy<exec>(0, rv.n_series), LAPLACE_KERNEL_LAMBDA(const int s) {
        const int S = rv.n_states, n_theta = rv.n_terms, NQ = cols.NQ;
        if (forward) {
          const int L = M.n_local();
          const int k0 = rv.series_begin(s), k1 = rv.series_begin(s + 1);
          if (k0 < k1) {  // Z_1: 0 (stationary, given) or, in row o_k, the weights of the start slots of level k (free)
            const int i0 = rv.units(k0);
            for (int j = 0; j < S; ++j)
              for (int l = 0; l < L; ++l) rv.store(i0, cols.Z + j * L + l) = 0.0;
            if (rv.start == 1) {
              for (int lk = 0; lk < rv.n_levels; ++lk)
                for_each_start_slot(rv, s, lk, rv.start_slot_of[lk], [&](int l, double a) {
                  rv.store(i0, cols.Z + rv.level_offset[lk] * L + l) += a;
                });
            }
          }
          // Z_{t+1}, written into the next unit's row from Z_t in this unit's row
          for (int k = k0; k + 1 < k1; ++k) {
            const int i = rv.units(k), in = rv.units(k + 1);
            for (int kk = 0; kk < S; ++kk) {
              for (int l = 0; l < L; ++l) {
                double v = 0.0;
                for (int j = 0; j < S; ++j) v += rv.store(i, cols.P + kk * NQ + E + j) * rv.store(i, cols.Z + j * L + l);
                rv.store(in, cols.Z + kk * L + l) = v;
              }
              for (int e = 0; e < M.width; ++e) {
                const int l = M.design_slot(i, e);
                if (l >= 0)
                  rv.store(in, cols.Z + kk * L + l) +=
                      rv.store(i, cols.P + kk * NQ + M.entry_predictor(e)) * M.design_value(i, e);
              }
              for (int t = 0; t < n_theta; ++t)
                for (int c = 0; c < coefficient_row_size(rv, t); ++c) {
                  const coefficient_row_entry r = coefficient_row(rv, i, t, c);
                  rv.store(in, cols.Z + kk * L + r.slot) += rv.store(i, cols.P + kk * NQ + E + S + t) * r.value;
                }
              for (int lk = 0; lk < rv.n_levels; ++lk) {
                if (kk == rv.level_offset[lk] && rv.level_slot_of[lk] >= 0)
                  rv.store(in, cols.Z + kk * L + rv.level_slot_of[lk]) += 1.0;
              }
              for (int t = 0; t < rv.n_exog_terms; ++t) {
                if (kk == rv.level_offset[rv.exog_level[t]])
                  rv.store(in, cols.Z + kk * L + rv.exog_slot[t]) += rv.exog(i, rv.exog_covariate[t]);
              }
            }
          }
        }
        if (!backward) return;
        double lam[SC], lam_prev[SC];
        for (int j = 0; j < S; ++j) lam[j] = 0.0;  // lambda_{T+1}
        for (int idx = rv.series_begin(s + 1) - 1; idx >= rv.series_begin(s); --idx) {
          const int i = rv.units(idx);
          for (int j = 0; j < S; ++j) rv.store(i, cols.lam + j) = lam[j];
          for (int j = 0; j < S; ++j) {
            double v = 0.0;
            for (int lk = 0; lk < rv.n_levels; ++lk) {
              if (j == rv.level_offset[lk]) {
                v = -rv.store(i, cols.lz + lk);
                break;
              }
            }
            for (int k = 0; k < S; ++k) v += rv.store(i, cols.P + k * NQ + E + j) * lam[k];
            lam_prev[j] = v;
          }
          for (int j = 0; j < S; ++j) lam[j] = lam_prev[j];
        }
      });
}

// The contribution of the unit at sorted position i: returns its log-density l_t, writes g (NQ) = -grad_q l_t and,
// with the information, Mt (packed on sorted leaf pairs) = -hess_q l_t + sum_k lambda_{t+1}[k] Hphi_k (observed)
// or the expected information in leaves with a predictor (expected given the past); xl receives the block's local slots
template <class D, int E, row_quantity Q>
LAPLACE_HD double vector_unit_terms(const row_model_view& M, const recursion_view& rv, const D& instance,
                                    const xview& x, int i, double* xl, double* g, double* Mt) {
  if constexpr (!chain_only_v<D>) {
    if (rv.step == 1 && !rv.has_term_values) return pq_unit_terms<D, E, Q>(M, rv, instance, x, i, xl, g, Mt);
  }
  constexpr int P = D::n_params;
  constexpr int SC = joint_caps<E>::SC, TC = joint_caps<E>::TC, UC = joint_caps<E>::UC;
  constexpr int INC = joint_caps<E>::INC, NQPC = joint_caps<E>::NQPC;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  constexpr bool observed = Q == row_quantity::observed_information;
  constexpr int K = observed ? 3 : 1;
  const int S = rv.n_states, n_theta = rv.n_terms, NQ = E + S + n_theta;
  const recursion_store_columns cols(E, S, n_theta, M.n_local(), rv.n_levels);
  double th[P], z[SC];
  leaf_value<E, K> val[E + row_node_capacity];
  leaf_value<E, K> out;
  for (int j = 0; j < S; ++j) z[j] = rv.store(i, cols.z + j);
  joint_unit_forward<E, P, K>(M, rv, x, i, z, xl, val, th);
  const double* rec = &M.unit_record(i, 0);
  const D d = distrib::distrib_at_unit(instance, th, rec + 1);
  double l;
  if constexpr (observed) {
    if constexpr (chain_only_v<D>) {
      l = unit_eta_tensors<E, P, K, 2>(M, rv, i, d, rec[0], val, out);
    } else {
      l = rv.step == 4 ? unit_eta_tensors<E, P, K, 2>(M, rv, i, d, rec[0], val, out)
                       : unit_eta_tensors<E, P, K>(M, rv, i, d, rec[0], val, out);
    }
  } else {
    l = unit_eta_tensors<E, P, K>(M, rv, i, d, rec[0], val, out);
  }
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    g[a] = ca >= 0 ? -out.d1[ca] : 0.0;
  }
  if constexpr (want_h) {
    const int NQP = NQ * (NQ + 1) / 2;
    for (int q = 0; q < NQP; ++q) Mt[q] = 0.0;
    if constexpr (observed) {
      for (int a = 0; a < NQ; ++a) {
        const int ca = joint_leaf_predictor(a, E, rv);
        if (ca < 0) continue;
        for (int b = a; b < NQ; ++b) {
          const int cb = joint_leaf_predictor(b, E, rv);
          if (cb < 0) continue;
          Mt[packed_pair(a, b, NQ)] = -out.d2[sorted_pair(ca, cb, E)];
        }
      }
      const leaf_value<E, K>* pin[P];
      for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
      double u[UC], du[UC * E], hu[UC * E * (E + 1) / 2], sw[scaled_score_ws_doubles(E, P)];
      (void)response_inputs<E, P, 2>(rv, i, d, rec[0], pin, out, u, du, hu, sw);
      double x_theta[TC], w[INC], f1[SC * INC], Hk[NQPC];
      const int bi = rv.block_of(i);
      for (int t = 0; t < n_theta; ++t) x_theta[t] = joint_coefficient(M, rv, x, val, i, t, bi);
      joint_step_inputs<E>(rv, z, u, x_theta, w);
      vector_step_d1(rv, joint_layout(rv), w, f1);
      if (chain_only_v<D> || rv.step == 4) {
        double lam[SC];
        for (int k = 0; k < S; ++k) lam[k] = rv.store(i, cols.lam + k);
        regime_add_lambda_d2<E>(rv, w, f1, du, hu, lam, Mt);
      } else if constexpr (!chain_only_v<D>) {
        for (int k = 0; k < S; ++k) {
          const double lamk = rv.store(i, cols.lam + k);
          joint_step_leaf_d2<E>(rv, f1, du, hu, val, k, Hk);
          for (int q = 0; q < NQP; ++q) Mt[q] += lamk * Hk[q];
        }
      }
    } else {
      const auto I = distrib::distrib_expected_info<0>(d);
      const leaf_value<E, K>* pin[P];
      for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
      for (int a = 0; a < NQ; ++a) {
        const int ca = joint_leaf_predictor(a, E, rv);
        if (ca < 0) continue;
        for (int b = a; b < NQ; ++b) {
          const int cb = joint_leaf_predictor(b, E, rv);
          if (cb < 0) continue;
          double t = 0.0;
          for (int j = 0; j < P; ++j)
            for (int k = 0; k < P; ++k) t += I.v[sorted_pair(j, k, P)] * pin[j]->d1[ca] * pin[k]->d1[cb];
          Mt[packed_pair(a, b, NQ)] = is_silent_unit(rv, i) ? 0.0 : t;
        }
      }
    }
  } else {
    (void)Mt;
  }
  return l;
}

// gl += K' g and, with the information, Hl += K' Mt K over m columns and NQ run-time leaves; row(q) is leaf q's row
template <class Row>
LAPLACE_HD void vector_leaf_rows_update(int NQ, int m, bool want_h, const Row& row, const double* g, const double* Mt,
                                        double* gl, double* Hl, double* T) {
  for (int q = 0; q < NQ; ++q) {
    const double* kq = row(q);
    for (int l = 0; l < m; ++l) gl[l] += kq[l] * g[q];
  }
  if (want_h) {
    // T = M K, then Hl(r, c) += sum_p K(p, r) T(p, c)
    for (int p = 0; p < NQ; ++p) {
      for (int l = 0; l < m; ++l) {
        double t = 0.0;
        for (int q = 0; q < NQ; ++q) t += Mt[sorted_pair(p, q, NQ)] * row(q)[l];
        T[l] = t;
      }
      const double* kp = row(p);
      for (int r = 0; r < m; ++r) {
        const double kr = kp[r];
        if (kr == 0.0) continue;
        for (int c = 0; c <= r; ++c) Hl[detail_rows::lower_index(r, c)] += kr * T[c];
      }
    }
  }
}

// Pass D on block b (the nested route): the block's sums gl (L), Hl (L(L+1)/2, with the information), the leaves'
// rows Kt (NQ x L, row q at Kt + q L), T (L) and the slots' values xl (L), on the thread's stack or in a scratch
// slot; written into a as assemble_rows() writes them
template <class D, int E, row_quantity Q, class Access>
LAPLACE_HD void vector_accumulate_block(const row_model_view& M, const recursion_view& rv, const D& instance,
                                        const xview& x, int b, Access& a, double* xl, double* gl, double* Hl,
                                        double* Kt, double* T) {
  constexpr int NQC = joint_caps<E>::NQC, NQPC = joint_caps<E>::NQPC;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  const int N = M.n_coordinates();
  const int L = M.n_local();
  const int S = rv.n_states, n_theta = rv.n_terms, NQ = E + S + n_theta;
  const recursion_store_columns cols(E, S, n_theta, L, rv.n_levels);
  double f = 0.0, g[NQC], Mt[NQPC];
  for (int l = 0; l < L; ++l) gl[l] = 0.0;
  if constexpr (want_h) {
    for (int l = 0; l < L * (L + 1) / 2; ++l) Hl[l] = 0.0;
  }
  for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
    f -= vector_unit_terms<D, E, Q>(M, rv, instance, x, i, xl, g, Mt);
    // the rows of the leaves over the local slots: the design rows (E), Z_t (S), then the theta rows (n_theta)
    for (int q = 0; q < E; ++q)
      for (int l = 0; l < L; ++l) Kt[q * L + l] = 0.0;
    for (int e = 0; e < M.width; ++e) {
      const int l = M.design_slot(i, e);
      if (l >= 0) Kt[(M.entry_predictor(e)) * L + l] += M.design_value(i, e);
    }
    for (int j = 0; j < S; ++j)
      for (int l = 0; l < L; ++l) Kt[(E + j) * L + l] = rv.store(i, cols.Z + j * L + l);
    for (int t = 0; t < n_theta; ++t) {
      for (int l = 0; l < L; ++l) Kt[(E + S + t) * L + l] = 0.0;
      for (int c = 0; c < coefficient_row_size(rv, t); ++c) {
        const coefficient_row_entry r = coefficient_row(rv, i, t, c);
        Kt[(E + S + t) * L + r.slot] += r.value;
      }
    }
    vector_leaf_rows_update(NQ, L, want_h, [&](int q) { return Kt + q * L; }, g, Mt, gl, Hl, T);
  }
  a(0) += f;
  for (int l = 0; l < L; ++l) a(1 + M.global_index(l, b)) += gl[l];
  if constexpr (want_h) {
    for (int r = 0; r < L; ++r)
      for (int c = 0; c <= r; ++c) {
        const int pos = M.information_position(b, r, c);
        if (pos >= 0) a(1 + N + pos) += Hl[detail_rows::lower_index(r, c)];
      }
  }
}

// Pass D on series s (the crossed route), its units in order: the series' sums gl (m) and Hl (m(m+1)/2) over its
// m = |S_s| slots, the design and theta rows Kt ((E + n_theta) x m), T (m), the state's rows Z (S x m) carried from
// unit to unit (so the forward part of pass C is fused here) and xl (L); written into a through slots and
// pair_position
template <class D, int E, row_quantity Q, class Access>
LAPLACE_HD void vector_accumulate_series(const row_model_view& M, const recursion_view& rv, const D& instance,
                                         const xview& x, int s, Access& a, double* xl, double* gl, double* Hl,
                                         double* Kt, double* T, double* Z) {
  constexpr int SC = joint_caps<E>::SC, NQC = joint_caps<E>::NQC, NQPC = joint_caps<E>::NQPC;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  const int N = M.n_coordinates();
  const int S = rv.n_states, n_theta = rv.n_terms, NQ = E + S + n_theta;
  const recursion_store_columns cols(E, S, n_theta, M.n_local(), rv.n_levels);
  const int sb = rv.slot_begin(s), m = rv.slot_begin(s + 1) - sb;
  double f = 0.0, g[NQC], Mt[NQPC];
  for (int l = 0; l < m; ++l) gl[l] = 0.0;
  for (int l = 0; l < S * m; ++l) Z[l] = 0.0;  // stationary and given starts depend on no coordinate
  if (rv.start == 1 && rv.series_begin(s) < rv.series_begin(s + 1)) {
    const int i0 = rv.units(rv.series_begin(s));
    for (int lk = 0; lk < rv.n_levels; ++lk) {
      for_each_start_slot(rv, s, lk, rv.start_slot_of[lk], [&](int l, double a) {  // free start: row o_k over S_s
        const int p = rv.unit_slot(i0, l);
        if (p >= 0) Z[rv.level_offset[lk] * m + p] += a;
      });
    }
  }
  if constexpr (want_h) {
    for (int l = 0; l < m * (m + 1) / 2; ++l) Hl[l] = 0.0;
  }
  for (int idx = rv.series_begin(s); idx < rv.series_begin(s + 1); ++idx) {
    const int i = rv.units(idx);
    f -= vector_unit_terms<D, E, Q>(M, rv, instance, x, i, xl, g, Mt);
    for (int l = 0; l < (E + n_theta) * m; ++l) Kt[l] = 0.0;
    for (int e = 0; e < M.width; ++e) {
      const int l = M.design_slot(i, e);
      if (l >= 0) {
        const int p = rv.unit_slot(i, l);
        if (p >= 0) Kt[M.entry_predictor(e) * m + p] += M.design_value(i, e);
      }
    }
    for (int t = 0; t < n_theta; ++t) {
      for (int c = 0; c < coefficient_row_size(rv, t); ++c) {
        const coefficient_row_entry r = coefficient_row(rv, i, t, c);
        const int p = rv.unit_slot(i, r.slot);
        if (p >= 0) Kt[(E + t) * m + p] += r.value;
      }
    }
    vector_leaf_rows_update(
        NQ, m, want_h, [&](int q) { return q < E ? Kt + q * m : (q < E + S ? Z + (q - E) * m : Kt + (q - S) * m); }, g,
        Mt, gl, Hl, T);
    for (int l = 0; l < m; ++l) {
      double zn[SC];
      for (int k = 0; k < S; ++k) {
        double v = 0.0;
        for (int j = 0; j < S; ++j) v += rv.store(i, cols.P + k * NQ + E + j) * Z[j * m + l];
        zn[k] = v;
      }
      for (int k = 0; k < S; ++k) Z[k * m + l] = zn[k];
    }
    for (int k = 0; k < S; ++k) {
      for (int e = 0; e < M.width; ++e) {
        const int l = M.design_slot(i, e);
        if (l >= 0) {
          const int p = rv.unit_slot(i, l);
          if (p >= 0) Z[k * m + p] += rv.store(i, cols.P + k * NQ + M.entry_predictor(e)) * M.design_value(i, e);
        }
      }
      for (int t = 0; t < n_theta; ++t) {
        for (int c = 0; c < coefficient_row_size(rv, t); ++c) {
          const coefficient_row_entry r = coefficient_row(rv, i, t, c);
          const int p = rv.unit_slot(i, r.slot);
          if (p >= 0) Z[k * m + p] += rv.store(i, cols.P + k * NQ + E + S + t) * r.value;
        }
      }
      for (int lk = 0; lk < rv.n_levels; ++lk) {
        if (k == rv.level_offset[lk] && rv.level_slot_of[lk] >= 0) {
          const int p = rv.unit_slot(i, rv.level_slot_of[lk]);
          if (p >= 0) Z[k * m + p] += 1.0;
        }
      }
      for (int t = 0; t < rv.n_exog_terms; ++t) {
        if (k == rv.level_offset[rv.exog_level[t]]) {
          const int p = rv.unit_slot(i, rv.exog_slot[t]);
          if (p >= 0) Z[k * m + p] += rv.exog(i, rv.exog_covariate[t]);
        }
      }
    }
  }
  a(0) += f;
  for (int l = 0; l < m; ++l) a(1 + rv.slots(sb + l)) += gl[l];
  if constexpr (want_h) {
    const std::size_t pb = rv.pair_begin(s);
    for (int r = 0; r < m; ++r)
      for (int c = 0; c <= r; ++c)
        a(1 + N + rv.pair_position(pb + detail_rows::lower_index(r, c))) += Hl[detail_rows::lower_index(r, c)];
  }
}

// Pass D on the crossed route: one thread per series, its arrays on the stack (stack route) or in a slot of the
// model's scratch buffer (scratch route, sized by the largest slot set)
template <class D, int E, row_quantity Q, class SV>
void vector_accumulate_series_pass(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x,
                                   SV& sv) {
  constexpr int LC = row_stack_local_capacity, SC = joint_caps<E>::SC, TC = joint_caps<E>::TC;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  constexpr int K = Q == row_quantity::observed_information ? 3 : 1;
  const std::size_t frame =
      sizeof(double) * static_cast<std::size_t>(recursion_vector_series_doubles(LC, LC, E, SC, TC, want_h)) +
      sizeof(double) * static_cast<std::size_t>(scaled_score_ws_doubles(E, D::n_params)) +
      sizeof(leaf_value<E, K>) * (E + row_node_capacity + 1);
  if (recursion_stack_route(M, rv.max_slots, frame)) {
    Kokkos::parallel_for(
        "laplace::engine::recursion_vector_accumulate_series", Kokkos::RangePolicy<exec>(0, rv.n_series),
        LAPLACE_KERNEL_LAMBDA(const int s) {
          auto a = sv.access();
          double xl[LC], gl[LC], Hl[want_h ? LC * (LC + 1) / 2 : 1], Kt[(E + TC) * LC], T[LC], Z[SC * LC];
          vector_accumulate_series<D, E, Q>(M, rv, instance, x, s, a, xl, gl, Hl, Kt, T, Z);
        });
  } else {
    using team_policy = Kokkos::TeamPolicy<exec>;
    using member = typename team_policy::member_type;
    const int n_ser = rv.n_series;
    const std::size_t bytes =
        sizeof(double) * static_cast<std::size_t>(recursion_vector_series_doubles(
                             rv.max_slots, M.n_local(), E, rv.n_states, rv.n_terms, want_h));
    const int ts = row_scratch_team_size(bytes);
    if (ts == 0) throw std::invalid_argument("assemble_row_model: a thread's scratch buffer exceeds a team's level-1 scratch");
    team_policy pol((n_ser + ts - 1) / ts, ts);
    const detail_scratch::scratch_token token;
    const int slots = detail_scratch::scratch_slots(n_ser, token);
    detail_scratch::reserve_scratch(M, bytes, slots);
    const row_model_view::dview buf = M.scratch_buffer;
    const std::size_t stride = detail_scratch::slot_doubles(bytes);
    const bool by_token = slots < n_ser;
    Kokkos::parallel_for(
        "laplace::engine::recursion_vector_accumulate_series_scratch", pol, LAPLACE_KERNEL_LAMBDA(const member& t) {
          const int s = t.league_rank() * t.team_size() + t.team_rank();
          if (s >= n_ser) return;
          auto a = sv.access();
          const int L = M.n_local(), m = rv.max_slots, S_st = rv.n_states, n_theta = rv.n_terms;
          const int slot = by_token ? token.acquire() : s;
          double* const xl = buf.data() + static_cast<std::size_t>(slot) * stride;
          double* const gl = xl + L;
          double* const T = gl + m;
          double* const Z = T + m;
          double* const Kt = Z + S_st * m;
          double* const Hl = Kt + (E + n_theta) * m;
          vector_accumulate_series<D, E, Q>(M, rv, instance, x, s, a, xl, gl, Hl, Kt, T, Z);
          if (by_token) token.release(slot);
        });
  }
}

// Pass D: the gradient and the information, written into acc as assemble_rows() writes them; block by block
// (nested route) or series by series (crossed route), the arrays on the thread's stack (stack route) or in a slot
// of the model's scratch buffer (scratch route)
template <class D, int E, row_quantity Q>
void vector_accumulate_pass(const row_model_view& M, const recursion_view& rv, const D& instance, const xview& x,
                            const row_model_view::dview& acc) {
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  constexpr int NQC = joint_caps<E>::NQC, LC = row_stack_local_capacity;
  constexpr bool want_h = Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  constexpr int K = Q == row_quantity::observed_information ? 3 : 1;
  SV sv(acc);
  if (rv.crossed) {
    vector_accumulate_series_pass<D, E, Q>(M, rv, instance, x, sv);
    Kokkos::Experimental::contribute(acc, sv);
    return;
  }
  const std::size_t frame = sizeof(double) * static_cast<std::size_t>(recursion_block_doubles(LC, NQC, want_h)) +
                            sizeof(double) * static_cast<std::size_t>(scaled_score_ws_doubles(E, D::n_params)) +
                            sizeof(leaf_value<E, K>) * (E + row_node_capacity + 1);
  if (recursion_stack_route(M, M.n_local(), frame)) {
    Kokkos::parallel_for(
        "laplace::engine::recursion_vector_accumulate", Kokkos::RangePolicy<exec>(0, M.n_blocks),
        LAPLACE_KERNEL_LAMBDA(const int b) {
          auto a = sv.access();
          double xl[LC], gl[LC], Hl[want_h ? LC * (LC + 1) / 2 : 1], Kt[NQC * LC], T[LC];
          vector_accumulate_block<D, E, Q>(M, rv, instance, x, b, a, xl, gl, Hl, Kt, T);
        });
  } else {
    using team_policy = Kokkos::TeamPolicy<exec>;
    using member = typename team_policy::member_type;
    const int Lh = M.n_local();
    const int NQ = E + rv.n_states + rv.n_terms;
    const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(recursion_block_doubles(Lh, NQ, want_h));
    const int ts = row_scratch_team_size(bytes);
    if (ts == 0) throw std::invalid_argument("assemble_row_model: a thread's scratch buffer exceeds a team's level-1 scratch");
    team_policy pol((M.n_blocks + ts - 1) / ts, ts);
    const detail_scratch::scratch_token token;
    const int slots = detail_scratch::scratch_slots(M.n_blocks, token);
    detail_scratch::reserve_scratch(M, bytes, slots);
    const row_model_view::dview buf = M.scratch_buffer;
    const std::size_t stride = detail_scratch::slot_doubles(bytes);
    const bool by_token = slots < M.n_blocks;
    Kokkos::parallel_for(
        "laplace::engine::recursion_vector_accumulate_scratch", pol, LAPLACE_KERNEL_LAMBDA(const member& t) {
          const int b = t.league_rank() * t.team_size() + t.team_rank();
          if (b >= M.n_blocks) return;
          auto a = sv.access();
          const int L = M.n_local();
          const int slot = by_token ? token.acquire() : b;
          double* const xl = buf.data() + static_cast<std::size_t>(slot) * stride;
          double* const gl = xl + L;
          double* const T = gl + L;
          double* const Kt = T + L;
          double* const Hl = Kt + NQ * L;
          vector_accumulate_block<D, E, Q>(M, rv, instance, x, b, a, xl, gl, Hl, Kt, T);
          if (by_token) token.release(slot);
        });
  }
  Kokkos::Experimental::contribute(acc, sv);
}

template <class D, int E>
void assemble_recursive_vector_at(const row_model& m, const D& instance, const xview& x, row_quantity q,
                                  const row_model_view::dview& acc) {
  const row_model_view& M = m.view;
  const recursion_view& rv = m.rec;
  const double F = vector_path_pass<D, E>(M, rv, instance, x);
  if (q == row_quantity::value) {
    Kokkos::parallel_for("laplace::engine::recursion_vector_value", Kokkos::RangePolicy<exec>(0, 1),
                         LAPLACE_KERNEL_LAMBDA(const int) { acc(0) += F; });
    return;
  }
  vector_step_gradient_pass<D, E>(M, rv, instance, x);
  vector_forward_backward_pass<E>(M, rv, !rv.crossed, q == row_quantity::observed_information);
  switch (q) {
    case row_quantity::gradient: vector_accumulate_pass<D, E, row_quantity::gradient>(M, rv, instance, x, acc); break;
    case row_quantity::observed_information:
      vector_accumulate_pass<D, E, row_quantity::observed_information>(M, rv, instance, x, acc);
      break;
    default:  // refused for a chain before the passes
      if constexpr (!chain_only_v<D>)
        vector_accumulate_pass<D, E, row_quantity::expected_information>(M, rv, instance, x, acc);
      break;
  }
}

// the vector recursion's passes for distrib D at the model's number of linear predictors (min_predictors<D>() to recursion_max_predictors<D>)
template <class D>
void assemble_recursive_vector(const row_model& m, const D& instance, const xview& x, row_quantity q,
                               const row_model_view::dview& acc) {
  at_predictor_count<D>(m.view.R, [&](auto e) { assemble_recursive_vector_at<D, decltype(e)::value>(m, instance, x, q, acc); });
}

// the filtered path alone (first state component z_{t,0}), in the units' input order
template <class D, class Draw>
std::vector<double> recursive_vector_path(const row_model& m, const D& instance, const xview& x, const Draw& draw) {
  at_predictor_count<D>(
      m.view.R, [&](auto e) { (void)vector_path_pass<D, decltype(e)::value>(m.view, m.rec, instance, x, draw); });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.store);
  std::vector<double> z(m.order.size());
  for (std::size_t p = 0; p < m.order.size(); ++p) z[m.order[p]] = h(p, 0);
  z.resize(static_cast<std::size_t>(m.n_data_units()));  // without the units added before the series
  return z;
}

template <class D>
std::vector<double> recursive_vector_path(const row_model& m, const D& instance, const xview& x) {
  return recursive_vector_path<D, no_draws>(m, instance, x, no_draws{});
}

// the filtered paths of every level (z_{t, o_k} for k < K), each in the units' input order
template <class D>
std::vector<std::vector<double>> recursive_vector_level_paths(const row_model& m, const D& instance, const xview& x) {
  at_predictor_count<D>(m.view.R, [&](auto e) { (void)vector_path_pass<D, decltype(e)::value>(m.view, m.rec, instance, x); });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.store);
  const int K = m.rec.n_levels;
  std::vector<std::vector<double>> zs(static_cast<std::size_t>(K), std::vector<double>(m.order.size()));
  for (int k = 0; k < K; ++k) {
    const int col = m.rec.level_offset[k];
    for (std::size_t p = 0; p < m.order.size(); ++p) zs[static_cast<std::size_t>(k)][m.order[p]] = h(p, col);
    zs[static_cast<std::size_t>(k)].resize(static_cast<std::size_t>(m.n_data_units()));
  }
  return zs;
}

}  // namespace laplace::engine::detail_recursion
