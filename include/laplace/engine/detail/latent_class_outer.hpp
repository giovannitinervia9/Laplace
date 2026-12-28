#pragma once

// The outer passes of orders 3 and 4 of a latent class per group (row_reduction_kind::log_sum_exp; inner passes in
// detail/latent_class_passes.hpp, outputs as in outer_rows.hpp). Group g contributes f_g = -F_g, F_g = LSE_k A_k.
// The derivatives of F_g are the joint cumulants, under the posterior p over the classes, of the derivatives of the
// A_k, summed over the partitions of the indices. With g_k, H_k, T_k, Q_k the derivatives of A_k
// over the group's local slots, delta_k = g_k - sum_j p_j g_j, Hi the inverse Hessian on the group's slots,
// w_k = Hi delta_k, s_k = delta_k' w_k, d_ka = delta_k' v_a, e_ka = H_k v_a, tr_k = tr(Hi H_k),
// h_kab = v_a' H_k v_b, t_ka = sum_rs Hi_rs T_k[v_a]_rs, u_kab = T_k[v_a, v_b]' w_k, C = sum_k p_k delta_k delta_k'
// and a bar for the mean under p:
//
//   tau(F)    = sum_k p_k (tau_k + 2 H_k w_k + (tr_k + s_k) delta_k),   tau_k = sum_rs Hi_rs T_k,rs.
//   T[v_a](F) = sum_k p_k (T_k[v_a] + d_ka H_k + e_ka delta_k' + delta_k e_ka' + d_ka delta_k delta_k')
//   q_ab(F)   = sum_k p_k (q_k,ab + t_ka d_kb + t_kb d_ka + 2 u_kab + (tr_k - trbar)(h_kab - hbar_ab + d_ka d_kb)
//               + 2 (e_ka - ebar_a)' Hi (e_kb - ebar_b) + 2 d_kb (e_ka - ebar_a)' w_k + 2 d_ka (e_kb - ebar_b)' w_k
//               + (h_kab - hbar_ab) s_k + s_k d_ka d_kb) - (sum_k p_k s_k) C_ab - 2 (C v_a)' Hi (C v_b)
//
// and the pass returns those of f, their negatives. The terms in T_k, Q_k and H_k (bar the dense outer products)
// are sums over the group's units, differentiated one class at a time in the predictors that class's own parameters
// reach, with the weights contracted once per group as a block of their own. One thread per group, two sweeps: g_k
// (sweep 1), then everything else; the per-group workspace lives on the thread's stack up to
// latent_direction_capacity, row_stack_local_capacity and latent_entry_capacity, and in scratch memory above.

#include <laplace/core/config.hpp>
#include <laplace/engine/detail/latent_class_passes.hpp>
#include <laplace/engine/outer_rows.hpp>

#include <algorithm>
#include <cstddef>

namespace laplace::engine::detail_latent {

/// Largest number of outer directions whose sums stay on the thread's stack; more go to scratch memory.
inline constexpr int latent_direction_capacity = 8;

// the moment of the one-hot vector of a categorical law (probabilities pi) over the positions of mask in idx
LAPLACE_HD double onehot_moment(const int* idx, int mask, const double* pi) {
  int j = -1;
  for (int t = 0; t < 4; ++t)
    if ((mask >> t) & 1) {
      if (j < 0) j = idx[t];
      else if (idx[t] != j) return 0.0;
    }
  return pi[j];
}

// the joint cumulant of order m (1 to 4) of that vector at idx: the derivative of order m of LSE(u, 0) in u
LAPLACE_HD double onehot_cumulant(const int* idx, int m, const double* pi) {
  const double a = onehot_moment(idx, 1, pi);
  if (m == 1) return a;
  const double b = onehot_moment(idx, 2, pi);
  if (m == 2) return onehot_moment(idx, 3, pi) - a * b;
  const double c = onehot_moment(idx, 4, pi);
  const double ab = onehot_moment(idx, 3, pi), ac = onehot_moment(idx, 5, pi), bc = onehot_moment(idx, 6, pi);
  if (m == 3) return onehot_moment(idx, 7, pi) - ab * c - ac * b - bc * a + 2.0 * a * b * c;
  const double d = onehot_moment(idx, 8, pi);
  const double ad = onehot_moment(idx, 9, pi), bd = onehot_moment(idx, 10, pi), cd = onehot_moment(idx, 12, pi);
  return onehot_moment(idx, 15, pi) -
         (onehot_moment(idx, 7, pi) * d + onehot_moment(idx, 11, pi) * c + onehot_moment(idx, 13, pi) * b +
          onehot_moment(idx, 14, pi) * a) -
         (ab * cd + ac * bd + ad * bc) + 2.0 * (ab * c * d + ac * b * d + ad * b * c + bc * a * d + bd * a * c + cd * a * b) -
         6.0 * a * b * c * d;
}

// the next sorted multi-index of order m over n variables (lexicographic); false after the last
LAPLACE_HD bool next_sorted(int* idx, int m, int n) {
  int j = m - 1;
  while (j >= 0 && idx[j] == n - 1) --j;
  if (j < 0) return false;
  ++idx[j];
  for (int t = j + 1; t < m; ++t) idx[t] = idx[j];
  return true;
}

// Doubles of the per-group workspace of an outer pass for KC classes, A outer directions, L local slots and `width`
// design entries per unit.
LAPLACE_HD constexpr std::size_t latent_outer_doubles(int KC, int A, int L, int width) {
  const std::size_t kc = static_cast<std::size_t>(KC);
  const std::size_t a = static_cast<std::size_t>(A);
  const std::size_t l = static_cast<std::size_t>(L);
  const std::size_t aa = a * (a + 1) / 2;
  const std::size_t nl = l * (l + 1) / 2;
  return l * a + kc * a + kc * a * l + kc * a + 2 * kc * aa + aa + a * nl + a * l + a + aa + 10 * a +
         l + l * l + 3 * kc * l + l + 4 * l + latent_entry_doubles(KC, width);
}

// what the units' terms are contracted with: Hi and V on the group's local slots
struct outer_group_inputs {
  const double* Hl;  // Hl[r * L + s]
  const double* vl;  // vl[s * nA + c]
  int L;
  int nA;
  double* work;  // 10 * nA doubles
};

// the sums over the units of one class (or of the weights)
struct outer_class_sums {
  double* rtau;  // [L], weighted by p
  double* tr;    // tr(Hi H_k)
  double* e;     // [nA][L]: H_k v_a
  double* t;     // [nA]: Hi : T_k[v_a]
  double* h;     // [pairs]: v_a' H_k v_b
  double* u;     // [pairs]: T_k[v_a, v_b]' w_k; null for the weights
  double* q;     // [pairs], weighted by p
  double* T;     // [nA][NL]: the row part of T[v_a], packed lower, weighted by p
};

// d2, d3, d4: packed derivatives of a unit's term in U directions; the ne design entries: slot es, direction ea, value ev;
// p: the weight; w: w_k on the slots (null: zero); dk[a] = delta_k' v_a (null: zero)
template <int U>
LAPLACE_HD_NOINLINE void contract_outer_terms(const double* d2, const double* d3, const double* d4, int ne,
                                              const int* es, const int* ea, const double* ev, double p,
                                              const double* w, const double* dk, const outer_group_inputs& G,
                                              const outer_class_sums& S) {
  const int L = G.L, NL = L * (L + 1) / 2;
  const int nA = G.nA;
  double L2[U][U], L3[U][U][U];
  detail_tensor::unpack2<U>(d2, L2);
  detail_tensor::unpack3<U>(d3, L3);

  double M[U][U], zeta[U];
  for (int a = 0; a < U; ++a) {
    zeta[a] = 0.0;
    for (int b = 0; b < U; ++b) M[a][b] = 0.0;
  }
  double* const xi = G.work;
  double* const l2xi = G.work + nA * U;
  for (int c = 0; c < nA; ++c)
    for (int a = 0; a < U; ++a) xi[c * U + a] = 0.0;

  for (int e1 = 0; e1 < ne; ++e1) {
    const int s1 = es[e1], a1 = ea[e1];
    const double v1 = ev[e1];
    if (w) zeta[a1] += v1 * w[s1];
    for (int c = 0; c < nA; ++c) xi[c * U + a1] += v1 * G.vl[s1 * nA + c];
    for (int e2 = 0; e2 < ne; ++e2) M[a1][ea[e2]] += v1 * ev[e2] * G.Hl[s1 * L + es[e2]];
  }

  double b3[U], tr = 0.0;
  for (int t = 0; t < U; ++t) {
    double s = 0.0;
    for (int a = 0; a < U; ++a) {
      tr += L2[a][t] * M[a][t];
      for (int r = 0; r < U; ++r) s += L3[a][r][t] * M[a][r];
    }
    b3[t] = s;
  }
  *S.tr += tr;

  double z[U];
  for (int t = 0; t < U; ++t) {
    double s = b3[t];
    if (w) {
      for (int a = 0; a < U; ++a) s += 2.0 * L2[t][a] * zeta[a];
    }
    z[t] = s;
  }
  for (int e = 0; e < ne; ++e) S.rtau[es[e]] += p * ev[e] * z[ea[e]];

  if (nA == 0) return;

  double L4[U][U][U][U];
  detail_tensor::unpack4<U>(d4, L4);
  double B[U][U];
  for (int r = 0; r < U; ++r)
    for (int q = 0; q < U; ++q) {
      double s = 0.0;
      for (int a = 0; a < U; ++a)
        for (int t = 0; t < U; ++t) s += L4[a][t][r][q] * M[a][t];
      B[r][q] = s;
    }

  double Z[U][U];
  if (w) {
    for (int a = 0; a < U; ++a)
      for (int t = 0; t < U; ++t) {
        double s = 0.0;
        for (int r = 0; r < U; ++r) s += L3[a][t][r] * zeta[r];
        Z[a][t] = s;
      }
  }

  for (int c = 0; c < nA; ++c) {
    double tc = 0.0;
    for (int t = 0; t < U; ++t) {
      double s = 0.0;
      for (int a = 0; a < U; ++a) s += L2[t][a] * xi[c * U + a];
      l2xi[c * U + t] = s;
      tc += b3[t] * xi[c * U + t];
    }
    S.t[c] += tc;
    for (int e = 0; e < ne; ++e) S.e[c * L + es[e]] += ev[e] * l2xi[c * U + ea[e]];

    double R[U][U];
    const double dkc = dk ? dk[c] : 0.0;
    for (int a = 0; a < U; ++a)
      for (int t = 0; t < U; ++t) {
        double s = dkc * L2[a][t];
        for (int r = 0; r < U; ++r) s += L3[a][t][r] * xi[c * U + r];
        R[a][t] = s;
      }
    for (int e1 = 0; e1 < ne; ++e1)
      for (int e2 = 0; e2 < ne; ++e2)
        if (es[e1] >= es[e2])
          S.T[c * NL + detail_rows::lower_index(es[e1], es[e2])] += p * ev[e1] * ev[e2] * R[ea[e1]][ea[e2]];
  }

  for (int c = 0; c < nA; ++c)
    for (int c2 = c; c2 < nA; ++c2) {
      const int ab = packed_pair(c, c2, nA);
      double h = 0.0, u = 0.0, q = 0.0;
      for (int t = 0; t < U; ++t) h += l2xi[c * U + t] * xi[c2 * U + t];
      if (S.u && w) {
        for (int a = 0; a < U; ++a)
          for (int t = 0; t < U; ++t) u += xi[c * U + a] * Z[a][t] * xi[c2 * U + t];
      }
      for (int r = 0; r < U; ++r)
        for (int q_idx = 0; q_idx < U; ++q_idx) q += B[r][q_idx] * xi[c * U + r] * xi[c2 * U + q_idx];
      S.h[ab] += h;
      if (S.u) S.u[ab] += u;
      S.q[ab] += p * q;
    }
}

template <int U, int Q>
LAPLACE_HD void add_class_outer_at(const row_model_view& M, int i, int k, const int* dir, unsigned mask,
                                   const double* v, const double* f1, const double* f2, const double* f3,
                                   const double* f4, double p, const double* w, const double* dk,
                                   const outer_group_inputs& G, const outer_class_sums& S,
                                   const latent_entries& E) {
  using V4 = predictor_value<U, detail_rows::value_order<4>>;
  alignas(double) unsigned char vb[row_value_capacity * sizeof(V4)];
  V4* const val = reinterpret_cast<V4*>(vb);
  class_values<U, 4>(M, i, dir, mask, v, val);
  const V4* pin[Q];
  for (int j = 0; j < Q; ++j) pin[j] = &val[M.param_value[k * Q + j]];
  V4 o;
  chain_rule_d1<U, Q>(pin, f1, o);
  chain_rule_d2<U, Q>(pin, f1, f2, o);
  chain_rule_d3<U, Q>(pin, f1, f2, f3, o);
  if (G.nA > 0) chain_rule_d4<U, Q>(pin, f1, f2, f3, f4, o);
  int* const es = E.slot;
  int* const ea = E.direction;
  double* const ev = E.value;
  int ne = 0;
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s < 0) continue;
    const int a = dir[M.entry_predictor(e)];
    if (a < 0) continue;
    es[ne] = s, ea[ne] = a, ev[ne] = M.design_value(i, e), ++ne;
  }
  contract_outer_terms<U>(o.d2, o.d3, G.nA > 0 ? o.d4 : nullptr, ne, es, ea, ev, p, w, dk, G, S);
}

template <int Q>
LAPLACE_HD_NOINLINE void add_class_outer(const row_model_view& M, int i, int k, int U, const int* dir, unsigned mask,
                                         const double* v, const double* f1, const double* f2, const double* f3,
                                         const double* f4, double p, const double* w, const double* dk,
                                         const outer_group_inputs& G, const outer_class_sums& S,
                                         const latent_entries& E) {
  switch (U) {
    case 1: add_class_outer_at<1, Q>(M, i, k, dir, mask, v, f1, f2, f3, f4, p, w, dk, G, S, E); break;
    case 2: add_class_outer_at<2, Q>(M, i, k, dir, mask, v, f1, f2, f3, f4, p, w, dk, G, S, E); break;
    case 3: add_class_outer_at<3, Q>(M, i, k, dir, mask, v, f1, f2, f3, f4, p, w, dk, G, S, E); break;
    default: add_class_outer_at<4, Q>(M, i, k, dir, mask, v, f1, f2, f3, f4, p, w, dk, G, S, E); break;
  }
}

// The derivatives of log pi_k of orders 2 to 4 are the same for every class, and sum_k p_k delta_k = 0 makes the
// terms in w_k and d_ka vanish when summed over k; so the weights are contracted once per group with p = 1, w = 0
// and dk = 0, and their tr, e, t and h are added afterwards to those of every class.
template <int KC>
LAPLACE_HD_NOINLINE void add_weight_outer(const row_model_view& M, int i, int A0, const double* pi,
                                          const outer_group_inputs& G, const outer_class_sums& S,
                                          const latent_entries& E) {
  constexpr int W = KC - 1;
  double d2[distrib::sym_tensor_size(W, 2)], d3[distrib::sym_tensor_size(W, 3)], d4[distrib::sym_tensor_size(W, 4)];
  int idx[4] = {0, 0, 0, 0};
  int pos = 0;
  do { d2[pos++] = -onehot_cumulant(idx, 2, pi); } while (next_sorted(idx, 2, W));
  for (int t = 0; t < 4; ++t) idx[t] = 0;
  pos = 0;
  do { d3[pos++] = -onehot_cumulant(idx, 3, pi); } while (next_sorted(idx, 3, W));
  if (G.nA > 0) {
    for (int t = 0; t < 4; ++t) idx[t] = 0;
    pos = 0;
    do { d4[pos++] = -onehot_cumulant(idx, 4, pi); } while (next_sorted(idx, 4, W));
  }
  int* const es = E.slot;
  int* const ea = E.direction;
  double* const ev = E.value;
  int ne = 0;
  for (int e = 0; e < M.width; ++e) {
    const int s = M.design_slot(i, e);
    if (s < 0) continue;
    const int r = M.entry_predictor(e);
    const double val = M.design_value(i, e);
    for (int j = 0; j < W; ++j)
      if (M.param_value[A0 + j] == r) es[ne] = s, ea[ne] = j, ev[ne] = val, ++ne;
  }
  contract_outer_terms<W>(d2, d3, G.nA > 0 ? d4 : nullptr, ne, es, ea, ev, 1.0, nullptr, nullptr, G, S);
}

template <class D>
void outer_latent_rows(const row_model& m, const D& instance,
                       const Kokkos::View<const double*, row_model_view::mem>& x,
                       const outer_information_view& Hi, const outer_matrix_view& V, int nA,
                       const row_model_view::dview& acc) {
  using exec = row_model_view::exec;
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  using S = latent_sizes<D, row_quantity::observed_information>;
  const row_model_view M = m.view;
  const Kokkos::View<int*, mem> gb = m.latent.group_block;
  const Kokkos::View<int**, Kokkos::LayoutRight, mem> direction = m.latent.direction;
  const Kokkos::View<unsigned*, mem> node_mask = m.latent.node_mask;
  const int U = m.latent.n_directions;
  const outer_pass_layout out{M.n_coordinates(), nA, M.information_size};
  SV sv(acc);
  const auto body = LAPLACE_KERNEL_LAMBDA(const int g, double* ws) {
    const int b0 = gb(g), b1 = gb(g + 1);
    if (b0 == b1) return;
    auto a = sv.access();
    (void)instance, (void)out, (void)V, (void)direction, (void)node_mask, (void)U;
    constexpr int P = S::P, QC = S::QC, KC = S::KC, A0 = S::A0;
    using C = latent_component_t<D>;
    const int L = M.n_local();
    const int NL = L * (L + 1) / 2;
    const int first = M.block_begin(b0);
    const int nAA = nA * (nA + 1) / 2;

    double* p_ws = ws;
    double* const vl = p_ws; p_ws += L * nA;
    double* const dka = p_ws; p_ws += KC * nA;
    double* const eka = p_ws; p_ws += KC * nA * L;
    double* const tka = p_ws; p_ws += KC * nA;
    double* const hkab = p_ws; p_ws += KC * nAA;
    double* const ukab = p_ws; p_ws += KC * nAA;
    double* const qrow = p_ws; p_ws += nAA;
    double* const Tl = p_ws; p_ws += nA * NL;
    double* const ew = p_ws; p_ws += nA * L;
    double* const tw = p_ws; p_ws += nA;
    double* const hw = p_ws; p_ws += nAA;
    double* const work = p_ws; p_ws += 10 * nA;
    double* const xl = p_ws; p_ws += L;
    double* const Hl = p_ws; p_ws += L * L;
    double* const gk = p_ws; p_ws += KC * L;
    double* const del = p_ws; p_ws += KC * L;
    double* const wk = p_ws; p_ws += KC * L;
    double* const rtau = p_ws; p_ws += L;
    double* const ebar_a = p_ws; p_ws += L;
    double* const ebar_b = p_ws; p_ws += L;
    double* const Ca = p_ws; p_ws += L;
    double* const Cb = p_ws; p_ws += L;
    const latent_entries E = latent_entry_space(p_ws, KC, M.width);

    for (int s = 0; s < L; ++s) {
      xl[s] = x(M.global_index(s, b0));
      for (int c = 0; c < nA; ++c) vl[s * nA + c] = V(M.global_index(s, b0), c);
    }
    for (int r = 0; r < L; ++r)
      for (int s = 0; s <= r; ++s) {
        const int pos = M.information_position(b0, r, s);
        Hl[r * L + s] = Hl[s * L + r] = pos >= 0 ? Hi(pos) : 0.0;
      }
    double A[KC], pi[KC], p[KC];
    for (int k = 0; k < KC; ++k)
      for (int s = 0; s < L; ++s) gk[k * L + s] = 0.0;
    // sweep 1: A_k and g_k
    for (int b = b0; b < b1; ++b)
      for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
        const double* rec = &M.unit_record(i, 0);
        const double wi = M.has_weight ? M.weight(i) : 1.0;
        double v[row_value_capacity];
        detail_layer::forward_all_values<false>(M, i, xl, v);
        double th[P];
        for (int j = 0; j < P; ++j) th[j] = v[M.param_value[j]];
        const D d = distrib::distrib_at_unit(instance, th, rec + 1);
        const double y = rec[0];
        if (i == first) {
          d.log_weights(A);
          for (int k = 0; k < KC; ++k) pi[k] = Kokkos::exp(A[k]);
        }
        for (int k = 0; k < KC; ++k) {
          const C& ck = d.component[k];
          A[k] += wi * detail_rows::log_density(ck, y);
          const auto c1 = detail_rows::log_density_d1(ck, y);
          double f1[QC];
          for (int j = 0; j < QC; ++j) f1[j] = c1.v[j];
          add_class_gradient<QC>(M, i, k, U, &direction(k, 0), node_mask(k), v, f1, wi, gk + k * L);
          if (i == first) add_weight_gradient<KC>(M, i, A0, k, pi, 1.0, gk + k * L);
        }
      }
    int cmax;
    math::log_sum_exp_value(KC, A, cmax, p);
    // the class terms that need g_k only
    double sk[KC];
    for (int s = 0; s < L; ++s) {
      double gbar = 0.0;
      for (int k = 0; k < KC; ++k) gbar += p[k] * gk[k * L + s];
      for (int k = 0; k < KC; ++k) del[k * L + s] = gk[k * L + s] - gbar;
    }
    for (int k = 0; k < KC; ++k) {
      double t = 0.0;
      for (int r = 0; r < L; ++r) {
        double u = 0.0;
        for (int s = 0; s < L; ++s) u += Hl[r * L + s] * del[k * L + s];
        wk[k * L + r] = u;
        t += del[k * L + r] * u;
      }
      sk[k] = t;
      for (int c = 0; c < nA; ++c) {
        double v = 0.0;
        for (int s = 0; s < L; ++s) v += del[k * L + s] * vl[s * nA + c];
        dka[k * nA + c] = v;
      }
    }
    // sweep 2: the sums over the units
    double trk[KC];
    for (int s = 0; s < L; ++s) rtau[s] = 0.0;
    for (int k = 0; k < KC; ++k) {
      trk[k] = 0.0;
      for (int c = 0; c < nA; ++c) {
        tka[k * nA + c] = 0.0;
        for (int s = 0; s < L; ++s) eka[(k * nA + c) * L + s] = 0.0;
      }
      for (int ab = 0; ab < nAA; ++ab) hkab[k * nAA + ab] = ukab[k * nAA + ab] = 0.0;
    }
    for (int ab = 0; ab < nAA; ++ab) qrow[ab] = 0.0;
    for (int c = 0; c < nA; ++c)
      for (int r = 0; r < L; ++r)
        for (int s = 0; s <= r; ++s) Tl[c * NL + detail_rows::lower_index(r, s)] = 0.0;

    const outer_group_inputs G_in{Hl, vl, L, nA, work};
    for (int b = b0; b < b1; ++b)
      for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
        const double* rec = &M.unit_record(i, 0);
        const double wi = M.has_weight ? M.weight(i) : 1.0;
        double v[row_value_capacity];
        detail_layer::forward_all_values<false>(M, i, xl, v);
        double th[P];
        for (int j = 0; j < P; ++j) th[j] = v[M.param_value[j]];
        const D d = distrib::distrib_at_unit(instance, th, rec + 1);
        const double y = rec[0];
        for (int k = 0; k < KC; ++k) {
          const C& ck = d.component[k];
          const auto c1 = detail_rows::log_density_d1(ck, y);
          const auto c2 = detail_rows::log_density_d2(ck, y);
          const auto c3 = detail_rows::log_density_d3(ck, y);
          double f1[QC], f2[distrib::sym_tensor_size(QC, 2)], f3[distrib::sym_tensor_size(QC, 3)],
              f4[distrib::sym_tensor_size(QC, 4)];
          for (int j = 0; j < QC; ++j) f1[j] = wi * c1.v[j];
          for (int j = 0; j < distrib::sym_tensor_size(QC, 2); ++j) f2[j] = wi * c2.v[j];
          for (int j = 0; j < distrib::sym_tensor_size(QC, 3); ++j) f3[j] = wi * c3.v[j];
          if (nA > 0) {
            const auto c4 = detail_rows::log_density_d4(ck, y);
            for (int j = 0; j < distrib::sym_tensor_size(QC, 4); ++j) f4[j] = wi * c4.v[j];
          }
          const outer_class_sums S_k{rtau, &trk[k], eka + k * nA * L, tka + k * nA, hkab + k * nAA, ukab + k * nAA,
                                     qrow, Tl};
          add_class_outer<QC>(M, i, k, U, &direction(k, 0), node_mask(k), v, f1, f2, f3, nA > 0 ? f4 : nullptr, p[k],
                              wk + k * L, dka + k * nA, G_in, S_k, E);
        }
        if (i == first) {
          double trw = 0.0;
          for (int c = 0; c < nA; ++c) {
            tw[c] = 0.0;
            for (int s = 0; s < L; ++s) ew[c * L + s] = 0.0;
          }
          for (int ab = 0; ab < nAA; ++ab) hw[ab] = 0.0;
          const outer_class_sums S_w{rtau, &trw, ew, tw, hw, nullptr, qrow, Tl};
          add_weight_outer<KC>(M, i, A0, pi, G_in, S_w, E);
          for (int k = 0; k < KC; ++k) {
            trk[k] += trw;
            for (int c = 0; c < nA; ++c) {
              tka[k * nA + c] += tw[c];
              for (int s = 0; s < L; ++s) eka[(k * nA + c) * L + s] += ew[c * L + s];
            }
            for (int ab = 0; ab < nAA; ++ab) hkab[k * nAA + ab] += hw[ab];
          }
        }
      }
    // the dense terms, and the outputs of f = -F
    for (int s = 0; s < L; ++s) {
      double t = rtau[s];
      for (int k = 0; k < KC; ++k) t += p[k] * (trk[k] + sk[k]) * del[k * L + s];
      a(out.tau() + M.global_index(s, b0)) += -t;
    }
    if (nA == 0) return;
    for (int c = 0; c < nA; ++c)
      for (int r = 0; r < L; ++r)
        for (int s = 0; s <= r; ++s) {
          double t = 0.0;
          for (int k = 0; k < KC; ++k)
            t += p[k] * (eka[(k * nA + c) * L + r] * del[k * L + s] + del[k * L + r] * eka[(k * nA + c) * L + s] +
                         dka[k * nA + c] * del[k * L + r] * del[k * L + s]);
          const int pos = M.information_position(b0, r, s);
          if (pos >= 0) a(out.third_direction(c) + pos) += -(t + Tl[c * NL + detail_rows::lower_index(r, s)]);
        }
    double trbar = 0.0, sbar = 0.0;
    for (int k = 0; k < KC; ++k) trbar += p[k] * trk[k], sbar += p[k] * sk[k];
    for (int c = 0; c < nA; ++c)
      for (int c2 = c; c2 < nA; ++c2) {
        const int ab = packed_pair(c, c2, nA);
        double hbar = 0.0, Cab = 0.0;
        for (int s = 0; s < L; ++s) ebar_a[s] = ebar_b[s] = Ca[s] = Cb[s] = 0.0;
        for (int k = 0; k < KC; ++k) {
          hbar += p[k] * hkab[k * nAA + ab];
          Cab += p[k] * dka[k * nA + c] * dka[k * nA + c2];
          for (int s = 0; s < L; ++s) {
            ebar_a[s] += p[k] * eka[(k * nA + c) * L + s], ebar_b[s] += p[k] * eka[(k * nA + c2) * L + s];
            Ca[s] += p[k] * del[k * L + s] * dka[k * nA + c], Cb[s] += p[k] * del[k * L + s] * dka[k * nA + c2];
          }
        }
        double q = qrow[ab];
        for (int k = 0; k < KC; ++k) {
          double ehe = 0.0, eaw = 0.0, ebw = 0.0;
          for (int r = 0; r < L; ++r) {
            const double ea = eka[(k * nA + c) * L + r] - ebar_a[r];
            eaw += ea * wk[k * L + r];
            ebw += (eka[(k * nA + c2) * L + r] - ebar_b[r]) * wk[k * L + r];
            for (int s = 0; s < L; ++s) ehe += ea * Hl[r * L + s] * (eka[(k * nA + c2) * L + s] - ebar_b[s]);
          }
          const double da = dka[k * nA + c], db = dka[k * nA + c2];
          q += p[k] * (tka[k * nA + c] * db + tka[k * nA + c2] * da + 2.0 * ukab[k * nAA + ab] +
                       (trk[k] - trbar) * (hkab[k * nAA + ab] - hbar + da * db) + 2.0 * ehe + 2.0 * db * eaw +
                       2.0 * da * ebw + (hkab[k * nAA + ab] - hbar) * sk[k] + sk[k] * da * db);
        }
        double cc = 0.0;
        for (int r = 0; r < L; ++r)
          for (int s = 0; s < L; ++s) cc += Ca[r] * Hl[r * L + s] * Cb[s];
        q += -sbar * Cab - 2.0 * cc;
        a(out.fourth_pair(ab)) += -q;
      }
  };
  constexpr int StackDoubles = static_cast<int>(
      latent_outer_doubles(S::KC, latent_direction_capacity, row_stack_local_capacity, latent_entry_capacity));
  const std::size_t doubles =
      std::max<std::size_t>(1, latent_outer_doubles(S::KC, nA, M.n_local(), M.width));
  m.view.outer_route_taken = detail_recursion::recursion_outer_launch<StackDoubles>(
      "laplace::engine::outer_latent", M, m.latent.n_groups, doubles,
      nA <= latent_direction_capacity && M.n_local() <= row_stack_local_capacity && M.width <= latent_entry_capacity,
      m.n_coordinates(), body);
  Kokkos::Experimental::contribute(acc, sv);
}

// The outer pass of a latent-class model of distrib D: order 3 (tau) with nA = 0, order 4 with nA directions
template <class D>
void outer_latent(const row_model& m, const D& instance, const Kokkos::View<const double*, row_model_view::mem>& x,
                  const outer_information_view& Hi, const outer_matrix_view& V, int nA,
                  const row_model_view::dview& acc) {
  if constexpr (!latent_mixture_distrib<D>) {
    (void)m, (void)instance, (void)x, (void)Hi, (void)V, (void)nA, (void)acc;
    throw std::invalid_argument("assemble_outer_row_model: a latent class per group needs a finite_mixture_distrib");
  } else {
    if (D::n_components != m.latent.n_classes)
      throw std::invalid_argument("assemble_outer_row_model: the mixture's components are not the model's latent_classes");
    outer_latent_rows<D>(m, instance, x, Hi, V, nA, acc);
  }
}

}  // namespace laplace::engine::detail_latent
