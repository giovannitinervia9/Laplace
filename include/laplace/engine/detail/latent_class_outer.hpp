#pragma once

// The outer passes of orders 3 and 4 of a latent class per group (row_reduction_kind::log_sum_exp; inner passes in
// detail/latent_class_passes.hpp, outputs as in outer_rows.hpp). Group g contributes f_g = -F_g, F_g = LSE_k A_k.
// The derivatives of F_g are the joint cumulants, under the posterior p over the classes, of the derivatives of the
// A_k, summed over the partitions of the indices (piece 8a's formula). With g_k, H_k, T_k, Q_k the derivatives of A_k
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
// are sums over the group's units, taken from each class's derivatives in the linear predictors (the chain rule of
// the class's tensors: component k's log-density times w_i, and at the group's first unit the derivatives of
// log pi_k in the weights). One thread per group, two sweeps: g_k (sweep 1), then everything else.

#include <laplace/engine/detail/latent_class_passes.hpp>
#include <laplace/engine/outer_rows.hpp>

namespace laplace::engine::detail_latent {

/// Largest number of outer directions of a latent-class outer pass.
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

// The tensor of order m (1 to 4) in the P parameters of class k's term at a unit: w times component k's
// log-density derivative c (packed over its Q parameters), and at the group's first unit the derivatives of log pi_k
// in the weights. f holds sym_tensor_size(P, m) numbers.
template <int P, int Q, int KC, class T>
LAPLACE_HD void class_tensor(int m, int k, const T& c, double w, bool first, const double* pi, double* f) {
  const int size = distrib::sym_tensor_size(P, m);
  for (int j = 0; j < size; ++j) f[j] = 0.0;
  int idx[4] = {0, 0, 0, 0}, big[4];
  int pos = 0;
  do {
    for (int t = 0; t < m; ++t) big[t] = k * Q + idx[t];
    f[detail_runtime::rt_packed_position(big, m, P)] = w * c[pos++];
  } while (next_sorted(idx, m, Q));
  if (!first) return;
  for (int t = 0; t < 4; ++t) idx[t] = 0;
  do {
    for (int t = 0; t < m; ++t) big[t] = KC * Q + idx[t];
    double v;
    if (m == 1) v = (idx[0] == k ? 1.0 : 0.0) - pi[idx[0]];
    else v = -onehot_cumulant(idx, m, pi);
    f[detail_runtime::rt_packed_position(big, m, P)] += v;
  } while (next_sorted(idx, m, KC - 1));
}

template <class D, int E>
void outer_latent_at(const row_model& m, const D& instance, const Kokkos::View<const double*, row_model_view::mem>& x,
                     const outer_information_view& Hi, const outer_matrix_view& V, int nA,
                     const row_model_view::dview& acc) {
  using exec = row_model_view::exec;
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  using S = latent_sizes<D, row_quantity::observed_information>;
  constexpr int AC = latent_direction_capacity, NAC = AC * (AC + 1) / 2;
  const row_model_view M = m.view;
  const Kokkos::View<int*, mem> gb = m.latent.group_block;
  const outer_pass_layout out{M.n_coordinates(), nA, M.information_size};
  SV sv(acc);
  Kokkos::parallel_for(
      "laplace::engine::outer_latent", Kokkos::RangePolicy<exec>(0, m.latent.n_groups), KOKKOS_LAMBDA(const int g) {
        const int b0 = gb(g), b1 = gb(g + 1);
        if (b0 == b1) return;
        auto a = sv.access();
        (void)instance, (void)out, (void)V;
        constexpr int P = S::P, QC = S::QC, KC = S::KC, LC = S::LC;
        using C = latent_component_t<D>;
        const int L = M.n_local();
        const int first = M.block_begin(b0);
        const int nAA = nA * (nA + 1) / 2;
        double xl[LC], Hl[LC][LC], vl[LC][AC];
        for (int s = 0; s < L; ++s) {
          xl[s] = x(M.global_index(s, b0));
          for (int c = 0; c < nA; ++c) vl[s][c] = V(M.global_index(s, b0), c);
        }
        for (int r = 0; r < L; ++r)
          for (int s = 0; s <= r; ++s) {
            const int pos = M.information_position(b0, r, s);
            Hl[r][s] = Hl[s][r] = pos >= 0 ? Hi(pos) : 0.0;
          }
        double A[KC], pi[KC], p[KC], gk[KC][LC];
        for (int k = 0; k < KC; ++k)
          for (int s = 0; s < L; ++s) gk[k][s] = 0.0;
        // sweep 1: A_k and g_k
        for (int b = b0; b < b1; ++b)
          for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
            const double* rec = &M.unit_record(i, 0);
            const double wi = M.has_weight ? M.weight(i) : 1.0;
            using V1 = predictor_value<E, detail_rows::value_order<1>>;
            alignas(double) unsigned char vb[(E + row_node_capacity) * sizeof(V1)];
            double th[P + 1];
            detail_layer::forward_at<E, P, 1, false>(M, i, xl, vb, th);
            const V1* const val = reinterpret_cast<const V1*>(vb);
            const V1* pin[P];
            for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
            const D d = distrib::distrib_at_unit(instance, th, rec + 1);
            const double y = rec[0];
            if (i == first) {
              d.log_weights(A);
              for (int k = 0; k < KC; ++k) pi[k] = Kokkos::exp(A[k]);
            }
            for (int k = 0; k < KC; ++k) {
              const C& ck = d.component[k];
              A[k] += wi * detail_rows::log_density(ck, y);
              double f1[P];
              class_tensor<P, QC, KC>(1, k, detail_rows::log_density_d1(ck, y), wi, i == first, pi, f1);
              V1 o;
              chain_rule_d1<E, P>(pin, f1, o);
              for (int e = 0; e < M.width; ++e) {
                const int s = M.design_slot(i, e);
                if (s >= 0) gk[k][s] += M.design_value(i, e) * o.d1[M.entry_predictor(e)];
              }
            }
          }
        int cmax;
        math::log_sum_exp_value(KC, A, cmax, p);
        // the class terms that need g_k only
        double del[KC][LC], wk[KC][LC], sk[KC], dka[KC][AC];
        for (int s = 0; s < L; ++s) {
          double gbar = 0.0;
          for (int k = 0; k < KC; ++k) gbar += p[k] * gk[k][s];
          for (int k = 0; k < KC; ++k) del[k][s] = gk[k][s] - gbar;
        }
        for (int k = 0; k < KC; ++k) {
          double t = 0.0;
          for (int r = 0; r < L; ++r) {
            double u = 0.0;
            for (int s = 0; s < L; ++s) u += Hl[r][s] * del[k][s];
            wk[k][r] = u;
            t += del[k][r] * u;
          }
          sk[k] = t;
          for (int c = 0; c < nA; ++c) {
            double v = 0.0;
            for (int s = 0; s < L; ++s) v += del[k][s] * vl[s][c];
            dka[k][c] = v;
          }
        }
        // sweep 2: the sums over the units
        double rtau[LC], trk[KC], eka[KC][AC][LC], tka[KC][AC], hkab[KC][NAC], ukab[KC][NAC], qrow[NAC];
        for (int s = 0; s < L; ++s) rtau[s] = 0.0;
        for (int k = 0; k < KC; ++k) {
          trk[k] = 0.0;
          for (int c = 0; c < nA; ++c) {
            tka[k][c] = 0.0;
            for (int s = 0; s < L; ++s) eka[k][c][s] = 0.0;
          }
          for (int ab = 0; ab < nAA; ++ab) hkab[k][ab] = ukab[k][ab] = 0.0;
        }
        for (int ab = 0; ab < nAA; ++ab) qrow[ab] = 0.0;
        for (int b = b0; b < b1; ++b)
          for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
            const double* rec = &M.unit_record(i, 0);
            const double wi = M.has_weight ? M.weight(i) : 1.0;
            using V4 = predictor_value<E, detail_rows::value_order<4>>;
            alignas(double) unsigned char vb[(E + row_node_capacity) * sizeof(V4)];
            double th[P + 1];
            detail_layer::forward_at<E, P, 4, false>(M, i, xl, vb, th);
            const V4* const val = reinterpret_cast<const V4*>(vb);
            const V4* pin[P];
            for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
            const D d = distrib::distrib_at_unit(instance, th, rec + 1);
            const double y = rec[0];
            // the unit's design entries, M_pq = X Hi X' and xi_a = X v_a
            int es[latent_entry_capacity], ep[latent_entry_capacity];
            double ev[latent_entry_capacity];
            int ne = 0;
            for (int e = 0; e < M.width; ++e) {
              const int s = M.design_slot(i, e);
              if (s < 0) continue;
              es[ne] = s, ep[ne] = M.entry_predictor(e), ev[ne] = M.design_value(i, e), ++ne;
            }
            double Mpq[E][E], xi[AC][E];
            for (int u = 0; u < E; ++u) {
              for (int t = 0; t < E; ++t) Mpq[u][t] = 0.0;
              for (int c = 0; c < nA; ++c) xi[c][u] = 0.0;
            }
            for (int e1 = 0; e1 < ne; ++e1) {
              for (int c = 0; c < nA; ++c) xi[c][ep[e1]] += ev[e1] * vl[es[e1]][c];
              for (int e2 = 0; e2 < ne; ++e2) Mpq[ep[e1]][ep[e2]] += ev[e1] * ev[e2] * Hl[es[e1]][es[e2]];
            }
            double Ra[AC][E][E];  // the row part of T[v_a] in the predictors: sum_k p_k (L3k[xi_a] + d_ka L2k)
            for (int c = 0; c < nA; ++c)
              for (int u = 0; u < E; ++u)
                for (int t = 0; t < E; ++t) Ra[c][u][t] = 0.0;
            for (int k = 0; k < KC; ++k) {
              const C& ck = d.component[k];
              const bool fu = i == first;
              double f1[P], f2[distrib::sym_tensor_size(P, 2)], f3[distrib::sym_tensor_size(P, 3)],
                  f4[distrib::sym_tensor_size(P, 4)];
              class_tensor<P, QC, KC>(1, k, detail_rows::log_density_d1(ck, y), wi, fu, pi, f1);
              class_tensor<P, QC, KC>(2, k, detail_rows::log_density_d2(ck, y), wi, fu, pi, f2);
              class_tensor<P, QC, KC>(3, k, detail_rows::log_density_d3(ck, y), wi, fu, pi, f3);
              if (nA > 0) class_tensor<P, QC, KC>(4, k, detail_rows::log_density_d4(ck, y), wi, fu, pi, f4);
              V4 o;
              chain_rule_d1<E, P>(pin, f1, o);
              chain_rule_d2<E, P>(pin, f1, f2, o);
              chain_rule_d3<E, P>(pin, f1, f2, f3, o);
              if (nA > 0) chain_rule_d4<E, P>(pin, f1, f2, f3, f4, o);
              auto L2 = [&](int u, int t) { const int z[2] = {u, t}; return o.d2[detail_runtime::rt_any_position(z, 2, E)]; };
              auto L3 = [&](int u, int t, int r) {
                const int z[3] = {u, t, r};
                return o.d3[detail_runtime::rt_any_position(z, 3, E)];
              };
              auto L4 = [&](int u, int t, int r, int q) {
                const int z[4] = {u, t, r, q};
                return o.d4[detail_runtime::rt_any_position(z, 4, E)];
              };
              double zeta[E];  // X w_k
              for (int u = 0; u < E; ++u) zeta[u] = 0.0;
              for (int e = 0; e < ne; ++e) zeta[ep[e]] += ev[e] * wk[k][es[e]];
              // tau_k + 2 H_k w_k, and tr_k
              for (int t = 0; t < E; ++t) {
                double z = 0.0;
                for (int u = 0; u < E; ++u) {
                  z += 2.0 * L2(t, u) * zeta[u];
                  for (int r = 0; r < E; ++r) z += L3(u, r, t) * Mpq[u][r];
                  trk[k] += L2(t, u) * Mpq[t][u];
                }
                for (int e = 0; e < ne; ++e)
                  if (ep[e] == t) rtau[es[e]] += p[k] * ev[e] * z;
              }
              for (int c = 0; c < nA; ++c) {
                // e_ka = H_k v_a, t_ka, and the row part of T[v_a]
                for (int t = 0; t < E; ++t) {
                  double z = 0.0;
                  for (int u = 0; u < E; ++u) {
                    z += L2(t, u) * xi[c][u];
                    double r3 = 0.0;
                    for (int r = 0; r < E; ++r) {
                      r3 += L3(t, u, r) * xi[c][r];
                      tka[k][c] += L3(t, u, r) * Mpq[t][u] * xi[c][r];
                    }
                    Ra[c][t][u] += p[k] * (r3 + dka[k][c] * L2(t, u));
                  }
                  for (int e = 0; e < ne; ++e)
                    if (ep[e] == t) eka[k][c][es[e]] += ev[e] * z;
                }
                for (int c2 = c; c2 < nA; ++c2) {
                  const int ab = packed_pair(c, c2, nA);
                  double h = 0.0, uu = 0.0, qq = 0.0;
                  for (int t = 0; t < E; ++t)
                    for (int u = 0; u < E; ++u) {
                      h += xi[c][t] * L2(t, u) * xi[c2][u];
                      for (int r = 0; r < E; ++r) {
                        uu += L3(t, u, r) * xi[c][t] * xi[c2][u] * zeta[r];
                        for (int q = 0; q < E; ++q) qq += L4(t, u, r, q) * Mpq[t][u] * xi[c][r] * xi[c2][q];
                      }
                    }
                  hkab[k][ab] += h, ukab[k][ab] += uu, qrow[ab] += p[k] * qq;
                }
              }
            }
            // the row part of T[v_a] spread over the unit's slot pairs (negated: f = -F)
            for (int c = 0; c < nA; ++c)
              for (int e1 = 0; e1 < ne; ++e1)
                for (int e2 = 0; e2 <= e1; ++e2) {
                  double v = ev[e1] * ev[e2] * Ra[c][ep[e1]][ep[e2]];
                  if (e1 != e2 && es[e1] == es[e2]) v *= 2.0;
                  const int r = es[e1] > es[e2] ? es[e1] : es[e2], s = es[e1] > es[e2] ? es[e2] : es[e1];
                  const int pos = M.information_position(b0, r, s);
                  if (pos >= 0) a(out.third_direction(c) + pos) += -v;
                }
          }
        // the dense terms, and the outputs of f = -F
        for (int s = 0; s < L; ++s) {
          double t = rtau[s];
          for (int k = 0; k < KC; ++k) t += p[k] * (trk[k] + sk[k]) * del[k][s];
          a(out.tau() + M.global_index(s, b0)) += -t;
        }
        if (nA == 0) return;
        for (int c = 0; c < nA; ++c)
          for (int r = 0; r < L; ++r)
            for (int s = 0; s <= r; ++s) {
              double t = 0.0;
              for (int k = 0; k < KC; ++k)
                t += p[k] * (eka[k][c][r] * del[k][s] + del[k][r] * eka[k][c][s] + dka[k][c] * del[k][r] * del[k][s]);
              const int pos = M.information_position(b0, r, s);
              if (pos >= 0) a(out.third_direction(c) + pos) += -t;
            }
        double trbar = 0.0, sbar = 0.0;
        for (int k = 0; k < KC; ++k) trbar += p[k] * trk[k], sbar += p[k] * sk[k];
        for (int c = 0; c < nA; ++c)
          for (int c2 = c; c2 < nA; ++c2) {
            const int ab = packed_pair(c, c2, nA);
            double hbar = 0.0, Cab = 0.0;
            double ebar_a[LC], ebar_b[LC], Ca[LC], Cb[LC];
            for (int s = 0; s < L; ++s) ebar_a[s] = ebar_b[s] = Ca[s] = Cb[s] = 0.0;
            for (int k = 0; k < KC; ++k) {
              hbar += p[k] * hkab[k][ab];
              Cab += p[k] * dka[k][c] * dka[k][c2];
              for (int s = 0; s < L; ++s) {
                ebar_a[s] += p[k] * eka[k][c][s], ebar_b[s] += p[k] * eka[k][c2][s];
                Ca[s] += p[k] * del[k][s] * dka[k][c], Cb[s] += p[k] * del[k][s] * dka[k][c2];
              }
            }
            double q = qrow[ab];
            for (int k = 0; k < KC; ++k) {
              double ehe = 0.0, eaw = 0.0, ebw = 0.0;
              for (int r = 0; r < L; ++r) {
                const double ea = eka[k][c][r] - ebar_a[r];
                eaw += ea * wk[k][r];
                ebw += (eka[k][c2][r] - ebar_b[r]) * wk[k][r];
                for (int s = 0; s < L; ++s) ehe += ea * Hl[r][s] * (eka[k][c2][s] - ebar_b[s]);
              }
              const double da = dka[k][c], db = dka[k][c2];
              q += p[k] * (tka[k][c] * db + tka[k][c2] * da + 2.0 * ukab[k][ab] +
                           (trk[k] - trbar) * (hkab[k][ab] - hbar + da * db) + 2.0 * ehe + 2.0 * db * eaw +
                           2.0 * da * ebw + (hkab[k][ab] - hbar) * sk[k] + sk[k] * da * db);
            }
            double cc = 0.0;
            for (int r = 0; r < L; ++r)
              for (int s = 0; s < L; ++s) cc += Ca[r] * Hl[r][s] * Cb[s];
            q += -sbar * Cab - 2.0 * cc;
            a(out.fourth_pair(ab)) += -q;
          }
      });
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
    if (nA > latent_direction_capacity)
      throw std::invalid_argument("assemble_outer_row_model: a latent class per group takes at most " +
                                  std::to_string(latent_direction_capacity) + " outer directions in this version");
    switch (detail_layer::layer_directions(m.view)) {
      case 1: outer_latent_at<D, 1>(m, instance, x, Hi, V, nA, acc); break;
      case 2: outer_latent_at<D, 2>(m, instance, x, Hi, V, nA, acc); break;
      case 3: outer_latent_at<D, 3>(m, instance, x, Hi, V, nA, acc); break;
      default: outer_latent_at<D, 4>(m, instance, x, Hi, V, nA, acc); break;
    }
  }
}

}  // namespace laplace::engine::detail_latent
