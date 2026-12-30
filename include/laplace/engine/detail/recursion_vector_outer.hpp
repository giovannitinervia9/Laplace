#pragma once

// Order-3 and order-4 outer passes of a gas_pq, gas_joint or regime recursive model (vector state, selected by the
// Joint template flag, which regime and a gas_pq with coefficients read from values share with gas_joint; the terms of
// regime are in recursion_regime_outer.hpp, those of the coefficients in recursion_value_outer.hpp) on the
// nested and crossed routes (row_reduction_kind::recursion, recursion_step_kind::gas_pq, gas_joint or regime). For F(x) = -sum_t l_t(q_t(x)), a symmetric matrix
// W = Hi on the information layout, and directions v_0, ..., v_{A-1} (columns of V, A = 0 at order 3), computes
// tau_c = sum_{r,s} Hi_rs T_rsc = d/dx_c tr(W H(x)) and, when A > 0, T[v_a]_rs = dH[v_a]_rs on the information
// layout and q_ab = tr(W d2H[v_a, v_b]) for pairs a <= b in lexicographic order, after the vector recursion's
// forward-backward passes (vector_path_pass, vector_step_gradient_pass, vector_forward_backward_pass):
//   V0 (crossed route only, one thread per series): state rows Z_{t,j} over the series' slot set into map.base.zr.
//   V1 (one thread per unit): leaf derivatives Phi2_k, order-3 and order-4 leaf contractions, Bh_t = K_t W K_t',
//      alpha_t, Ms_t, beta_t, gamma_t, and when A > 0 the per-direction and per-pair contractions k^a, dP^a, Dp^a,
//      phib^a, P3kk^ab, c4^ab, e^ab written to the vector outer store.
//   V2-V3 fused (one thread per series): forward sweeps for mu (and zeta^a, zeta^ab, sig_ab when A > 0) and
//      backward sweeps for Gam (scattering K_t' at_t into tau) and dlam^a, dlam^ab when A > 0.
//   V4 (one thread per unit, when A > 0): scatters T[v_a] and q_ab into the pass accumulator.
//
// Each pass runs on the stack route (per-thread workspace arrays on the thread's stack at the stack capacities) when
// the slot counts and direction count fit row_stack_local_capacity and row_outer_stack_direction_capacity and, on
// CUDA, the kernel's frame fits row_model_spec::device_stack_memory_share of the device; otherwise it runs on the
// scratch route (a slot of M.scratch_buffer sized at the model's actual widths). Devices are supported on both routes.

#include <laplace/core/config.hpp>
#include <laplace/engine/detail/recursion_outer.hpp>
#include <laplace/engine/detail/recursion_regime_outer.hpp>
#include <laplace/engine/detail/recursion_value_outer.hpp>
#include <laplace/engine/detail/recursion_vector_passes.hpp>

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace laplace::engine::detail_recursion {

template <int E, bool Joint>
struct vector_outer_caps {
  using type = std::conditional_t<Joint, joint_caps<E>, vector_caps<E>>;
};

// X3[x, y] (NQ numbers into out)
template <int E>
LAPLACE_HD void vector_leaf_d3_pair(int NQ, int G, double cl, const double* l3, double cu, const double* u3,
                                    const double* u2, const double* v, const double* x, const double* y, double* out) {
  double vx = 0.0, vy = 0.0;
  for (int a = 0; a < NQ; ++a) {
    vx += v[a] * x[a];
    vy += v[a] * y[a];
  }
  double u2xy = 0.0;
  for (int p = 0; p <= E; ++p) {
    const int cp = leaf_predictor(p, E, G);
    for (int q = 0; q <= E; ++q) {
      const int cq = leaf_predictor(q, E, G);
      u2xy += u2[sorted_pair(cp, cq, E)] * x[p] * y[q];
    }
  }
  for (int r = 0; r <= E; ++r) {
    const int cr = leaf_predictor(r, E, G);
    double s = 0.0;
    double u2y = 0.0, u2x = 0.0;
    for (int p = 0; p <= E; ++p) {
      const int cp = leaf_predictor(p, E, G);
      const double u2rp = u2[sorted_pair(cr, cp, E)];
      u2x += u2rp * x[p];
      u2y += u2rp * y[p];
      for (int q = 0; q <= E; ++q) {
        const int cq = leaf_predictor(q, E, G);
        const int idx = detail_outer::sorted_triple<E>(cp, cq, cr);
        s += (cl * l3[idx] + cu * u3[idx]) * x[p] * y[q];
      }
    }
    out[r] = s + vx * u2y + vy * u2x;
  }
  for (int r = E + 1; r < NQ; ++r) out[r] = v[r] * u2xy;
}

// X3[x] (packed NQP, packed_pair(a, b, NQ), a <= b)
template <int E>
LAPLACE_HD void vector_leaf_d3_matrix(int NQ, int G, double cl, const double* l3, double cu, const double* u3,
                                      const double* u2, const double* v, const double* x, double* out) {
  double vx = 0.0;
  for (int a = 0; a < NQ; ++a) vx += v[a] * x[a];
  double u2x[E + 1];
  for (int a = 0; a <= E; ++a) {
    const int ca = leaf_predictor(a, E, G);
    double s = 0.0;
    for (int r = 0; r <= E; ++r) s += u2[sorted_pair(ca, leaf_predictor(r, E, G), E)] * x[r];
    u2x[a] = s;
  }
  for (int a = 0; a <= E; ++a) {
    const int ca = leaf_predictor(a, E, G);
    for (int b = a; b <= E; ++b) {
      const int cb = leaf_predictor(b, E, G);
      double s = 0.0;
      for (int r = 0; r <= E; ++r) {
        const int cr = leaf_predictor(r, E, G);
        const int idx = detail_outer::sorted_triple<E>(ca, cb, cr);
        s += (cl * l3[idx] + cu * u3[idx]) * x[r];
      }
      out[packed_pair(a, b, NQ)] = s + vx * u2[sorted_pair(ca, cb, E)];
    }
    for (int b = E + 1; b < NQ; ++b) out[packed_pair(a, b, NQ)] = v[b] * u2x[a];
  }
  for (int a = E + 1; a < NQ; ++a)
    for (int b = a; b < NQ; ++b) out[packed_pair(a, b, NQ)] = 0.0;
}

// X3 : B (NQ numbers into out): out[r] = sum_{a, b} X3(a, b, r) B[a][b]
template <int E>
LAPLACE_HD void vector_leaf_d3_trace(int NQ, int G, double cl, const double* l3, double cu, const double* u3,
                                     const double* u2, const double* v, const double* B, double* out) {
  double Bv[E + 1];
  for (int q = 0; q <= E; ++q) {
    double s = 0.0;
    for (int s_idx = 0; s_idx < NQ; ++s_idx) s += B[q * NQ + s_idx] * v[s_idx];
    Bv[q] = s;
  }
  double u2B = 0.0;
  for (int p = 0; p <= E; ++p) {
    const int cp = leaf_predictor(p, E, G);
    for (int q = 0; q <= E; ++q) {
      const int cq = leaf_predictor(q, E, G);
      u2B += u2[sorted_pair(cp, cq, E)] * B[p * NQ + q];
    }
  }
  for (int r = 0; r <= E; ++r) {
    const int cr = leaf_predictor(r, E, G);
    double s = 0.0;
    double u2Bv = 0.0;
    for (int q = 0; q <= E; ++q) {
      const int cq = leaf_predictor(q, E, G);
      u2Bv += u2[sorted_pair(cr, cq, E)] * Bv[q];
      for (int p = 0; p <= E; ++p) {
        const int cp = leaf_predictor(p, E, G);
        const int idx = detail_outer::sorted_triple<E>(cp, cq, cr);
        s += (cl * l3[idx] + cu * u3[idx]) * B[p * NQ + q];
      }
    }
    out[r] = s + 2.0 * u2Bv;
  }
  for (int r = E + 1; r < NQ; ++r) out[r] = v[r] * u2B;
}

// X4[x, y] : B = sum_{a, b, c, d} X4(a, b, c, d) B[a][b] x_c y_d
template <int E>
LAPLACE_HD double vector_leaf_d4_trace(int NQ, int G, double cl, const double* l4, double cu, const double* u4,
                                       const double* u3, const double* v, const double* x, const double* y,
                                       const double* B) {
  double vx = 0.0, vy = 0.0;
  for (int a = 0; a < NQ; ++a) {
    vx += v[a] * x[a];
    vy += v[a] * y[a];
  }
  double Bv[E + 1];
  for (int q = 0; q <= E; ++q) {
    double s = 0.0;
    for (int s_idx = 0; s_idx < NQ; ++s_idx) s += B[q * NQ + s_idx] * v[s_idx];
    Bv[q] = s;
  }
  double t_a4 = 0.0;
  double t_bv = 0.0;
  double t_vx = 0.0;
  double t_vy = 0.0;
  for (int p = 0; p <= E; ++p) {
    const int cp = leaf_predictor(p, E, G);
    for (int q = 0; q <= E; ++q) {
      const int cq = leaf_predictor(q, E, G);
      const double bpq = B[p * NQ + q];
      for (int r = 0; r <= E; ++r) {
        const int cr = leaf_predictor(r, E, G);
        const double u3pqr = u3[detail_outer::sorted_triple<E>(cp, cq, cr)];
        t_vx += u3pqr * bpq * y[r];
        t_vy += u3pqr * bpq * x[r];
        for (int s_idx = 0; s_idx <= E; ++s_idx) {
          const int cs = leaf_predictor(s_idx, E, G);
          const int idx4 = sorted_quad<E>(cp, cq, cr, cs);
          t_a4 += (cl * l4[idx4] + cu * u4[idx4]) * bpq * x[r] * y[s_idx];
        }
      }
    }
  }
  for (int q = 0; q <= E; ++q) {
    const int cq = leaf_predictor(q, E, G);
    double s = 0.0;
    for (int r = 0; r <= E; ++r) {
      const int cr = leaf_predictor(r, E, G);
      for (int s_idx = 0; s_idx <= E; ++s_idx) {
        const int cs = leaf_predictor(s_idx, E, G);
        s += u3[detail_outer::sorted_triple<E>(cq, cr, cs)] * x[r] * y[s_idx];
      }
    }
    t_bv += Bv[q] * s;
  }
  return t_a4 + 2.0 * t_bv + vx * t_vx + vy * t_vy;
}

// Joint leaf contractions: R is the set of leaves that read a predictor (joint_leaf_predictor(a, E, rv) >= 0),
// at most E + 4 entries; nu scores with coefficients cu[j], derivatives u3[j * ET + ...], u2[j * NP + ...],
// u4[j * EQ + ...] and off-R vectors v[j * NQ + a] (zero on R).

// X3[x, y] (NQ numbers into out): out[r] = sum_{p, q} X3(p, q, r) x_p y_q
template <int E>
LAPLACE_HD void joint_leaf_d3_pair(const recursion_view& rv, int NQ, double cl, const double* l3, int nu,
                                   const double* cu, const double* u3, const double* u2, const double* v,
                                   const double* x, const double* y, double* out) {
  constexpr int NP = E * (E + 1) / 2;
  constexpr int ET = E * (E + 1) * (E + 2) / 6;
  constexpr int UC = joint_caps<E>::UC;
  int r_leaf[E + 4], r_pred[E + 4];
  int nr = 0;
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca >= 0) {
      r_leaf[nr] = a;
      r_pred[nr] = ca;
      ++nr;
    }
  }
  double vx[UC], vy[UC], u2xy[UC];
  for (int j = 0; j < nu; ++j) {
    double sx = 0.0, sy = 0.0;
    for (int a = 0; a < NQ; ++a) {
      sx += v[j * NQ + a] * x[a];
      sy += v[j * NQ + a] * y[a];
    }
    vx[j] = sx;
    vy[j] = sy;
    double s2 = 0.0;
    for (int ip = 0; ip < nr; ++ip) {
      const int p = r_leaf[ip], cp = r_pred[ip];
      for (int iq = 0; iq < nr; ++iq) {
        const int q = r_leaf[iq], cq = r_pred[iq];
        s2 += u2[j * NP + sorted_pair(cp, cq, E)] * x[p] * y[q];
      }
    }
    u2xy[j] = s2;
  }
  for (int r = 0; r < NQ; ++r) {
    double s = 0.0;
    for (int j = 0; j < nu; ++j) s += v[j * NQ + r] * u2xy[j];
    out[r] = s;
  }
  for (int ir = 0; ir < nr; ++ir) {
    const int r = r_leaf[ir], cr = r_pred[ir];
    double s = 0.0;
    double uv = 0.0;
    for (int ip = 0; ip < nr; ++ip) {
      const int p = r_leaf[ip], cp = r_pred[ip];
      const int crp = sorted_pair(cr, cp, E);
      for (int j = 0; j < nu; ++j) {
        const double u2rp = u2[j * NP + crp];
        uv += vx[j] * u2rp * y[p] + vy[j] * u2rp * x[p];
      }
      for (int iq = 0; iq < nr; ++iq) {
        const int q = r_leaf[iq], cq = r_pred[iq];
        const int idx = detail_outer::sorted_triple<E>(cp, cq, cr);
        double t3 = cl * l3[idx];
        for (int j = 0; j < nu; ++j) t3 += cu[j] * u3[j * ET + idx];
        s += t3 * x[p] * y[q];
      }
    }
    out[r] = s + uv;
  }
}

// X3[x] (packed NQP, packed_pair(a, b, NQ), a <= b): out[packed_pair(a, b, NQ)] = sum_r X3(a, b, r) x_r
template <int E>
LAPLACE_HD void joint_leaf_d3_matrix(const recursion_view& rv, int NQ, double cl, const double* l3, int nu,
                                     const double* cu, const double* u3, const double* u2, const double* v,
                                     const double* x, double* out) {
  constexpr int NP = E * (E + 1) / 2;
  constexpr int ET = E * (E + 1) * (E + 2) / 6;
  constexpr int UC = joint_caps<E>::UC;
  constexpr int NQC = joint_caps<E>::NQC;
  int r_leaf[E + 4], r_pred[E + 4];
  bool is_r[NQC];
  for (int a = 0; a < NQ; ++a) is_r[a] = false;
  int nr = 0;
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca >= 0) {
      r_leaf[nr] = a;
      r_pred[nr] = ca;
      is_r[a] = true;
      ++nr;
    }
  }
  const int NQP = NQ * (NQ + 1) / 2;
  for (int q = 0; q < NQP; ++q) out[q] = 0.0;
  double vx[UC];
  double u2x[UC * (E + 4)];
  for (int j = 0; j < nu; ++j) {
    double sx = 0.0;
    for (int a = 0; a < NQ; ++a) sx += v[j * NQ + a] * x[a];
    vx[j] = sx;
    for (int ia = 0; ia < nr; ++ia) {
      const int ca = r_pred[ia];
      double s = 0.0;
      for (int ir = 0; ir < nr; ++ir) s += u2[j * NP + sorted_pair(ca, r_pred[ir], E)] * x[r_leaf[ir]];
      u2x[j * (E + 4) + ia] = s;
    }
  }
  for (int ia = 0; ia < nr; ++ia) {
    const int a = r_leaf[ia], ca = r_pred[ia];
    for (int ib = ia; ib < nr; ++ib) {
      const int b = r_leaf[ib], cb = r_pred[ib];
      double s = 0.0;
      for (int ir = 0; ir < nr; ++ir) {
        const int r = r_leaf[ir], cr = r_pred[ir];
        const int idx = detail_outer::sorted_triple<E>(ca, cb, cr);
        double t3 = cl * l3[idx];
        for (int j = 0; j < nu; ++j) t3 += cu[j] * u3[j * ET + idx];
        s += t3 * x[r];
      }
      const int cab = sorted_pair(ca, cb, E);
      for (int j = 0; j < nu; ++j) s += vx[j] * u2[j * NP + cab];
      out[packed_pair(a, b, NQ)] = s;
    }
    for (int b = 0; b < NQ; ++b) {
      if (is_r[b]) continue;
      double s = 0.0;
      for (int j = 0; j < nu; ++j) s += v[j * NQ + b] * u2x[j * (E + 4) + ia];
      out[sorted_pair(a, b, NQ)] = s;
    }
  }
}

// X3 : B (NQ numbers into out): out[r] = sum_{a, b} X3(a, b, r) B[a][b]
template <int E>
LAPLACE_HD void joint_leaf_d3_trace(const recursion_view& rv, int NQ, double cl, const double* l3, int nu,
                                    const double* cu, const double* u3, const double* u2, const double* v,
                                    const double* B, double* out) {
  constexpr int NP = E * (E + 1) / 2;
  constexpr int ET = E * (E + 1) * (E + 2) / 6;
  constexpr int UC = joint_caps<E>::UC;
  int r_leaf[E + 4], r_pred[E + 4];
  int nr = 0;
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca >= 0) {
      r_leaf[nr] = a;
      r_pred[nr] = ca;
      ++nr;
    }
  }
  double Bv[UC * (E + 4)];
  double u2B[UC];
  for (int j = 0; j < nu; ++j) {
    for (int iq = 0; iq < nr; ++iq) {
      const int q = r_leaf[iq];
      double s = 0.0;
      for (int s_idx = 0; s_idx < NQ; ++s_idx) s += B[q * NQ + s_idx] * v[j * NQ + s_idx];
      Bv[j * (E + 4) + iq] = s;
    }
    double s2 = 0.0;
    for (int ip = 0; ip < nr; ++ip) {
      const int p = r_leaf[ip], cp = r_pred[ip];
      for (int iq = 0; iq < nr; ++iq) {
        const int q = r_leaf[iq], cq = r_pred[iq];
        s2 += u2[j * NP + sorted_pair(cp, cq, E)] * B[p * NQ + q];
      }
    }
    u2B[j] = s2;
  }
  for (int r = 0; r < NQ; ++r) {
    double s = 0.0;
    for (int j = 0; j < nu; ++j) s += v[j * NQ + r] * u2B[j];
    out[r] = s;
  }
  for (int ir = 0; ir < nr; ++ir) {
    const int r = r_leaf[ir], cr = r_pred[ir];
    double s = 0.0;
    double u2Bv = 0.0;
    for (int iq = 0; iq < nr; ++iq) {
      const int q = r_leaf[iq], cq = r_pred[iq];
      const int crq = sorted_pair(cr, cq, E);
      for (int j = 0; j < nu; ++j) u2Bv += u2[j * NP + crq] * Bv[j * (E + 4) + iq];
      for (int ip = 0; ip < nr; ++ip) {
        const int p = r_leaf[ip], cp = r_pred[ip];
        const int idx = detail_outer::sorted_triple<E>(cp, cq, cr);
        double t3 = cl * l3[idx];
        for (int j = 0; j < nu; ++j) t3 += cu[j] * u3[j * ET + idx];
        s += t3 * B[p * NQ + q];
      }
    }
    out[r] = s + 2.0 * u2Bv;
  }
}

// X4[x, y] : B = sum_{a, b, c, d} X4(a, b, c, d) B[a][b] x_c y_d
template <int E>
LAPLACE_HD double joint_leaf_d4_trace(const recursion_view& rv, int NQ, double cl, const double* l4, int nu,
                                      const double* cu, const double* u4, const double* u3, const double* v,
                                      const double* x, const double* y, const double* B) {
  constexpr int ET = E * (E + 1) * (E + 2) / 6;
  constexpr int EQ = E * (E + 1) * (E + 2) * (E + 3) / 24;
  constexpr int UC = joint_caps<E>::UC;
  int r_leaf[E + 4], r_pred[E + 4];
  int nr = 0;
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca >= 0) {
      r_leaf[nr] = a;
      r_pred[nr] = ca;
      ++nr;
    }
  }
  double vx[UC], vy[UC];
  double Bv[UC * (E + 4)];
  double t_vx[UC], t_vy[UC];
  for (int j = 0; j < nu; ++j) {
    double sx = 0.0, sy = 0.0;
    for (int a = 0; a < NQ; ++a) {
      sx += v[j * NQ + a] * x[a];
      sy += v[j * NQ + a] * y[a];
    }
    vx[j] = sx;
    vy[j] = sy;
    t_vx[j] = 0.0;
    t_vy[j] = 0.0;
    for (int iq = 0; iq < nr; ++iq) {
      const int q = r_leaf[iq];
      double s = 0.0;
      for (int s_idx = 0; s_idx < NQ; ++s_idx) s += B[q * NQ + s_idx] * v[j * NQ + s_idx];
      Bv[j * (E + 4) + iq] = s;
    }
  }
  double t_a4 = 0.0;
  double t_bv = 0.0;
  for (int ip = 0; ip < nr; ++ip) {
    const int p = r_leaf[ip], cp = r_pred[ip];
    for (int iq = 0; iq < nr; ++iq) {
      const int q = r_leaf[iq], cq = r_pred[iq];
      const double bpq = B[p * NQ + q];
      for (int ir = 0; ir < nr; ++ir) {
        const int r = r_leaf[ir], cr = r_pred[ir];
        const int idx3 = detail_outer::sorted_triple<E>(cp, cq, cr);
        for (int j = 0; j < nu; ++j) {
          const double u3pqr = u3[j * ET + idx3];
          t_vx[j] += u3pqr * bpq * y[r];
          t_vy[j] += u3pqr * bpq * x[r];
        }
        for (int is = 0; is < nr; ++is) {
          const int s_idx = r_leaf[is], cs = r_pred[is];
          const int idx4 = sorted_quad<E>(cp, cq, cr, cs);
          double t4 = cl * l4[idx4];
          for (int j = 0; j < nu; ++j) t4 += cu[j] * u4[j * EQ + idx4];
          t_a4 += t4 * bpq * x[r] * y[s_idx];
        }
      }
    }
  }
  for (int iq = 0; iq < nr; ++iq) {
    const int cq = r_pred[iq];
    for (int j = 0; j < nu; ++j) {
      double s = 0.0;
      for (int ir = 0; ir < nr; ++ir) {
        const int r = r_leaf[ir], cr = r_pred[ir];
        for (int is = 0; is < nr; ++is) {
          const int s_idx = r_leaf[is], cs = r_pred[is];
          s += u3[j * ET + detail_outer::sorted_triple<E>(cq, cr, cs)] * x[r] * y[s_idx];
        }
      }
      t_bv += Bv[j * (E + 4) + iq] * s;
    }
  }
  double vxy = 0.0;
  for (int j = 0; j < nu; ++j) vxy += vx[j] * t_vx[j] + vy[j] * t_vy[j];
  return t_a4 + 2.0 * t_bv + vxy;
}

// The slots of a unit in the vector outer passes (outer_slot_map), and its state rows Z_{t,j}: from the store on the
// nested route, from the ragged array zr (S rows of the series' slot count per unit, at zoff(i)) on the crossed route.
struct vector_outer_slot_map {
  outer_slot_map base;
  int S = 1;
  int Zcol = 0;  // recursion_store_columns::Z
  LAPLACE_HD double z(int i, int j, int l) const {
    if (!base.rv.crossed) return base.rv.store(i, Zcol + j * base.M.n_local() + l);
    return base.zr(base.zoff(i) + j * base.width(i) + l);
  }
};

// Doubles of each vector pass's per-thread workspace: NQ leaves, S states, Ll = M.n_local() (the unit's xl),
// L slots (L_w), A directions, AA = A(A+1)/2; K_chain is the states of a hidden chain (0 for another recursion),
// adding regime_direction_doubles(K_chain, A) to the unit pass.
LAPLACE_HD constexpr int recursion_vector_outer_rows_doubles(int S, int L) { return S * L; }
LAPLACE_HD constexpr int recursion_vector_outer_unit_doubles(int NQ, int S, int Ll, int L, int A, int K_chain) {
  return Ll + NQ * L + L * L + L + 2 * S * L + A * NQ + A * (NQ * (NQ + 1) / 2) +
         regime_direction_doubles(K_chain, A);
}
LAPLACE_HD constexpr int recursion_vector_outer_series_doubles(int NQ, int S, int L, int A) {
  return A * S * L + (A * (A + 1) / 2) * S * L + (A * (A + 1) / 2) * S + S * L + NQ * L + A * S + (A * (A + 1) / 2) * S;
}
LAPLACE_HD constexpr int recursion_vector_outer_final_doubles(int NQ, int S, int L, int A) {
  return NQ * L + L * L + S * L + A * (NQ * (NQ + 1) / 2) + A * S * L + A * S * NQ + NQ * L;
}

// Column offsets of the vector outer store: NQ leaves, S states, L slots (L_w), A directions (0 at order 3).
struct recursion_vector_outer_columns {
  int NQ = 0, NQP = 0, S = 0, L = 0, A = 0, AA = 0;
  int alpha = 0;   // NQ
  int Ms = 0;      // S * NQ        Ms_j[p] at Ms + j * NQ + p
  int Phi2 = 0;    // S * NQP       Phi2_k at Phi2 + k * NQP
  int beta = 0;    // S
  int mu = 0;      // S
  int gamma = 0;   // S * L         gamma_j[l] at gamma + j * L + l
  int k = 0;       // A * NQ
  int dp = 0;      // A * S * NQ    dP^a[k][p] at dp + (a * S + k) * NQ + p
  int Dp = 0;      // A * NQP
  int phib = 0;    // A * S
  int P3kk = 0;    // AA * S * NQ   at P3kk + (ab * S + k) * NQ + p
  int c4 = 0;      // AA
  int e = 0;       // AA * S
  int zeta = 0;    // A * S * L     zeta^a_j[l] at zeta + (a * S + j) * L + l
  int gz = 0;      // AA            sum over j and l of gamma_j[l] zeta^ab_j[l]: zeta^ab itself is not stored
  int sig = 0;     // AA * S
  int dlam = 0;    // A * S
  int dlamab = 0;  // AA * S
  int total = 0;

  LAPLACE_HD recursion_vector_outer_columns(int E, int n_states, int n_theta, int n_local, int n_directions)
      : NQ(E + n_states + n_theta),
        NQP((E + n_states + n_theta) * (E + n_states + n_theta + 1) / 2),
        S(n_states),
        L(n_local),
        A(n_directions),
        AA(n_directions * (n_directions + 1) / 2) {
    int c = 0;
    alpha = c;
    c += NQ;
    Ms = c;
    c += S * NQ;
    Phi2 = c;
    c += S * NQP;
    beta = c;
    c += S;
    mu = c;
    c += S;
    gamma = c;
    c += S * L;
    k = c;
    c += A * NQ;
    dp = c;
    c += A * S * NQ;
    Dp = c;
    c += A * NQP;
    phib = c;
    c += A * S;
    P3kk = c;
    c += AA * S * NQ;
    c4 = c;
    c += AA;
    e = c;
    c += AA * S;
    zeta = c;
    c += A * S * L;
    gz = c;
    c += AA;
    sig = c;
    c += AA * S;
    dlam = c;
    c += A * S;
    dlamab = c;
    c += AA * S;
    total = c;
  }
};

// Pass V0: state's rows Z_{t,j} on the crossed route, stored into map.base.zr per series in unit order.
template <int E, bool Joint>
row_accumulator_route vector_outer_state_rows_pass(const vector_outer_slot_map& map) {
  constexpr int LC = row_stack_local_capacity;
  constexpr int SC = vector_outer_caps<E, Joint>::type::SC;
  const int S = map.S;
  const int Ll = map.base.M.n_local();
  const int Lw = map.base.rv.crossed ? map.base.rv.max_slots : Ll;
  const recursion_store_columns rc(E, S, map.base.rv.n_terms, Ll, map.base.rv.n_levels);
  const auto body = LAPLACE_KERNEL_LAMBDA(const int s, double* ws) {
    const row_model_view& M = map.base.M;
    const recursion_view& rv = map.base.rv;
    const int n_theta = rv.n_terms;
    const int NQ = rc.NQ;
    const int m = rv.slot_begin(s + 1) - rv.slot_begin(s);
    double* const Z = ws;
    for (int l = 0; l < S * m; ++l) Z[l] = 0.0;
    if (rv.start == 1 && rv.series_begin(s) < rv.series_begin(s + 1)) {
      const int i0 = rv.units(rv.series_begin(s));
      for (int lk = 0; lk < rv.n_levels; ++lk) {
        for_each_start_slot(rv, s, lk, rv.start_slot_of[lk], [&](int l, double a) {  // free start: row o_k over S_s
          const int p = rv.unit_slot(i0, l);
          if (p >= 0) Z[rv.level_offset[lk] * m + p] += a;
        });
      }
    }
    for (int k = rv.series_begin(s); k < rv.series_begin(s + 1); ++k) {
      const int i = rv.units(k);
      const int off = map.base.zoff(i);
      for (int j = 0; j < S; ++j)
        for (int l = 0; l < m; ++l) map.base.zr(off + j * m + l) = Z[j * m + l];
      for (int l = 0; l < m; ++l) {
        double zn[SC];
        for (int kk = 0; kk < S; ++kk) {
          double v = 0.0;
          for (int j = 0; j < S; ++j) v += rv.store(i, rc.P + kk * NQ + E + j) * Z[j * m + l];
          zn[kk] = v;
        }
        for (int kk = 0; kk < S; ++kk) Z[kk * m + l] = zn[kk];
      }
      for (int kk = 0; kk < S; ++kk) {
        for (int e = 0; e < M.width; ++e) {
          const int l = M.design_slot(i, e);
          if (l >= 0) {
            const int p = rv.unit_slot(i, l);
            if (p >= 0) Z[kk * m + p] += rv.store(i, rc.P + kk * NQ + M.entry_predictor(e)) * M.design_value(i, e);
          }
        }
        for (int t = 0; t < n_theta; ++t) {
          for (int c = 0; c < coefficient_row_size(rv, t); ++c) {
            const coefficient_row_entry r = coefficient_row(rv, i, t, c);
            const int p = rv.unit_slot(i, r.slot);
            if (p >= 0) Z[kk * m + p] += rv.store(i, rc.P + kk * NQ + E + S + t) * r.value;
          }
        }
        for (int lk = 0; lk < rv.n_levels; ++lk) {
          if (kk == rv.level_offset[lk] && rv.level_slot_of[lk] >= 0) {
            const int p = rv.unit_slot(i, rv.level_slot_of[lk]);
            if (p >= 0) Z[kk * m + p] += 1.0;
          }
        }
        for (int t = 0; t < rv.n_exog_terms; ++t) {
          if (kk == rv.level_offset[rv.exog_level[t]]) {
            const int p = rv.unit_slot(i, rv.exog_slot[t]);
            if (p >= 0) Z[kk * m + p] += rv.exog(i, rv.exog_covariate[t]);
          }
        }
      }
    }
  };
  return recursion_outer_launch<recursion_vector_outer_rows_doubles(SC, LC)>(
      "laplace::engine::recursion_vector_outer_state_rows", map.base.M, map.base.rv.n_series,
      recursion_vector_outer_rows_doubles(S, Lw), Lw <= LC && Ll <= LC, map.base.M.n_coordinates(), body);
}

// Pass V1: per-unit leaf tensors, Bh_t = K_t W K_t', alpha_t, Ms_t, Phi2_k, beta_t, gamma_t and, when Order4 is true,
// the per-direction and per-pair contractions into os.
template <class D, int E, bool Order4, bool Joint>
row_accumulator_route vector_outer_unit_pass(const vector_outer_slot_map& map, const D& instance, const xview& x,
                                             const Kokkos::View<const double*, row_model_view::mem>& Hi,
                                             const outer_matrix_view& V, int A,
                                             const recursion_vector_outer_columns& cols, const ostore& os) {
  constexpr int WalkOrder = Order4 ? 5 : 4;
  constexpr int P = D::n_params;
  constexpr int NP = E * (E + 1) / 2;
  constexpr int ET = E * (E + 1) * (E + 2) / 6;
  constexpr int EQ = E * (E + 1) * (E + 2) * (E + 3) / 24;
  constexpr int LC = row_stack_local_capacity;
  constexpr int AC = row_outer_stack_direction_capacity;
  using caps = typename vector_outer_caps<E, Joint>::type;
  constexpr int SC = caps::SC;
  constexpr int TC = caps::TC;
  constexpr int NQC = caps::NQC;
  constexpr int NQPC = caps::NQPC;
  constexpr int INC = caps::INC;
  constexpr int UC_arr = Joint ? joint_caps<E>::UC : 1;
  constexpr int D2C = Joint ? gas_joint_step_type::max_d2_entries : 1;
  // the K-state chain (regime) runs only over a finite mixture, whose K sizes its work; any other distrib, plain
  // gas_joint included, compiles none of it
  using regime_work = std::conditional_t<regime_outer_v<D, Joint>, regime_outer_work<E, regime_work_states<D>()>, int>;
  const int S = map.S;
  const int n_theta = map.base.rv.n_terms;
  const int NQ = cols.NQ;
  const int Ll = map.base.M.n_local();
  const int Lw = map.base.rv.crossed ? map.base.rv.max_slots : Ll;
  const recursion_store_columns rc(E, S, n_theta, Ll, map.base.rv.n_levels);
  constexpr int KC = regime_outer_v<D, Joint> ? regime_work_states<D>() : 0;
  const int K_chain = map.base.rv.step == 4 ? S + 1 : 0;
  const auto body = LAPLACE_KERNEL_LAMBDA(const int i, double* ws) {
    (void)V, (void)A;
    const row_model_view& M = map.base.M;
    const recursion_view& rv = map.base.rv;
    const int G = rv.state_predictor;
    const int L = map.base.width(i);
    const int NQP = cols.NQP;
    const int p_lags = rv.score_lags;
    const int n_u = E == 1 ? 1 : rv.n_scores;  // n_scores <= E: with E = 1 the joint score is not compiled
    const int n_in = S + n_u + n_theta;
    double* const xl = ws;
    double* const Kt = xl + Ll;
    double* const W = Kt + NQ * L;
    double* const tmp = W + L * L;
    double* const kme = tmp + L;
    double* const gamma = kme + S * L;
    double* const ka = gamma + S * L;
    double* const Dp = ka + A * NQ;
    double* const directions = Dp + A * NQP;
    (void)ka, (void)Dp, (void)directions;

    double th[P];
    leaf_value<E, WalkOrder> val[E + row_node_capacity];
    leaf_value<E, WalkOrder> out;
    double sw[scaled_score_ws_doubles(E, P)];
    double sw3[scaled_score_d34_ws_doubles(E, P)];

    double x_theta[TC], z[SC], w[INC], f1[SC * INC];
    double u[UC_arr], du[UC_arr * E], hu[UC_arr * NP], u3[UC_arr * ET];
    double u4[Order4 ? UC_arr * EQ : 1];
    double Phi2[SC * NQPC];
    double kap[SC], lam[SC];
    double Lam = 0.0;
    double Lamj[UC_arr];
    double lk[UC_arr * NQC];
    int dk[D2C], dj[D2C], dl[D2C];
    double dv[D2C];
    int nd2 = 0;
    double Mt[NQPC];
    // the K-state chain's work (regime, recursion_regime_outer.hpp); a finite mixture only
    regime_work rw;
    (void)rw;

    // nvcc refuses a first capture inside an if constexpr of an extended lambda: name every
    // captured value that the Joint branch reads before the branch.
    (void)S, (void)rc, (void)x, (void)instance, (void)os, (void)cols, (void)P, (void)NP, (void)ET, (void)EQ;
    if constexpr (Joint) {
      (void)G, (void)p_lags, (void)kap, (void)Lam;
      for (int j = 0; j < S; ++j) z[j] = rv.store(i, rc.z + j);
      joint_unit_forward<E, P, WalkOrder>(M, rv, x, i, z, xl, val, th);
      const double* rec = &M.unit_record(i, 0);
      const D d = distrib::distrib_at_unit(instance, th, rec + 1);
      const leaf_value<E, WalkOrder>* pin[P];
      for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
      bool ok = true;
      bool chain = false;
      if constexpr (regime_outer_v<D, Joint>) {
        if (rv.step == 4) {
          (void)unit_eta_tensors<E, P, WalkOrder, WalkOrder - 1>(M, rv, i, d, rec[0], val, out);
          (void)chain_log_terms<E, P, Order4 ? 4 : 3>(rv, i, d, rec[0], pin, u, du, hu, u3, u4);
          chain = true;
        }
      }
      if constexpr (!chain_only_v<D>) {
        if (!chain) {
          (void)unit_eta_tensors<E, P, WalkOrder>(M, rv, i, d, rec[0], val, out);
          if (n_u > 1 && rv.score_power != 0.0) {
            ok = joint_scaled_score<E, P, 2>(rv.score_power, rv.score_predictor, n_u, d, pin, out, u, du, hu);
            ok = joint_scaled_score_d3<E, P>(rv.score_power, rv.score_predictor, n_u, d, pin, out, u3) && ok;
            if constexpr (Order4) {
              ok = joint_scaled_score_d4<E, P>(rv.score_power, rv.score_predictor, n_u, d, pin, out, u4) && ok;
            }
          }
          for (int j = 0; j < n_u && !(n_u > 1 && rv.score_power != 0.0); ++j) {
            const int Gj = rv.score_predictor[j];
            const bool ok2 = scaled_score<E, P, 2>(rv.score_power, Gj, d, pin, out, u[j], du + j * E, hu + j * NP, sw);
            ok = ok && ok2 && scaled_score_d3<E, P>(rv.score_power, Gj, d, pin, out, u3 + j * ET, sw3);
            if constexpr (Order4) {
              ok = ok && scaled_score_d4<E, P>(rv.score_power, Gj, d, pin, out, u4 + j * EQ, sw3);
            } else {
              (void)u4;
            }
          }
        }
      }
      if (!ok) {
        const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
        for (int c = 0; c < cols.total; ++c) os(i, c) = nan;
        return;
      }

      const int bi = rv.block_of(i);
      for (int t = 0; t < n_theta; ++t) x_theta[t] = joint_coefficient(M, rv, x, val, i, t, bi);
      joint_step_inputs<E>(rv, z, u, x_theta, w);
      const joint_step_layout g = joint_layout(rv);
      vector_step_d1(rv, g, w, f1);

      for (int s = 0; s < S; ++s) lam[s] = rv.store(i, rc.lam + s);
      bool regime_step = false;
      if constexpr (regime_outer_v<D, Joint>) {
        if (rv.step == 4) {
          regime_step = true;
          regime_outer_begin<E>(rv, w, du, lam, rw);
          for (int s = 0; s < S; ++s) regime_leaf_d2<E>(rv, rw, f1, s, hu, Phi2 + s * NQP);
        }
      }
      if constexpr (!chain_only_v<D>) {
        if (!regime_step) {
          for (int s = 0; s < S; ++s) joint_step_leaf_d2<E>(rv, f1, du, hu, val, s, Phi2 + s * NQP);
        }
      }
      for (int j = 0; j < n_u; ++j) {
        double s_val = 0.0;
        for (int s = 0; s < S; ++s) s_val += lam[s] * f1[s * n_in + S + j];
        Lamj[j] = s_val;
      }
      for (int idx = 0; idx < n_u * NQ; ++idx) lk[idx] = 0.0;
      if constexpr (regime_outer_v<D, Joint>) {
        if (regime_step) {
          for (int idx = 0; idx < n_u * NQ; ++idx) lk[idx] = rw.vlam[idx];
        }
      }
      if (!regime_step) {
        nd2 = gas_joint_step_type::d2_sparse(g, dk, dj, dl, dv);
      }
      for (int m = 0; m < nd2; ++m) {
        if (dj[m] >= S && dj[m] < S + n_u && dl[m] >= S + n_u) {
          const int j = dj[m] - S;
          const int e = dl[m] - (S + n_u);
          lk[j * NQ + E + S + e] += lam[dk[m]] * dv[m];
        }
      }

      for (int q = 0; q < NQP; ++q) Mt[q] = 0.0;
      for (int a = 0; a < NQ; ++a) {
        const int ca = joint_leaf_predictor(a, E, rv);
        if (ca < 0) continue;
        for (int b = a; b < NQ; ++b) {
          const int cb = joint_leaf_predictor(b, E, rv);
          if (cb < 0) continue;
          Mt[packed_pair(a, b, NQ)] = -out.d2[sorted_pair(ca, cb, E)];
        }
      }
      for (int k = 0; k < S; ++k) {
        const double lamk = lam[k];
        for (int q = 0; q < NQP; ++q) Mt[q] += lamk * Phi2[k * NQP + q];
      }
    } else {
      (void)n_u, (void)n_in, (void)Lamj, (void)dk, (void)dj, (void)dl, (void)dv, (void)nd2;
      const double z0 = rv.store(i, rc.z);
      unit_forward<E, P, WalkOrder>(M, rv, x, i, z0, xl, val, th);
      const double* rec = &M.unit_record(i, 0);
      const D d = distrib::distrib_at_unit(instance, th, rec + 1);
      (void)unit_eta_tensors<E, P, WalkOrder>(M, rv, i, d, rec[0], val, out);

      const leaf_value<E, WalkOrder>* pin[P];
      for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
      const bool ok2 = scaled_score<E, P, 2>(rv.score_power, G, d, pin, out, u[0], du, hu, sw);
      bool ok = ok2 && scaled_score_d3<E, P>(rv.score_power, G, d, pin, out, u3, sw3);
      if constexpr (Order4) {
        ok = ok && scaled_score_d4<E, P>(rv.score_power, G, d, pin, out, u4, sw3);
      } else {
        (void)u4;
      }
      if (!ok) {
        const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
        for (int c = 0; c < cols.total; ++c) os(i, c) = nan;
        return;
      }

      const int bi = rv.block_of(i);
      for (int t = 0; t < n_theta; ++t) x_theta[t] = step_coefficient(M, rv, x, i, t, bi);
      for (int j = 0; j < S; ++j) z[j] = rv.store(i, rc.z + j);
      vector_step_inputs<E, 1>(rv, z, u[0], x_theta, w);
      gas_pq_step_type::d1(rv.score_lags, rv.state_lags, w, f1);

      for (int k = 0; k < S; ++k) vector_step_leaf_d2<E>(rv, f1, du, hu, G, k, Phi2 + k * NQP);

      for (int a = 0; a < NQ; ++a) lk[a] = 0.0;
      for (int k = 0; k < S; ++k) {
        kap[k] = k < p_lags ? x_theta[k] : 0.0;
        lam[k] = rv.store(i, rc.lam + k);
        if (k < p_lags) {
          Lam += lam[k] * kap[k];
          lk[E + S + k] = lam[k];
        }
      }

      for (int q = 0; q < NQP; ++q) Mt[q] = 0.0;
      for (int a = 0; a <= E; ++a) {
        const int ca = leaf_predictor(a, E, G);
        for (int b = a; b <= E; ++b) Mt[packed_pair(a, b, NQ)] = -out.d2[sorted_pair(ca, leaf_predictor(b, E, G), E)];
      }
      for (int k = 0; k < S; ++k) {
        const double lamk = lam[k];
        for (int q = 0; q < NQP; ++q) Mt[q] += lamk * Phi2[k * NQP + q];
      }
    }

    double Ms[SC * NQC];
    for (int j = 0; j < S; ++j)
      for (int p = 0; p < NQ; ++p) Ms[j * NQ + p] = Mt[sorted_pair(E + j, p, NQ)];

    for (int q = 0; q < E; ++q)
      for (int l = 0; l < L; ++l) Kt[q * L + l] = 0.0;
    for (int e = 0; e < M.width; ++e) {
      const int l = map.base.slot(i, M.design_slot(i, e));
      if (l >= 0) Kt[M.entry_predictor(e) * L + l] += M.design_value(i, e);
    }
    for (int j = 0; j < S; ++j)
      for (int l = 0; l < L; ++l) Kt[(E + j) * L + l] = map.z(i, j, l);
    for (int t = 0; t < n_theta; ++t) {
      for (int l = 0; l < L; ++l) Kt[(E + S + t) * L + l] = 0.0;
      for (int c = 0; c < coefficient_row_size(rv, t); ++c) {
        const coefficient_row_entry r = coefficient_row(rv, i, t, c);
        const int l = map.base.slot(i, r.slot);
        if (l >= 0) Kt[(E + S + t) * L + l] += r.value;
      }
    }

    for (int r = 0; r < L; ++r)
      for (int c = 0; c <= r; ++c) {
        const int pos = map.base.position(i, r, c);
        const double v = pos >= 0 ? Hi(pos) : 0.0;
        W[r * L + c] = v;
        W[c * L + r] = v;
      }

    double Bh[NQC * NQC];
    for (int p = 0; p < NQ; ++p) {
      for (int l = 0; l < L; ++l) {
        double s = 0.0;
        for (int m = 0; m < L; ++m) s += W[l * L + m] * Kt[p * L + m];
        tmp[l] = s;
      }
      for (int q = p; q < NQ; ++q) {
        double s = 0.0;
        for (int l = 0; l < L; ++l) s += Kt[q * L + l] * tmp[l];
        Bh[p * NQ + q] = s;
        Bh[q * NQ + p] = s;
      }
    }

    if constexpr (regime_outer_v<D, Joint>) {
      if (rv.step == 4) {
        // the directions' leaf vectors first (the loop below recomputes them), then the streamed contractions
        if constexpr (Order4) {
          for (int ad = 0; ad < A; ++ad)
            for (int p = 0; p < NQ; ++p) {
              double s = 0.0;
              for (int l = 0; l < L; ++l) s += Kt[p * L + l] * V(map.base.global(i, l), ad);
              ka[ad * NQ + p] = s;
            }
        }
        regime_outer_stream<E>(rv, w, Bh, hu, lam, ka, Order4 ? A : 0, Order4, rw, directions);
      }
    }

    double alpha[NQC];
    if constexpr (Joint) {
      joint_leaf_d3_trace<E>(rv, NQ, -1.0, out.d3, n_u, Lamj, u3, hu, lk, Bh, alpha);
      if constexpr (regime_outer_v<D, Joint>) {
        if (rv.step == 4) {
          regime_add_jt<E>(rw, rw.F3Glam, alpha);
          regime_add_trace<E>(rv, rw, rw.vlam, alpha);
        }
      }
      if constexpr (!chain_only_v<D>) {
        if (rv.has_term_values) value_terms_d3_trace<E>(rv, joint_layout(rv), NQ, w, val, du, hu, u3, lam, Bh, alpha);
      }
    } else {
      vector_leaf_d3_trace<E>(NQ, G, -1.0, out.d3, Lam, u3, hu, lk, Bh, alpha);
    }

    double beta[SC];
    for (int k = 0; k < S; ++k) {
      double s = 0.0;
      for (int p = 0; p < NQ; ++p)
        for (int q = 0; q < NQ; ++q) s += Phi2[k * NQP + sorted_pair(p, q, NQ)] * Bh[p * NQ + q];
      beta[k] = s;
    }

    for (int j = 0; j < S; ++j) {
      for (int l = 0; l < L; ++l) {
        double s = 0.0;
        for (int p = 0; p < NQ; ++p) s += Kt[p * L + l] * Ms[j * NQ + p];
        kme[j * L + l] = s;
      }
      for (int l = 0; l < L; ++l) {
        double s = 0.0;
        for (int m = 0; m < L; ++m) s += W[l * L + m] * kme[j * L + m];
        gamma[j * L + l] = 2.0 * s;
      }
    }

    for (int a = 0; a < NQ; ++a) os(i, cols.alpha + a) = alpha[a];
    for (int j = 0; j < S; ++j)
      for (int p = 0; p < NQ; ++p) os(i, cols.Ms + j * NQ + p) = Ms[j * NQ + p];
    for (int k = 0; k < S; ++k)
      for (int q = 0; q < NQP; ++q) os(i, cols.Phi2 + k * NQP + q) = Phi2[k * NQP + q];
    for (int k = 0; k < S; ++k) {
      os(i, cols.beta + k) = beta[k];
      os(i, cols.mu + k) = 0.0;
    }
    for (int j = 0; j < S; ++j)
      for (int l = 0; l < L; ++l) os(i, cols.gamma + j * cols.L + l) = gamma[j * L + l];

    if constexpr (Order4) {
      double ek[UC_arr * NQC];
      double t3[SC * NQC];
      if constexpr (Joint) {
        double cus[UC_arr];
        for (int s = 0; s < S; ++s) {
          for (int j = 0; j < n_u; ++j) cus[j] = f1[s * n_in + S + j];
          for (int idx = 0; idx < n_u * NQ; ++idx) ek[idx] = 0.0;
          if constexpr (regime_outer_v<D, Joint>) {
            if (rv.step == 4) {
              for (int idx = 0; idx < n_u * NQ; ++idx) ek[idx] = rw.vk[s][idx];
            }
          }
          for (int m = 0; m < nd2; ++m) {
            if (dk[m] == s && dj[m] >= S && dj[m] < S + n_u && dl[m] >= S + n_u) {
              const int j = dj[m] - S;
              const int e = dl[m] - (S + n_u);
              ek[j * NQ + E + S + e] += dv[m];
            }
          }
          joint_leaf_d3_trace<E>(rv, NQ, 0.0, out.d3, n_u, cus, u3, hu, ek, Bh, t3 + s * NQ);
          if constexpr (regime_outer_v<D, Joint>) {
            if (rv.step == 4) {
              regime_add_jt<E>(rw, rw.F3G[s], t3 + s * NQ);
              regime_add_trace<E>(rv, rw, rw.vk[s], t3 + s * NQ);
            }
          }
          if constexpr (!chain_only_v<D>) {
            if (rv.has_term_values) {
              double one[SC];
              for (int j = 0; j < S; ++j) one[j] = j == s ? 1.0 : 0.0;
              value_terms_d3_trace<E>(rv, joint_layout(rv), NQ, w, val, du, hu, u3, one, Bh, t3 + s * NQ);
            }
          }
        }
      } else {
        for (int k = 0; k < S; ++k) {
          for (int a = 0; a < NQ; ++a) ek[a] = 0.0;
          if (k < p_lags) ek[E + S + k] = 1.0;
          vector_leaf_d3_trace<E>(NQ, G, 0.0, out.d3, kap[k], u3, hu, ek, Bh, t3 + k * NQ);
        }
      }

      for (int ad = 0; ad < A; ++ad) {
        for (int p = 0; p < NQ; ++p) {
          double s = 0.0;
          for (int l = 0; l < L; ++l) s += Kt[p * L + l] * V(map.base.global(i, l), ad);
          ka[ad * NQ + p] = s;
          os(i, cols.k + ad * NQ + p) = s;
        }
        for (int k = 0; k < S; ++k) {
          for (int p = 0; p < NQ; ++p) {
            double s = 0.0;
            for (int q = 0; q < NQ; ++q) s += Phi2[k * NQP + sorted_pair(p, q, NQ)] * ka[ad * NQ + q];
            os(i, cols.dp + (ad * S + k) * NQ + p) = s;
          }
        }
        if constexpr (Joint) {
          joint_leaf_d3_matrix<E>(rv, NQ, -1.0, out.d3, n_u, Lamj, u3, hu, lk, ka + ad * NQ, Dp + ad * NQP);
          if constexpr (regime_outer_v<D, Joint>) {
            if (rv.step == 4) {
              regime_add_matrix<E>(rv, rw, hu, ad, ka + ad * NQ, Dp + ad * NQP);
            }
          }
          if constexpr (!chain_only_v<D>) {
            if (rv.has_term_values)
              value_terms_d3_matrix<E>(rv, joint_layout(rv), NQ, w, val, du, hu, u3, lam, ka + ad * NQ, Dp + ad * NQP);
          }
        } else {
          vector_leaf_d3_matrix<E>(NQ, G, -1.0, out.d3, Lam, u3, hu, lk, ka + ad * NQ, Dp + ad * NQP);
        }
        for (int q = 0; q < NQP; ++q) os(i, cols.Dp + ad * NQP + q) = Dp[ad * NQP + q];
        for (int k = 0; k < S; ++k) {
          double s = 0.0;
          for (int r = 0; r < NQ; ++r) s += t3[k * NQ + r] * ka[ad * NQ + r];
          os(i, cols.phib + ad * S + k) = s;
        }
      }

      double p3_buf[NQC];
      for (int ad = 0; ad < A; ++ad) {
        for (int bd = ad; bd < A; ++bd) {
          const int ab = packed_pair(ad, bd, A);
          if constexpr (Joint) {
            double cus[UC_arr];
            for (int s = 0; s < S; ++s) {
              for (int j = 0; j < n_u; ++j) cus[j] = f1[s * n_in + S + j];
              for (int idx = 0; idx < n_u * NQ; ++idx) ek[idx] = 0.0;
              if constexpr (regime_outer_v<D, Joint>) {
                if (rv.step == 4) {
                  for (int idx = 0; idx < n_u * NQ; ++idx) ek[idx] = rw.vk[s][idx];
                }
              }
              for (int m = 0; m < nd2; ++m) {
                if (dk[m] == s && dj[m] >= S && dj[m] < S + n_u && dl[m] >= S + n_u) {
                  const int j = dj[m] - S;
                  const int e = dl[m] - (S + n_u);
                  ek[j * NQ + E + S + e] += dv[m];
                }
              }
              joint_leaf_d3_pair<E>(rv, NQ, 0.0, out.d3, n_u, cus, u3, hu, ek, ka + ad * NQ, ka + bd * NQ, p3_buf);
              if constexpr (regime_outer_v<D, Joint>) {
                if (rv.step == 4) {
                  regime_add_pair<E>(rv, rw, hu, ka, s, ad, bd, p3_buf);
                }
              }
              if constexpr (!chain_only_v<D>) {
                if (rv.has_term_values)
                  value_terms_d3_pair<E>(rv, joint_layout(rv), NQ, w, val, du, hu, u3, s, ka + ad * NQ, ka + bd * NQ,
                                         p3_buf);
              }
              for (int p = 0; p < NQ; ++p) os(i, cols.P3kk + (ab * S + s) * NQ + p) = p3_buf[p];
            }
            double c4 =
                joint_leaf_d4_trace<E>(rv, NQ, -1.0, out.d4, n_u, Lamj, u4, u3, lk, ka + ad * NQ, ka + bd * NQ, Bh);
            if constexpr (regime_outer_v<D, Joint>) {
              if (rv.step == 4) {
                c4 += regime_c4<E>(rv, rw, hu, Bh, ka, ad, bd);
              }
            }
            if constexpr (!chain_only_v<D>) {
              if (rv.has_term_values)
                c4 += value_terms_d4_trace<E>(rv, joint_layout(rv), NQ, w, val, du, hu, u3, lam, ka + ad * NQ, ka + bd * NQ,
                                              Bh);
            }
            os(i, cols.c4 + ab) = c4;
          } else {
            for (int k = 0; k < S; ++k) {
              for (int a = 0; a < NQ; ++a) ek[a] = 0.0;
              if (k < p_lags) ek[E + S + k] = 1.0;
              vector_leaf_d3_pair<E>(NQ, G, 0.0, out.d3, kap[k], u3, hu, ek, ka + ad * NQ, ka + bd * NQ, p3_buf);
              for (int p = 0; p < NQ; ++p) os(i, cols.P3kk + (ab * S + k) * NQ + p) = p3_buf[p];
            }
            os(i, cols.c4 + ab) =
                vector_leaf_d4_trace<E>(NQ, G, -1.0, out.d4, Lam, u4, u3, lk, ka + ad * NQ, ka + bd * NQ, Bh);
          }
          for (int j = 0; j < S; ++j) {
            double s = 0.0;
            for (int q = 0; q < NQ; ++q) s += Dp[bd * NQP + sorted_pair(q, E + j, NQ)] * ka[ad * NQ + q];
            os(i, cols.e + ab * S + j) = s;
          }
        }
      }
    }
  };
  return recursion_outer_launch<recursion_vector_outer_unit_doubles(NQC, SC, LC, LC, AC, KC)>(
      "laplace::engine::recursion_vector_outer_unit", map.base.M, map.base.M.n,
      recursion_vector_outer_unit_doubles(NQ, S, Ll, Lw, cols.A, K_chain), Lw <= LC && Ll <= LC && cols.A <= AC,
      map.base.M.n_coordinates(), body);
}

// Pass V2-V3 fused: forward mu (and zeta^a, zeta^ab when A > 0) sweep and backward Gam (and dlam^a, dlam^ab when
// A > 0) sweep per series, scattering K_t' at_t into tau.
template <int E, bool Joint, class SV>
row_accumulator_route vector_outer_series_pass(const vector_outer_slot_map& map, const outer_matrix_view& V,
                                               const recursion_vector_outer_columns& cols, const ostore& os,
                                               SV& tau_scatter) {
  constexpr int LC = row_stack_local_capacity;
  constexpr int AC = row_outer_stack_direction_capacity;
  constexpr int SC = vector_outer_caps<E, Joint>::type::SC;
  constexpr int NQC = vector_outer_caps<E, Joint>::type::NQC;
  const int S = map.S;
  const int n_theta = map.base.rv.n_terms;
  const int NQ = cols.NQ;
  const int Ll = map.base.M.n_local();
  const int Lw = map.base.rv.crossed ? map.base.rv.max_slots : Ll;
  const recursion_store_columns rc(E, S, n_theta, Ll, map.base.rv.n_levels);
  const auto body = LAPLACE_KERNEL_LAMBDA(const int s, double* ws) {
    const row_model_view& M = map.base.M;
    const recursion_view& rv = map.base.rv;
    const int k0 = rv.series_begin(s);
    const int k1 = rv.series_begin(s + 1);
    if (k0 == k1) return;
    const int L = map.base.width(rv.units(k0));
    const int A = cols.A;
    const int AA = cols.AA;
    double* const zeta = ws;
    double* const zetaab = zeta + A * S * L;
    double* const sig = zetaab + AA * S * L;
    double* const Gam = sig + AA * S;
    double* const Kt = Gam + S * L;
    double* const dl = Kt + NQ * L;
    double* const dlab = dl + A * S;

    double mu[SC], nz[SC];
    for (int j = 0; j < S; ++j) mu[j] = 0.0;
    for (int idx = 0; idx < A * S * L; ++idx) zeta[idx] = 0.0;
    for (int idx = 0; idx < AA * S * L; ++idx) zetaab[idx] = 0.0;

    for (int k = k0; k < k1; ++k) {
      const int i = rv.units(k);
      for (int j = 0; j < S; ++j) os(i, cols.mu + j) = mu[j];
      for (int kk = 0; kk < S; ++kk) {
        double v = os(i, cols.beta + kk);
        for (int j = 0; j < S; ++j) v += rv.store(i, rc.P + kk * NQ + E + j) * mu[j];
        nz[kk] = v;
      }
      for (int kk = 0; kk < S; ++kk) mu[kk] = nz[kk];

      if (A > 0) {
        for (int ad = 0; ad < A; ++ad)
          for (int j = 0; j < S; ++j)
            for (int l = 0; l < L; ++l) os(i, cols.zeta + (ad * S + j) * cols.L + l) = zeta[(ad * S + j) * L + l];
        for (int ab = 0; ab < AA; ++ab) {
          double sum = 0.0;
          for (int j = 0; j < S; ++j)
            for (int l = 0; l < L; ++l) sum += os(i, cols.gamma + j * cols.L + l) * zetaab[(ab * S + j) * L + l];
          os(i, cols.gz + ab) = sum;
        }

        for (int ad = 0; ad < A; ++ad) {
          for (int bd = ad; bd < A; ++bd) {
            const int ab = packed_pair(ad, bd, A);
            for (int j = 0; j < S; ++j) {
              double sg = 0.0;
              for (int l = 0; l < L; ++l) sg += zeta[(bd * S + j) * L + l] * V(map.base.global(i, l), ad);
              sig[ab * S + j] = sg;
              os(i, cols.sig + ab * S + j) = sg;
            }
          }
        }

        // Update zetaab before zeta: it reads zeta_t.
        for (int ad = 0; ad < A; ++ad) {
          for (int bd = ad; bd < A; ++bd) {
            const int ab = packed_pair(ad, bd, A);
            double d2P[SC * NQC];
            for (int kk = 0; kk < S; ++kk) {
              for (int p = 0; p < NQ; ++p) {
                double v = os(i, cols.P3kk + (ab * S + kk) * NQ + p);
                for (int j = 0; j < S; ++j)
                  v += sig[ab * S + j] * os(i, cols.Phi2 + kk * cols.NQP + sorted_pair(p, E + j, NQ));
                d2P[kk * NQ + p] = v;
              }
            }
            for (int l = 0; l < L; ++l) {
              for (int kk = 0; kk < S; ++kk) {
                double v = 0.0;
                for (int j = 0; j < S; ++j) {
                  v += rv.store(i, rc.P + kk * NQ + E + j) * zetaab[(ab * S + j) * L + l] +
                       d2P[kk * NQ + E + j] * map.z(i, j, l) +
                       os(i, cols.dp + (ad * S + kk) * NQ + E + j) * zeta[(bd * S + j) * L + l] +
                       os(i, cols.dp + (bd * S + kk) * NQ + E + j) * zeta[(ad * S + j) * L + l];
                }
                nz[kk] = v;
              }
              for (int kk = 0; kk < S; ++kk) zetaab[(ab * S + kk) * L + l] = nz[kk];
            }
            for (int kk = 0; kk < S; ++kk) {
              for (int e = 0; e < M.width; ++e) {
                const int l = map.base.slot(i, M.design_slot(i, e));
                if (l >= 0) zetaab[(ab * S + kk) * L + l] += d2P[kk * NQ + M.entry_predictor(e)] * M.design_value(i, e);
              }
              for (int t = 0; t < n_theta; ++t) {
                for (int c = 0; c < coefficient_row_size(rv, t); ++c) {
                  const coefficient_row_entry r = coefficient_row(rv, i, t, c);
                  const int l = map.base.slot(i, r.slot);
                  if (l >= 0) zetaab[(ab * S + kk) * L + l] += d2P[kk * NQ + E + S + t] * r.value;
                }
              }
            }
          }
        }

        for (int ad = 0; ad < A; ++ad) {
          for (int l = 0; l < L; ++l) {
            for (int kk = 0; kk < S; ++kk) {
              double v = 0.0;
              for (int j = 0; j < S; ++j) {
                v += rv.store(i, rc.P + kk * NQ + E + j) * zeta[(ad * S + j) * L + l] +
                     os(i, cols.dp + (ad * S + kk) * NQ + E + j) * map.z(i, j, l);
              }
              nz[kk] = v;
            }
            for (int kk = 0; kk < S; ++kk) zeta[(ad * S + kk) * L + l] = nz[kk];
          }
          for (int kk = 0; kk < S; ++kk) {
            for (int e = 0; e < M.width; ++e) {
              const int l = map.base.slot(i, M.design_slot(i, e));
              if (l >= 0)
                zeta[(ad * S + kk) * L + l] +=
                    os(i, cols.dp + (ad * S + kk) * NQ + M.entry_predictor(e)) * M.design_value(i, e);
            }
            for (int t = 0; t < n_theta; ++t) {
              for (int c = 0; c < coefficient_row_size(rv, t); ++c) {
                const coefficient_row_entry r = coefficient_row(rv, i, t, c);
                const int l = map.base.slot(i, r.slot);
                if (l >= 0) zeta[(ad * S + kk) * L + l] += os(i, cols.dp + (ad * S + kk) * NQ + E + S + t) * r.value;
              }
            }
          }
        }
      }
    }

    auto acc = tau_scatter.access();
    double kg[SC * NQC], at[NQC];
    for (int idx = 0; idx < S * L; ++idx) Gam[idx] = 0.0;
    for (int idx = 0; idx < A * S; ++idx) dl[idx] = 0.0;
    for (int idx = 0; idx < AA * S; ++idx) dlab[idx] = 0.0;

    for (int k = k1 - 1; k >= k0; --k) {
      const int i = rv.units(k);
      for (int q = 0; q < E; ++q)
        for (int l = 0; l < L; ++l) Kt[q * L + l] = 0.0;
      for (int e = 0; e < M.width; ++e) {
        const int l = map.base.slot(i, M.design_slot(i, e));
        if (l >= 0) Kt[M.entry_predictor(e) * L + l] += M.design_value(i, e);
      }
      for (int j = 0; j < S; ++j)
        for (int l = 0; l < L; ++l) Kt[(E + j) * L + l] = map.z(i, j, l);
      for (int t = 0; t < n_theta; ++t) {
        for (int l = 0; l < L; ++l) Kt[(E + S + t) * L + l] = 0.0;
        for (int c = 0; c < coefficient_row_size(rv, t); ++c) {
          const coefficient_row_entry r = coefficient_row(rv, i, t, c);
          const int l = map.base.slot(i, r.slot);
          if (l >= 0) Kt[(E + S + t) * L + l] += r.value;
        }
      }

      for (int kk = 0; kk < S; ++kk) {
        for (int p = 0; p < NQ; ++p) {
          double sum = 0.0;
          for (int l = 0; l < L; ++l) sum += Kt[p * L + l] * Gam[kk * L + l];
          kg[kk * NQ + p] = sum;
        }
      }

      for (int p = 0; p < NQ; ++p) {
        double v = os(i, cols.alpha + p);
        for (int j = 0; j < S; ++j) v += os(i, cols.Ms + j * NQ + p) * os(i, cols.mu + j);
        for (int kk = 0; kk < S; ++kk)
          for (int q = 0; q < NQ; ++q)
            v += os(i, cols.Phi2 + kk * cols.NQP + sorted_pair(p, q, NQ)) * kg[kk * NQ + q];
        at[p] = v;
      }

      for (int l = 0; l < L; ++l) {
        double sum = 0.0;
        for (int p = 0; p < NQ; ++p) sum += Kt[p * L + l] * at[p];
        acc(map.base.global(i, l)) += sum;
      }

      for (int l = 0; l < L; ++l) {
        for (int j = 0; j < S; ++j) {
          double v = os(i, cols.gamma + j * cols.L + l);
          for (int kk = 0; kk < S; ++kk) v += Gam[kk * L + l] * rv.store(i, rc.P + kk * NQ + E + j);
          nz[j] = v;
        }
        for (int j = 0; j < S; ++j) Gam[j * L + l] = nz[j];
      }

      if (A > 0) {
        for (int ad = 0; ad < A; ++ad)
          for (int kk = 0; kk < S; ++kk) os(i, cols.dlam + ad * S + kk) = dl[ad * S + kk];
        for (int ab = 0; ab < AA; ++ab)
          for (int kk = 0; kk < S; ++kk) os(i, cols.dlamab + ab * S + kk) = dlab[ab * S + kk];

        // Update dlab before dl: it reads the old dl.
        for (int ad = 0; ad < A; ++ad) {
          for (int bd = ad; bd < A; ++bd) {
            const int ab = packed_pair(ad, bd, A);
            for (int j = 0; j < S; ++j) {
              double v = os(i, cols.e + ab * S + j);
              for (int kk = 0; kk < S; ++kk) {
                v += dl[bd * S + kk] * os(i, cols.dp + (ad * S + kk) * NQ + E + j) +
                     os(i, cols.dp + (bd * S + kk) * NQ + E + j) * dl[ad * S + kk] +
                     rv.store(i, rc.P + kk * NQ + E + j) * dlab[ab * S + kk];
              }
              for (int jp = 0; jp < S; ++jp) v += os(i, cols.Ms + j * NQ + E + jp) * os(i, cols.sig + ab * S + jp);
              nz[j] = v;
            }
            for (int j = 0; j < S; ++j) dlab[ab * S + j] = nz[j];
          }
        }

        for (int ad = 0; ad < A; ++ad) {
          for (int j = 0; j < S; ++j) {
            double v = 0.0;
            for (int p = 0; p < NQ; ++p) v += os(i, cols.Ms + j * NQ + p) * os(i, cols.k + ad * NQ + p);
            for (int kk = 0; kk < S; ++kk) v += rv.store(i, rc.P + kk * NQ + E + j) * dl[ad * S + kk];
            nz[j] = v;
          }
          for (int j = 0; j < S; ++j) dl[ad * S + j] = nz[j];
        }
      }
    }
  };
  return recursion_outer_launch<recursion_vector_outer_series_doubles(NQC, SC, LC, AC)>(
      "laplace::engine::recursion_vector_outer_series", map.base.M, map.base.rv.n_series,
      recursion_vector_outer_series_doubles(NQ, S, Lw, cols.A), Lw <= LC && Ll <= LC && cols.A <= AC,
      map.base.M.n_coordinates(), body);
}

// Pass V4: per-unit accumulation of T[v_a] (at lo.third_direction(a) + pos) and q_ab (at lo.fourth_pair(ab)).
template <int E, bool Joint, class SV>
row_accumulator_route vector_outer_final_pass(const vector_outer_slot_map& map,
                                              const Kokkos::View<const double*, row_model_view::mem>& Hi,
                                              const recursion_vector_outer_columns& cols, const ostore& os,
                                              const outer_pass_layout& lo, SV& sv) {
  constexpr int LC = row_stack_local_capacity;
  constexpr int AC = row_outer_stack_direction_capacity;
  constexpr int SC = vector_outer_caps<E, Joint>::type::SC;
  constexpr int NQC = vector_outer_caps<E, Joint>::type::NQC;
  const int S = map.S;
  const int n_theta = map.base.rv.n_terms;
  const int NQ = cols.NQ;
  const int NQP = cols.NQP;
  const int Ll = map.base.M.n_local();
  const int Lw = map.base.rv.crossed ? map.base.rv.max_slots : Ll;
  const auto body = LAPLACE_KERNEL_LAMBDA(const int i, double* ws) {
    auto acc = sv.access();
    const row_model_view& M = map.base.M;
    const recursion_view& rv = map.base.rv;
    const int L = map.base.width(i);
    const int A = cols.A;
    double* const Kt = ws;
    double* const W = Kt + NQ * L;
    double* const kme = W + L * L;
    double* const dM = kme + S * L;
    double* const wzeta = dM + A * NQP;
    double* const y = wzeta + A * S * L;
    double* const tmp_mk = y + A * S * NQ;

    for (int q = 0; q < E; ++q)
      for (int l = 0; l < L; ++l) Kt[q * L + l] = 0.0;
    for (int e = 0; e < M.width; ++e) {
      const int l = map.base.slot(i, M.design_slot(i, e));
      if (l >= 0) Kt[M.entry_predictor(e) * L + l] += M.design_value(i, e);
    }
    for (int j = 0; j < S; ++j)
      for (int l = 0; l < L; ++l) Kt[(E + j) * L + l] = map.z(i, j, l);
    for (int t = 0; t < n_theta; ++t) {
      for (int l = 0; l < L; ++l) Kt[(E + S + t) * L + l] = 0.0;
      for (int c = 0; c < coefficient_row_size(rv, t); ++c) {
        const coefficient_row_entry r = coefficient_row(rv, i, t, c);
        const int l = map.base.slot(i, r.slot);
        if (l >= 0) Kt[(E + S + t) * L + l] += r.value;
      }
    }

    for (int r = 0; r < L; ++r)
      for (int c = 0; c <= r; ++c) {
        const int pos = map.base.position(i, r, c);
        const double v = pos >= 0 ? Hi(pos) : 0.0;
        W[r * L + c] = v;
        W[c * L + r] = v;
      }

    for (int j = 0; j < S; ++j) {
      for (int l = 0; l < L; ++l) {
        double s = 0.0;
        for (int p = 0; p < NQ; ++p) s += Kt[p * L + l] * os(i, cols.Ms + j * NQ + p);
        kme[j * L + l] = s;
      }
    }

    for (int ad = 0; ad < A; ++ad) {
      for (int q = 0; q < NQP; ++q) {
        double v = os(i, cols.Dp + ad * NQP + q);
        for (int kk = 0; kk < S; ++kk) v += os(i, cols.dlam + ad * S + kk) * os(i, cols.Phi2 + kk * NQP + q);
        dM[ad * NQP + q] = v;
      }

      for (int p = 0; p < NQ; ++p)
        for (int c = 0; c < L; ++c) {
          double s = 0.0;
          for (int q = 0; q < NQ; ++q) s += dM[ad * NQP + sorted_pair(p, q, NQ)] * Kt[q * L + c];
          tmp_mk[p * L + c] = s;
        }

      const int td = lo.third_direction(ad);
      for (int r = 0; r < L; ++r)
        for (int c = 0; c <= r; ++c) {
          const int pos = map.base.position(i, r, c);
          if (pos >= 0) {
            double kdk = 0.0;
            for (int p = 0; p < NQ; ++p) kdk += Kt[p * L + r] * tmp_mk[p * L + c];
            double zk = 0.0;
            for (int j = 0; j < S; ++j)
              zk += os(i, cols.zeta + (ad * S + j) * cols.L + r) * kme[j * L + c] +
                    kme[j * L + r] * os(i, cols.zeta + (ad * S + j) * cols.L + c);
            acc(td + pos) += kdk + zk;
          }
        }

      for (int j = 0; j < S; ++j) {
        for (int l = 0; l < L; ++l) {
          double s = 0.0;
          for (int m = 0; m < L; ++m) s += W[l * L + m] * os(i, cols.zeta + (ad * S + j) * cols.L + m);
          wzeta[(ad * S + j) * L + l] = s;
        }
        for (int p = 0; p < NQ; ++p) {
          double s = 0.0;
          for (int l = 0; l < L; ++l) s += Kt[p * L + l] * wzeta[(ad * S + j) * L + l];
          y[(ad * S + j) * NQ + p] = s;
        }
      }
    }

    for (int ad = 0; ad < A; ++ad) {
      for (int bd = ad; bd < A; ++bd) {
        const int ab = packed_pair(ad, bd, A);
        double qab = os(i, cols.c4 + ab) + os(i, cols.gz + ab);
        for (int j = 0; j < S; ++j) qab += os(i, cols.sig + ab * S + j) * os(i, cols.alpha + E + j);
        for (int kk = 0; kk < S; ++kk) {
          qab += os(i, cols.dlamab + ab * S + kk) * os(i, cols.beta + kk) +
                 os(i, cols.dlam + ad * S + kk) * os(i, cols.phib + bd * S + kk) +
                 os(i, cols.dlam + bd * S + kk) * os(i, cols.phib + ad * S + kk);
        }
        double zwz_term = 0.0;
        for (int j = 0; j < S; ++j) {
          for (int jp = 0; jp < S; ++jp) {
            double zwz = 0.0;
            for (int l = 0; l < L; ++l)
              zwz += os(i, cols.zeta + (ad * S + j) * cols.L + l) * wzeta[(bd * S + jp) * L + l];
            zwz_term += os(i, cols.Ms + j * NQ + E + jp) * zwz;
          }
        }
        double my_term = 0.0;
        for (int j = 0; j < S; ++j) {
          for (int p = 0; p < NQ; ++p) {
            const int pe = sorted_pair(p, E + j, NQ);
            my_term +=
                dM[bd * NQP + pe] * y[(ad * S + j) * NQ + p] + dM[ad * NQP + pe] * y[(bd * S + j) * NQ + p];
          }
        }
        qab += 2.0 * zwz_term + 2.0 * my_term;
        acc(lo.fourth_pair(ab)) += qab;
      }
    }
  };
  return recursion_outer_launch<recursion_vector_outer_final_doubles(NQC, SC, LC, AC)>(
      "laplace::engine::recursion_vector_outer_final", map.base.M, map.base.M.n,
      recursion_vector_outer_final_doubles(NQ, S, Lw, cols.A), Lw <= LC && Ll <= LC && cols.A <= AC,
      map.base.M.n_coordinates(), body);
}

// Launches passes V0, V1, V2-V3 and V4 for either gas_pq (Joint == false) or gas_joint (Joint == true).
template <class D, int E, bool Joint>
void vector_outer_recursive_run(const row_model_view& M, const recursion_view& rv, const vector_outer_slot_map& map,
                                const D& instance, const xview& x,
                                const Kokkos::View<const double*, row_model_view::mem>& Hi, const outer_matrix_view& V,
                                int A, const recursion_vector_outer_columns& cols, const row_model_view::dview& acc) {
  bool any_scratch = false;
  if (rv.crossed && vector_outer_state_rows_pass<E, Joint>(map) == row_accumulator_route::scratch) any_scratch = true;
  ostore os("laplace::engine::recursion_vector_outer_store", M.n, cols.total);
  const row_accumulator_route r_unit =
      A > 0 ? vector_outer_unit_pass<D, E, true, Joint>(map, instance, x, Hi, V, A, cols, os)
            : vector_outer_unit_pass<D, E, false, Joint>(map, instance, x, Hi, V, 0, cols, os);
  if (r_unit == row_accumulator_route::scratch) any_scratch = true;
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  SV sv(acc);
  if (vector_outer_series_pass<E, Joint>(map, V, cols, os, sv) == row_accumulator_route::scratch) any_scratch = true;
  if (A > 0) {
    const outer_pass_layout lo{M.n_coordinates(), A, M.information_size};
    if (vector_outer_final_pass<E, Joint>(map, Hi, cols, os, lo, sv) == row_accumulator_route::scratch)
      any_scratch = true;
  }
  M.outer_route_taken = any_scratch ? row_accumulator_route::scratch : row_accumulator_route::stack;
  Kokkos::Experimental::contribute(acc, sv);
}

// The order-3 (A == 0) and order-4 (A > 0) outer pass of a gas_pq or gas_joint recursive model (nested or crossed
// route) for distrib D at E predictors: tau into acc[0 .. N) and, when A > 0, T[v_a] and q_ab at their
// outer_pass_layout offsets.
template <class D, int E>
void vector_outer_recursive_at(const row_model& m, const D& instance, const xview& x,
                               const Kokkos::View<const double*, row_model_view::mem>& Hi, const outer_matrix_view& V,
                               int A, const row_model_view::dview& acc) {
  const row_model_view& M = m.view;
  const recursion_view& rv = m.rec;
  const int S = rv.n_states;
  const int n_th = rv.n_terms;
  const int Lw = rv.crossed ? rv.max_slots : M.n_local();
  const recursion_vector_outer_columns cols(E, S, n_th, Lw, A);
  Kokkos::View<int*, Kokkos::HostSpace> h_sb, h_units, h_slb;
  std::size_t ztotal = 0;
  if (rv.crossed) {
    h_sb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rv.series_begin);
    h_units = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rv.units);
    h_slb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rv.slot_begin);
    for (int s = 0; s < rv.n_series; ++s) {
      const std::size_t ts = static_cast<std::size_t>(h_sb(s + 1) - h_sb(s));
      const std::size_t ms = static_cast<std::size_t>(h_slb(s + 1) - h_slb(s));
      ztotal += static_cast<std::size_t>(S) * ts * ms;
    }
  }
  std::size_t need = sizeof(double) * static_cast<std::size_t>(M.n) * static_cast<std::size_t>(cols.total);
  if (rv.crossed) need += sizeof(double) * ztotal + sizeof(double) * 2 * static_cast<std::size_t>(M.n);
  const std::size_t have = detail_scratch::memory_figure(m.scratch_memory_limit, m.n_coordinates());
  if (need > have)
    throw std::invalid_argument(
        std::string("assemble_outer_row_model: the ") + (A > 0 ? "order-4" : "order-3") +
        " recursion outer store needs " + std::to_string(need) + " bytes (" + detail_scratch::megabytes(need) +
        ") and " + (m.scratch_memory_limit > 0 ? "the scratch_memory_limit is " : "the device has ") +
        std::to_string(have) + " bytes (" + detail_scratch::megabytes(have) + ")");
  vector_outer_slot_map map;
  map.base.M = M;
  map.base.rv = rv;
  map.S = S;
  map.Zcol = recursion_store_columns(E, S, n_th, M.n_local(), rv.n_levels).Z;
  if (rv.crossed) {
    Kokkos::View<int*, Kokkos::HostSpace> h_ser("laplace::engine::recursion_vector_outer_series_of", M.n);
    Kokkos::View<int*, Kokkos::HostSpace> h_zoff("laplace::engine::recursion_vector_outer_zoff", M.n);
    int zbase = 0;
    for (int s = 0; s < rv.n_series; ++s) {
      const int k0 = h_sb(s);
      const int k1 = h_sb(s + 1);
      const int ms = h_slb(s + 1) - h_slb(s);
      for (int k = k0; k < k1; ++k) {
        const int i = h_units(k);
        h_ser(i) = s;
        h_zoff(i) = zbase + (k - k0) * ms * S;
      }
      zbase += (k1 - k0) * ms * S;
    }
    map.base.series_of = Kokkos::create_mirror_view_and_copy(row_model_view::mem(), h_ser);
    map.base.zoff = Kokkos::create_mirror_view_and_copy(row_model_view::mem(), h_zoff);
    map.base.zr =
        row_model_view::dview("laplace::engine::recursion_vector_outer_zr", ztotal > 0 ? ztotal : std::size_t{1});
  }
  (void)vector_path_pass<D, E>(M, rv, instance, x);
  vector_step_gradient_pass<D, E>(M, rv, instance, x);
  vector_forward_backward_pass<E>(M, rv, !rv.crossed, true);
  if constexpr (chain_only_v<D>) {
    vector_outer_recursive_run<D, E, true>(M, rv, map, instance, x, Hi, V, A, cols, acc);
  } else if (rv.step == 2 || rv.step == 4 || rv.has_term_values) {
    vector_outer_recursive_run<D, E, true>(M, rv, map, instance, x, Hi, V, A, cols, acc);
  } else {
    vector_outer_recursive_run<D, E, false>(M, rv, map, instance, x, Hi, V, A, cols, acc);
  }
}

template <class D>
void vector_outer_recursive(const row_model& m, const D& instance, const xview& x,
                            const Kokkos::View<const double*, row_model_view::mem>& Hi, const outer_matrix_view& V,
                            int A, const row_model_view::dview& acc) {
  at_predictor_count<D>(m.view.R, [&](auto e) { vector_outer_recursive_at<D, decltype(e)::value>(m, instance, x, Hi, V, A, acc); });
}

}  // namespace laplace::engine::detail_recursion
