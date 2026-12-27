#pragma once

// The terms of the outer pass V1 (recursion_vector_outer.hpp) that the K-state chain (recursion_step_kind::regime,
// regime_step_type) adds to those of the joint layout. The step Phi_k(w) reads the inputs w = (a, theta), with
// a_0 .. a_S the shifted log terms and derivatives in the n = S + KS inputs (a_m for m != c, theta), a_c the largest
// term, held; input j is a_m - a_c = (z_m - z_c) + g_j where z (z_S = 0) and theta are leaves and
// g_j = log f_m - log f_c (m = regimek_input_state(j, c)) are functions of the predictor
// leaves with derivatives du, hu (H_j), u3, u4. By the chain rule (Faa di Bruno) the leaf derivatives of Phi_k are
//   order 2: J' f2 J + f1 . H
//   order 3: f3[J, J, J] + 3 sym f2[J, H] + f1 . T
//   order 4: f4[J, J, J, J] + 6 sym f3[J, J, H] + 3 sym f2[H, H] + 4 sym f2[J, T] + f1 . Q
// with J = da/dq (n x NQ) the leaf map of the n derivative inputs. The joint helpers (joint_leaf_d3_*,
// joint_leaf_d4_trace) already give the f1 terms (cu = f1 over the g_j) and the f2 terms with one factor H or T on
// a g_j, when their vectors v_j are v_j = J' f2[., j]; this header adds the f3 and f4 terms, the f2[H, H] terms of
// the order-4 trace, and the f2 term of the order-3 matrix whose two free leaves are both predictor leaves. The
// derivatives of orders 3 and 4 are streamed from regimek_entry one sorted tuple at a time into the contractions
// that use them:
//   F3G_k[i]       = sum_{jl} f3_k[i, j, l] G_jl,  G = J B J'
//   M3v_k[a][i][j] = sum_l f3_k[i, j, l] v_a[l],    v_a = J x_a (x_a the leaf vector of direction a)
//   F4G[i][j]      = sum_k lam_k sum_{lm} f4_k[i, j, l, m] G_lm
// The arrays with one entry per direction are in the unit's workspace, so the number of directions has no limit.

#include <laplace/engine/detail/recursion_vector_passes.hpp>

#include <laplace/engine/recursion_step.hpp>

namespace laplace::engine::detail_recursion {

// the regime terms of pass V1 are compiled only in the joint layout over a finite mixture of 2 to 4 components
template <class D, bool Joint>
inline constexpr bool regime_outer_v = Joint && regime_mixture_states<D>() > 0;

// the K that sizes regime_outer_work<E, K> (2 when D is not such a mixture; the work is then not declared)
template <class D>
constexpr int regime_work_states() {
  return regime_mixture_states<D>() > 0 ? regime_mixture_states<D>() : 2;
}

// The doubles of the three arrays of regime_outer_work that depend on the number of directions A, at K states; 0 for
// K < 2 (a recursion that is not a chain)
LAPLACE_HD constexpr int regime_direction_doubles(int K, int A) {
  if (K < 2) return 0;
  const int n = (K - 1) + K * (K - 1);
  return A * n + K * A * n * n;
}

// sized by the mixture's K (2 to 4): N = S + KS step derivative inputs, S = K - 1 outputs
template <int E, int K>
struct regime_outer_work {
  static constexpr int SK = K - 1;
  static constexpr int N = SK + K * SK;  // 3, 8, 15 at K = 2, 3, 4
  static constexpr int NQC = joint_caps<E>::NQC;
  static constexpr int UC = joint_caps<E>::UC;
  int n = 0, S = 0, NQ = 0, A = 0;
  double J[N * NQC];               // J[i * NQ + a]
  double F2[SK][N * N];             // f2_k dense
  double F2lam[N * N];             // sum_k lam_k f2_k
  double vk[SK][UC * NQC];          // v_j of output k: J' f2_k[., j]
  double vlam[UC * NQC];           // sum_k lam_k vk[k]
  double G[N * N];                 // J B J'
  double h[UC];                    // tr(B H_j)
  double F3G[SK][N], F3Glam[N];
  double F4G[N * N];
  // sized by the pass's directions, in the unit's workspace (regime_direction_doubles(K, A) doubles)
  double* vdir = nullptr;    // J x_d at vdir + d * n
  double* M3v = nullptr;     // M3v_k[d] (n x n) at M3v + (k * A + d) * n * n
  double* M3vlam = nullptr;  // sum_k lam_k M3v_k[d] (n x n) at M3vlam + d * n * n
};

// J, f2 per output, vk and vlam
template <int E, int K>
LAPLACE_HD void regime_outer_begin(const recursion_view& rv, const double* w, const double* du, const double* lam,
                                   regime_outer_work<E, K>& rw) {
  constexpr int N = regime_outer_work<E, K>::N;
  constexpr int N2 = N * (N + 1) / 2;
  const int S = rv.n_states, n = regime_step_type::n_step_inputs(S + 1);
  const int n_theta = rv.n_terms, NQ = E + S + n_theta, nt = n * (n + 1) / 2;
  rw.n = n, rw.S = S, rw.NQ = NQ;
  for (int q = 0; q < n * NQ; ++q) rw.J[q] = 0.0;
  const int held = detail_regime::regimek_held(S + 1, w);
  for (int i = 0; i < S; ++i) {
    for (int l = 0; l < S; ++l) rw.J[i * NQ + E + l] = regime_input_dz(i, l, held);
    for (int a = 0; a < NQ; ++a) {
      const int ca = joint_leaf_predictor(a, E, rv);
      if (ca >= 0) rw.J[i * NQ + a] += du[i * E + ca];
    }
  }
  for (int e = 0; e < n_theta; ++e) rw.J[(S + e) * NQ + E + S + e] = 1.0;
  double f2[regime_outer_work<E, K>::SK * N2];
  regime_step_type::d2(S + 1, w, f2);
  for (int q = 0; q < n * n; ++q) rw.F2lam[q] = 0.0;
  for (int k = 0; k < S; ++k)
    for (int i = 0; i < n; ++i)
      for (int j = i; j < n; ++j) {
        const double v = f2[k * nt + packed_pair(i, j, n)];
        rw.F2[k][i * n + j] = rw.F2[k][j * n + i] = v;
        rw.F2lam[i * n + j] += lam[k] * v;
        if (j != i) rw.F2lam[j * n + i] += lam[k] * v;
      }
  for (int j = 0; j < S; ++j)
    for (int a = 0; a < NQ; ++a) {
      double sl = 0.0;
      for (int k = 0; k < S; ++k) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += rw.F2[k][i * n + j] * rw.J[i * NQ + a];
        rw.vk[k][j * NQ + a] = s;
        sl += lam[k] * s;
      }
      rw.vlam[j * NQ + a] = sl;
    }
}

// Phi2_k (packed over the NQ leaves) = sum_j f1_k[S + j] H_j + J' f2_k J (f1 in the expanded layout, n_in = 2S + KS)
template <int E, int K>
LAPLACE_HD void regime_leaf_d2(const recursion_view& rv, const regime_outer_work<E, K>& rw, const double* f1, int k,
                               const double* hu, double* Phi2) {
  constexpr int NP = E * (E + 1) / 2;
  const int n = rw.n, S = rw.S, NQ = rw.NQ, n_in = 2 * S + rv.n_terms;
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    for (int b = a; b < NQ; ++b) {
      const int cb = joint_leaf_predictor(b, E, rv);
      double v = 0.0;
      if (ca >= 0 && cb >= 0) {
        const int cab = sorted_pair(ca, cb, E);
        for (int j = 0; j < S; ++j) v += f1[k * n_in + S + j] * hu[j * NP + cab];
      }
      for (int i = 0; i < n; ++i) {
        const double ja = rw.J[i * NQ + a];
        if (ja == 0.0) continue;
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += rw.F2[k][i * n + j] * rw.J[j * NQ + b];
        v += ja * s;
      }
      Phi2[packed_pair(a, b, NQ)] = v;
    }
  }
}

// x' H_j y over the predictor leaves
template <int E>
LAPLACE_HD double regime_hxy(const recursion_view& rv, int NQ, const double* hu_j, const double* x, const double* y) {
  double s = 0.0;
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca < 0 || x[a] == 0.0) continue;
    for (int b = 0; b < NQ; ++b) {
      const int cb = joint_leaf_predictor(b, E, rv);
      if (cb >= 0) s += x[a] * hu_j[sorted_pair(ca, cb, E)] * y[b];
    }
  }
  return s;
}

// (H_j x) on the NQ leaves (zero off the predictor leaves)
template <int E>
LAPLACE_HD void regime_hx(const recursion_view& rv, int NQ, const double* hu_j, const double* x, double* out) {
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    double s = 0.0;
    if (ca >= 0)
      for (int b = 0; b < NQ; ++b) {
        const int cb = joint_leaf_predictor(b, E, rv);
        if (cb >= 0) s += hu_j[sorted_pair(ca, cb, E)] * x[b];
      }
    out[a] = s;
  }
}

// G = J B J', h_j = tr(B H_j), vdir[a] = J x_a; then the order-3 entries streamed into F3G and (A > 0) M3v, and,
// when with4, the order-4 entries into F4G
template <int E, int K>
LAPLACE_HD void regime_outer_stream(const recursion_view& rv, const double* w, const double* B, const double* hu,
                                    const double* lam, const double* X, int A, bool with4, regime_outer_work<E, K>& rw,
                                    double* directions) {
  constexpr int NP = E * (E + 1) / 2;
  const int n = rw.n, S = rw.S, NQ = rw.NQ;
  rw.A = A;
  rw.vdir = directions;
  rw.M3v = rw.vdir + A * n;
  rw.M3vlam = rw.M3v + S * A * n * n;
  for (int i = 0; i < n; ++i) {
    double JB[joint_caps<E>::NQC];
    for (int b = 0; b < NQ; ++b) {
      double s = 0.0;
      for (int a = 0; a < NQ; ++a) s += rw.J[i * NQ + a] * B[a * NQ + b];
      JB[b] = s;
    }
    for (int j = 0; j < n; ++j) {
      double s = 0.0;
      for (int b = 0; b < NQ; ++b) s += JB[b] * rw.J[j * NQ + b];
      rw.G[i * n + j] = s;
    }
  }
  for (int j = 0; j < S; ++j) {
    double s = 0.0;
    for (int a = 0; a < NQ; ++a) {
      const int ca = joint_leaf_predictor(a, E, rv);
      if (ca < 0) continue;
      for (int b = 0; b < NQ; ++b) {
        const int cb = joint_leaf_predictor(b, E, rv);
        if (cb >= 0) s += B[a * NQ + b] * hu[j * NP + sorted_pair(ca, cb, E)];
      }
    }
    rw.h[j] = s;
  }
  for (int d = 0; d < A; ++d)
    for (int i = 0; i < n; ++i) {
      double s = 0.0;
      for (int a = 0; a < NQ; ++a) s += rw.J[i * NQ + a] * X[d * NQ + a];
      rw.vdir[d * n + i] = s;
    }
  for (int i = 0; i < n; ++i) rw.F3Glam[i] = 0.0;
  for (int d = 0; d < A; ++d)
    for (int q = 0; q < n * n; ++q) rw.M3vlam[d * n * n + q] = 0.0;
  for (int q = 0; q < n * n; ++q) rw.F4G[q] = 0.0;
  const detail_regime::regimek_parts r = detail_regime::regimek_prepare(S + 1, w, with4 ? 4 : 3);
  for (int k = 0; k < S; ++k) {
    for (int i = 0; i < n; ++i) rw.F3G[k][i] = 0.0;
    for (int d = 0; d < A; ++d)
      for (int q = 0; q < n * n; ++q) rw.M3v[(k * A + d) * n * n + q] = 0.0;
    int t[3] = {0, 0, 0};
    for (;;) {
      const double f = detail_regime::regimek_entry(r, k, t, 3);
      // every ordered triple of the multiset t, once: the 6 position orders, each weighted by 1 / (prod mult!)
      const double wgt = 1.0 / ((t[0] == t[1] ? 2.0 : 1.0) * (t[1] == t[2] ? (t[0] == t[1] ? 3.0 : 2.0) : 1.0));
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
          if (b == a) continue;
          const int c = 3 - a - b;
          const int i0 = t[a], i1 = t[b], i2 = t[c];
          const double fw = f * wgt;
          rw.F3G[k][i0] += fw * rw.G[i1 * n + i2];
          for (int d = 0; d < A; ++d) rw.M3v[(k * A + d) * n * n + i0 * n + i1] += fw * rw.vdir[d * n + i2];
        }
      int j = 2;
      while (j >= 0 && t[j] == n - 1) --j;
      if (j < 0) break;
      ++t[j];
      for (int l = j + 1; l < 3; ++l) t[l] = t[j];
    }
    for (int i = 0; i < n; ++i) rw.F3Glam[i] += lam[k] * rw.F3G[k][i];
    for (int d = 0; d < A; ++d)
      for (int q = 0; q < n * n; ++q) rw.M3vlam[d * n * n + q] += lam[k] * rw.M3v[(k * A + d) * n * n + q];
  }
  if (!with4) return;
  int t[4] = {0, 0, 0, 0};
  for (;;) {
    double f = 0.0;
    for (int k = 0; k < S; ++k) f += lam[k] * detail_regime::regimek_entry(r, k, t, 4);
    // 1 / prod mult! over the runs of the sorted tuple
    double mult = 1.0;
    int run = 1;
    for (int l = 1; l <= 4; ++l) {
      if (l < 4 && t[l] == t[l - 1]) {
        ++run;
      } else {
        for (int c = 2; c <= run; ++c) mult *= c;
        run = 1;
      }
    }
    const double fw = f / mult;
    for (int a = 0; a < 4; ++a)
      for (int b = 0; b < 4; ++b) {
        if (b == a) continue;
        for (int c = 0; c < 4; ++c) {
          if (c == a || c == b) continue;
          const int d = 6 - a - b - c;
          rw.F4G[t[a] * n + t[b]] += fw * rw.G[t[c] * n + t[d]];
        }
      }
    int j = 3;
    while (j >= 0 && t[j] == n - 1) --j;
    if (j < 0) break;
    ++t[j];
    for (int l = j + 1; l < 4; ++l) t[l] = t[j];
  }
}

// out[a] += sum_i J[i][a] y[i]
template <int E, int K>
LAPLACE_HD void regime_add_jt(const regime_outer_work<E, K>& rw, const double* y, double* out) {
  for (int a = 0; a < rw.NQ; ++a) {
    double s = 0.0;
    for (int i = 0; i < rw.n; ++i) s += rw.J[i * rw.NQ + a] * y[i];
    out[a] += s;
  }
}

// Dp[d] (packed NQP) += J' M3vlam[d] J + sum_j (v_j[a] (H_j x_d)[b] + v_j[b] (H_j x_d)[a]) on predictor pairs
template <int E, int K>
LAPLACE_HD void regime_add_matrix(const recursion_view& rv, const regime_outer_work<E, K>& rw, const double* hu, int d,
                                  const double* x, double* Dp) {
  constexpr int NP = E * (E + 1) / 2;
  constexpr int NQC = joint_caps<E>::NQC;
  const int n = rw.n, S = rw.S, NQ = rw.NQ;
  double T[regime_outer_work<E, K>::N * NQC];
  for (int i = 0; i < n; ++i)
    for (int b = 0; b < NQ; ++b) {
      double s = 0.0;
      for (int j = 0; j < n; ++j) s += rw.M3vlam[d * n * n + i * n + j] * rw.J[j * NQ + b];
      T[i * NQ + b] = s;
    }
  double hx[joint_caps<E>::UC][NQC];
  for (int j = 0; j < S; ++j) regime_hx<E>(rv, NQ, hu + j * NP, x, hx[j]);
  for (int a = 0; a < NQ; ++a) {
    const bool pa = joint_leaf_predictor(a, E, rv) >= 0;
    for (int b = a; b < NQ; ++b) {
      double s = 0.0;
      for (int i = 0; i < n; ++i) s += rw.J[i * NQ + a] * T[i * NQ + b];
      if (pa && joint_leaf_predictor(b, E, rv) >= 0)
        for (int j = 0; j < S; ++j) s += rw.vlam[j * NQ + a] * hx[j][b] + rw.vlam[j * NQ + b] * hx[j][a];
      Dp[packed_pair(a, b, NQ)] += s;
    }
  }
}

// out[r] += sum_j v_j[r] h_j on the predictor leaves r: joint_leaf_d3_trace sets those entries without the term of
// f2[J, H] whose H takes the trace, which is zero when v lives off the predictor leaves (gas_joint) and not here
template <int E, int K>
LAPLACE_HD void regime_add_trace(const recursion_view& rv, const regime_outer_work<E, K>& rw, const double* v,
                                 double* out) {
  for (int r = 0; r < rw.NQ; ++r) {
    if (joint_leaf_predictor(r, E, rv) < 0) continue;
    double s = 0.0;
    for (int j = 0; j < rw.S; ++j) s += v[j * rw.NQ + r] * rw.h[j];
    out[r] += s;
  }
}

// out (NQ) += J' (M3v_k[d] y), y = J x_e: the f3 term of P3kk_k for the pair (d, e); and, on the predictor leaves r,
// the term sum_j vk_j[r] (x_d' H_j x_e) that joint_leaf_d3_pair leaves out there (as in regime_add_trace)
template <int E, int K>
LAPLACE_HD void regime_add_pair(const recursion_view& rv, const regime_outer_work<E, K>& rw, const double* hu,
                                const double* X, int k, int d, int e, double* out) {
  constexpr int NP = E * (E + 1) / 2;
  const int n = rw.n, NQ = rw.NQ;
  double hde[joint_caps<E>::UC];
  for (int j = 0; j < rw.S; ++j) hde[j] = regime_hxy<E>(rv, NQ, hu + j * NP, X + d * NQ, X + e * NQ);
  for (int r = 0; r < NQ; ++r) {
    if (joint_leaf_predictor(r, E, rv) < 0) continue;
    double s = 0.0;
    for (int j = 0; j < rw.S; ++j) s += rw.vk[k][j * NQ + r] * hde[j];
    out[r] += s;
  }
  double y[regime_outer_work<E, K>::N];
  for (int i = 0; i < n; ++i) {
    double s = 0.0;
    for (int j = 0; j < n; ++j) s += rw.M3v[(k * rw.A + d) * n * n + i * n + j] * rw.vdir[e * n + j];
    y[i] = s;
  }
  regime_add_jt<E>(rw, y, out);
}

// The regime terms of c4 for the pair (d, e): f4[v_d, v_e, G] + f3 terms + f2[H, H] terms (all lam-weighted)
template <int E, int K>
LAPLACE_HD double regime_c4(const recursion_view& rv, const regime_outer_work<E, K>& rw, const double* hu,
                            const double* B, const double* X, int d, int e) {
  constexpr int NP = E * (E + 1) / 2;
  constexpr int NQC = joint_caps<E>::NQC;
  constexpr int UC = joint_caps<E>::UC;
  const int n = rw.n, S = rw.S, NQ = rw.NQ;
  const double* xd = X + d * NQ;
  const double* xe = X + e * NQ;
  const double* vd = rw.vdir + d * n;
  const double* ve = rw.vdir + e * n;
  double c = 0.0;
  // f4[v_d, v_e, G]
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) c += vd[i] * rw.F4G[i * n + j] * ve[j];
  double hde[UC], Hxd[UC][NQC], Hxe[UC][NQC];
  for (int j = 0; j < S; ++j) {
    hde[j] = regime_hxy<E>(rv, NQ, hu + j * NP, xd, xe);
    regime_hx<E>(rv, NQ, hu + j * NP, xd, Hxd[j]);
    regime_hx<E>(rv, NQ, hu + j * NP, xe, Hxe[j]);
  }
  // f3: G_ij (x_d' H_l x_e), v_d v_e h_l, 2 v_e (J_j B H_l x_d), 2 v_d (J_j B H_l x_e)
  for (int l = 0; l < S; ++l) c += rw.F3Glam[l] * hde[l];
  for (int l = 0; l < S; ++l) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += rw.M3vlam[d * n * n + i * n + l] * ve[i];
    c += s * rw.h[l];
  }
  for (int l = 0; l < S; ++l) {
    // BH_l x_d, BH_l x_e on the NQ leaves
    double BHd[NQC], BHe[NQC];
    for (int a = 0; a < NQ; ++a) {
      double sd = 0.0, se = 0.0;
      for (int b = 0; b < NQ; ++b) sd += B[a * NQ + b] * Hxd[l][b], se += B[a * NQ + b] * Hxe[l][b];
      BHd[a] = sd, BHe[a] = se;
    }
    for (int j = 0; j < n; ++j) {
      double xjd = 0.0, xje = 0.0;  // J_j B H_l x_d, J_j B H_l x_e
      for (int a = 0; a < NQ; ++a) xjd += rw.J[j * NQ + a] * BHd[a], xje += rw.J[j * NQ + a] * BHe[a];
      c += 2.0 * rw.M3vlam[e * n * n + j * n + l] * xjd + 2.0 * rw.M3vlam[d * n * n + j * n + l] * xje;
    }
  }
  // f2[H, H]: (x_d' H_i x_e) h_j + 2 (H_i x_d)' B (H_j x_e), i, j over the inputs of the log terms
  for (int i = 0; i < S; ++i)
    for (int j = 0; j < S; ++j) {
      const double f = rw.F2lam[i * n + j];
      if (f == 0.0) continue;
      double hbh = 0.0;
      for (int a = 0; a < NQ; ++a) {
        if (Hxd[i][a] == 0.0) continue;
        double s = 0.0;
        for (int b = 0; b < NQ; ++b) s += B[a * NQ + b] * Hxe[j][b];
        hbh += Hxd[i][a] * s;
      }
      c += f * (hde[i] * rw.h[j] + 2.0 * hbh);
    }
  return c;
}

}  // namespace laplace::engine::detail_recursion
