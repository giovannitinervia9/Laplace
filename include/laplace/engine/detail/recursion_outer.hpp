#pragma once

// Order-3 and order-4 outer passes of a recursive model on the nested and crossed routes
// (row_reduction_kind::recursion). For F(x) = -sum_t l_t(q_t(x)), a symmetric matrix W = Hi on the information
// layout, and directions v_0, ..., v_{A-1} (columns of V, A = 0 at order 3), computes
// tau_c = sum_{r,s} Hi_rs T_rsc = d/dx_c tr(W H(x)) and, when A > 0, T[v_a]_rs = dH[v_a]_rs on the information
// layout and q_ab = tr(W d2H[v_a, v_b]) for pairs a <= b in lexicographic order, after the recursion's
// forward-backward passes (path_pass, step_gradient_pass, forward_backward_pass, and outer_state_rows_pass on the
// crossed route):
//   O1 (one thread per unit): leaf derivatives Phi2, Phi3 (and Phi4 when A > 0), l3 (and l4 when A > 0),
//      Bh_t = K_t W K_t', alpha_t, beta_t, gamma_t, and the per-direction and per-pair contractions k^a, dp^a, Dp^a,
//      phib^a, P3kk^ab, c4^ab, e^ab written to the outer store.
//   O2-O3 fused (one thread per series): forward sweeps for mu (and zeta^a, zeta^ab, sig_ab when A > 0) and
//      backward sweeps for Gam (scattering K_t' at_t into tau) and dlam^a, dlam^ab when A > 0.
//   O4 (one thread per unit, when A > 0): scatters T[v_a] and q_ab into the pass accumulator.

#include <laplace/engine/detail/recursion_passes.hpp>
#include <laplace/engine/recursion_score.hpp>

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace laplace::engine::detail_recursion {

using ostore = Kokkos::View<double**, Kokkos::LayoutRight, row_model_view::mem>;

// The slots of a unit in the outer passes: the block's local slots (nested route) or the positions in its series'
// slot set S_s (crossed route), with the state's row Z_t read from the store or from the ragged array zr.
struct outer_slot_map {
  row_model_view M;
  recursion_view rv;
  Kokkos::View<int*, row_model_view::mem> series_of, zoff;  // per unit (crossed route only)
  row_model_view::dview zr;                                  // crossed route only
  int E4 = 0;                                                // E + 4

  LAPLACE_HD int width(int i) const {
    if (!rv.crossed) return M.n_local();
    const int s = series_of(i);
    return rv.slot_begin(s + 1) - rv.slot_begin(s);
  }

  LAPLACE_HD int slot(int i, int l) const {
    if (l < 0) return -1;
    if (!rv.crossed) return l;
    return rv.unit_slot(i, l);
  }

  LAPLACE_HD int global(int i, int l) const {
    if (!rv.crossed) return M.global_index(l, rv.block_of(i));
    return rv.slots(rv.slot_begin(series_of(i)) + l);
  }

  LAPLACE_HD int position(int i, int r, int c) const {
    if (!rv.crossed) return M.information_position(rv.block_of(i), r, c);
    const int hi = r >= c ? r : c;
    const int lo = r >= c ? c : r;
    return rv.pair_position(rv.pair_begin(series_of(i)) + static_cast<std::size_t>(detail_rows::lower_index(hi, lo)));
  }

  LAPLACE_HD double z(int i, int l) const {
    if (!rv.crossed) return rv.store(i, E4 + l);
    return zr(zoff(i) + l);
  }
};

// State's rows Z_t on the crossed route, stored into map.zr per series in unit order.
template <int E>
void outer_state_rows_pass(const outer_slot_map& map) {
  constexpr int LC = row_stack_local_capacity;
  Kokkos::parallel_for(
      "laplace::engine::recursion_outer_state_rows", Kokkos::RangePolicy<exec>(0, map.rv.n_series),
      KOKKOS_LAMBDA(const int s) {
        const int m = map.rv.slot_begin(s + 1) - map.rv.slot_begin(s);
        double Z[LC];
        for (int l = 0; l < m; ++l) Z[l] = 0.0;
        if (map.rv.start == 1 && map.rv.series_begin(s) < map.rv.series_begin(s + 1)) {
          const int p = map.rv.unit_slot(map.rv.units(map.rv.series_begin(s)), map.rv.start_slot);
          if (p >= 0) Z[p] = 1.0;  // the free start: Z_1 = e_{start_slot} over S_s
        }
        for (int k = map.rv.series_begin(s); k < map.rv.series_begin(s + 1); ++k) {
          const int i = map.rv.units(k);
          const int off = map.zoff(i);
          for (int l = 0; l < m; ++l) map.zr(off + l) = Z[l];
          const double pz = map.rv.store(i, 1 + E);
          for (int l = 0; l < m; ++l) Z[l] *= pz;
          for (int e = 0; e < map.M.width; ++e) {
            const int l = map.M.design_slot(i, e);
            if (l >= 0) {
              const int p = map.rv.unit_slot(i, l);
              if (p >= 0) Z[p] += map.rv.store(i, 1 + map.M.entry_predictor(e)) * map.M.design_value(i, e);
            }
          }
          if (map.rv.level_slot >= 0) {
            const int p = map.rv.unit_slot(i, map.rv.level_slot);
            if (p >= 0) Z[p] += 1.0;
          }
        }
      });
}

template <int N>
LAPLACE_HD int sorted_quad(int a, int b, int c, int d) {
  int ix[4] = {a, b, c, d};
  return detail_outer::packed_position<N>(ix);
}

// Column offsets of the outer store for E linear predictors, L local slots, and A outer directions (0 at order 3).
struct recursion_outer_columns {
  int NQ = 0, NQP = 0, L = 0, A = 0, AA = 0;
  int alpha = 0;   // NQ
  int Me = 0;      // NQ
  int Phi2 = 0;    // NQP
  int beta = 0;    // 1
  int mu = 0;      // 1
  int gamma = 0;   // L
  int k = 0;       // A * NQ
  int dp = 0;      // A * NQ
  int Dp = 0;      // A * NQP
  int phib = 0;    // A
  int P3kk = 0;    // AA * NQ
  int c4 = 0;      // AA
  int e = 0;       // AA
  int zeta = 0;    // A * L
  int zetaab = 0;  // AA * L
  int sig = 0;     // AA
  int dlam = 0;    // A
  int dlamab = 0;  // AA
  int total = 0;

  LAPLACE_HD recursion_outer_columns(int E, int n_local, int n_directions)
      : NQ(E + 1),
        NQP((E + 1) * (E + 2) / 2),
        L(n_local),
        A(n_directions),
        AA(n_directions * (n_directions + 1) / 2) {
    int c = 0;
    alpha = c;
    c += NQ;
    Me = c;
    c += NQ;
    Phi2 = c;
    c += NQP;
    beta = c;
    c += 1;
    mu = c;
    c += 1;
    gamma = c;
    c += L;
    k = c;
    c += A * NQ;
    dp = c;
    c += A * NQ;
    Dp = c;
    c += A * NQP;
    phib = c;
    c += A;
    P3kk = c;
    c += AA * NQ;
    c4 = c;
    c += AA;
    e = c;
    c += AA;
    zeta = c;
    c += A * L;
    zetaab = c;
    c += AA * L;
    sig = c;
    c += AA;
    dlam = c;
    c += A;
    dlamab = c;
    c += AA;
    total = c;
  }
};

// Third leaf derivatives of the step Phi(w) over the E + 1 leaves, packed on sorted leaf triples
// (packed_triple<E + 1>). f1 (4), f2 (10, packed pairs), f3 (20, packed triples) are the step's
// derivatives in its 4 inputs; dw, hw, tw are the inputs' first, second and third leaf derivatives.
template <int E>
LAPLACE_HD void step_leaf_d3(const double* f1, const double* f2, const double* f3, const double (*dw)[E + 1],
                             const double (*hw)[(E + 1) * (E + 2) / 2],
                             const double (*tw)[(E + 1) * (E + 2) * (E + 3) / 6], double* phi3) {
  constexpr int NQ = E + 1;
  for (int p = 0; p < NQ; ++p)
    for (int q = p; q < NQ; ++q)
      for (int r = q; r < NQ; ++r) {
        const int pq = packed_pair(p, q, NQ);
        const int pr = packed_pair(p, r, NQ);
        const int qr = packed_pair(q, r, NQ);
        const int pqr = packed_triple<NQ>(p, q, r);
        double s = 0.0;
        for (int j = 0; j < 4; ++j) s += f1[j] * tw[j][pqr];
        for (int j = 0; j < 4; ++j)
          for (int k = 0; k < 4; ++k)
            s += f2[sorted_pair(j, k, 4)] * (dw[j][p] * hw[k][qr] + dw[j][q] * hw[k][pr] + dw[j][r] * hw[k][pq]);
        if constexpr (gas_step_type::max_nonzero_order >= 3) {
          for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
              for (int l = 0; l < 4; ++l)
                s += f3[detail_outer::sorted_triple<4>(j, k, l)] * dw[j][p] * dw[k][q] * dw[l][r];
        } else {
          (void)f3;
        }
        phi3[pqr] = s;
      }
}

// Fourth leaf derivatives of the step Phi(w) over the E + 1 leaves, packed on sorted leaf quads
// (packed_quad<E + 1>). f1 (4), f2 (10), f3 (20), f4 (35) are the step's derivatives in its 4 inputs;
// dw, hw, tw, qw are the inputs' first through fourth leaf derivatives.
template <int E>
LAPLACE_HD void step_leaf_d4(const double* f1, const double* f2, const double* f3, const double* f4,
                             const double (*dw)[E + 1], const double (*hw)[(E + 1) * (E + 2) / 2],
                             const double (*tw)[(E + 1) * (E + 2) * (E + 3) / 6],
                             const double (*qw)[(E + 1) * (E + 2) * (E + 3) * (E + 4) / 24], double* phi4) {
  constexpr int NQ = E + 1;
  for (int a = 0; a < NQ; ++a)
    for (int b = a; b < NQ; ++b)
      for (int c = b; c < NQ; ++c)
        for (int d = c; d < NQ; ++d) {
          const int ab = packed_pair(a, b, NQ);
          const int ac = packed_pair(a, c, NQ);
          const int ad = packed_pair(a, d, NQ);
          const int bc = packed_pair(b, c, NQ);
          const int bd = packed_pair(b, d, NQ);
          const int cd = packed_pair(c, d, NQ);
          const int abc = packed_triple<NQ>(a, b, c);
          const int abd = packed_triple<NQ>(a, b, d);
          const int acd = packed_triple<NQ>(a, c, d);
          const int bcd = packed_triple<NQ>(b, c, d);
          const int abcd = packed_quad<NQ>(a, b, c, d);
          double s = 0.0;
          for (int j = 0; j < 4; ++j) s += f1[j] * qw[j][abcd];
          for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
              s += f2[sorted_pair(j, k, 4)] *
                   (dw[j][a] * tw[k][bcd] + dw[j][b] * tw[k][acd] + dw[j][c] * tw[k][abd] + dw[j][d] * tw[k][abc] +
                    hw[j][ab] * hw[k][cd] + hw[j][ac] * hw[k][bd] + hw[j][ad] * hw[k][bc]);
          if constexpr (gas_step_type::max_nonzero_order >= 3) {
            for (int j = 0; j < 4; ++j)
              for (int k = 0; k < 4; ++k)
                for (int l = 0; l < 4; ++l)
                  s += f3[detail_outer::sorted_triple<4>(j, k, l)] *
                       (dw[j][a] * dw[k][b] * hw[l][cd] + dw[j][a] * dw[k][c] * hw[l][bd] +
                        dw[j][a] * dw[k][d] * hw[l][bc] + dw[j][b] * dw[k][c] * hw[l][ad] +
                        dw[j][b] * dw[k][d] * hw[l][ac] + dw[j][c] * dw[k][d] * hw[l][ab]);
          } else {
            (void)f3;
          }
          if constexpr (gas_step_type::max_nonzero_order >= 4) {
            for (int j = 0; j < 4; ++j)
              for (int k = 0; k < 4; ++k)
                for (int l = 0; l < 4; ++l)
                  for (int m = 0; m < 4; ++m)
                    s += f4[sorted_quad<4>(j, k, l, m)] * dw[j][a] * dw[k][b] * dw[l][c] * dw[m][d];
          } else {
            (void)f4;
          }
          phi4[abcd] = s;
        }
}

// Pass O1: per-unit leaf tensors, Bh_t = K_t W K_t', alpha_t, Me_t, Phi2, beta_t, gamma_t and, when Order4 is true,
// the per-direction and per-pair contractions into os.
template <class D, int E, bool Order4>
void outer_unit_pass(const outer_slot_map& map, const D& instance, const xview& x,
                     const Kokkos::View<const double*, row_model_view::mem>& Hi, const outer_matrix_view& V, int A,
                     const recursion_outer_columns& cols, const ostore& os) {
  constexpr int WalkOrder = Order4 ? 5 : 4;
  constexpr int P = D::n_params;
  constexpr int NQ = E + 1;
  constexpr int NQP = NQ * (NQ + 1) / 2;
  constexpr int NQT = NQ * (NQ + 1) * (NQ + 2) / 6;
  constexpr int NQQ = NQ * (NQ + 1) * (NQ + 2) * (NQ + 3) / 24;
  constexpr int ET = E * (E + 1) * (E + 2) / 6;
  constexpr int EQ = E * (E + 1) * (E + 2) * (E + 3) / 24;
  constexpr int LC = row_stack_local_capacity;
  constexpr int AC = row_outer_stack_direction_capacity;
  Kokkos::parallel_for(
      "laplace::engine::recursion_outer_unit", Kokkos::RangePolicy<exec>(0, map.M.n), KOKKOS_LAMBDA(const int i) {
        (void)V, (void)A;
        const row_model_view& M = map.M;
        const recursion_view& rv = map.rv;
        const int G = rv.state_predictor;
        const int L = map.width(i);
        const int S = cols.total;
        double xl[LC], th[P];
        leaf_value<E, WalkOrder> val[E + row_node_capacity];
        leaf_value<E, WalkOrder> out;
        double sw[scaled_score_ws_doubles(E, P)];
        double sw3[scaled_score_d34_ws_doubles(E, P)];

        const double z = rv.store(i, 0);
        unit_forward<E, P, WalkOrder>(M, rv, x, i, z, xl, val, th);
        const double* rec = &M.unit_record(i, 0);
        const D d = distrib::distrib_at_unit(instance, th, rec + 1);
        (void)unit_eta_tensors<E, P, WalkOrder>(M, d, rec[0], val, out);

        const leaf_value<E, WalkOrder>* pin[P];
        for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
        double u, du[E], hu[E * (E + 1) / 2], u3[ET];
        double u4[Order4 ? EQ : 1];
        const bool ok2 = scaled_score<E, P, 2>(rv.score_power, G, d, pin, out, u, du, hu, sw);
        bool ok = ok2 && scaled_score_d3<E, P>(rv.score_power, G, d, pin, out, u3, sw3);
        if constexpr (Order4) {
          ok = ok && scaled_score_d4<E, P>(rv.score_power, G, d, pin, out, u4, sw3);
        } else {
          (void)u4;
        }
        if (!ok) {
          const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
          for (int c = 0; c < S; ++c) os(i, c) = nan;
          return;
        }

        double w[4], dw[4][NQ], hw[4][NQP], tw[4][NQT];
        step_inputs<E, WalkOrder, true>(rv, z, u, du, hu, val, w, dw, hw);
        const leaf_value<E, WalkOrder>& kv = val[rv.step_value[0]];
        const leaf_value<E, WalkOrder>& xv = val[rv.step_value[1]];
        for (int a = 0; a < NQ; ++a) {
          const int ca = leaf_predictor(a, E, G);
          for (int c1 = a; c1 < NQ; ++c1) {
            const int cb = leaf_predictor(c1, E, G);
            for (int c2 = c1; c2 < NQ; ++c2) {
              const int cc = leaf_predictor(c2, E, G);
              const int q = packed_triple<NQ>(a, c1, c2);
              const int e3 = detail_outer::sorted_triple<E>(ca, cb, cc);
              tw[0][q] = 0.0;
              tw[1][q] = u3[e3];
              tw[2][q] = kv.d3[e3];
              tw[3][q] = xv.d3[e3];
            }
          }
        }

        double f1[4], f2[10], f3[20] = {}, Phi2[NQP], Phi3[NQT];
        gas_step_type::d1(w, f1);
        gas_step_type::d2(w, f2);
        if constexpr (gas_step_type::max_nonzero_order >= 3) {
          gas_step_type::d3(w, f3);
        }
        for (int p = 0; p < NQ; ++p)
          for (int q = p; q < NQ; ++q) {
            const int pq = packed_pair(p, q, NQ);
            double h = 0.0;
            for (int j = 0; j < 4; ++j) h += f1[j] * hw[j][pq];
            for (int j = 0; j < 4; ++j)
              for (int k = 0; k < 4; ++k) h += f2[sorted_pair(j, k, 4)] * dw[j][p] * dw[k][q];
            Phi2[pq] = h;
          }
        step_leaf_d3<E>(f1, f2, f3, dw, hw, tw, Phi3);

        const double lam = rv.store(i, E + 3);
        double Me[NQ];
        for (int p = 0; p < NQ; ++p) {
          const int cp = leaf_predictor(p, E, G);
          Me[p] = -out.d2[sorted_pair(cp, G, E)] + lam * Phi2[packed_pair(p, E, NQ)];
        }

        double Kt[NQ * LC];
        for (int q = 0; q < E; ++q)
          for (int l = 0; l < L; ++l) Kt[q * L + l] = 0.0;
        for (int e = 0; e < M.width; ++e) {
          const int l = map.slot(i, M.design_slot(i, e));
          if (l >= 0) Kt[M.entry_predictor(e) * L + l] += M.design_value(i, e);
        }
        for (int l = 0; l < L; ++l) Kt[E * L + l] = map.z(i, l);

        double W[LC * LC];
        for (int r = 0; r < L; ++r)
          for (int c = 0; c <= r; ++c) {
            const int pos = map.position(i, r, c);
            const double v = pos >= 0 ? Hi(pos) : 0.0;
            W[r * L + c] = v;
            W[c * L + r] = v;
          }

        double Bh[NQ][NQ], tmp[LC];
        for (int p = 0; p < NQ; ++p) {
          for (int l = 0; l < L; ++l) {
            double s = 0.0;
            for (int m = 0; m < L; ++m) s += W[l * L + m] * Kt[p * L + m];
            tmp[l] = s;
          }
          for (int q = p; q < NQ; ++q) {
            double s = 0.0;
            for (int l = 0; l < L; ++l) s += Kt[q * L + l] * tmp[l];
            Bh[p][q] = s;
            Bh[q][p] = s;
          }
        }

        double alpha[NQ];
        for (int r = 0; r < NQ; ++r) {
          const int cr = leaf_predictor(r, E, G);
          double s = 0.0;
          for (int p = 0; p < NQ; ++p) {
            const int cp = leaf_predictor(p, E, G);
            for (int q = 0; q < NQ; ++q) {
              const int cq = leaf_predictor(q, E, G);
              const double l3 = out.d3[detail_outer::sorted_triple<E>(cp, cq, cr)];
              const double p3 = Phi3[detail_outer::sorted_triple<NQ>(p, q, r)];
              s += (-l3 + lam * p3) * Bh[p][q];
            }
          }
          alpha[r] = s;
        }

        double beta = 0.0;
        for (int p = 0; p < NQ; ++p)
          for (int q = 0; q < NQ; ++q) beta += Phi2[sorted_pair(p, q, NQ)] * Bh[p][q];

        double kme[LC], gamma[LC];
        for (int l = 0; l < L; ++l) {
          double s = 0.0;
          for (int p = 0; p < NQ; ++p) s += Kt[p * L + l] * Me[p];
          kme[l] = s;
        }
        for (int l = 0; l < L; ++l) {
          double s = 0.0;
          for (int m = 0; m < L; ++m) s += W[l * L + m] * kme[m];
          gamma[l] = 2.0 * s;
        }

        for (int a = 0; a < NQ; ++a) os(i, cols.alpha + a) = alpha[a];
        for (int a = 0; a < NQ; ++a) os(i, cols.Me + a) = Me[a];
        for (int q = 0; q < NQP; ++q) os(i, cols.Phi2 + q) = Phi2[q];
        os(i, cols.beta) = beta;
        os(i, cols.mu) = 0.0;
        for (int l = 0; l < L; ++l) os(i, cols.gamma + l) = gamma[l];

        if constexpr (Order4) {
          double qw[4][NQQ];
          for (int a = 0; a < NQ; ++a) {
            const int ca = leaf_predictor(a, E, G);
            for (int c1 = a; c1 < NQ; ++c1) {
              const int cb = leaf_predictor(c1, E, G);
              for (int c2 = c1; c2 < NQ; ++c2) {
                const int cc = leaf_predictor(c2, E, G);
                for (int c3 = c2; c3 < NQ; ++c3) {
                  const int cd = leaf_predictor(c3, E, G);
                  const int q = packed_quad<NQ>(a, c1, c2, c3);
                  const int e4 = sorted_quad<E>(ca, cb, cc, cd);
                  qw[0][q] = 0.0;
                  qw[1][q] = u4[e4];
                  qw[2][q] = kv.d4[e4];
                  qw[3][q] = xv.d4[e4];
                }
              }
            }
          }
          double f4[35] = {}, Phi4[NQQ];
          if constexpr (gas_step_type::max_nonzero_order >= 4) {
            gas_step_type::d4(w, f4);
          }
          step_leaf_d4<E>(f1, f2, f3, f4, dw, hw, tw, qw, Phi4);

          double ka[AC][NQ], Dp[AC][NQP];
          for (int ad = 0; ad < A; ++ad) {
            for (int p = 0; p < NQ; ++p) {
              double s = 0.0;
              for (int l = 0; l < L; ++l) s += Kt[p * L + l] * V(map.global(i, l), ad);
              ka[ad][p] = s;
              os(i, cols.k + ad * NQ + p) = s;
            }
            for (int p = 0; p < NQ; ++p) {
              double s = 0.0;
              for (int q = 0; q < NQ; ++q) s += Phi2[sorted_pair(p, q, NQ)] * ka[ad][q];
              os(i, cols.dp + ad * NQ + p) = s;
            }
            double phib_a = 0.0;
            for (int p = 0; p < NQ; ++p) {
              const int cp = leaf_predictor(p, E, G);
              for (int q = p; q < NQ; ++q) {
                const int cq = leaf_predictor(q, E, G);
                double dp_pq = 0.0;
                double p3_pq = 0.0;
                for (int r = 0; r < NQ; ++r) {
                  const int cr = leaf_predictor(r, E, G);
                  const double kr = ka[ad][r];
                  const double l3 = out.d3[detail_outer::sorted_triple<E>(cp, cq, cr)];
                  const double p3 = Phi3[detail_outer::sorted_triple<NQ>(p, q, r)];
                  dp_pq += (-l3 + lam * p3) * kr;
                  p3_pq += p3 * kr;
                }
                const int pq = packed_pair(p, q, NQ);
                Dp[ad][pq] = dp_pq;
                os(i, cols.Dp + ad * NQP + pq) = dp_pq;
                phib_a += (p == q ? 1.0 : 2.0) * p3_pq * Bh[p][q];
              }
            }
            os(i, cols.phib + ad) = phib_a;
          }

          for (int ad = 0; ad < A; ++ad) {
            for (int bd = ad; bd < A; ++bd) {
              const int ab = packed_pair(ad, bd, A);
              for (int p = 0; p < NQ; ++p) {
                double s = 0.0;
                for (int q = 0; q < NQ; ++q)
                  for (int r = 0; r < NQ; ++r)
                    s += Phi3[detail_outer::sorted_triple<NQ>(p, q, r)] * ka[ad][q] * ka[bd][r];
                os(i, cols.P3kk + ab * NQ + p) = s;
              }
              double c4_ab = 0.0;
              for (int p = 0; p < NQ; ++p) {
                const int cp = leaf_predictor(p, E, G);
                for (int q = p; q < NQ; ++q) {
                  const int cq = leaf_predictor(q, E, G);
                  double t = 0.0;
                  for (int r = 0; r < NQ; ++r) {
                    const int cr = leaf_predictor(r, E, G);
                    for (int s_idx = 0; s_idx < NQ; ++s_idx) {
                      const int cs = leaf_predictor(s_idx, E, G);
                      const double l4 = out.d4[sorted_quad<E>(cp, cq, cr, cs)];
                      const double p4 = Phi4[sorted_quad<NQ>(p, q, r, s_idx)];
                      t += (-l4 + lam * p4) * ka[ad][r] * ka[bd][s_idx];
                    }
                  }
                  c4_ab += (p == q ? 1.0 : 2.0) * t * Bh[p][q];
                }
              }
              os(i, cols.c4 + ab) = c4_ab;

              double e_ab = 0.0;
              for (int q = 0; q < NQ; ++q) e_ab += Dp[bd][packed_pair(q, E, NQ)] * ka[ad][q];
              os(i, cols.e + ab) = e_ab;
            }
          }
        }
      });
}

// Pass O2-O3 fused: forward mu (and zeta^a, zeta^ab when A > 0) sweep and backward Gam (and dlam^a, dlam^ab when
// A > 0) sweep per series, scattering K_t' at_t into tau.
template <int E, class SV>
void outer_series_pass(const outer_slot_map& map, const outer_matrix_view& V,
                       const recursion_outer_columns& cols, const ostore& os, SV& tau_scatter) {
  constexpr int NQ = E + 1;
  constexpr int LC = row_stack_local_capacity;
  constexpr int AC = row_outer_stack_direction_capacity;
  constexpr int AAC = AC * (AC + 1) / 2;
  Kokkos::parallel_for(
      "laplace::engine::recursion_outer_series", Kokkos::RangePolicy<exec>(0, map.rv.n_series), KOKKOS_LAMBDA(const int s) {
        const row_model_view& M = map.M;
        const recursion_view& rv = map.rv;
        const int k0 = rv.series_begin(s);
        const int k1 = rv.series_begin(s + 1);
        if (k0 == k1) return;
        const int L = map.width(rv.units(k0));
        const int A = cols.A;
        double mu = 0.0;
        double zeta[AC][LC], zetaab[AAC][LC];
        for (int ad = 0; ad < A; ++ad)
          for (int l = 0; l < L; ++l) zeta[ad][l] = 0.0;
        for (int ab = 0; ab < cols.AA; ++ab)
          for (int l = 0; l < L; ++l) zetaab[ab][l] = 0.0;

        for (int k = k0; k < k1; ++k) {
          const int i = rv.units(k);
          const double pE = rv.store(i, 1 + E);
          os(i, cols.mu) = mu;
          mu = pE * mu + os(i, cols.beta);
          if (A > 0) {
            for (int ad = 0; ad < A; ++ad)
              for (int l = 0; l < L; ++l) os(i, cols.zeta + ad * cols.L + l) = zeta[ad][l];
            for (int ab = 0; ab < cols.AA; ++ab)
              for (int l = 0; l < L; ++l) os(i, cols.zetaab + ab * cols.L + l) = zetaab[ab][l];

            double sig[AAC];
            for (int ad = 0; ad < A; ++ad) {
              for (int bd = ad; bd < A; ++bd) {
                const int ab = packed_pair(ad, bd, A);
                double sg = 0.0;
                for (int l = 0; l < L; ++l) sg += zeta[bd][l] * V(map.global(i, l), ad);
                sig[ab] = sg;
                os(i, cols.sig + ab) = sg;
              }
            }

            for (int ad = 0; ad < A; ++ad) {
              const double dpa_E = os(i, cols.dp + ad * NQ + E);
              for (int bd = ad; bd < A; ++bd) {
                const double dpb_E = os(i, cols.dp + bd * NQ + E);
                const int ab = packed_pair(ad, bd, A);
                const double sg = sig[ab];
                double d2p[NQ];
                for (int p = 0; p < NQ; ++p)
                  d2p[p] = os(i, cols.P3kk + ab * NQ + p) + sg * os(i, cols.Phi2 + packed_pair(p, E, NQ));
                for (int l = 0; l < L; ++l)
                  zetaab[ab][l] = d2p[E] * map.z(i, l) + dpa_E * zeta[bd][l] + dpb_E * zeta[ad][l] +
                                  pE * zetaab[ab][l];
                for (int e = 0; e < M.width; ++e) {
                  const int l = map.slot(i, M.design_slot(i, e));
                  if (l >= 0) zetaab[ab][l] += d2p[M.entry_predictor(e)] * M.design_value(i, e);
                }
              }
            }
            for (int ad = 0; ad < A; ++ad) {
              const double dpa_E = os(i, cols.dp + ad * NQ + E);
              for (int l = 0; l < L; ++l) zeta[ad][l] = dpa_E * map.z(i, l) + pE * zeta[ad][l];
              for (int e = 0; e < M.width; ++e) {
                const int l = map.slot(i, M.design_slot(i, e));
                if (l >= 0) zeta[ad][l] += os(i, cols.dp + ad * NQ + M.entry_predictor(e)) * M.design_value(i, e);
              }
            }
          }
        }

        auto a = tau_scatter.access();
        double Gam[LC], Kt[NQ * LC], kg[NQ], at[NQ];
        double dl[AC], dlab[AAC];
        for (int l = 0; l < L; ++l) Gam[l] = 0.0;
        for (int ad = 0; ad < A; ++ad) dl[ad] = 0.0;
        for (int ab = 0; ab < cols.AA; ++ab) dlab[ab] = 0.0;
        for (int k = k1 - 1; k >= k0; --k) {
          const int i = rv.units(k);
          for (int q = 0; q < E; ++q)
            for (int l = 0; l < L; ++l) Kt[q * L + l] = 0.0;
          for (int e = 0; e < M.width; ++e) {
            const int l = map.slot(i, M.design_slot(i, e));
            if (l >= 0) Kt[M.entry_predictor(e) * L + l] += M.design_value(i, e);
          }
          for (int l = 0; l < L; ++l) Kt[E * L + l] = map.z(i, l);

          for (int p = 0; p < NQ; ++p) {
            double sum = 0.0;
            for (int l = 0; l < L; ++l) sum += Kt[p * L + l] * Gam[l];
            kg[p] = sum;
          }

          const double mu_t = os(i, cols.mu);
          for (int p = 0; p < NQ; ++p) {
            double phi2_kg = 0.0;
            for (int q = 0; q < NQ; ++q) phi2_kg += os(i, cols.Phi2 + sorted_pair(p, q, NQ)) * kg[q];
            at[p] = os(i, cols.alpha + p) + mu_t * os(i, cols.Me + p) + phi2_kg;
          }

          for (int l = 0; l < L; ++l) {
            double sum = 0.0;
            for (int p = 0; p < NQ; ++p) sum += Kt[p * L + l] * at[p];
            a(map.global(i, l)) += sum;
          }

          const double pE = rv.store(i, 1 + E);
          for (int l = 0; l < L; ++l) Gam[l] = os(i, cols.gamma + l) + pE * Gam[l];

          if (A > 0) {
            for (int ad = 0; ad < A; ++ad) os(i, cols.dlam + ad) = dl[ad];
            for (int ab = 0; ab < cols.AA; ++ab) os(i, cols.dlamab + ab) = dlab[ab];

            const double Me_E = os(i, cols.Me + E);
            for (int ad = 0; ad < A; ++ad) {
              const double dpa_E = os(i, cols.dp + ad * NQ + E);
              for (int bd = ad; bd < A; ++bd) {
                const double dpb_E = os(i, cols.dp + bd * NQ + E);
                const int ab = packed_pair(ad, bd, A);
                dlab[ab] = os(i, cols.e + ab) + dl[bd] * dpa_E + Me_E * os(i, cols.sig + ab) + dpb_E * dl[ad] +
                           pE * dlab[ab];
              }
            }
            for (int ad = 0; ad < A; ++ad) {
              double mk = 0.0;
              for (int p = 0; p < NQ; ++p) mk += os(i, cols.Me + p) * os(i, cols.k + ad * NQ + p);
              dl[ad] = mk + pE * dl[ad];
            }
          }
        }
      });
}

// Pass O4: per-unit accumulation of T[v_a] (at lo.third_direction(a) + pos) and q_ab (at lo.fourth_pair(ab)).
template <int E, class SV>
void outer_final_pass(const outer_slot_map& map,
                      const Kokkos::View<const double*, row_model_view::mem>& Hi,
                      const recursion_outer_columns& cols, const ostore& os, const outer_pass_layout& lo, SV& sv) {
  constexpr int NQ = E + 1;
  constexpr int NQP = NQ * (NQ + 1) / 2;
  constexpr int LC = row_stack_local_capacity;
  constexpr int AC = row_outer_stack_direction_capacity;
  Kokkos::parallel_for(
      "laplace::engine::recursion_outer_final", Kokkos::RangePolicy<exec>(0, map.M.n), KOKKOS_LAMBDA(const int i) {
        auto acc = sv.access();
        const row_model_view& M = map.M;
        const int L = map.width(i);
        const int A = cols.A;

        double Kt[NQ * LC];
        for (int q = 0; q < E; ++q)
          for (int l = 0; l < L; ++l) Kt[q * L + l] = 0.0;
        for (int e = 0; e < M.width; ++e) {
          const int l = map.slot(i, M.design_slot(i, e));
          if (l >= 0) Kt[M.entry_predictor(e) * L + l] += M.design_value(i, e);
        }
        for (int l = 0; l < L; ++l) Kt[E * L + l] = map.z(i, l);

        double W[LC * LC];
        for (int r = 0; r < L; ++r)
          for (int c = 0; c <= r; ++c) {
            const int pos = map.position(i, r, c);
            const double v = pos >= 0 ? Hi(pos) : 0.0;
            W[r * L + c] = v;
            W[c * L + r] = v;
          }

        double kme[LC];
        for (int l = 0; l < L; ++l) {
          double s = 0.0;
          for (int p = 0; p < NQ; ++p) s += Kt[p * L + l] * os(i, cols.Me + p);
          kme[l] = s;
        }

        double dM[AC][NQP], wzeta[AC][LC], y[AC][NQ], tmp_mk[NQ][LC];
        for (int ad = 0; ad < A; ++ad) {
          const double dla = os(i, cols.dlam + ad);
          for (int q = 0; q < NQP; ++q) dM[ad][q] = os(i, cols.Dp + ad * NQP + q) + dla * os(i, cols.Phi2 + q);

          for (int p = 0; p < NQ; ++p)
            for (int c = 0; c < L; ++c) {
              double s = 0.0;
              for (int q = 0; q < NQ; ++q) s += dM[ad][sorted_pair(p, q, NQ)] * Kt[q * L + c];
              tmp_mk[p][c] = s;
            }

          const int td = lo.third_direction(ad);
          for (int r = 0; r < L; ++r)
            for (int c = 0; c <= r; ++c) {
              const int pos = map.position(i, r, c);
              if (pos >= 0) {
                double kdk = 0.0;
                for (int p = 0; p < NQ; ++p) kdk += Kt[p * L + r] * tmp_mk[p][c];
                acc(td + pos) += kdk + os(i, cols.zeta + ad * cols.L + r) * kme[c] +
                                 kme[r] * os(i, cols.zeta + ad * cols.L + c);
              }
            }

          for (int l = 0; l < L; ++l) {
            double s = 0.0;
            for (int m = 0; m < L; ++m) s += W[l * L + m] * os(i, cols.zeta + ad * cols.L + m);
            wzeta[ad][l] = s;
          }
          for (int p = 0; p < NQ; ++p) {
            double s = 0.0;
            for (int l = 0; l < L; ++l) s += Kt[p * L + l] * wzeta[ad][l];
            y[ad][p] = s;
          }
        }

        const double alpha_E = os(i, cols.alpha + E);
        const double beta = os(i, cols.beta);
        const double Me_E = os(i, cols.Me + E);
        for (int ad = 0; ad < A; ++ad) {
          for (int bd = ad; bd < A; ++bd) {
            const int ab = packed_pair(ad, bd, A);
            double gz = 0.0;
            for (int l = 0; l < L; ++l) gz += os(i, cols.gamma + l) * os(i, cols.zetaab + ab * cols.L + l);
            double zwz = 0.0;
            for (int l = 0; l < L; ++l) zwz += os(i, cols.zeta + ad * cols.L + l) * wzeta[bd][l];
            double my_ba = 0.0, my_ab = 0.0;
            for (int p = 0; p < NQ; ++p) {
              const int pe = packed_pair(p, E, NQ);
              my_ba += dM[bd][pe] * y[ad][p];
              my_ab += dM[ad][pe] * y[bd][p];
            }
            const double qab = os(i, cols.c4 + ab) + os(i, cols.sig + ab) * alpha_E + os(i, cols.dlamab + ab) * beta +
                               os(i, cols.dlam + ad) * os(i, cols.phib + bd) +
                               os(i, cols.dlam + bd) * os(i, cols.phib + ad) + gz + 2.0 * Me_E * zwz + 2.0 * my_ba +
                               2.0 * my_ab;
            acc(lo.fourth_pair(ab)) += qab;
          }
        }
      });
}

// The order-3 (A == 0) and order-4 (A > 0) outer pass of a recursive model (nested or crossed route) for distrib D at
// E predictors: tau into acc[0 .. N) and, when A > 0, T[v_a] and q_ab at their outer_pass_layout offsets.
template <class D, int E>
void outer_recursive_at(const row_model& m, const D& instance, const xview& x,
                        const Kokkos::View<const double*, row_model_view::mem>& Hi, const outer_matrix_view& V, int A,
                        const row_model_view::dview& acc) {
  const row_model_view& M = m.view;
  const recursion_view& rv = m.rec;
  if (M.n_local() > row_stack_local_capacity)
    throw std::invalid_argument("assemble_outer_row_model: the outer passes of a recursion with more local slots "
                                "than row_stack_local_capacity are not in this version");
  if (rv.crossed && rv.max_slots > row_stack_local_capacity)
    throw std::invalid_argument("assemble_outer_row_model: the outer passes of a recursion with more series slots "
                                "than row_stack_local_capacity are not in this version");
  if (A > row_outer_stack_direction_capacity)
    throw std::invalid_argument("assemble_outer_row_model: the outer passes of a recursion with more directions than "
                                "row_outer_stack_direction_capacity are not in this version");
  if constexpr (!std::is_same_v<exec, Kokkos::DefaultHostExecutionSpace>) {
    (void)instance, (void)x, (void)Hi, (void)V, (void)A, (void)acc;
    throw std::invalid_argument("assemble_outer_row_model: the outer passes of a recursion on a device are not in "
                                "this version");
  } else {
    const recursion_outer_columns cols(E, rv.crossed ? rv.max_slots : M.n_local(), A);
    Kokkos::View<int*, Kokkos::HostSpace> h_sb, h_units, h_slb;
    std::size_t ztotal = 0;
    if (rv.crossed) {
      h_sb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rv.series_begin);
      h_units = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rv.units);
      h_slb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rv.slot_begin);
      for (int s = 0; s < rv.n_series; ++s) {
        const std::size_t ts = static_cast<std::size_t>(h_sb(s + 1) - h_sb(s));
        const std::size_t ms = static_cast<std::size_t>(h_slb(s + 1) - h_slb(s));
        ztotal += ts * ms;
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
    outer_slot_map map;
    map.M = M;
    map.rv = rv;
    map.E4 = E + 4;
    if (rv.crossed) {
      Kokkos::View<int*, Kokkos::HostSpace> h_ser("laplace::engine::recursion_outer_series_of", M.n);
      Kokkos::View<int*, Kokkos::HostSpace> h_zoff("laplace::engine::recursion_outer_zoff", M.n);
      int zbase = 0;
      for (int s = 0; s < rv.n_series; ++s) {
        const int k0 = h_sb(s);
        const int k1 = h_sb(s + 1);
        const int ms = h_slb(s + 1) - h_slb(s);
        for (int k = k0; k < k1; ++k) {
          const int i = h_units(k);
          h_ser(i) = s;
          h_zoff(i) = zbase + (k - k0) * ms;
        }
        zbase += (k1 - k0) * ms;
      }
      map.series_of = Kokkos::create_mirror_view_and_copy(row_model_view::mem(), h_ser);
      map.zoff = Kokkos::create_mirror_view_and_copy(row_model_view::mem(), h_zoff);
      map.zr = row_model_view::dview("laplace::engine::recursion_outer_zr", ztotal > 0 ? ztotal : std::size_t{1});
    }
    (void)path_pass<D, E>(M, rv, instance, x);
    step_gradient_pass<D, E>(M, rv, instance, x);
    forward_backward_pass<E>(M, rv, !rv.crossed, true);
    if (rv.crossed) outer_state_rows_pass<E>(map);
    ostore os("laplace::engine::recursion_outer_store", M.n, cols.total);
    if (A > 0) outer_unit_pass<D, E, true>(map, instance, x, Hi, V, A, cols, os);
    else outer_unit_pass<D, E, false>(map, instance, x, Hi, V, 0, cols, os);
    using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
    SV sv(acc);
    outer_series_pass<E>(map, V, cols, os, sv);
    if (A > 0) {
      const outer_pass_layout lo{M.n_coordinates(), A, M.information_size};
      outer_final_pass<E>(map, Hi, cols, os, lo, sv);
    }
    Kokkos::Experimental::contribute(acc, sv);
  }
}

template <class D>
void outer_recursive(const row_model& m, const D& instance, const xview& x,
                     const Kokkos::View<const double*, row_model_view::mem>& Hi, const outer_matrix_view& V, int A,
                     const row_model_view::dview& acc) {
  switch (m.view.R) {
    case 1: outer_recursive_at<D, 1>(m, instance, x, Hi, V, A, acc); break;
    case 2: outer_recursive_at<D, 2>(m, instance, x, Hi, V, A, acc); break;
    case 3: outer_recursive_at<D, 3>(m, instance, x, Hi, V, A, acc); break;
    default: outer_recursive_at<D, 4>(m, instance, x, Hi, V, A, acc); break;
  }
}

}  // namespace laplace::engine::detail_recursion
