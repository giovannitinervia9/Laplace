// The body of one block of assemble_outer_rows() (outer_rows.hpp), included in the lambda of each route:
// the stack route (local arrays of fixed capacity) and the scratch route (the same names bound to a buffer
// of the block's own size in team scratch). Before the include the lambda declares a, out, nA, V, instance,
// L, gi, xl, tau (filled), hd, rh, qq, vl, ph, h5, k5, nJ, third_cumulant, and defines LAPLACE_ENGINE_OUTER_XI, the
// declaration of the unit's xi; b is the block. Not a header: included only inside those two lambdas.
        if constexpr (Order >= 4) {
          for (int d = 0; d < nA; ++d) {
            for (int q = 0; q < L * (L + 1) / 2; ++q) hd[d][q] = 0.0;
            for (int s = 0; s < L; ++s) vl[d][s] = V(gi[s], d);
          }
          for (int p = 0; p < nA * (nA + 1) / 2; ++p) {
            qq[p] = 0.0;
            for (int s = 0; s < L; ++s) rh[p][s] = 0.0;
          }
          for (int s = 0; nJ > 0 && s < L; ++s) ph[s] = 0.0;
        }
        if constexpr (Order == 5) {
          for (int p = 0; p < nA * (nA + 1) / 2; ++p) h5[p] = 0.0, k5[p] = 0.0;
        }
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          double eta[R];
          for (int r = 0; r < R; ++r) eta[r] = M.has_offset && r < M.R ? M.offset(i, r) : 0.0;  // R = M.R + 1 in a smooth model
          for (int e = 0; e < M.width; ++e) {
            const int s = M.design_slot(i, e);
            if (s >= 0) eta[M.entry_predictor(e)] += M.design_value(i, e) * xl[s];
          }
          const double* rec = &M.unit_record(i, 0);  // the response, then the data fields
          const double y = rec[0], wi = M.has_weight ? M.weight(i) : 1.0;
          Val val[row_value_capacity];
          for (int r = 0; r < R; ++r) val[r] = linear_predictor_value<R, Order>(r, eta[r]);
          detail_rows::walk_nodes<R, Order, Smooth>(M, i, val, xl);
          const Val* pin[S::P];
          double th[S::P];
          for (int j = 0; j < S::P; ++j) {
            pin[j] = &val[M.param_value[j]];
            th[j] = pin[j]->v;
          }
          const D d = distrib::distrib_at_unit(instance, th, rec + 1);
          // The unit's derivative tensors (detail_outer::outer_unit_tensors): L3_pqt, the derivative along eta_t of the
          // unit's information in (eta_p, eta_q), at order 4 L4_pqtu the second along (eta_t, eta_u), times w4, and at
          // order 5 L5. Observed: the derivatives of -w l, read in place from o (L3 and L5 scaled by -w, w4 = -w).
          // Expected: w d_t K_pq and w d2_tu K_pq on p <= q (outer_rows.hpp), w4 = 1. Every contraction below runs
          // over p <= q with the factor 2 - delta_pq, the symmetry in (p, q) that both routes share.
          constexpr bool observed = Info == marginal_determinant_information::observed;
          constexpr int NP2 = R * (R + 1) / 2;
          double K3p[observed ? 1 : NP2 * R];
          double K4p[observed || Order < 4 ? 1 : NP2 * NP2];
          Val o;
          detail_outer::outer_unit_tensors<R, observed> T;
          double w4 = 1.0;
          if constexpr (!observed) {
            (void)y, (void)o;
            detail_outer::expected_info_tensors<R, S::P, Order>(d, pin, wi, K3p, K4p);
            T.d3 = K3p, T.d4 = K4p;
          } else {
            (void)K3p, (void)K4p;
            const auto l1 = detail_rows::log_density_d1(d, y);
            const auto l2 = detail_rows::log_density_d2(d, y);
            const auto l3 = detail_rows::log_density_d3(d, y);
            chain_rule_d1<R, S::P>(pin, l1.v, o);
            if constexpr (Smooth) chain_rule_d2<R, S::P>(pin, l1.v, l2.v, o);  // the smooth path carries every order
            chain_rule_d3<R, S::P>(pin, l1.v, l2.v, l3.v, o);
            T.d3 = o.d3, T.s3 = -wi;
            if constexpr (Order >= 4) {
              const auto l4 = detail_rows::log_density_d4(d, y);
              chain_rule_d4<R, S::P>(pin, l1.v, l2.v, l3.v, l4.v, o);
              T.d4 = o.d4;
              if constexpr (Order == 5) {
                const auto l5 = detail_rows::log_density_d5(d, y);
                chain_rule_d5<R, S::P>(pin, l1.v, l2.v, l3.v, l4.v, l5.v, o);
                T.d5 = o.d5, T.s5 = -wi;
              }
            }
            w4 = -wi;
          }
          if constexpr (Smooth) {
            {
              // a smooth model (route b2): the tensors are in p = (eta, zeta); the chain rule to the bases and the
              // contractions over the leaf list do not depend on the distrib (detail_outer::smooth_outer_unit)
              double K2p[observed ? 1 : NP2];
              if constexpr (!observed) {
                const auto I0 = distrib::distrib_expected_info<0>(d);
                for (int p = 0; p < R; ++p)
                  for (int q = p; q < R; ++q) {
                    double t = 0.0;
                    for (int j = 0; j < S::P; ++j)
                      for (int k = 0; k < S::P; ++k)
                        t += I0[j <= k ? packed_pair(j, k, S::P) : packed_pair(k, j, S::P)] * pin[j]->d1[p] * pin[k]->d1[q];
                    K2p[packed_pair(p, q, R)] = wi * t;
                  }
              }
              detail_outer::smooth_outer_unit<R, Order, Info>(M, i, b, xl, val[M.nodes[M.smooth_node].input[0]], wi, o,
                                                              K2p, K3p, K4p, Hi, V, third_cumulant, nA, nJ, gi, tau,
                                                              hd, rh, qq, vl, ph, h5, k5, LAPLACE_ENGINE_OUTER_XI_BUF);
              continue;
            }
          }
          if constexpr (!Smooth) {  // a smooth model's kernel does not compile the contractions over the design entries
#define LAPLACE_OUTER_N M.width
#define LAPLACE_OUTER_SLOT(e) M.design_slot(i, e)
#define LAPLACE_OUTER_VALUE(e) M.design_value(i, e)
#define LAPLACE_OUTER_BASE(e) M.entry_predictor(e)
#include <laplace/engine/detail/outer_unit_contract.inc>
#undef LAPLACE_OUTER_N
#undef LAPLACE_OUTER_SLOT
#undef LAPLACE_OUTER_VALUE
#undef LAPLACE_OUTER_BASE
          }
        }
        for (int s = 0; s < L; ++s) a(out.tau() + gi[s]) += tau[s];
        if constexpr (Order >= 4) {
          for (int dd = 0; dd < nA; ++dd)
            for (int r = 0; r < L; ++r)
              for (int c = 0; c <= r; ++c) {
                const int pos = M.information_position(b, r, c);
                a(out.third_direction(dd) + pos) += hd[dd][detail_rows::lower_index(r, c)];
              }
          for (int p = 0; p < nA * (nA + 1) / 2; ++p) {
            for (int s = 0; s < L; ++s) a(out.third_pair(p) + gi[s]) += rh[p][s];
            a(out.fourth_pair(p)) += qq[p];
          }
          for (int s = 0; nJ > 0 && s < L; ++s) a(out.fourth_third_moment(Order) + gi[s]) += ph[s];
        }
        if constexpr (Order == 5) {
          for (int p = 0; p < nA * (nA + 1) / 2; ++p) {
            a(out.fifth_mean_pair(p)) += h5[p];
            a(out.fifth_cumulant_pair(p)) += k5[p];
          }
        }
