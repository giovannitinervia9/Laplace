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
          for (int r = 0; r < R; ++r) eta[r] = M.has_offset ? M.offset(i, r) : 0.0;
          for (int e = 0; e < M.width; ++e) {
            const int s = M.design_slot(i, e);
            if (s >= 0) eta[M.entry_predictor(e)] += M.design_value(i, e) * xl[s];
          }
          const double* rec = &M.unit_record(i, 0);  // the response, then the data fields
          const double y = rec[0], wi = M.has_weight ? M.weight(i) : 1.0;
          Val val[row_value_capacity];
          for (int r = 0; r < R; ++r) val[r] = linear_predictor_value<R, Order>(r, eta[r]);
          detail_rows::walk_nodes<R, Order>(M, i, val);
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
          // L3 once per unit on (p <= q, t), pair-major: the contractions below read it several times per unit
          // (observed: each sorted triple a <= b <= c of o.d3 scattered to its three splits (pair | t), no sort)
          double L3c[NP2 * R];
          if constexpr (observed) {
            for (int a3 = 0; a3 < R; ++a3)
              for (int b3 = a3; b3 < R; ++b3)
                for (int c3i = b3; c3i < R; ++c3i) {
                  const double v = T.s3 * T.d3[packed_triple<R>(a3, b3, c3i)];
                  L3c[packed_pair(a3, b3, R) * R + c3i] = v;
                  L3c[packed_pair(a3, c3i, R) * R + b3] = v;
                  L3c[packed_pair(b3, c3i, R) * R + a3] = v;
                }
          } else {
            for (int p = 0; p < R; ++p)
              for (int q = p; q < R; ++q)
                for (int t = 0; t < R; ++t) L3c[packed_pair(p, q, R) * R + t] = T.l3(p, q, t);
          }
          // M_pq over the pairs of design entries, each unordered pair once (M is symmetric)
          double Mq[R][R];
          for (int p = 0; p < R; ++p)
            for (int q = 0; q < R; ++q) Mq[p][q] = 0.0;
          for (int e1 = 0; e1 < M.width; ++e1) {
            const int s1 = M.design_slot(i, e1);
            if (s1 < 0) continue;
            const double v1 = M.design_value(i, e1);
            const int p1 = M.entry_predictor(e1);
            for (int e2 = 0; e2 <= e1; ++e2) {
              const int s2 = M.design_slot(i, e2);
              if (s2 < 0) continue;
              const double h = Hi(s1 >= s2 ? M.information_position(b, s1, s2) : M.information_position(b, s2, s1));
              const double c = v1 * M.design_value(i, e2) * h;
              const int p2 = M.entry_predictor(e2);
              Mq[p1][p2] += c;
              if (e2 != e1) Mq[p2][p1] += c;
            }
          }
          double c3[R];
          for (int t = 0; t < R; ++t) {
            double v = 0.0;
            for (int p = 0; p < R; ++p)
              for (int q = p; q < R; ++q) v += (p == q ? 1.0 : 2.0) * L3c[packed_pair(p, q, R) * R + t] * Mq[p][q];
            c3[t] = v;
          }
          for (int e = 0; e < M.width; ++e) {
            const int s = M.design_slot(i, e);
            if (s >= 0) tau[s] += M.design_value(i, e) * c3[M.entry_predictor(e)];
          }
          if constexpr (Order >= 4) {
            // xi_a,p
            LAPLACE_ENGINE_OUTER_XI
            for (int dd = 0; dd < nA; ++dd)
              for (int p = 0; p < R; ++p) xi[dd][p] = 0.0;
            for (int e = 0; e < M.width; ++e) {
              const int s = M.design_slot(i, e);
              if (s < 0) continue;
              const double v = M.design_value(i, e);
              const int p = M.entry_predictor(e);
              for (int dd = 0; dd < nA; ++dd) xi[dd][p] += v * vl[dd][s];
            }
            // L4 once per unit on (p <= q, t <= u), pair-major, read by N4 and F4
            // (observed: each sorted quadruple x0 <= x1 <= x2 <= x3 of o.d4 scattered to its six splits
            // (pair | pair), no sort)
            double L4c[NP2 * NP2];
            if constexpr (observed) {
              for (int x0 = 0; x0 < R; ++x0)
                for (int x1 = x0; x1 < R; ++x1)
                  for (int x2 = x1; x2 < R; ++x2)
                    for (int x3 = x2; x3 < R; ++x3) {
                      const double v = T.d4[packed_quad<R>(x0, x1, x2, x3)];
                      const int p01 = packed_pair(x0, x1, R), p23 = packed_pair(x2, x3, R);
                      const int p02 = packed_pair(x0, x2, R), p13 = packed_pair(x1, x3, R);
                      const int p03 = packed_pair(x0, x3, R), p12 = packed_pair(x1, x2, R);
                      L4c[p01 * NP2 + p23] = L4c[p23 * NP2 + p01] = v;
                      L4c[p02 * NP2 + p13] = L4c[p13 * NP2 + p02] = v;
                      L4c[p03 * NP2 + p12] = L4c[p12 * NP2 + p03] = v;
                    }
            } else {
              for (int p = 0; p < R; ++p)
                for (int q = p; q < R; ++q)
                  for (int t = 0; t < R; ++t)
                    for (int u = t; u < R; ++u) L4c[packed_pair(p, q, R) * NP2 + packed_pair(t, u, R)] = T.l4(p, q, t, u);
            }
            // N4_tu = sum_pq L4_pqtu M_pq, on t <= u (L4 is symmetric in (t, u) on both routes)
            double N4[R][R];
            for (int t = 0; t < R; ++t)
              for (int u = t; u < R; ++u) {
                double v = 0.0;
                for (int p = 0; p < R; ++p)
                  for (int q = p; q < R; ++q)
                    v += (p == q ? 1.0 : 2.0) * L4c[packed_pair(p, q, R) * NP2 + packed_pair(t, u, R)] * Mq[p][q];
                N4[t][u] = N4[u][t] = w4 * v;
              }
            int ab = 0;
            for (int da = 0; da < nA; ++da)
              for (int db = da; db < nA; ++db, ++ab) {
                double z[R], qv = 0.0;
                for (int t = 0; t < R; ++t) {
                  double v = 0.0;
                  // T[v_a, v_b]: the observed pass only (the expected one leaves rh zero)
                  if (Info == marginal_determinant_information::observed)  // a plain if: nvcc rejects a brace-less if constexpr in the lambda
                    for (int p = 0; p < R; ++p)
                      for (int q = p; q < R; ++q)
                        v += L3c[packed_pair(p, q, R) * R + t] * (p == q ? xi[da][p] * xi[db][p] : xi[da][p] * xi[db][q] + xi[da][q] * xi[db][p]);
                  z[t] = v;
                  for (int u = 0; u < R; ++u) qv += N4[t][u] * xi[da][t] * xi[db][u];
                }
                qq[ab] += qv;
                if (Info == marginal_determinant_information::observed)  // a plain if: nvcc rejects a brace-less if constexpr in the lambda
                  for (int e = 0; e < M.width; ++e) {
                    const int s = M.design_slot(i, e);
                    if (s >= 0) rh[ab][s] += M.design_value(i, e) * z[M.entry_predictor(e)];
                  }
              }
            for (int dd = 0; dd < nA; ++dd) {
              double C[R][R];
              for (int p = 0; p < R; ++p)
                for (int q = p; q < R; ++q) {
                  double v = 0.0;
                  for (int t = 0; t < R; ++t) v += L3c[packed_pair(p, q, R) * R + t] * xi[dd][t];
                  C[p][q] = C[q][p] = v;
                }
              for (int e1 = 0; e1 < M.width; ++e1) {
                const int s1 = M.design_slot(i, e1);
                if (s1 < 0) continue;
                const double v1 = M.design_value(i, e1);
                const int p1 = M.entry_predictor(e1);
                for (int e2 = 0; e2 <= e1; ++e2) {
                  const int s2 = M.design_slot(i, e2);
                  if (s2 < 0) continue;
                  double c = v1 * M.design_value(i, e2) * C[p1][M.entry_predictor(e2)];
                  if (e1 != e2 && s1 == s2) c *= 2.0;  // both orders of the pair fall on the diagonal
                  hd[dd][s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
                }
              }
            }
            if (Order == 5 || nJ > 0) {
              // m_p and W_pj from the columns of V after the directions, then K_pqt = kappa[W, W, W]
              constexpr int JC = outer_cumulant_vector_capacity;
              double mp[R], Wp[R][JC];
              for (int p = 0; p < R; ++p) {
                mp[p] = 0.0;
                for (int j = 0; j < nJ; ++j) Wp[p][j] = 0.0;
              }
              for (int e = 0; e < M.width; ++e) {
                const int s = M.design_slot(i, e);
                if (s < 0) continue;
                const double v = M.design_value(i, e);
                const int p = M.entry_predictor(e);
                mp[p] += v * V(gi[s], nA);
                for (int j = 0; j < nJ; ++j) Wp[p][j] += v * V(gi[s], nA + 1 + j);
              }
              constexpr int NT3 = (R + 2) * (R + 1) * R / 6;
              double Kt[NT3];  // packed on p <= q <= t, then pair-major in Ktc
              for (int x = 0; x < NT3; ++x) Kt[x] = 0.0;
              for (int j = 0; j < nJ; ++j)
                for (int k = 0; k < nJ; ++k)
                  for (int l = 0; l < nJ; ++l) {
                    const double kap = third_cumulant((j * nJ + k) * nJ + l);
                    if (kap == 0.0) continue;
                    for (int p = 0; p < R; ++p)
                      for (int q = p; q < R; ++q) {
                        const double pq = kap * Wp[p][j] * Wp[q][k];
                        for (int t = q; t < R; ++t) Kt[packed_triple<R>(p, q, t)] += pq * Wp[t][l];
                      }
                  }
              // Kt pair-major once per unit, each sorted triple scattered to its three splits
              double Ktc[NP2 * R];
              for (int a3 = 0; a3 < R; ++a3)
                for (int b3 = a3; b3 < R; ++b3)
                  for (int c3i = b3; c3i < R; ++c3i) {
                    const double v = Kt[packed_triple<R>(a3, b3, c3i)];
                    Ktc[packed_pair(a3, b3, R) * R + c3i] = v;
                    Ktc[packed_pair(a3, c3i, R) * R + b3] = v;
                    Ktc[packed_pair(b3, c3i, R) * R + a3] = v;
                  }
              // the fourth derivatives against the third moment E3_pqt = 3 m_p M_qt + K_pqt (L4 symmetric):
              // F_u = sum_pqt L4_pqtu E3_pqt, spread on the unit's design entries; over p <= q with E3
              // symmetrized in (p, q)
              if (nJ > 0) {
                // E3 symmetrized in (p, q) once per unit, then F_u over (p <= q, t)
                double E3s[NP2 * R];
                for (int p = 0; p < R; ++p)
                  for (int q = p; q < R; ++q)
                    for (int t = 0; t < R; ++t) {
                      const double kt = Ktc[packed_pair(p, q, R) * R + t];
                      E3s[packed_pair(p, q, R) * R + t] = p == q ? 3.0 * mp[p] * Mq[p][t] + kt
                                                                 : 3.0 * (mp[p] * Mq[q][t] + mp[q] * Mq[p][t]) + 2.0 * kt;
                    }
                double F4[R];
                for (int u = 0; u < R; ++u) {
                  double f = 0.0;
                  for (int pq = 0; pq < NP2; ++pq)
                    for (int t = 0; t < R; ++t)
                      f += L4c[pq * NP2 + (t <= u ? packed_pair(t, u, R) : packed_pair(u, t, R))] * E3s[pq * R + t];
                  F4[u] = w4 * f;
                }
                for (int e = 0; e < M.width; ++e) {
                  const int s = M.design_slot(i, e);
                  if (s >= 0) ph[s] += M.design_value(i, e) * F4[M.entry_predictor(e)];
                }
              }
              if constexpr (Order == 5) {
              // G5_uv = sum_pqt L5_pqtuv M_pq m_t and K5_uv = sum_pqt L5_pqtuv K_pqt, on u <= v and p <= q
              double G5[R][R], K5[R][R];
              for (int u = 0; u < R; ++u)
                for (int v = u; v < R; ++v) {
                  double g = 0.0, k = 0.0;
                  for (int p = 0; p < R; ++p)
                    for (int q = p; q < R; ++q) {
                      double gt = 0.0, kt = 0.0;
                      for (int t = 0; t < R; ++t) {
                        const double l5 = T.l5(p, q, t, u, v);
                        gt += l5 * mp[t];
                        kt += l5 * Ktc[packed_pair(p, q, R) * R + t];
                      }
                      const double f = p == q ? 1.0 : 2.0;
                      g += f * Mq[p][q] * gt, k += f * kt;
                    }
                  G5[u][v] = G5[v][u] = g, K5[u][v] = K5[v][u] = k;
                }
              int ab5 = 0;
              for (int da = 0; da < nA; ++da)
                for (int db = da; db < nA; ++db, ++ab5) {
                  double hv = 0.0, kv = 0.0;
                  for (int u = 0; u < R; ++u)
                    for (int v = 0; v < R; ++v) {
                      const double xx = xi[da][u] * xi[db][v];
                      hv += G5[u][v] * xx, kv += K5[u][v] * xx;
                    }
                  h5[ab5] += hv, k5[ab5] += kv;
                }
              }
            }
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
