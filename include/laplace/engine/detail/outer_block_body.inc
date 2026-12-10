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
          // L3[p][q][t]: the derivative along eta_t of the unit's information in (eta_p, eta_q), and at order 4
          // L4[p][q][t][u] the second along (eta_t, eta_u), times w4. Observed: the third derivative of -w l
          // (symmetric) and the fourth of l, w4 = -w. Expected: w d_t K_pq and w d2_tu K_pq (outer_rows.hpp), w4 = 1.
          double L3[R][R][R];
          double L4[Order >= 4 ? R : 1][R][R][R];
          double L5[Order == 5 ? R : 1][Order == 5 ? R : 1][Order == 5 ? R : 1][Order == 5 ? R : 1][Order == 5 ? R : 1];
          double w4 = 1.0;
          if constexpr (Info == marginal_determinant_information::expected) {
            (void)y;
            detail_outer::expected_info_tensors<R, S::P, Order>(d, pin, wi, L3, L4);
          } else {
            const auto l1 = detail_rows::log_density_d1(d, y);
            const auto l2 = detail_rows::log_density_d2(d, y);
            const auto l3 = detail_rows::log_density_d3(d, y);
            Val o;
            chain_rule_d1<R, S::P>(pin, l1.v, o);
            chain_rule_d3<R, S::P>(pin, l1.v, l2.v, l3.v, o);
            for (int p = 0; p < R; ++p)
              for (int q = p; q < R; ++q)
                for (int t = q; t < R; ++t) {
                  const double v = -wi * o.d3[packed_triple<R>(p, q, t)];
                  L3[p][q][t] = L3[p][t][q] = L3[q][p][t] = L3[q][t][p] = L3[t][p][q] = L3[t][q][p] = v;
                }
            if constexpr (Order >= 4) {
              const auto l4 = detail_rows::log_density_d4(d, y);
              chain_rule_d4<R, S::P>(pin, l1.v, l2.v, l3.v, l4.v, o);
              detail_tensor::unpack4<R>(o.d4, L4);
              if constexpr (Order == 5) {
                const auto l5 = detail_rows::log_density_d5(d, y);
                chain_rule_d5<R, S::P>(pin, l1.v, l2.v, l3.v, l4.v, l5.v, o);
                detail_outer::unpack5_scaled<R>(o.d5, -wi, L5);
              } else {
                (void)L5;
              }
            } else {
              (void)L4, (void)L5;
            }
            w4 = -wi;
          }
          // M_pq over the pairs of design entries
          double Mq[R][R];
          for (int p = 0; p < R; ++p)
            for (int q = 0; q < R; ++q) Mq[p][q] = 0.0;
          for (int e1 = 0; e1 < M.width; ++e1) {
            const int s1 = M.design_slot(i, e1);
            if (s1 < 0) continue;
            const double v1 = M.design_value(i, e1);
            const int p1 = M.entry_predictor(e1);
            for (int e2 = 0; e2 < M.width; ++e2) {
              const int s2 = M.design_slot(i, e2);
              if (s2 < 0) continue;
              const double h = Hi(s1 >= s2 ? M.information_position(b, s1, s2) : M.information_position(b, s2, s1));
              Mq[p1][M.entry_predictor(e2)] += v1 * M.design_value(i, e2) * h;
            }
          }
          double c3[R];
          for (int t = 0; t < R; ++t) {
            double v = 0.0;
            for (int p = 0; p < R; ++p)
              for (int q = 0; q < R; ++q) v += L3[p][q][t] * Mq[p][q];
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
            // N4_tu = sum_pq L4_pqtu M_pq, with L4 the full R^4 array
            double N4[R][R];
            for (int t = 0; t < R; ++t)
              for (int u = 0; u < R; ++u) {
                double v = 0.0;
                for (int p = 0; p < R; ++p)
                  for (int q = 0; q < R; ++q) v += L4[p][q][t][u] * Mq[p][q];
                N4[t][u] = w4 * v;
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
                      for (int q = 0; q < R; ++q) v += L3[p][q][t] * xi[da][p] * xi[db][q];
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
                for (int q = 0; q < R; ++q) {
                  double v = 0.0;
                  for (int t = 0; t < R; ++t) v += L3[p][q][t] * xi[dd][t];
                  C[p][q] = v;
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
              double Kt[R][R][R];
              for (int p = 0; p < R; ++p)
                for (int q = 0; q < R; ++q)
                  for (int t = 0; t < R; ++t) Kt[p][q][t] = 0.0;
              for (int j = 0; j < nJ; ++j)
                for (int k = 0; k < nJ; ++k)
                  for (int l = 0; l < nJ; ++l) {
                    const double kap = third_cumulant((j * nJ + k) * nJ + l);
                    if (kap == 0.0) continue;
                    for (int p = 0; p < R; ++p)
                      for (int q = 0; q < R; ++q) {
                        const double pq = kap * Wp[p][j] * Wp[q][k];
                        for (int t = 0; t < R; ++t) Kt[p][q][t] += pq * Wp[t][l];
                      }
                  }
              // the fourth derivatives against the third moment E3_pqt = 3 m_p M_qt + K_pqt (L4 symmetric):
              // F_u = sum_pqt L4_pqtu E3_pqt, spread on the unit's design entries
              if (nJ > 0) {
                double F4[R];
                for (int u = 0; u < R; ++u) {
                  double f = 0.0;
                  for (int p = 0; p < R; ++p)
                    for (int q = 0; q < R; ++q)
                      for (int t = 0; t < R; ++t) f += L4[p][q][t][u] * (3.0 * mp[p] * Mq[q][t] + Kt[p][q][t]);
                  F4[u] = w4 * f;
                }
                for (int e = 0; e < M.width; ++e) {
                  const int s = M.design_slot(i, e);
                  if (s >= 0) ph[s] += M.design_value(i, e) * F4[M.entry_predictor(e)];
                }
              }
              if constexpr (Order == 5) {
              // G5_uv = sum_pqt L5_pqtuv M_pq m_t and K5_uv = sum_pqt L5_pqtuv K_pqt
              double G5[R][R], K5[R][R];
              for (int u = 0; u < R; ++u)
                for (int v = 0; v < R; ++v) {
                  double g = 0.0, k = 0.0;
                  for (int p = 0; p < R; ++p)
                    for (int q = 0; q < R; ++q)
                      for (int t = 0; t < R; ++t) {
                        const double l5 = L5[p][q][t][u][v];
                        g += l5 * Mq[p][q] * mp[t];
                        k += l5 * Kt[p][q][t];
                      }
                  G5[u][v] = g, K5[u][v] = k;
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
