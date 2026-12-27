// The contractions of one unit of an outer pass (outer_rows.hpp), included where the unit's derivative tensors T in
// the R bases are ready: in the body of assemble_outer_rows() (the bases are the linear predictors, the entries
// the unit's design entries) and in detail_outer::smooth_outer_unit() (route b2: the bases are the linear
// predictors and the channels of the smooth node, the entries its leaf list). Before the include the includer
// declares R, NP2, observed, T, w4, M, i, b, Hi, V, nA, nJ, third_cumulant, gi, tau, hd, rh, qq, vl, ph, h5, k5, tw
// and defines LAPLACE_ENGINE_OUTER_XI and the entry accessors LAPLACE_OUTER_N, LAPLACE_OUTER_SLOT(e),
// LAPLACE_OUTER_VALUE(e), LAPLACE_OUTER_BASE(e). Not a header.
          constexpr int JC = outer_cumulant_vector_capacity;
          constexpr int NT3 = (R + 2) * (R + 1) * R / 6;
          constexpr int oL3c = 0, oMq = oL3c + NP2 * R, oc3 = oMq + R * R, oL4c = oc3 + R, oN4 = oL4c + NP2 * NP2,
                        oz = oN4 + R * R, oC = oz + R, omp = oC + R * R, oWp = omp + R, oKt = oWp + R * JC,
                        oKtc = oKt + NT3, oE3s = oKtc + NP2 * R, oF4 = oE3s + NP2 * R, oG5 = oF4 + R, oK5 = oG5 + R * R,
                        oxis = oK5 + R * R;
          static_assert(oxis + row_outer_stack_direction_capacity * R == detail_outer::outer_contract_ws_doubles(R),
                        "outer_contract_ws_doubles must match the contraction area layout");
          // L3 once per unit on (p <= q, t), pair-major: the contractions below read it several times per unit
          // (observed: each sorted triple a <= b <= c of o.d3 scattered to its three splits (pair | t), no sort)
          double* const L3c = tw + oL3c;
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
          double (&Mq)[R][R] = *reinterpret_cast<double (*)[R][R]>(tw + oMq);
          for (int p = 0; p < R; ++p)
            for (int q = 0; q < R; ++q) Mq[p][q] = 0.0;
          for (int e1 = 0; e1 < LAPLACE_OUTER_N; ++e1) {
            const int s1 = LAPLACE_OUTER_SLOT(e1);
            if (s1 < 0) continue;
            const double v1 = LAPLACE_OUTER_VALUE(e1);
            const int p1 = LAPLACE_OUTER_BASE(e1);
            for (int e2 = 0; e2 <= e1; ++e2) {
              const int s2 = LAPLACE_OUTER_SLOT(e2);
              if (s2 < 0) continue;
              const double h = Hi(s1 >= s2 ? M.information_position(b, s1, s2) : M.information_position(b, s2, s1));
              const double c = v1 * LAPLACE_OUTER_VALUE(e2) * h;
              const int p2 = LAPLACE_OUTER_BASE(e2);
              Mq[p1][p2] += c;
              if (e2 != e1) Mq[p2][p1] += c;
            }
          }
          double* const c3 = tw + oc3;
          for (int t = 0; t < R; ++t) {
            double v = 0.0;
            for (int p = 0; p < R; ++p)
              for (int q = p; q < R; ++q) v += (p == q ? 1.0 : 2.0) * L3c[packed_pair(p, q, R) * R + t] * Mq[p][q];
            c3[t] = v;
          }
          for (int e = 0; e < LAPLACE_OUTER_N; ++e) {
            const int s = LAPLACE_OUTER_SLOT(e);
            if (s >= 0) tau[s] += LAPLACE_OUTER_VALUE(e) * c3[LAPLACE_OUTER_BASE(e)];
          }
          if constexpr (Order >= 4) {
            // xi_a,p
            LAPLACE_ENGINE_OUTER_XI
            // T[v_a, v_b] and T[v_a] are spread on the entries that stay (outer_block_body.inc lists them after gi), or on all
            const bool part = xi_buf != nullptr && M.outer_left_out.extent(0) > 0;
            const int* const stay = part ? gi + M.n_local() + 1 : nullptr;
            const int n_stay = part ? gi[M.n_local()] : LAPLACE_OUTER_N;
            for (int dd = 0; dd < nA; ++dd)
              for (int p = 0; p < R; ++p) xi[dd][p] = 0.0;
            for (int e = 0; e < LAPLACE_OUTER_N; ++e) {
              const int s = LAPLACE_OUTER_SLOT(e);
              if (s < 0) continue;
              const double v = LAPLACE_OUTER_VALUE(e);
              const int p = LAPLACE_OUTER_BASE(e);
              for (int dd = 0; dd < nA; ++dd) xi[dd][p] += v * vl[dd][s];
            }
            // L4 once per unit on (p <= q, t <= u), pair-major, read by N4 and F4
            // (observed: each sorted quadruple x0 <= x1 <= x2 <= x3 of o.d4 scattered to its six splits
            // (pair | pair), no sort)
            double* const L4c = tw + oL4c;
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
            double (&N4)[R][R] = *reinterpret_cast<double (*)[R][R]>(tw + oN4);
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
                double* const z = tw + oz;
                double qv = 0.0;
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
                  for (int k = 0; k < n_stay; ++k) {
                    const int e = part ? stay[k] : k;
                    const int s = LAPLACE_OUTER_SLOT(e);
                    if (s >= 0) rh[ab][s] += LAPLACE_OUTER_VALUE(e) * z[LAPLACE_OUTER_BASE(e)];
                  }
              }
            for (int dd = 0; dd < nA; ++dd) {
              double (&C)[R][R] = *reinterpret_cast<double (*)[R][R]>(tw + oC);
              for (int p = 0; p < R; ++p)
                for (int q = p; q < R; ++q) {
                  double v = 0.0;
                  for (int t = 0; t < R; ++t) v += L3c[packed_pair(p, q, R) * R + t] * xi[dd][t];
                  C[p][q] = C[q][p] = v;
                }
              for (int k1 = 0; k1 < n_stay; ++k1) {
                const int e1 = part ? stay[k1] : k1;
                const int s1 = LAPLACE_OUTER_SLOT(e1);
                if (s1 < 0) continue;
                const double v1 = LAPLACE_OUTER_VALUE(e1);
                const int p1 = LAPLACE_OUTER_BASE(e1);
                for (int k2 = 0; k2 <= k1; ++k2) {
                  const int e2 = part ? stay[k2] : k2;
                  const int s2 = LAPLACE_OUTER_SLOT(e2);
                  if (s2 < 0) continue;
                  double c = v1 * LAPLACE_OUTER_VALUE(e2) * C[p1][LAPLACE_OUTER_BASE(e2)];
                  if (e1 != e2 && s1 == s2) c *= 2.0;  // both orders of the pair fall on the diagonal
                  hd[dd][s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
                }
              }
            }
            if (Order == 5 || nJ > 0) {
              // m_p and W_pj from the columns of V after the directions, then K_pqt = kappa[W, W, W]
              double* const mp = tw + omp;
              double (&Wp)[R][JC] = *reinterpret_cast<double (*)[R][JC]>(tw + oWp);
              for (int p = 0; p < R; ++p) {
                mp[p] = 0.0;
                for (int j = 0; j < nJ; ++j) Wp[p][j] = 0.0;
              }
              for (int e = 0; e < LAPLACE_OUTER_N; ++e) {
                const int s = LAPLACE_OUTER_SLOT(e);
                if (s < 0) continue;
                const double v = LAPLACE_OUTER_VALUE(e);
                const int p = LAPLACE_OUTER_BASE(e);
                mp[p] += v * V(gi[s], nA);
                for (int j = 0; j < nJ; ++j) Wp[p][j] += v * V(gi[s], nA + 1 + j);
              }
              double* const Kt = tw + oKt;  // packed on p <= q <= t, then pair-major in Ktc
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
              double* const Ktc = tw + oKtc;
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
                double* const E3s = tw + oE3s;
                for (int p = 0; p < R; ++p)
                  for (int q = p; q < R; ++q)
                    for (int t = 0; t < R; ++t) {
                      const double kt = Ktc[packed_pair(p, q, R) * R + t];
                      E3s[packed_pair(p, q, R) * R + t] = p == q ? 3.0 * mp[p] * Mq[p][t] + kt
                                                                 : 3.0 * (mp[p] * Mq[q][t] + mp[q] * Mq[p][t]) + 2.0 * kt;
                    }
                double* const F4 = tw + oF4;
                for (int u = 0; u < R; ++u) {
                  double f = 0.0;
                  for (int pq = 0; pq < NP2; ++pq)
                    for (int t = 0; t < R; ++t)
                      f += L4c[pq * NP2 + (t <= u ? packed_pair(t, u, R) : packed_pair(u, t, R))] * E3s[pq * R + t];
                  F4[u] = w4 * f;
                }
                for (int e = 0; e < LAPLACE_OUTER_N; ++e) {
                  const int s = LAPLACE_OUTER_SLOT(e);
                  if (s >= 0) ph[s] += LAPLACE_OUTER_VALUE(e) * F4[LAPLACE_OUTER_BASE(e)];
                }
              }
              if constexpr (Order == 5) {
              // G5_uv = sum_pqt L5_pqtuv M_pq m_t and K5_uv = sum_pqt L5_pqtuv K_pqt, on u <= v and p <= q
              double (&G5)[R][R] = *reinterpret_cast<double (*)[R][R]>(tw + oG5);
              double (&K5)[R][R] = *reinterpret_cast<double (*)[R][R]>(tw + oK5);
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
