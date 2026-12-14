// The body of one block of assemble_rows() (row_kernels.hpp), included in the lambda of each route: the
// stack route (local arrays of fixed capacity) and the scratch route (the same names bound to a buffer of
// the block's own size in team scratch). Before the include the lambda declares a, N, instance, L, xl
// (filled), f, gl and Hl; b is the block. Not a header: included only inside those two lambdas.
        if constexpr (S::want_g)
          for (int s = 0; s < L; ++s) gl[s] = 0.0;
        if constexpr (S::want_h)
          for (int s = 0; s < L * (L + 1) / 2; ++s) Hl[s] = 0.0;
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          double eta[R];
          for (int r = 0; r < R; ++r) eta[r] = M.has_offset && r < M.R ? M.offset(i, r) : 0.0;  // R = M.R + 1 in a smooth model
          for (int e = 0; e < M.width; ++e) {
            const int s = M.design_slot(i, e);
            if (s >= 0) eta[M.entry_predictor(e)] += M.design_value(i, e) * xl[s];
          }
          const double* rec = &M.unit_record(i, 0);  // the response, then the data fields
          const double y = rec[0], wi = M.has_weight ? M.weight(i) : 1.0;
          double th[S::P];
          if constexpr (!S::want_g) {
            double v[row_value_capacity];
            for (int r = 0; r < R; ++r) v[r] = eta[r];
            detail_rows::walk_node_values<Smooth>(M, i, v, xl);
            for (int j = 0; j < S::P; ++j) th[j] = v[M.param_value[j]];
            const D d = distrib::distrib_at_unit(instance, th, rec + 1);
            f -= wi * detail_rows::log_density(d, y);
          } else {
            predictor_value<R> val[row_value_capacity];
            for (int r = 0; r < R; ++r) val[r] = linear_predictor_value<R>(r, eta[r]);
            detail_rows::walk_nodes<R, S::K, Smooth>(M, i, val, xl);
            const predictor_value<R>* pin[S::P];
            for (int j = 0; j < S::P; ++j) {
              pin[j] = &val[M.param_value[j]];
              th[j] = pin[j]->v;
            }
            const D d = distrib::distrib_at_unit(instance, th, rec + 1);
            f -= wi * detail_rows::log_density(d, y);
            const auto l1 = detail_rows::log_density_d1(d, y);
            predictor_value<R> out;
            chain_rule_d1<R, S::P>(pin, l1.v, out);
            if constexpr (Smooth) {
              {
                // a smooth model (route b2): out is in p = (eta, zeta); the spread over the bases and the leaf
                // list does not depend on the distrib (detail_rows::smooth_spread_rows)
                const auto& uv = val[M.nodes[M.smooth_node].input[0]];
                if constexpr (!S::want_h) {
                  detail_rows::smooth_spread_rows<R, S::K, false, false>(M, i, xl, uv, wi, out.d1, nullptr, gl, Hl);
                } else if constexpr (Q == row_quantity::observed_information) {
                  const auto l2 = detail_rows::log_density_d2(d, y);
                  chain_rule_d2<R, S::P>(pin, l1.v, l2.v, out);
                  detail_rows::smooth_spread_rows<R, S::K, true, true>(M, i, xl, uv, wi, out.d1, out.d2, gl, Hl);
                } else {
                  double ip[S::NP];  // the weighted expected information in p
                  const auto I = distrib::distrib_expected_info<0>(d);
                  for (int ra = 0; ra < R; ++ra)
                    for (int rb = ra; rb < R; ++rb) {
                      double t = 0.0;
                      for (int j = 0; j < S::P; ++j)
                        for (int k = 0; k < S::P; ++k)
                          t += I[j <= k ? packed_pair(j, k, S::P) : packed_pair(k, j, S::P)] * pin[j]->d1[ra] * pin[k]->d1[rb];
                      ip[packed_pair(ra, rb, R)] = wi * t;
                    }
                  detail_rows::smooth_spread_rows<R, S::K, true, false>(M, i, xl, uv, wi, out.d1, ip, gl, Hl);
                }
                continue;
              }
            }
            for (int e = 0; e < M.width; ++e) {
              const int s = M.design_slot(i, e);
              if (s >= 0) gl[s] -= wi * M.design_value(i, e) * out.d1[M.entry_predictor(e)];
            }
            if constexpr (S::want_h) {
              double info[S::NP];  // the information of the unit in eta, packed on sorted pairs
              if constexpr (Q == row_quantity::observed_information) {
                const auto l2 = detail_rows::log_density_d2(d, y);
                chain_rule_d2<R, S::P>(pin, l1.v, l2.v, out);
                for (int q = 0; q < S::NP; ++q) info[q] = -wi * out.d2[q];
              } else {
                const auto I = distrib::distrib_expected_info<0>(d);
                for (int ra = 0; ra < R; ++ra)
                  for (int rb = ra; rb < R; ++rb) {
                    double t = 0.0;
                    for (int j = 0; j < S::P; ++j)
                      for (int k = 0; k < S::P; ++k)
                        t += I[j <= k ? packed_pair(j, k, S::P) : packed_pair(k, j, S::P)] * pin[j]->d1[ra] * pin[k]->d1[rb];
                    info[packed_pair(ra, rb, R)] = wi * t;
                  }
              }
              for (int e1 = 0; e1 < M.width; ++e1) {
                const int s1 = M.design_slot(i, e1);
                if (s1 < 0) continue;
                const double v1 = M.design_value(i, e1);
                const int p1 = M.entry_predictor(e1);
                for (int e2 = 0; e2 <= e1; ++e2) {
                  const int s2 = M.design_slot(i, e2);
                  if (s2 < 0) continue;
                  const int p2 = M.entry_predictor(e2);
                  double c = v1 * M.design_value(i, e2) * info[p1 <= p2 ? packed_pair(p1, p2, R) : packed_pair(p2, p1, R)];
                  if (e1 != e2 && s1 == s2) c *= 2.0;  // both orders of the pair fall on the diagonal
                  Hl[s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
                }
              }
            }
          }
        }
        a(0) += f;
        if constexpr (S::want_g)
          for (int s = 0; s < L; ++s) a(1 + M.global_index(s, b)) += gl[s];
        if constexpr (S::want_h) {
          for (int r = 0; r < L; ++r)
            for (int c = 0; c <= r; ++c) a(1 + N + M.information_position(b, r, c)) += Hl[detail_rows::lower_index(r, c)];
        }
