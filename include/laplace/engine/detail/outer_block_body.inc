// The body of one block of assemble_outer_rows() (outer_rows.hpp), included in the lambda of each route:
// the stack route (local arrays of fixed capacity) and the scratch route (the same names bound to a buffer
// of the block's own size in team scratch). Before the include the lambda declares a, out, nA, V, instance,
// L, gi, xl, tau (filled), hd, rh, qq, vl, ph, h5, k5, nJ, third_cumulant, uw, and defines LAPLACE_ENGINE_OUTER_XI_BUF, the
// scratch route's xi buffer (null on the stack route, where xi lives in tw); b is the block. Not a header: included only inside those two lambdas.
// LAPLACE_ENGINE_OUTER_RT is 1 on the scratch route, where the lambda also declares rt (whether the node layer's
// run-time form runs) and ws (its workspace); there each backward step goes to detail_runtime when rt is set.
// At order 4 and above on the scratch route, `part` is set when row_model_view::outer_left_out is non-empty, so the
// block skips the entries of hd and rh on left-out coordinates and lists each unit's remaining design entries after gi.
#if LAPLACE_ENGINE_OUTER_RT
#define LAPLACE_ENGINE_OUTER_RT_CALL                                                                               \
  if (rt)                                                                                                         \
    detail_runtime::rt_outer_backward<Order, Info>(M, i, b, xl, S::P, ws, wi, F.d, F.i0 ? F.i0->v : nullptr,     \
                                                   F.i1 ? F.i1->pair[0].v : nullptr,                             \
                                                   F.i2 ? F.i2->pair[0].v : nullptr, Hi, V, third_cumulant, nA,  \
                                                   nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5, xi_buf);             \
  else
#define LAPLACE_ENGINE_OUTER_UP_CALL                                                                               \
  if constexpr (Info == marginal_determinant_information::observed && !Resp) {                                     \
    if (use_up) {                                                                                                  \
      if (rt) {                                                                                                    \
        detail_runtime::rt_unit_program_outer<Order>(M, i, b, xl, v_up, ws, wi, F.d, Hi, V, third_cumulant, nA,   \
                                                     nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5, xi_buf);            \
      } else {                                                                                                     \
        detail_layer::unit_program_outer<S::P, Order, Smooth>(M, i, b, xl, v_up, wi, F.d, Hi, V, third_cumulant,  \
                                                              nA, nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5,        \
                                                              LAPLACE_ENGINE_OUTER_XI_BUF, bw, sw, tw);           \
      }                                                                                                            \
    } else if (rt) {                                                                                               \
      detail_runtime::rt_outer_backward<Order, Info>(M, i, b, xl, S::P, ws, wi, F.d, F.i0 ? F.i0->v : nullptr,    \
                                                     F.i1 ? F.i1->pair[0].v : nullptr,                             \
                                                     F.i2 ? F.i2->pair[0].v : nullptr, Hi, V, third_cumulant, nA, \
                                                     nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5, xi_buf);            \
    } else {                                                                                                       \
      detail_layer::outer_backward<S::P, Order, Info, Smooth>(M, i, b, xl, vb, wi, F, Hi, V, third_cumulant, nA,  \
                                                              nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5,            \
                                                              LAPLACE_ENGINE_OUTER_XI_BUF, bw, sw, tw);           \
    }                                                                                                              \
  } else {                                                                                                         \
    LAPLACE_ENGINE_OUTER_RT_CALL detail_layer::outer_backward<S::P, Order, Info, Smooth>(                          \
        M, i, b, xl, vb, wi, F, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5,                \
        LAPLACE_ENGINE_OUTER_XI_BUF, bw, sw, tw);                                                                  \
  }
#else
#define LAPLACE_ENGINE_OUTER_RT_CALL
#define LAPLACE_ENGINE_OUTER_UP_CALL                                                                               \
  if constexpr (Info == marginal_determinant_information::observed && !Resp) {                                     \
    if (use_up) {                                                                                                  \
      detail_layer::unit_program_outer<S::P, Order, Smooth>(M, i, b, xl, v_up, wi, F.d, Hi, V, third_cumulant,    \
                                                            nA, nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5,          \
                                                            LAPLACE_ENGINE_OUTER_XI_BUF, bw, sw, tw);             \
    } else {                                                                                                       \
      detail_layer::outer_backward<S::P, Order, Info, Smooth>(M, i, b, xl, vb, wi, F, Hi, V, third_cumulant, nA,  \
                                                              nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5,            \
                                                              LAPLACE_ENGINE_OUTER_XI_BUF, bw, sw, tw);           \
    }                                                                                                              \
  } else {                                                                                                         \
    detail_layer::outer_backward<S::P, Order, Info, Smooth>(M, i, b, xl, vb, wi, F, Hi, V, third_cumulant, nA,    \
                                                            nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5,              \
                                                            LAPLACE_ENGINE_OUTER_XI_BUF, bw, sw, tw);             \
  }
#endif
#if LAPLACE_ENGINE_OUTER_RT
        // the coordinates left out (row_model_view::outer_left_out): the scratch route alone skips their entries
        const bool part = Order >= 4 && M.outer_left_out.extent(0) > 0;
#else
        constexpr bool part = false;
#endif
        (void)part;
        if constexpr (Order >= 4) {
          for (int d = 0; d < nA; ++d) {
            if (part) {
              for (int r = 0; r < L; ++r)
                if (M.outer_left_out(gi[r]) == 0)
                  for (int c = 0; c <= r; ++c)
                    if (M.outer_left_out(gi[c]) == 0) hd[d][detail_rows::lower_index(r, c)] = 0.0;
            } else {
              for (int q = 0; q < L * (L + 1) / 2; ++q) hd[d][q] = 0.0;
            }
            for (int s = 0; s < L; ++s) vl[d][s] = V(gi[s], d);
          }
          for (int p = 0; p < nA * (nA + 1) / 2; ++p) {
            qq[p] = 0.0;
            if (!part) {
              for (int s = 0; s < L; ++s) rh[p][s] = 0.0;
            }
          }
          if (part) {
            for (int s = 0; s < L; ++s)
              if (M.outer_left_out(gi[s]) == 0)
                for (int p = 0; p < nA * (nA + 1) / 2; ++p) rh[p][s] = 0.0;
          }
          for (int s = 0; nJ > 0 && s < L; ++s) ph[s] = 0.0;
        }
        if constexpr (Order == 5) {
          for (int p = 0; p < nA * (nA + 1) / 2; ++p) h5[p] = 0.0, k5[p] = 0.0;
        }
        const bool use_up = up && unit_program_order(M, Order);
        (void)use_up;
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          // the node layer (detail_layer) does every step that does not depend on the distrib: eta, the walk of the
          // nodes and theta (forward), then the chain rule from theta to eta and the contractions (outer_backward);
          // the body only calls the distrib
          const double* rec = &M.unit_record(i, 0);  // the response, then the data fields
          const double wi = M.has_weight ? M.weight(i) : 1.0;
#if LAPLACE_ENGINE_OUTER_RT
          if (part) {
            int kept = 0;
            for (int e = 0; e < M.width; ++e) {
              const int s = M.design_slot(i, e);
              if (s >= 0 && M.outer_left_out(gi[s]) == 0) gi[L + 1 + kept++] = e;
            }
            gi[L] = kept;
          }
#endif
          double th[S::P + 1];  // theta, then with a response node (Resp) the response y and the contribution c
          double v_up[row_value_capacity];
          unsigned char* const vb = reinterpret_cast<unsigned char*>(uw);  // the walk's values (outer_unit_ws_doubles)
          const int Ew = detail_layer::layer_directions(M);
          double* const bw = uw + (Ew + M.n_nodes) * detail_outer::predictor_value_doubles(Ew, Order);
          double* const sw = bw + detail_outer::outer_backward_ws_doubles(
                                      Ew, S::P, Order, Info == marginal_determinant_information::observed);
          double* const tw = sw + detail_outer::outer_smooth_ws_doubles(
                                      Ew, Order, Info == marginal_determinant_information::observed, Smooth);
          if constexpr (Info == marginal_determinant_information::observed && !Resp) {
            if (use_up) {
              detail_layer::forward_all_values<Smooth>(M, i, xl, v_up);
              for (int j = 0; j < S::P; ++j) th[j] = v_up[M.param_value[j]];
            } else {
#if LAPLACE_ENGINE_OUTER_RT
              // the run-time form (scratch route only): the values in the workspace ws, E and P at run time
              static_assert(sizeof(distrib::sym_tensor<S::P, 1>) == S::P * sizeof(double) &&
                                sizeof(distrib::sym_tensor<S::P, 2>) == S::P * (S::P + 1) / 2 * sizeof(double),
                            "the run-time layer reads the expected information's derivatives as one flat array");
              if (rt) detail_runtime::rt_forward(M, i, xl, Order, S::P, ws, th);
              else
#endif
                detail_layer::forward<S::P, Order, Smooth>(M, i, xl, vb, th);
            }
          } else {
            (void)v_up;
#if LAPLACE_ENGINE_OUTER_RT
            // the run-time form (scratch route only): the values in the workspace ws, E and P at run time
            static_assert(sizeof(distrib::sym_tensor<S::P, 1>) == S::P * sizeof(double) &&
                              sizeof(distrib::sym_tensor<S::P, 2>) == S::P * (S::P + 1) / 2 * sizeof(double),
                          "the run-time layer reads the expected information's derivatives as one flat array");
            if (rt) detail_runtime::rt_forward(M, i, xl, Order, S::P, ws, th);
            else
#endif
              detail_layer::forward<S::P, Order, Smooth>(M, i, xl, vb, th);
          }
          const D d = distrib::distrib_at_unit(instance, th, rec + 1);
          const double y = detail_rows::unit_response<Resp, D>(th, rec);
          detail_layer::outer_distrib_tensors<S::P> F;
          if constexpr (Info == marginal_determinant_information::observed) {
            const auto l1 = detail_rows::unit_log_density_dk<1, Resp>(M, d, y);
            const auto l2 = detail_rows::unit_log_density_dk<2, Resp>(M, d, y);
            const auto l3 = detail_rows::unit_log_density_dk<3, Resp>(M, d, y);
            F.d[0] = l1.v, F.d[1] = l2.v, F.d[2] = l3.v;
            if constexpr (Order >= 4) {
              const auto l4 = detail_rows::unit_log_density_dk<4, Resp>(M, d, y);
              F.d[3] = l4.v;
              if constexpr (Order == 5) {
                const auto l5 = detail_rows::unit_log_density_dk<5, Resp>(M, d, y);
                F.d[4] = l5.v;
                LAPLACE_ENGINE_OUTER_UP_CALL
              } else {
                LAPLACE_ENGINE_OUTER_UP_CALL
              }
            } else {
              LAPLACE_ENGINE_OUTER_UP_CALL
            }
          } else {
            (void)y;
            const auto I0 = distrib::distrib_expected_info<0>(d);
            const auto I1 = distrib::distrib_expected_info<1>(d);
            F.i0 = &I0, F.i1 = &I1;
            if constexpr (Order == 4) {
              const auto I2 = distrib::distrib_expected_info<2>(d);
              F.i2 = &I2;
              LAPLACE_ENGINE_OUTER_RT_CALL detail_layer::outer_backward<S::P, Order, Info, Smooth>(M, i, b, xl, vb, wi, F, Hi, V, third_cumulant, nA,
                                                                      nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5,
                                                                      LAPLACE_ENGINE_OUTER_XI_BUF, bw, sw, tw);
            } else {
              LAPLACE_ENGINE_OUTER_RT_CALL detail_layer::outer_backward<S::P, Order, Info, Smooth>(M, i, b, xl, vb, wi, F, Hi, V, third_cumulant, nA,
                                                                      nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5,
                                                                      LAPLACE_ENGINE_OUTER_XI_BUF, bw, sw, tw);
            }
          }
        }
        for (int s = 0; s < L; ++s) a(out.tau() + gi[s]) += tau[s];
        if constexpr (Order >= 4) {
          for (int dd = 0; dd < nA; ++dd)
            for (int r = 0; r < L; ++r) {
              if (part && M.outer_left_out(gi[r]) != 0) continue;
              for (int c = 0; c <= r; ++c) {
                if (part && M.outer_left_out(gi[c]) != 0) continue;
                const int pos = M.information_position(b, r, c);
                if (pos >= 0) a(out.third_direction(dd) + pos) += hd[dd][detail_rows::lower_index(r, c)];
              }
            }
          for (int p = 0; p < nA * (nA + 1) / 2; ++p) {
            if (!part) {
              for (int s = 0; s < L; ++s) a(out.third_pair(p) + gi[s]) += rh[p][s];
            }
            a(out.fourth_pair(p)) += qq[p];
          }
          if (part) {
            for (int s = 0; s < L; ++s)
              if (M.outer_left_out(gi[s]) == 0)
                for (int p = 0; p < nA * (nA + 1) / 2; ++p) a(out.third_pair(p) + gi[s]) += rh[p][s];
          }
          for (int s = 0; nJ > 0 && s < L; ++s) a(out.fourth_third_moment(Order) + gi[s]) += ph[s];
        }
        if constexpr (Order == 5) {
          for (int p = 0; p < nA * (nA + 1) / 2; ++p) {
            a(out.fifth_mean_pair(p)) += h5[p];
            a(out.fifth_cumulant_pair(p)) += k5[p];
          }
        }
#undef LAPLACE_ENGINE_OUTER_RT_CALL
#undef LAPLACE_ENGINE_OUTER_UP_CALL
