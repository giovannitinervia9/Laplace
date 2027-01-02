// The body of one block of assemble_rows() (row_kernels.hpp), included in the lambda of each route: the
// stack route (local arrays of fixed capacity) and the scratch route (the same names bound to a buffer of
// the block's own size in team scratch). Before the include the lambda declares a, N, instance, L, xl
// (filled), f, gl and Hl, and on the host `four`, the space for the units whose information is added together; b is the block. Not a header: included only inside those two lambdas.
        if constexpr (S::want_g)
          for (int s = 0; s < L; ++s) gl[s] = 0.0;
        if constexpr (S::want_h)
          for (int s = 0; s < L * (L + 1) / 2; ++s) Hl[s] = 0.0;
#if !defined(KOKKOS_ENABLE_CUDA)
        // the units whose information waits to be added: their values by slot, the values times the weights, the informations
        const int pairs = M.R * (M.R + 1) / 2;
        double* const weighted = S::want_h ? four + detail_rows::rows_summed_together * L : four;
        double* const waiting = S::want_h ? weighted + detail_rows::rows_summed_together * L : four;
#if LAPLACE_ENGINE_ROWS_RT
        const bool together = S::want_h && M.rows_together && !rt;
#else
        const bool together = S::want_h && M.rows_together;
#endif
        int held = 0;
#endif
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          // the node layer (detail_layer) does every step that does not depend on the distrib: eta, the walk of the
          // nodes and theta (forward), then the chain rule from theta to eta and the spread over the design
          // entries (row_backward); the body only calls the distrib
          const double* rec = &M.unit_record(i, 0);  // the response, then the data fields
          const double wi = M.has_weight ? M.weight(i) : 1.0;
          double th[S::P + 1];  // theta, then with a response node (Resp) the response y and the contribution c
          if constexpr (!S::want_g) {
            detail_layer::forward_values<S::P, Smooth>(M, i, xl, th);
            const D d = distrib::distrib_at_unit(instance, th, rec + 1);
            const double y = detail_rows::unit_response<Resp, D>(th, rec);
            f -= wi * detail_rows::unit_log_density<Resp>(M, d, y, th);
          } else {
            alignas(double) unsigned char vb[detail_layer::value_buffer_bytes<S::K>];
#if LAPLACE_ENGINE_ROWS_RT
            // the run-time form (scratch route only): the values in the workspace ws, E and P at run time
            if (rt) detail_runtime::rt_forward(M, i, xl, S::K, S::P, ws, th);
            else
#endif
              detail_layer::forward<S::P, S::K, Smooth>(M, i, xl, vb, th);
            const D d = distrib::distrib_at_unit(instance, th, rec + 1);
            const double y = detail_rows::unit_response<Resp, D>(th, rec);
            f -= wi * detail_rows::unit_log_density<Resp>(M, d, y, th);
            const auto l1 = detail_rows::unit_log_density_dk<1, Resp>(M, d, y);
#if defined(KOKKOS_ENABLE_CUDA)
            double* const kept = nullptr;
#else
            double* const kept = together ? waiting + held * pairs : nullptr;
#endif
            (void)kept;
            const double* h = nullptr;  // observed: d2 l; expected: the distrib's information I
            if constexpr (Q == row_quantity::observed_information) {
              const auto l2 = detail_rows::unit_log_density_dk<2, Resp>(M, d, y);
              h = l2.v;
#if LAPLACE_ENGINE_ROWS_RT
              if (rt) detail_runtime::rt_row_backward<Q>(M, i, xl, S::P, ws, wi, l1.v, h, gl, Hl);
              else
#endif
                detail_layer::row_backward<S::P, Q, Smooth>(M, i, xl, vb, wi, l1.v, h, gl, Hl, kept);
            } else if constexpr (Q == row_quantity::expected_information) {
              const auto I = distrib::distrib_expected_info<0>(d);
              h = I.v;
#if LAPLACE_ENGINE_ROWS_RT
              if (rt) detail_runtime::rt_row_backward<Q>(M, i, xl, S::P, ws, wi, l1.v, h, gl, Hl);
              else
#endif
                detail_layer::row_backward<S::P, Q, Smooth>(M, i, xl, vb, wi, l1.v, h, gl, Hl, kept);
            } else {
#if LAPLACE_ENGINE_ROWS_RT
              if (rt) detail_runtime::rt_row_backward<Q>(M, i, xl, S::P, ws, wi, l1.v, h, gl, Hl);
              else
#endif
                detail_layer::row_backward<S::P, Q, Smooth>(M, i, xl, vb, wi, l1.v, h, gl, Hl);
            }
#if !defined(KOKKOS_ENABLE_CUDA)
            if (together) {
              for (int s = 0; s < L; ++s) four[held * L + s] = M.design_value(i, M.slot_entry(s));
              if (++held == detail_rows::rows_summed_together || i + 1 == M.block_end(b)) {
                detail_rows::add_information_of_rows(held, L, M.R, M.slot_predictor.data(), four, waiting, weighted, Hl);
                held = 0;
              }
            }
#endif
          }
        }
        a(0) += f;
        if constexpr (S::want_g)
          for (int s = 0; s < L; ++s) a(1 + M.global_index(s, b)) += gl[s];
        if constexpr (S::want_h) {
          for (int r = 0; r < L; ++r)
            for (int c = 0; c <= r; ++c) {
              const int pos = M.information_position(b, r, c);
              if (pos >= 0) a(1 + N + pos) += Hl[detail_rows::lower_index(r, c)];
            }
        }
