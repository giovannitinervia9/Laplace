#pragma once

// Outer passes (order 3 and order 4, observed information) for a unit whose
// response is a vector (laplace::engine).
//
// Uses the output layout outer_pass_layout and signs of
// assemble_outer_rows<D, Order, marginal_determinant_information::observed>
// without cumulant vectors:
//   order 3   tau_c = sum_rs Hi_rs T_rsc
//   order 4   tau, T[v_a]_rs = sum_c T_rsc v_a,c, T[v_a, v_b]_c = sum_rs T_crs v_a,r v_b,s,
//             q_ab = sum_rstu Hi_rs Q_rstu v_a,t v_b,u
//
// Runs on the scratch route with one slot per thread in M.scratch_buffer and
// no thread-stack array whose size depends on P, R, d or L.

#include <laplace/core/config.hpp>
#include <laplace/engine/detail/vector_unit_cumulants.hpp>
#include <laplace/engine/detail/vector_unit_rows.hpp>
#include <laplace/engine/outer_rows.hpp>

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace laplace::engine {

namespace detail_vector {

// Pulls back the contracted third derivative vector c3t from parameter space to
// predictor space:
//   c3[r_j] += g1_j (c3t_j + (H s)_j) + 2 g2_j u_j + l_j g3_j N_j
// with N_j = M[r_j, r_j], s_j = g2_j N_j, and u_j = sum_k H_jk g1_k M[r_j, r_k].
LAPLACE_HD void pullback_c3(const row_model_view& M, int P, int R, const double* g1, const double* g2,
                            const double* g3, const double* l, const double* H, const double* c3t, const double* N,
                            const double* s, const double* u, double* c3) {
  for (int r = 0; r < R; ++r) c3[r] = 0.0;
  for (int j = 0; j < P; ++j) {
    double hs_j = 0.0;
    const double* const Hj = H + j * P;
    for (int k = 0; k < P; ++k) hs_j += Hj[k] * s[k];
    const int rj = unit_links::predictor_of(M, j);
    c3[rj] += g1[j] * (c3t[j] + hs_j) + 2.0 * g2[j] * u[j] + l[j] * g3[j] * N[j];
  }
}

// Pulls back the directional third-derivative matrix Ct_a from parameter space
// to predictor space:
//   C_a[r_j, r_k] += g1_j Ct_a[j, k] g1_k + g2_j xi_a[r_j] H_jk g1_k + g1_j H_jk g2_k xi_a[r_k]
//   C_a[r_j, r_j] += g2_j (H xt_a)_j + l_j g3_j xi_a[r_j]
// with xt_a[j] = g1_j xi_a[r_j].
LAPLACE_HD void pullback_C(const row_model_view& M, int P, int R, const double* g1, const double* g2,
                           const double* g3, const double* l, const double* H, const double* Ct_a,
                           const double* xi_a, const double* xt_a, double* C_a) {
  for (int q = 0; q < R * R; ++q) C_a[q] = 0.0;
  for (int j = 0; j < P; ++j) {
    const int rj = unit_links::predictor_of(M, j);
    const double g1j = g1[j];
    const double g2j = g2[j];
    const double xaj = xi_a[rj];
    const double g2x_j = g2j * xaj;
    const double* const Hj = H + j * P;
    const double* const Ctj = Ct_a + j * P;
    double hxt_j = 0.0;
    for (int k = 0; k < P; ++k) {
      const int rk = unit_links::predictor_of(M, k);
      const double hjk = Hj[k];
      hxt_j += hjk * xt_a[k];
      C_a[rj * R + rk] += g1j * Ctj[k] * g1[k] + g2x_j * hjk * g1[k] + g1j * hjk * g2[k] * xi_a[rk];
    }
    C_a[rj * R + rj] += g2j * hxt_j + l[j] * g3[j] * xaj;
  }
}

// Pulls back the contracted fourth-derivative scalar nt_ab for pair (a, b) from
// parameter space to predictor space:
//   n_ab = nt_ab + s' Ct_a xt_b + sum_j c3t_j w_j + W(a, b) + W(b, a) + s' H w
//          + 2 sum_jk g2_j xi_a[r_j] H_jk g2_k xi_b[r_k] M[r_j, r_k]
//          + sum_j g3_j N_j (xi_a[r_j] (H xt_b)_j + xi_b[r_j] (H xt_a)_j)
//          + 2 sum_j g3_j xi_a[r_j] xi_b[r_j] u_j
//          + sum_j l_j g4_j N_j xi_a[r_j] xi_b[r_j]
// with w_j = g2_j xi_a[r_j] xi_b[r_j] and
// W(a, b) = 2 sum_jk g2_j xi_a[r_j] Ct_b[j, k] g1_k M[r_j, r_k].
LAPLACE_HD double pullback_n(const row_model_view& M, int P, int R, const double* g1, const double* g2,
                             const double* g3, const double* g4, const double* l, const double* H, const double* c3t,
                             const double* Ct_a, const double* Ct_b, double nt_ab, const double* M_eta,
                             const double* N, const double* s, const double* u, const double* xi_a,
                             const double* xi_b, const double* xt_a, const double* xt_b) {
  double val = nt_ab;
  for (int j = 0; j < P; ++j) {
    const int rj = unit_links::predictor_of(M, j);
    const double xaj = xi_a[rj];
    const double xbj = xi_b[rj];
    const double wj = g2[j] * xaj * xbj;
    const double g2a_j = g2[j] * xaj;
    const double g2b_j = g2[j] * xbj;
    const double sj = s[j];
    const double* const Hj = H + j * P;
    const double* const Ctaj = Ct_a + j * P;
    const double* const Ctbj = Ct_b + j * P;

    double hxt_a = 0.0;
    double hxt_b = 0.0;
    double s_cta_xtb = 0.0;
    double wab = 0.0;
    double wba = 0.0;
    double s_h_w = 0.0;
    double g2h_term = 0.0;

    for (int k = 0; k < P; ++k) {
      const int rk = unit_links::predictor_of(M, k);
      const double xak = xi_a[rk];
      const double xbk = xi_b[rk];
      const double wk = g2[k] * xak * xbk;
      const double hjk = Hj[k];
      const double mrk = M_eta[rj * R + rk];
      const double g1k_mrk = g1[k] * mrk;

      hxt_a += hjk * xt_a[k];
      hxt_b += hjk * xt_b[k];
      s_cta_xtb += Ctaj[k] * xt_b[k];
      wab += Ctbj[k] * g1k_mrk;
      wba += Ctaj[k] * g1k_mrk;
      s_h_w += hjk * wk;
      g2h_term += hjk * g2[k] * xbk * mrk;
    }

    val += sj * s_cta_xtb + c3t[j] * wj + 2.0 * g2a_j * wab + 2.0 * g2b_j * wba + sj * s_h_w +
           2.0 * g2a_j * g2h_term + g3[j] * N[j] * (xaj * hxt_b + xbj * hxt_a) +
           2.0 * g3[j] * xaj * xbj * u[j] + l[j] * g4[j] * N[j] * xaj * xbj;
  }
  return val;
}

// Computes the vector z_ab = C_a xi_b in predictor space (length R):
//   z[r] = sum_s C_a[r, s] xi_b[s].
LAPLACE_HD void pullback_z(int R, const double* C_a, const double* xi_b, double* z) {
  for (int r = 0; r < R; ++r) {
    double v = 0.0;
    const double* const Cr = C_a + r * R;
    for (int s = 0; s < R; ++s) v += Cr[s] * xi_b[s];
    z[r] = v;
  }
}

}  // namespace detail_vector

/**
 * \ingroup engine_vector_rows
 * \brief Executes the observed-information outer pass of order 3 or 4 for a vector-response unit with multivariate
 *        distribution `D`, adding into `acc`.
 *
 * Launches one work item per unit block over `M.n_blocks` on `row_model_view::exec` using the scratch route in
 * `M.scratch_buffer` and `Kokkos::Experimental::ScatterView`. Uses the output layout outer_pass_layout and the signs
 * of `assemble_outer_rows<D, Order, marginal_determinant_information::observed>` without cumulant vectors:
 * - `Order == 3`: accumulates \f$\tau\f$ of length \f$N\f$;
 * - `Order == 4`: also accumulates \f$T[v_a]\f$ on the information layout, \f$T[v_a, v_b]\f$ of length \f$N\f$, and
 *   \f$q_{ab}\f$ for pairs \f$0 \le a \le b < A\f$.
 *
 * When every parameter reads its own predictor directly (\f$R = P\f$ and `param_value[j] == j`), the kernel is called
 * directly on the predictor-space matrix \f$M\f$ and directions \f$\xi_a\f$ without link pullbacks. Parameters may also
 * read any pointwise node (links, library nodes, compiled formulas, nested nodes, and a smooth_of_value node), in which
 * case the general node-value route is used.
 *
 * \tparam D Multivariate distribution type satisfying `distrib::multivariate_distrib`.
 * \tparam Order Pass order: `3` or `4`.
 * \param M Built device model view.
 * \param law Multivariate distribution instance copied by value into the kernel.
 * \param x Device view of coordinates of length \f$N = \f$ `M.n_coordinates()`.
 * \param Hi Device \f$H^{-1}\f$ on the information layout (outer_information_view).
 * \param V Device directions, \f$N \times A\f$ column-major (outer_matrix_view; unused when `Order == 3`).
 * \param n_directions Number of directions \f$A\f$ (ignored when `Order == 3`).
 * \param acc Device accumulator view of length `outer_pass_layout{N, A, M.information_size}.size(Order)`.
 *
 * \see assemble_outer_rows(), assemble_vector_rows(), outer_pass_layout, row_model_view
 */
template <class D, int Order>
void assemble_vector_outer_rows(const row_model_view& M, const D& law,
                                const Kokkos::View<const double*, row_model_view::mem>& x,
                                const outer_information_view& Hi, const outer_matrix_view& V, int n_directions,
                                const row_model_view::dview& acc) {
  static_assert(Order == 3 || Order == 4, "assemble_vector_outer_rows supports Order 3 or 4 only");

  const int nA = Order == 4 ? n_directions : 0;
  if (nA < 0) {
    throw std::invalid_argument("assemble_vector_outer_rows: n_directions must be non-negative");
  }
  if (Order == 4 && nA > 0 && static_cast<long>(V.extent(1)) < nA) {
    throw std::invalid_argument("assemble_vector_outer_rows: V must hold at least n_directions columns");
  }

  const distrib::mv_unit_incomplete_kernel<D> kernel(law, M.has_missing);
  const int P = kernel.param_size();
  const int d = law.dim();
  detail_vector::check_vector_model("assemble_vector_outer_rows", M, P, d, detail_vector::unit_data_size(law));
  if (M.n_blocks == 0) return;

  const bool general = detail_vector::needs_general_route(M, P);
  const bool direct = !general && detail_vector::unit_links::is_direct(M, P);
  const detail_vector::unit_value_layout Y =
      general ? detail_vector::build_unit_value_layout("assemble_vector_outer_rows", M, P, Order)
              : detail_vector::unit_value_layout{};
  const detail_vector::general_outer_layout GL =
      general ? detail_vector::build_general_outer_layout(Y, P, nA, Order) : detail_vector::general_outer_layout{};

  using exec = row_model_view::exec;
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  using team_policy = Kokkos::TeamPolicy<exec>;
  using member = typename team_policy::member_type;

  const int N = M.n_coordinates();
  const int Lh = M.n_local();
  const int R = M.R;
  const int nAA = nA * (nA + 1) / 2;
  const outer_pass_layout out{N, nA, M.information_size};
  const int kws_doubles = kernel.scratch_size(Order, nA);

  // Per-thread scratch layout (all doubles, followed by gi as ints):
  //   Block sums: xl (L), tau (L), [Order 4: hd (nA * L(L+1)/2), rh (nAA * L), qq (nAA), vl (nA * L)]
  //   Unit work:  the larger of the standard route (xi, eta, theta, M_eta, c3, ..., kws) and the
  //               general route (GL.total + kws_doubles) when general is true,
  //   trailing:   gi (L ints, rounded up to doubles).
  const std::size_t ls = static_cast<std::size_t>(Lh);
  const std::size_t ll = ls * (ls + 1) / 2;
  const std::size_t as = static_cast<std::size_t>(nA);
  const std::size_t aas = static_cast<std::size_t>(nAA);
  const std::size_t rs = static_cast<std::size_t>(R);
  const std::size_t ps = static_cast<std::size_t>(P);

  std::size_t block_doubles = 2 * ls;
  if constexpr (Order == 4) {
    block_doubles += as * ll + aas * ls + aas + as * ls;
  }

  std::size_t std_unit_doubles = rs + ps + rs * rs + rs + static_cast<std::size_t>(kws_doubles);
  if constexpr (Order == 4) {
    std_unit_doubles += as * rs + rs + as * ps * ps + aas + (direct ? 0 : rs * rs);
  }
  if (!direct) {
    std_unit_doubles += 3 * ps + (Order == 4 ? ps : 0) + ps + ps * ps + ps * ps + ps + 3 * ps +
                        (Order == 4 ? as * ps : 0);
  }
  const std::size_t gen_unit_doubles = static_cast<std::size_t>(GL.total) + static_cast<std::size_t>(kws_doubles);
  const std::size_t unit_doubles = general ? std::max(std_unit_doubles, gen_unit_doubles) : std_unit_doubles;

  const std::size_t gi_doubles = (ls + 1) / 2;
  const std::size_t bytes = sizeof(double) * (block_doubles + unit_doubles + gi_doubles);

  detail_scratch::check_scratch("assemble_vector_outer_rows",
                                "vector-unit outer pass of order " + std::to_string(Order) + " of this model" +
                                    detail_vector::unit_size_text(d, P),
                                bytes, M.n_blocks, N, M.scratch_memory_limit);
  const int ts = row_scratch_team_size(bytes);

  team_policy pol((M.n_blocks + ts - 1) / ts, ts);
  const detail_scratch::scratch_token token;
  const int slots = detail_scratch::scratch_slots(M.n_blocks, token);
  detail_scratch::reserve_scratch(M, bytes, slots);
  const row_model_view::dview buf = M.scratch_buffer;
  const std::size_t stride = detail_scratch::slot_doubles(bytes);
  const bool by_token = slots < M.n_blocks;
  const std::size_t kws_at =
      block_doubles + (general ? gen_unit_doubles : std_unit_doubles) - static_cast<std::size_t>(kws_doubles);
  if (distrib::mv_unit_incomplete_kernel<D>::keeps_table) detail_vector::clear_slot_numbers(buf, slots, stride, kws_at);

  SV sv(acc);
  Kokkos::parallel_for(
      "laplace::engine::assemble_vector_outer_rows", pol, KOKKOS_LAMBDA(const member& t) {
        const int b = t.league_rank() * t.team_size() + t.team_rank();
        if (b >= M.n_blocks) return;
        auto a = sv.access();
        (void)out;
        (void)nA;
        (void)nAA;
        (void)V;
        (void)Hi;
        (void)direct;
        (void)general;
        (void)Y;
        (void)GL;
        (void)unit_doubles;
        (void)R;
        (void)P;

        const int L = M.n_local();
        const int LL = L * (L + 1) / 2;
        const int slot = by_token ? token.acquire() : b;
        double* cur = buf.data() + static_cast<std::size_t>(slot) * stride;

        double* const xl = cur;
        cur += L;
        double* const tau = cur;
        cur += L;
        const detail_rows::scratch_rows hd{cur, LL};
        if constexpr (Order == 4) {
          cur += nA * LL;
        }
        const detail_rows::scratch_rows rh{cur, L};
        if constexpr (Order == 4) {
          cur += nAA * L;
        }
        double* const qq = cur;
        if constexpr (Order == 4) {
          cur += nAA;
        }
        const detail_rows::scratch_rows vl{cur, L};
        if constexpr (Order == 4) {
          cur += nA * L;
        }
        double* const unit_base = cur;
        double* const gen_base = unit_base;
        double* const gen_kws = xl + kws_at;
        double* const xi = cur;
        if constexpr (Order == 4) {
          cur += nA * R;
        }

        double* const eta = cur;
        cur += R;
        double* const theta = cur;
        cur += P;
        double* const M_eta = cur;
        cur += R * R;
        double* const c3 = cur;
        cur += R;
        double* const z = cur;
        if constexpr (Order == 4) {
          cur += R;
        }
        double* const Ct_all = cur;
        if constexpr (Order == 4) {
          cur += nA * P * P;
        }
        double* const nt_all = cur;
        if constexpr (Order == 4) {
          cur += nAA;
        }
        double* const C_cur = cur;
        if constexpr (Order == 4) {
          if (!direct) cur += R * R;
        }

        double* g1 = nullptr;
        double* g2 = nullptr;
        double* g3 = nullptr;
        double* g4 = nullptr;
        double* l1 = nullptr;
        double* H = nullptr;
        double* Mt = nullptr;
        double* c3t = nullptr;
        double* N_buf = nullptr;
        double* s_buf = nullptr;
        double* u_buf = nullptr;
        double* xt = nullptr;
        if (!direct) {
          g1 = cur;
          cur += P;
          g2 = cur;
          cur += P;
          g3 = cur;
          cur += P;
          if constexpr (Order == 4) {
            g4 = cur;
            cur += P;
          }
          l1 = cur;
          cur += P;
          H = cur;
          cur += P * P;
          Mt = cur;
          cur += P * P;
          c3t = cur;
          cur += P;
          N_buf = cur;
          cur += P;
          s_buf = cur;
          cur += P;
          u_buf = cur;
          cur += P;
          if constexpr (Order == 4) {
            xt = cur;
            cur += nA * P;
          }
        }
        double* const kws = xl + kws_at;
        int* const gi = reinterpret_cast<int*>(unit_base + unit_doubles);

        for (int s = 0; s < L; ++s) {
          gi[s] = M.global_index(s, b);
          xl[s] = x(gi[s]);
          tau[s] = 0.0;
        }
        if constexpr (Order == 4) {
          for (int dd = 0; dd < nA; ++dd) {
            for (int q = 0; q < LL; ++q) hd[dd][q] = 0.0;
            for (int s = 0; s < L; ++s) vl[dd][s] = V(gi[s], dd);
          }
          for (int p = 0; p < nAA; ++p) {
            qq[p] = 0.0;
            for (int s = 0; s < L; ++s) rh[p][s] = 0.0;
          }
        }

        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          const double* const y = &M.unit_record(i, 0);
          const double wi = M.has_weight ? M.weight(i) : 1.0;
          const double nw = -wi;

          if (general) {
            int* const lv_slot = reinterpret_cast<int*>(gen_base + GL.leaf_ints);
            int* const lv_base = lv_slot + Y.n_leaves;
            const detail_vector::unit_leaves lv{Y.n_leaves, lv_slot, lv_base, gen_base + GL.leaf_value};
            detail_vector::eval_unit_values<Order>(M, Y, i, xl, gen_base + GL.val, gen_base + GL.T, gen_base + GL.work,
                                                   lv);
            double* const th = gen_base + GL.theta;
            for (int j = 0; j < P; ++j) th[j] = gen_base[GL.val + static_cast<int>(M.param_value[j])];
            detail_vector::general_prepare_outer(M, Y, GL, b, P, nA, Hi, vl, lv, gen_base);
            auto u = kernel.prepare(y, th, Order, nA, gen_kws, true);
            kernel.d1(u, gen_base + GL.l);
            kernel.d2(u, gen_base + GL.H);
            if constexpr (Order == 3) {
              kernel.set_directions(u, nullptr);
              kernel.d3_contracted(u, gen_base + GL.Mt, gen_base + GL.c3t, nullptr);
            } else {
              kernel.set_directions(u, nA > 0 ? gen_base + GL.xt : nullptr);
              kernel.d3_contracted(u, gen_base + GL.Mt, gen_base + GL.c3t, gen_base + GL.Ct);
              kernel.d4_contracted(u, gen_base + GL.Mt, gen_base + GL.nt);
            }
            detail_vector::general_accumulate_outer<Order>(M, Y, GL, P, nA, wi, lv, gen_base, tau, hd, rh, qq);
            continue;
          }

          // 1. Linear predictors, parameters, link derivatives, M_rs from Hi, and xi_a from vl.
          if (direct) {
            detail_vector::unit_links::eval_eta(M, i, xl, eta);
            for (int j = 0; j < P; ++j) theta[j] = eta[j];
          } else {
            detail_vector::unit_links::forward<Order>(M, i, P, xl, eta, theta, g1, g2, g3, g4);
          }

          for (int q = 0; q < R * R; ++q) M_eta[q] = 0.0;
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
              M_eta[p1 * R + p2] += c;
              if (e2 != e1) M_eta[p2 * R + p1] += c;
            }
          }

          if constexpr (Order == 4) {
            for (int dd = 0; dd < nA; ++dd)
              for (int p = 0; p < R; ++p) xi[dd * R + p] = 0.0;
            for (int e = 0; e < M.width; ++e) {
              const int s = M.design_slot(i, e);
              if (s < 0) continue;
              const double v = M.design_value(i, e);
              const int p = M.entry_predictor(e);
              for (int dd = 0; dd < nA; ++dd) xi[dd * R + p] += v * vl[dd][s];
            }
          }

          // 2 & 3. Kernel contractions and link pullbacks to predictor space.
          if (direct) {
            auto u = kernel.prepare(y, theta, Order, nA, kws, true);
            if constexpr (Order == 3) {
              kernel.set_directions(u, nullptr);
              kernel.d3_contracted(u, M_eta, c3, nullptr);
            } else {
              kernel.set_directions(u, nA > 0 ? xi : nullptr);
              kernel.d3_contracted(u, M_eta, c3, Ct_all);
              kernel.d4_contracted(u, M_eta, nt_all);
            }

            // 4. Accumulate tau, hd, rh, qq (everything times -wi).
            for (int e = 0; e < M.width; ++e) {
              const int s = M.design_slot(i, e);
              if (s >= 0) tau[s] += M.design_value(i, e) * (nw * c3[M.entry_predictor(e)]);
            }

            if constexpr (Order == 4) {
              int ab = 0;
              for (int da = 0; da < nA; ++da) {
                const double* const Ca = Ct_all + da * R * R;
                for (int e1 = 0; e1 < M.width; ++e1) {
                  const int s1 = M.design_slot(i, e1);
                  if (s1 < 0) continue;
                  const double v1 = M.design_value(i, e1);
                  const int p1 = M.entry_predictor(e1);
                  for (int e2 = 0; e2 <= e1; ++e2) {
                    const int s2 = M.design_slot(i, e2);
                    if (s2 < 0) continue;
                    double c = v1 * M.design_value(i, e2) * (nw * Ca[p1 * R + M.entry_predictor(e2)]);
                    if (e1 != e2 && s1 == s2) c *= 2.0;
                    hd[da][s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
                  }
                }
                for (int db = da; db < nA; ++db, ++ab) {
                  detail_vector::pullback_z(R, Ca, xi + db * R, z);
                  for (int e = 0; e < M.width; ++e) {
                    const int s = M.design_slot(i, e);
                    if (s >= 0) rh[ab][s] += M.design_value(i, e) * (nw * z[M.entry_predictor(e)]);
                  }
                  qq[ab] += nw * nt_all[ab];
                }
              }
            }
          } else {
            for (int j = 0; j < P; ++j) {
              const int rj = detail_vector::unit_links::predictor_of(M, j);
              N_buf[j] = M_eta[rj * R + rj];
              s_buf[j] = g2[j] * N_buf[j];
              const double g1j = g1[j];
              for (int k = 0; k < P; ++k) {
                const int rk = detail_vector::unit_links::predictor_of(M, k);
                Mt[j * P + k] = g1j * g1[k] * M_eta[rj * R + rk];
              }
            }
            if constexpr (Order == 4) {
              for (int dd = 0; dd < nA; ++dd) {
                const double* const xid = xi + dd * R;
                double* const xtd = xt + dd * P;
                for (int j = 0; j < P; ++j) xtd[j] = g1[j] * xid[detail_vector::unit_links::predictor_of(M, j)];
              }
            }

            auto u = kernel.prepare(y, theta, Order, nA, kws, true);
            kernel.d1(u, l1);
            kernel.d2(u, H);
            if constexpr (Order == 3) {
              kernel.set_directions(u, nullptr);
              kernel.d3_contracted(u, Mt, c3t, nullptr);
            } else {
              kernel.set_directions(u, nA > 0 ? xt : nullptr);
              kernel.d3_contracted(u, Mt, c3t, Ct_all);
              kernel.d4_contracted(u, Mt, nt_all);
            }

            for (int j = 0; j < P; ++j) {
              const int rj = detail_vector::unit_links::predictor_of(M, j);
              const double* const Hj = H + j * P;
              double uj = 0.0;
              for (int k = 0; k < P; ++k) {
                const int rk = detail_vector::unit_links::predictor_of(M, k);
                uj += Hj[k] * g1[k] * M_eta[rj * R + rk];
              }
              u_buf[j] = uj;
            }

            detail_vector::pullback_c3(M, P, R, g1, g2, g3, l1, H, c3t, N_buf, s_buf, u_buf, c3);
            for (int e = 0; e < M.width; ++e) {
              const int s = M.design_slot(i, e);
              if (s >= 0) tau[s] += M.design_value(i, e) * (nw * c3[M.entry_predictor(e)]);
            }

            if constexpr (Order == 4) {
              int ab = 0;
              for (int da = 0; da < nA; ++da) {
                const double* const xia = xi + da * R;
                const double* const xta = xt + da * P;
                const double* const Cta = Ct_all + da * P * P;
                detail_vector::pullback_C(M, P, R, g1, g2, g3, l1, H, Cta, xia, xta, C_cur);
                for (int e1 = 0; e1 < M.width; ++e1) {
                  const int s1 = M.design_slot(i, e1);
                  if (s1 < 0) continue;
                  const double v1 = M.design_value(i, e1);
                  const int p1 = M.entry_predictor(e1);
                  for (int e2 = 0; e2 <= e1; ++e2) {
                    const int s2 = M.design_slot(i, e2);
                    if (s2 < 0) continue;
                    double c = v1 * M.design_value(i, e2) * (nw * C_cur[p1 * R + M.entry_predictor(e2)]);
                    if (e1 != e2 && s1 == s2) c *= 2.0;
                    hd[da][s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
                  }
                }
                for (int db = da; db < nA; ++db, ++ab) {
                  const double* const xib = xi + db * R;
                  const double* const xtb = xt + db * P;
                  const double* const Ctb = Ct_all + db * P * P;
                  detail_vector::pullback_z(R, C_cur, xib, z);
                  for (int e = 0; e < M.width; ++e) {
                    const int s = M.design_slot(i, e);
                    if (s >= 0) rh[ab][s] += M.design_value(i, e) * (nw * z[M.entry_predictor(e)]);
                  }
                  const double nab = detail_vector::pullback_n(M, P, R, g1, g2, g3, g4, l1, H, c3t, Cta, Ctb,
                                                               nt_all[ab], M_eta, N_buf, s_buf, u_buf, xia, xib, xta,
                                                               xtb);
                  qq[ab] += nw * nab;
                }
              }
            }
          }
        }

        for (int s = 0; s < L; ++s) a(out.tau() + gi[s]) += tau[s];
        if constexpr (Order == 4) {
          for (int dd = 0; dd < nA; ++dd)
            for (int r = 0; r < L; ++r)
              for (int c = 0; c <= r; ++c) {
                const int pos = M.information_position(b, r, c);
                if (pos >= 0) a(out.third_direction(dd) + pos) += hd[dd][detail_rows::lower_index(r, c)];
              }
          for (int p = 0; p < nAA; ++p) {
            for (int s = 0; s < L; ++s) a(out.third_pair(p) + gi[s]) += rh[p][s];
            a(out.fourth_pair(p)) += qq[p];
          }
        }
        if (by_token) token.release(slot);
      });
  Kokkos::Experimental::contribute(acc, sv);
}

namespace detail_outer {

template <distrib::multivariate_distrib D, marginal_determinant_information Info, int MaxOrder, bool CompileSmooth,
          bool CompileResp>
void run_distrib(const row_model& m, int order, const Kokkos::View<const double*, row_model_view::mem>& x,
                 const outer_information_view& Hi, const outer_matrix_view& V, int nA,
                 const row_model_view::dview& acc, int nJ,
                 const Kokkos::View<const double*, row_model_view::mem>& kappa) {
  detail_rows::check_distrib<D>(m);
  if constexpr (Info == marginal_determinant_information::expected) {
    (void)order, (void)x, (void)Hi, (void)V, (void)nA, (void)acc, (void)nJ, (void)kappa;
    throw std::invalid_argument(
        "assemble_outer_row_model: the expected information of a multivariate distrib is not in this version");
  } else {
    // the terms of the third moment (order 5, or order 4 with a third cumulant) have a pass of their own
    if ((order == 5 || nJ != 0) && !detail_vector::vector_model_has_cumulants<D>(m))
      detail_vector::refuse_cumulants("assemble_outer_row_model");
    const D law = detail_rows::model_instance<D>(m);
    if (order == 3) assemble_vector_outer_rows<D, 3>(m.view, law, x, Hi, V, nA, acc);
    else assemble_vector_outer_rows<D, 4>(m.view, law, x, Hi, V, nA, acc);
    if constexpr (distrib::mv_unit_has_triples<D>) {
      if (order == 4 && nJ > 0) assemble_vector_cumulant_rows<D, 4>(m.view, law, x, Hi, V, nA, nJ, kappa, acc);
      if constexpr (MaxOrder == 5) {
        if (order == 5) assemble_vector_cumulant_rows<D, 5>(m.view, law, x, Hi, V, nA, nJ, kappa, acc);
      }
    }
  }
}

}  // namespace detail_outer

}  // namespace laplace::engine
