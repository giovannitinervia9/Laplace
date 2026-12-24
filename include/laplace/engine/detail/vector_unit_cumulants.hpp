#pragma once

// The terms of the outer passes of order 4 and 5 that read the third moment of
// a near law (laplace::engine), for a unit whose response is a vector: phi_c,
// h_ab and k_ab of outer_rows.hpp. They are contractions of the fourth and
// fifth derivatives of a unit's log-density along triples of directions
// (distrib::mv_unit_triples), so they have a pass of their own, which adds
// them to the output of assemble_vector_outer_rows<D, 4>. Include outer_rows.hpp, which brings this header in.

#include <laplace/core/config.hpp>
#include <laplace/distrib/multivariate_unit_missing.hpp>
#include <laplace/distrib/multivariate_unit_triples.hpp>
#include <laplace/engine/detail/vector_unit_rows.hpp>
#include <laplace/engine/outer_rows.hpp>

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace laplace::engine {

namespace detail_vector {

// Whether the law and the model admit the terms of the third moment: a law
// with mv_unit_triples, and every parameter a linear predictor or a link of one.
template <distrib::multivariate_distrib D>
bool vector_model_has_cumulants(const row_model& m) {
  if constexpr (!distrib::mv_unit_has_triples<D>) {
    (void)m;
    return false;
  } else {
    return !needs_general_route(m.view, m.view.P);
  }
}

inline void refuse_cumulants(const char* who) {
  throw std::invalid_argument(
      std::string(who) +
      ": the derivatives of orders 4 and 5 against a third cumulant (the cubic correction of a kinked penalty) are not "
      "in this version for this multivariate distrib, or for a parameter read through a formula, a library node, a node "
      "of another node or a smooth; set marginal_kink_correction::none");
}

// Throws when a unit of a censored law has too many censored components for the cubic correction.
template <distrib::multivariate_distrib D>
void check_cumulant_records(const row_model& m, const char* who) {
  if constexpr (requires { D::admits_cubic_correction(nullptr, 0); }) {
    const auto record = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.view.unit_record);
    for (int i = 0; i < m.view.n; ++i)
      if (!D::admits_cubic_correction(&record(i, 0), m.view.unit_record_size))
        throw std::invalid_argument(std::string(who) +
                                    ": the cubic correction of a kinked penalty is not in this version for a response "
                                    "with more than two censored components in a unit (unit " +
                                    std::to_string(i) + " is the first); set marginal_kink_correction::none");
  }
}

// Throws when the model's law, looked up in List, is multivariate and does not admit those terms.
template <class List>
void check_cumulant_model(const row_model& m, const char* who) {
  bool ok = true;
  auto records = [&]<class D>() {
    if constexpr (distrib::multivariate_distrib<D>) check_cumulant_records<D>(m, who);
  };
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    auto one = [&]<class D>() {
      if constexpr (distrib::multivariate_distrib<D>) ok = vector_model_has_cumulants<D>(m);
    };
    ((k++ == m.distrib ? (one.template operator()<Ds>(), records.template operator()<Ds>()) : void()), ...);
  }(List{});
  if (!ok) refuse_cumulants(who);
}

// Derivatives of orders 1 to 5 of the map from the linear predictor to parameter j: g[(k - 1) P + j].
LAPLACE_HD void unit_link_table(const row_model_view& M, int P, const double* eta, double* theta, double* g) {
  for (int j = 0; j < P; ++j) {
    const int v = static_cast<int>(M.param_value[j]);
    if (v < M.R) {
      theta[j] = eta[v];
      g[j] = 1.0;
      for (int k = 1; k < 5; ++k) g[k * P + j] = 0.0;
    } else {
      const pointwise_node& nd = M.nodes[v - M.R];
      const double u = eta[nd.input[0]];
      theta[j] = nd.link.inverse(u);
      g[j] = nd.link.inverse_d1(u);
      g[P + j] = nd.link.inverse_d2(u);
      g[2 * P + j] = nd.link.inverse_d3(u);
      g[3 * P + j] = nd.link.inverse_d4(u);
      g[4 * P + j] = nd.link.inverse_d5(u);
    }
  }
}

}  // namespace detail_vector

/**
 * \ingroup engine_vector_rows
 * \brief Adds to `acc` the terms of an outer pass that read a third moment, for a vector-response unit with
 *        multivariate distribution `D`.
 *
 * With \f$M\f$, \f$\xi_a\f$, \f$m\f$ and \f$w_j\f$ the matrix `Hi`, the directions and the vectors of `V` read by the
 * linear predictors of unit \f$i\f$, and \f$D^k \ell_i\f$ the derivatives of its log-density in them, the pass computes
 * \f[
 *   \varphi_c = -\sum_i w_i \Bigl( 3 \sum_p D^4 \ell_i[e_p, M e_p, m, e_c]
 *               + \sum_{jkl} \kappa_{jkl}\, D^4 \ell_i[w_j, w_k, w_l, e_c] \Bigr),
 * \f]
 * with \f$e_c\f$ read as the direction that coordinate \f$c\f$ moves, and at order 5
 * \f[
 *   h_{ab} = -\sum_i w_i \sum_p D^5 \ell_i[e_p, M e_p, m, \xi_a, \xi_b], \qquad
 *   k_{ab} = -\sum_i w_i \sum_{jkl} \kappa_{jkl}\, D^5 \ell_i[w_j, w_k, w_l, \xi_a, \xi_b].
 * \f]
 * They are written at the offsets `fourth_third_moment()`, `fifth_mean_pair()` and `fifth_cumulant_pair()` of
 * outer_pass_layout; nothing else of `acc` is changed. \f$\varphi\f$ is computed only when \f$J > 0\f$. When the pass has
 * more directions than the unit has linear predictors, the pairs are computed over the unit vectors of the predictors
 * and then contracted with the \f$\xi_a\f$.
 *
 * \tparam D Multivariate distribution type satisfying `distrib::mv_unit_has_triples`.
 * \tparam Order `4` (\f$\varphi\f$) or `5` (\f$\varphi\f$, \f$h\f$ and \f$k\f$).
 * \param M Built device model view, whose parameters read a linear predictor directly or through a link.
 * \param law Multivariate distribution instance copied by value into the kernel.
 * \param x Device view of coordinates of length `M.n_coordinates()`.
 * \param Hi Device symmetric matrix on the information layout.
 * \param V Device matrix whose columns are the \f$A\f$ directions, \f$m\f$ and the \f$J\f$ vectors \f$w_j\f$.
 * \param n_directions Number of directions \f$A\f$.
 * \param n_cumulant_vectors Number of vectors \f$J\f$.
 * \param kappa Device \f$J^3\f$ numbers, \f$\kappa_{jkl}\f$ at \f$(jJ + k)J + l\f$, symmetric.
 * \param acc Device accumulator of length `outer_pass_layout::size(Order)`, plus \f$N\f$ when \f$J > 0\f$.
 *
 * \see assemble_vector_outer_rows(), assemble_outer_rows(), outer_pass_layout, distrib::mv_unit_triples
 */
template <class D, int Order>
  requires distrib::mv_unit_has_triples<D>
void assemble_vector_cumulant_rows(const row_model_view& M, const D& law,
                                   const Kokkos::View<const double*, row_model_view::mem>& x,
                                   const outer_information_view& Hi, const outer_matrix_view& V, int n_directions,
                                   int n_cumulant_vectors,
                                   const Kokkos::View<const double*, row_model_view::mem>& kappa,
                                   const row_model_view::dview& acc) {
  static_assert(Order == 4 || Order == 5, "assemble_vector_cumulant_rows supports Order 4 or 5 only");
  const int nA = n_directions, nJ = n_cumulant_vectors;
  if (nA < 0 || nJ < 0) throw std::invalid_argument("assemble_vector_cumulant_rows: a negative number of vectors");
  if (static_cast<long>(V.extent(1)) < nA + 1 + nJ)
    throw std::invalid_argument("assemble_vector_cumulant_rows: V must hold the directions, m and the J vectors");
  if (static_cast<long>(kappa.extent(0)) < static_cast<long>(nJ) * nJ * nJ)
    throw std::invalid_argument("assemble_vector_cumulant_rows: kappa must hold J^3 numbers");

  const distrib::mv_unit_incomplete_triples<D> kernel(law, M.has_missing);
  const int P = kernel.param_size();
  detail_vector::check_vector_model("assemble_vector_cumulant_rows", M, P, law.dim(),
                                    detail_vector::unit_data_size(law));
  if (detail_vector::needs_general_route(M, P)) detail_vector::refuse_cumulants("assemble_vector_cumulant_rows");
  const int n5 = Order == 5 ? nA : 0;  // directions of the fifth derivatives
  if (M.n_blocks == 0 || (n5 == 0 && nJ == 0)) return;

  bool links = false;
  for (int j = 0; j < P; ++j) links = links || static_cast<int>(M.param_value[j]) >= M.R;

  using exec = row_model_view::exec;
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  using team_policy = Kokkos::TeamPolicy<exec>;
  using member = typename team_policy::member_type;

  const int N = M.n_coordinates();
  const int R = M.R;
  const outer_pass_layout out{N, nA, M.information_size};
  const bool units = n5 > R;          // the pairs over the predictors' unit vectors
  const int A5 = units ? R : n5;      // directions given to the law at order 5
  const int nP5 = A5 * (A5 + 1) / 2;  // their pairs
  const int nAA = n5 * (n5 + 1) / 2;
  const int nV = n5 + 1 + nJ;  // columns of V read: the directions (order 5), m, the w_j
  const int v0 = nA - n5;      // the first of them
  int kws_doubles = nJ > 0 ? kernel.scratch_size(4, R) : 0;
  if (n5 > 0) kws_doubles = std::max(kws_doubles, kernel.scratch_size(5, A5));

  // Per-thread scratch layout (doubles, then gi as ints):
  //   block: xl (L), vl (nV L), ph (L), hh (nAA), kk (nAA)
  //   unit:  eta (R), theta (P), g (5 P), Me (R R), vr (nV R), vp (nV P), ep (R P), mp (R P), buf and sum
  //          (max(R, nP5) each), h5 (nP5), k5 (nP5), the law's workspace
  const std::size_t ls = static_cast<std::size_t>(M.n_local()), rs = static_cast<std::size_t>(R),
                    ps = static_cast<std::size_t>(P), vs = static_cast<std::size_t>(nV);
  const int n_buf = std::max(R, nP5);
  const std::size_t unit_and_block = ls * (2 + vs) + 2 * static_cast<std::size_t>(nAA) + rs + 6 * ps + rs * rs +
                                     vs * (rs + ps) + 2 * rs * ps + 2 * static_cast<std::size_t>(n_buf) +
                                     2 * static_cast<std::size_t>(nP5) + static_cast<std::size_t>(kws_doubles);
  const std::size_t bytes = sizeof(double) * (unit_and_block + (ls + 1) / 2);

  const int ts = row_scratch_team_size(bytes);
  if (ts == 0)
    throw std::invalid_argument(
        "assemble_vector_cumulant_rows: a thread's scratch buffer exceeds a team's level-1 scratch");
  detail_scratch::check_scratch("assemble_vector_cumulant_rows",
                                "third-moment pass of order " + std::to_string(Order) + " of this model", bytes,
                                M.n_blocks, N, M.scratch_memory_limit);
  team_policy pol((M.n_blocks + ts - 1) / ts, ts);
  const detail_scratch::scratch_token token;
  const int slots = detail_scratch::scratch_slots(M.n_blocks, token);
  detail_scratch::reserve_scratch(M, bytes, slots);
  const row_model_view::dview buffer = M.scratch_buffer;
  const std::size_t stride = detail_scratch::slot_doubles(bytes);
  const bool by_token = slots < M.n_blocks;

  SV sv(acc);
  Kokkos::parallel_for(
      "laplace::engine::assemble_vector_cumulant_rows", pol, KOKKOS_LAMBDA(const member& t) {
        const int b = t.league_rank() * t.team_size() + t.team_rank();
        if (b >= M.n_blocks) return;
        auto a = sv.access();
        const int L = M.n_local();
        const int slot = by_token ? token.acquire() : b;
        double* cur = buffer.data() + static_cast<std::size_t>(slot) * stride;
        auto take = [&cur](int n) {
          double* const p = cur;
          cur += n;
          return p;
        };
        double* const xl = take(L);
        double* const vl = take(nV * L);
        double* const ph = take(L);
        double* const hh = take(nAA);
        double* const kk = take(nAA);
        double* const eta = take(R);
        double* const theta = take(P);
        double* const g = take(5 * P);
        double* const Me = take(R * R);
        double* const vr = take(nV * R);
        double* const vp = take(nV * P);
        double* const ep = take(R * P);
        double* const mp = take(R * P);
        double* const tmp = take(n_buf);
        double* const sum = take(n_buf);
        double* const h5 = take(nP5);
        double* const k5 = take(nP5);
        double* const kws = take(kws_doubles);
        int* const gi = reinterpret_cast<int*>(cur);

        for (int s = 0; s < L; ++s) {
          gi[s] = M.global_index(s, b);
          xl[s] = x(gi[s]);
          ph[s] = 0.0;
          for (int c = 0; c < nV; ++c) vl[c * L + s] = V(gi[s], v0 + c);
        }
        for (int ab = 0; ab < nAA; ++ab) hh[ab] = kk[ab] = 0.0;
        // the unit vectors of the predictors, one entry per parameter
        for (int r = 0; r < R; ++r)
          for (int j = 0; j < P; ++j) ep[r * P + j] = detail_vector::unit_links::predictor_of(M, j) == r ? 1.0 : 0.0;
        const double* const mv = vp + n5 * P;  // m
        const double* const wv = mv + P;       // the w_j

        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          const double* const y = &M.unit_record(i, 0);
          const double nw = M.has_weight ? -M.weight(i) : -1.0;

          detail_vector::unit_links::eval_eta(M, i, xl, eta);
          detail_vector::unit_link_table(M, P, eta, theta, g);
          const double* const gt = links ? g : nullptr;

          for (int q = 0; q < R * R; ++q) Me[q] = 0.0;
          for (int q = 0; q < nV * R; ++q) vr[q] = 0.0;
          for (int e1 = 0; e1 < M.width; ++e1) {
            const int s1 = M.design_slot(i, e1);
            if (s1 < 0) continue;
            const double v1 = M.design_value(i, e1);
            const int p1 = M.entry_predictor(e1);
            for (int c = 0; c < nV; ++c) vr[c * R + p1] += v1 * vl[c * L + s1];
            for (int e2 = 0; e2 <= e1; ++e2) {
              const int s2 = M.design_slot(i, e2);
              if (s2 < 0) continue;
              const double h = Hi(s1 >= s2 ? M.information_position(b, s1, s2) : M.information_position(b, s2, s1));
              const double c = v1 * M.design_value(i, e2) * h;
              const int p2 = M.entry_predictor(e2);
              Me[p1 * R + p2] += c;
              if (e2 != e1) Me[p2 * R + p1] += c;
            }
          }
          for (int j = 0; j < P; ++j) {
            const int rj = detail_vector::unit_links::predictor_of(M, j);
            for (int c = 0; c < nV; ++c) vp[c * P + j] = vr[c * R + rj];
            for (int r = 0; r < R; ++r) mp[r * P + j] = Me[r * R + rj];
          }

          const double one = 1.0;
          if (nJ > 0) {
            auto u = kernel.prepare(y, theta, gt, 4, R, kws);
            kernel.set_directions(u, ep);
            for (int r = 0; r < R; ++r) sum[r] = 0.0;
            for (int p = 0; p < R; ++p) {
              kernel.d4_triples(u, 1, &one, ep + p * P, mp + p * P, mv, tmp);
              for (int r = 0; r < R; ++r) sum[r] += 3.0 * tmp[r];
            }
            for (int j = 0; j < nJ; ++j)
              for (int k = j; k < nJ; ++k)
                for (int l = k; l < nJ; ++l) {
                  const double kap = kappa((j * nJ + k) * nJ + l) * (j == k && k == l ? 1.0 : j == k || k == l ? 3.0 : 6.0);
                  if (kap == 0.0) continue;
                  kernel.d4_triples(u, 1, &kap, wv + j * P, wv + k * P, wv + l * P, tmp);
                  for (int r = 0; r < R; ++r) sum[r] += tmp[r];
                }
            for (int e = 0; e < M.width; ++e) {
              const int s = M.design_slot(i, e);
              if (s >= 0) ph[s] += M.design_value(i, e) * (nw * sum[M.entry_predictor(e)]);
            }
          }

          if (n5 > 0) {
            auto u = kernel.prepare(y, theta, gt, 5, A5, kws);
            kernel.set_directions(u, units ? ep : vp);
            for (int q = 0; q < nP5; ++q) h5[q] = k5[q] = 0.0;
            for (int p = 0; p < R; ++p) {
              kernel.d5_triples(u, 1, &one, ep + p * P, mp + p * P, mv, tmp);
              for (int q = 0; q < nP5; ++q) h5[q] += tmp[q];
            }
            for (int j = 0; j < nJ; ++j)
              for (int k = j; k < nJ; ++k)
                for (int l = k; l < nJ; ++l) {
                  const double kap = kappa((j * nJ + k) * nJ + l) * (j == k && k == l ? 1.0 : j == k || k == l ? 3.0 : 6.0);
                  if (kap == 0.0) continue;
                  kernel.d5_triples(u, 1, &kap, wv + j * P, wv + k * P, wv + l * P, tmp);
                  for (int q = 0; q < nP5; ++q) k5[q] += tmp[q];
                }
            if (!units) {
              for (int ab = 0; ab < nAA; ++ab) {
                hh[ab] += nw * h5[ab];
                kk[ab] += nw * k5[ab];
              }
            } else {
              for (int da = 0, ab = 0; da < n5; ++da)
                for (int db = da; db < n5; ++db, ++ab) {
                  const double* const xa = vr + da * R;
                  const double* const xb = vr + db * R;
                  double sh = 0.0, sk = 0.0;
                  for (int r = 0, q = 0; r < R; ++r)
                    for (int s = r; s < R; ++s, ++q) {
                      const double c = r == s ? xa[r] * xb[r] : xa[r] * xb[s] + xa[s] * xb[r];
                      sh += c * h5[q];
                      sk += c * k5[q];
                    }
                  hh[ab] += nw * sh;
                  kk[ab] += nw * sk;
                }
            }
          }
        }

        if (nJ > 0)
          for (int s = 0; s < L; ++s) a(out.fourth_third_moment(Order) + gi[s]) += ph[s];
        for (int ab = 0; ab < nAA; ++ab) {
          a(out.fifth_mean_pair(ab)) += hh[ab];
          a(out.fifth_cumulant_pair(ab)) += kk[ab];
        }
        if (by_token) token.release(slot);
      });
  Kokkos::Experimental::contribute(acc, sv);
}

}  // namespace laplace::engine
