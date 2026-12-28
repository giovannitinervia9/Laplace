#pragma once

// Row kernels for a unit whose response is a vector (laplace::engine):
// value, gradient, observed information, and expected information for a
// multivariate distribution D evaluated through distrib::mv_unit_kernel<D>.
//
// Each unit's response is the d numbers of its record (&M.unit_record(i, 0)),
// from row_model_spec::y with response_dimension = d. Each of the P scalar
// parameters of D reads either a linear predictor directly or a link node whose
// single input is a linear predictor. Multiple parameters may read the same
// predictor (in general R != P).
//
// Signs and accumulator layout match assemble_rows():
//   value                  f(x) = -sum_i w_i l_i
//   gradient               also grad f
//   observed_information   also the Hessian of f
//   expected_information   also sum_i w_i J_i' I(theta_i) J_i
//
// Every pass runs on the scratch route of assemble_rows() with one slot per
// thread in M.scratch_buffer, keeping no thread-stack array whose size depends
// on P, R, d or L.

#include <laplace/core/config.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/multivariate_unit_missing.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/detail/vector_unit_values.hpp>

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace laplace::engine {

namespace detail_vector {

template <class D>
concept has_unit_data_size = requires(const D& law) { law.unit_data_size(); };

// Data fields of a unit's record after its d responses.
template <class D>
LAPLACE_HD int unit_data_size(const D& law) {
  if constexpr (has_unit_data_size<D>) return law.unit_data_size();
  else return 0;
}

// Sets to 0 the number at `offset` of each of the first `slots` slots of the scratch buffer.
inline void clear_slot_numbers(const row_model_view::dview& buf, int slots, std::size_t stride, std::size_t offset) {
  Kokkos::parallel_for(
      "laplace::engine::clear_slot_numbers", Kokkos::RangePolicy<row_model_view::exec>(0, slots),
      LAPLACE_KERNEL_LAMBDA(const int s) { buf(static_cast<std::size_t>(s) * stride + offset) = 0.0; });
}

// The size of the unit, for the message of a pass that does not fit in memory.
inline std::string unit_size_text(int d, int P) {
  return " (response of dimension " + std::to_string(d) + ", " + std::to_string(P) + " parameters)";
}

// Validates that a built row_model_view M matches a multivariate distribution
// with P scalar parameters, observation dimension d and Q data fields per unit. Runs on the host.
inline void check_vector_model(const char* who, const row_model_view& M, int P, int d, int Q = 0) {
  if (M.unit_record_size != d + Q) {
    throw std::invalid_argument(std::string(who) + ": unit_record_size (" + std::to_string(M.unit_record_size) +
                                ") differs from the distribution dimension d (" + std::to_string(d) + ")" +
                                (Q > 0 ? " plus its " + std::to_string(Q) + " data fields" : ""));
  }
  if (M.P != P) {
    throw std::invalid_argument(std::string(who) + ": model parameter count (" + std::to_string(M.P) +
                                ") differs from kernel parameter count P (" + std::to_string(P) + ")");
  }
  if (M.has_response) {
    throw std::invalid_argument(std::string(who) + ": a response through a node is not supported for a vector unit");
  }
  if (M.has_contribution) {
    throw std::invalid_argument(std::string(who) + ": a contribution value is not supported for a vector unit");
  }
  for (int j = 0; j < P; ++j) {
    const int v = M.parameter_value(j);
    if (v < 0 || v >= M.R + M.n_nodes) {
      throw std::invalid_argument(std::string(who) + ": param_value[" + std::to_string(j) + "] (" +
                                  std::to_string(v) + ") is outside [0, " + std::to_string(M.R + M.n_nodes) + ")");
    }
    if (v >= M.R) {
      const auto kind = M.node(v - M.R).kind;
      if (kind == pointwise_node_kind::box_cox_of_data || kind == pointwise_node_kind::box_cox_log_jacobian) {
        throw std::invalid_argument(std::string(who) + ": param_value[" + std::to_string(j) +
                                    "] must not be a node of the response");
      }
    }
  }
  if (needs_general_route(M, P)) {
    unit_value_tables tables;
    build_unit_value_layout(who, M, P, 4, &tables);
    for (int k = 0; k < M.n_nodes; ++k) {
      if (!tables.used[static_cast<std::size_t>(M.R + k)]) continue;
      const auto kind = M.node(k).kind;
      if (kind == pointwise_node_kind::box_cox_of_data || kind == pointwise_node_kind::box_cox_log_jacobian) {
        throw std::invalid_argument(std::string(who) + ": a parameter must not be a node of the response");
      }
    }
  }
}

// Helpers shared by the row and outer vector-unit passes: predictor mapping
// r(j), forward pass to eta and theta, and inverse-link derivatives g1..gK.
struct unit_links {
  // Returns the linear predictor index r(j) feeding parameter j.
  LAPLACE_HD static int predictor_of(const row_model_view& M, int j) {
    const int v = M.parameter_value(j);
    return v < M.R ? v : M.node(v - M.R).input[0];
  }

  // Returns true on the host when every parameter reads its own predictor
  // directly (R == P and param_value[j] == j for all j).
  static bool is_direct(const row_model_view& M, int P) {
    if (M.R != P) return false;
    for (int j = 0; j < P; ++j) {
      if (M.parameter_value(j) != j) return false;
    }
    return true;
  }

  // Evaluates the R linear predictors eta of unit i (offsets included) from
  // the block's local coordinates xl.
  LAPLACE_HD static void eval_eta(const row_model_view& M, int i, const double* xl, double* eta) {
    for (int r = 0; r < M.R; ++r) eta[r] = M.has_offset ? M.offset(i, r) : 0.0;
    for (int e = 0; e < M.width; ++e) {
      const int s = M.design_slot(i, e);
      if (s >= 0) eta[M.entry_predictor(e)] += M.design_value(i, e) * xl[s];
    }
  }

  // Evaluates theta_j = g_j(eta_{r(j)}) and inverse-link derivatives up to
  // order K (0 <= K <= 4) for j = 0..P-1.
  template <int K>
  LAPLACE_HD static void eval_links(const row_model_view& M, int P, const double* eta, double* theta,
                                    double* g1 = nullptr, double* g2 = nullptr, double* g3 = nullptr,
                                    double* g4 = nullptr) {
    (void)g1;
    (void)g2;
    (void)g3;
    (void)g4;
    for (int j = 0; j < P; ++j) {
      const int v = M.parameter_value(j);
      if (v < M.R) {
        theta[j] = eta[v];
        if constexpr (K >= 1) {
          g1[j] = 1.0;
        }
        if constexpr (K >= 2) {
          g2[j] = 0.0;
        }
        if constexpr (K >= 3) {
          g3[j] = 0.0;
        }
        if constexpr (K >= 4) {
          g4[j] = 0.0;
        }
      } else {
        const pointwise_node& nd = M.node(v - M.R);
        const double u = eta[nd.input[0]];
        theta[j] = nd.link.inverse(u);
        if constexpr (K >= 1) {
          g1[j] = nd.link.inverse_d1(u);
        }
        if constexpr (K >= 2) {
          g2[j] = nd.link.inverse_d2(u);
        }
        if constexpr (K >= 3) {
          g3[j] = nd.link.inverse_d3(u);
        }
        if constexpr (K >= 4) {
          g4[j] = nd.link.inverse_d4(u);
        }
      }
    }
  }

  // Computes eta, theta and inverse-link derivatives up to order K for unit i.
  template <int K>
  LAPLACE_HD static void forward(const row_model_view& M, int i, int P, const double* xl, double* eta, double* theta,
                                 double* g1 = nullptr, double* g2 = nullptr, double* g3 = nullptr,
                                 double* g4 = nullptr) {
    eval_eta(M, i, xl, eta);
    eval_links<K>(M, P, eta, theta, g1, g2, g3, g4);
  }
};

// Workspace of the expected information of a unit with missing components, 0 when the model has none.
template <class D>
int missing_info_scratch(const D& law, bool has_missing) {
  if constexpr (distrib::mv_unit_admits_missing<D> && distrib::mv_unit_has_expected_info<D>) {
    if (has_missing) return distrib::mv_unit_incomplete_expected_info_scratch_size(law);
  }
  return 0;
}

// Expected information of one unit, of its observed components when some are missing.
template <class D>
LAPLACE_HD void unit_expected_info(const D& law, bool has_missing, const double* y, const double* theta, double* I,
                                   double* w) {
  if constexpr (distrib::mv_unit_admits_missing<D>) {
    if (has_missing && distrib::mv_unit_is_incomplete(y, law.dim())) {
      distrib::mv_unit_incomplete_expected_info(law, y, theta, I, w);
      return;
    }
  }
  (void)has_missing;
  distrib::mv_unit_expected_info(law, y, theta, I, w);
}

template <row_quantity Q>
struct vector_row_traits {
  static constexpr bool want_g = Q != row_quantity::value;
  static constexpr bool want_h =
      Q == row_quantity::observed_information || Q == row_quantity::expected_information;
  static constexpr int order = Q == row_quantity::value ? 0 : (Q == row_quantity::observed_information ? 2 : 1);
};

}  // namespace detail_vector

/**
 * \ingroup engine_vector_rows
 * \brief Executes the Kokkos row kernel for a vector-response unit with multivariate distribution `D` and quantity `Q`,
 *        adding into `acc`.
 *
 * Launches one work item per unit block over `M.n_blocks` on `row_model_view::exec` using the scratch route in
 * `M.scratch_buffer` and `Kokkos::Experimental::ScatterView`. Each unit reads its \f$d\f$-vector response from
 * `&M.unit_record(i, 0)` and evaluates `distrib::mv_unit_kernel<D>(law)` at parameter values that may read linear
 * predictors or any pointwise node (links, library nodes, compiled formulas, nested nodes, and a smooth_of_value node).
 * Accumulates minus the weighted log-likelihood, its gradient, and its observed or expected information into `acc`
 * using the layout and signs of assemble_rows(): length \f$1\f$ (`value`), \f$1 + N\f$ (`gradient`), or
 * \f$1 + N + \f$ `M.information_size` (`observed_information` or `expected_information`).
 *
 * Throws `std::invalid_argument` if `Q` is `row_quantity::complete_data_information`, if `Q` is
 * `row_quantity::expected_information` and `D` does not satisfy `distrib::mv_unit_has_expected_info`, if `M` fails
 * vector-model validation, or if the per-thread scratch buffer exceeds the device limits.
 *
 * \tparam D Multivariate distribution type satisfying `distrib::multivariate_distrib`.
 * \tparam Q Quantity to assemble (`row_quantity`).
 * \param M Built device model view.
 * \param law Multivariate distribution instance copied by value into the kernel.
 * \param x Device view of coordinates of length \f$N = \f$ `M.n_coordinates()`.
 * \param acc Device accumulator view initialized by the caller; contributions are added into it.
 *
 * \see assemble_rows(), assemble_vector_outer_rows(), row_quantity, row_model_view
 */
template <class D, row_quantity Q>
void assemble_vector_rows(const row_model_view& M, const D& law,
                          const Kokkos::View<const double*, row_model_view::mem>& x, const row_model_view::dview& acc) {
  if constexpr (Q == row_quantity::complete_data_information) {
    throw std::invalid_argument(
        "assemble_vector_rows: complete_data_information is not supported for a vector-response unit");
  } else if constexpr (Q == row_quantity::expected_information && !distrib::mv_unit_has_expected_info<D>) {
    throw std::invalid_argument(
        "assemble_vector_rows: expected_information requires a distribution satisfying mv_unit_has_expected_info");
  } else {
    const distrib::mv_unit_incomplete_kernel<D> kernel(law, M.has_missing);
    const int P = kernel.param_size();
    const int d = law.dim();
    detail_vector::check_vector_model("assemble_vector_rows", M, P, d, detail_vector::unit_data_size(law));
    if (M.n_blocks == 0) return;

    using exec = row_model_view::exec;
    using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
    using team_policy = Kokkos::TeamPolicy<exec>;
    using member = typename team_policy::member_type;
    using S = detail_vector::vector_row_traits<Q>;

    const int N = M.n_coordinates();
    const int Lh = M.n_local();
    const int R = M.R;
    const bool general = detail_vector::needs_general_route(M, P);
    const detail_vector::unit_value_layout Y =
        general ? detail_vector::build_unit_value_layout("assemble_vector_rows", M, P, S::order)
                : detail_vector::unit_value_layout{};
    int kws_doubles = kernel.scratch_size(S::order, 0);
    if constexpr (Q == row_quantity::expected_information) {
      const int ews_doubles = distrib::mv_unit_expected_info_scratch_size(law);
      if (ews_doubles > kws_doubles) kws_doubles = ews_doubles;
      kws_doubles = std::max(kws_doubles, detail_vector::missing_info_scratch(law, M.has_missing));
    }

    // Per-thread scratch layout (all doubles; no thread-stack arrays sized by P, R, d or L):
    //   xl (L), gl (S::want_g ? L : 0), Hl (S::want_h ? L(L+1)/2 : 0),
    //   eta (R), theta (P), g1 (S::want_g ? P : 0), g2 (observed ? P : 0),
    //   l1 (S::want_g ? P : 0), H_buf (S::want_h ? P*P : 0),
    //   G_eta (S::want_g ? R : 0), I_eta (S::want_h ? R*R : 0),
    //   [general: G_gen (S::want_g ? NB : 0), I_gen (S::want_h ? NB*NB : 0),
    //             val (n_values), T (table_doubles), work (work_doubles), leaves (2 * n_leaves)],
    //   kws (kws_doubles).
    const std::size_t ls = static_cast<std::size_t>(Lh);
    const std::size_t ps = static_cast<std::size_t>(P);
    const std::size_t rs = static_cast<std::size_t>(R);
    const std::size_t block_doubles = ls + (S::want_g ? ls : 0) + (S::want_h ? ls * (ls + 1) / 2 : 0);
    std::size_t unit_doubles = rs + ps + (S::want_g ? ps : 0) +
                               (Q == row_quantity::observed_information ? ps : 0) + (S::want_g ? ps : 0) +
                               (S::want_h ? ps * ps : 0) + (S::want_g ? rs : 0) + (S::want_h ? rs * rs : 0) +
                               static_cast<std::size_t>(kws_doubles);
    if (general) {
      const std::size_t nbs = static_cast<std::size_t>(Y.NB);
      const std::size_t nls = static_cast<std::size_t>(Y.n_leaves);
      unit_doubles += (S::want_g ? nbs : 0) + (S::want_h ? nbs * nbs : 0) + static_cast<std::size_t>(Y.n_values) +
                      static_cast<std::size_t>(Y.table_doubles) + static_cast<std::size_t>(Y.work_doubles) + 2 * nls;
    }
    const std::size_t bytes = sizeof(double) * (block_doubles + unit_doubles);

    detail_scratch::check_scratch("assemble_vector_rows",
                                  "vector-unit row pass of this model" + detail_vector::unit_size_text(d, P), bytes,
                                  M.n_blocks, N, M.scratch_memory_limit);
    const int ts = row_scratch_team_size(bytes);
    team_policy pol((M.n_blocks + ts - 1) / ts, ts);
    const detail_scratch::scratch_token token;
    const int slots = detail_scratch::scratch_slots(M.n_blocks, token);
    detail_scratch::reserve_scratch(M, bytes, slots);
    const row_model_view::dview buf = M.scratch_buffer;
    const std::size_t stride = detail_scratch::slot_doubles(bytes);
    const bool by_token = slots < M.n_blocks;
    const std::size_t kws_at = block_doubles + unit_doubles - static_cast<std::size_t>(kws_doubles);
    if (distrib::mv_unit_incomplete_kernel<D>::keeps_table) detail_vector::clear_slot_numbers(buf, slots, stride, kws_at);

    SV sv(acc);
    Kokkos::parallel_for(
        "laplace::engine::assemble_vector_rows", pol, LAPLACE_KERNEL_LAMBDA(const member& t) {
          const int b = t.league_rank() * t.team_size() + t.team_rank();
          if (b >= M.n_blocks) return;
          auto a = sv.access();
          // the expected information writes over the kernel's workspace
          constexpr bool reuse = Q != row_quantity::expected_information;
          (void)N;
          (void)law;
          (void)R;
          (void)P;
          (void)general;
          (void)Y;
          const int L = M.n_local();
          const int slot = by_token ? token.acquire() : b;
          double* cur = buf.data() + static_cast<std::size_t>(slot) * stride;
          double* const xl = cur;
          cur += L;
          double* const gl = cur;
          if constexpr (S::want_g) {
            cur += L;
          }
          double* const Hl = cur;
          if constexpr (S::want_h) {
            cur += L * (L + 1) / 2;
          }
          double* const eta = cur;
          cur += R;
          double* const theta = cur;
          cur += P;
          double* const g1 = cur;
          if constexpr (S::want_g) {
            cur += P;
          }
          double* const g2 = cur;
          if constexpr (Q == row_quantity::observed_information) {
            cur += P;
          }
          double* const l1 = cur;
          if constexpr (S::want_g) {
            cur += P;
          }
          double* const H_buf = cur;
          if constexpr (S::want_h) {
            cur += P * P;
          }
          double* const G_eta = cur;
          if constexpr (S::want_g) {
            cur += R;
          }
          double* const I_eta = cur;
          if constexpr (S::want_h) {
            cur += R * R;
          }
          double* G_gen = nullptr;
          double* I_gen = nullptr;
          double* val_gen = nullptr;
          double* T_gen = nullptr;
          double* work_gen = nullptr;
          double* lv_val = nullptr;
          int* lv_slot = nullptr;
          int* lv_base = nullptr;
          if (general) {
            G_gen = cur;
            if constexpr (S::want_g) {
              cur += Y.NB;
            }
            I_gen = cur;
            if constexpr (S::want_h) {
              cur += Y.NB * Y.NB;
            }
            val_gen = cur;
            cur += Y.n_values;
            T_gen = cur;
            cur += Y.table_doubles;
            work_gen = cur;
            cur += Y.work_doubles;
            lv_val = cur;
            cur += Y.n_leaves;
            lv_slot = reinterpret_cast<int*>(cur);
            lv_base = lv_slot + Y.n_leaves;
            cur += Y.n_leaves;
          }
          double* const kws = xl + kws_at;

          for (int s = 0; s < L; ++s) xl[s] = x(M.global_index(s, b));
          double f = 0.0;
          if constexpr (S::want_g) {
            for (int s = 0; s < L; ++s) gl[s] = 0.0;
          }
          if constexpr (S::want_h) {
            for (int q = 0; q < L * (L + 1) / 2; ++q) Hl[q] = 0.0;
          }

          for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
            const double* const y = &M.unit_record(i, 0);
            const double wi = M.has_weight ? M.weight(i) : 1.0;

            if (general) {
              const detail_vector::unit_leaves lv{Y.n_leaves, lv_slot, lv_base, lv_val};
              detail_vector::eval_unit_values<S::order>(M, Y, i, xl, val_gen, T_gen, work_gen, lv);
              for (int j = 0; j < P; ++j) theta[j] = val_gen[M.parameter_value(j)];
              const auto u = kernel.prepare(y, theta, S::order, 0, kws, reuse);
              f -= wi * kernel.value(u);
              if constexpr (S::want_g) {
                kernel.d1(u, l1);
                detail_vector::general_add_gradient(M, Y, P, wi, l1, T_gen, lv, G_gen, gl);
              }
              if constexpr (S::want_h) {
                if constexpr (Q == row_quantity::observed_information) {
                  kernel.d2(u, H_buf);
                  detail_vector::general_add_information(M, Y, P, wi, true, l1, H_buf, T_gen, lv, I_gen, Hl);
                } else {
                  detail_vector::unit_expected_info(law, M.has_missing, y, theta, H_buf, kws);
                  detail_vector::general_add_information(M, Y, P, wi, false, l1, H_buf, T_gen, lv, I_gen, Hl);
                }
              }
              continue;
            }

            detail_vector::unit_links::forward<S::order>(M, i, P, xl, eta, theta, g1, g2);
            const auto u = kernel.prepare(y, theta, S::order, 0, kws, reuse);
            f -= wi * kernel.value(u);

            if constexpr (S::want_g) {
              kernel.d1(u, l1);
              for (int r = 0; r < R; ++r) G_eta[r] = 0.0;
              for (int j = 0; j < P; ++j) {
                G_eta[detail_vector::unit_links::predictor_of(M, j)] += g1[j] * l1[j];
              }
              for (int e = 0; e < M.width; ++e) {
                const int s = M.design_slot(i, e);
                if (s >= 0) gl[s] -= wi * M.design_value(i, e) * G_eta[M.entry_predictor(e)];
              }
            }

            if constexpr (S::want_h) {
              for (int q = 0; q < R * R; ++q) I_eta[q] = 0.0;
              if constexpr (Q == row_quantity::observed_information) {
                kernel.d2(u, H_buf);
                for (int j = 0; j < P; ++j) {
                  const int rj = detail_vector::unit_links::predictor_of(M, j);
                  I_eta[rj * R + rj] -= wi * g2[j] * l1[j];
                  const double g1j = g1[j];
                  for (int k = 0; k < P; ++k) {
                    const int rk = detail_vector::unit_links::predictor_of(M, k);
                    I_eta[rj * R + rk] -= wi * g1j * H_buf[j * P + k] * g1[k];
                  }
                }
              } else {
                detail_vector::unit_expected_info(law, M.has_missing, y, theta, H_buf, kws);
                for (int j = 0; j < P; ++j) {
                  const int rj = detail_vector::unit_links::predictor_of(M, j);
                  const double g1j = g1[j];
                  for (int k = 0; k < P; ++k) {
                    const int rk = detail_vector::unit_links::predictor_of(M, k);
                    I_eta[rj * R + rk] += wi * g1j * H_buf[j * P + k] * g1[k];
                  }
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
                  double c = v1 * M.design_value(i, e2) * I_eta[p1 * R + p2];
                  if (e1 != e2 && s1 == s2) c *= 2.0;  // both orders of the pair fall on the diagonal
                  Hl[s1 >= s2 ? detail_rows::lower_index(s1, s2) : detail_rows::lower_index(s2, s1)] += c;
                }
              }
            }
          }

          a(0) += f;
          if constexpr (S::want_g) {
            for (int s = 0; s < L; ++s) a(1 + M.global_index(s, b)) += gl[s];
          }
          if constexpr (S::want_h) {
            for (int r = 0; r < L; ++r)
              for (int c = 0; c <= r; ++c) {
                const int pos = M.information_position(b, r, c);
                if (pos >= 0) a(1 + N + pos) += Hl[detail_rows::lower_index(r, c)];
              }
          }
          if (by_token) token.release(slot);
        });
    Kokkos::Experimental::contribute(acc, sv);
  }
}

namespace detail_rows {

template <class Kernel>
concept unit_kernel_with_max_dim = requires { Kernel::max_dim; };
// The kernel of a unit, refused by name when the law's dimension is above the kernel's largest one: the constructor of
// the kernel also runs on the device, so it aborts instead of throwing.
template <distrib::multivariate_distrib D>
distrib::mv_unit_kernel<D> checked_unit_kernel(const D& law) {
  if constexpr (unit_kernel_with_max_dim<distrib::mv_unit_kernel<D>>) {
    constexpr int largest = distrib::mv_unit_kernel<D>::max_dim;
    if (law.dim() > largest)
      throw std::invalid_argument("row model: the response has dimension " + std::to_string(law.dim()) +
                                  ", and this multivariate distrib admits at most " + std::to_string(largest));
  }
  return distrib::mv_unit_kernel<D>(law);
}

template <distrib::multivariate_distrib D>
void check_distrib(const row_model& m) {
  if (m.distrib_instance.bytes.empty())
    throw std::invalid_argument(
        "row model: a multivariate distrib holds its dimension: give row_model_spec::distrib_instance");
  if (m.rec.n_series > 0 || m.latent.n_classes > 0)
    throw std::invalid_argument(
        "row model: a recursion or a latent class with a multivariate distrib is not in this version");
  const D law = model_instance<D>(m);
  const distrib::mv_unit_kernel<D> kernel = checked_unit_kernel(law);
  detail_vector::check_vector_model("row model", m.view, kernel.param_size(), law.dim(),
                                    detail_vector::unit_data_size(law));
  if (m.view.has_missing && !distrib::mv_unit_admits_missing<D>)
    throw std::invalid_argument(
        "row model: the response has a missing component (a NaN), and only the multivariate Gaussian and Student t "
        "over a log-Cholesky matrix and the copulas admit one in this version");
}

template <distrib::multivariate_distrib D>
void check_response_compiled(const row_model& m, bool compiled, const char* where) {
  (void)compiled;
  if (m.view.has_response)
    throw std::invalid_argument(std::string(where) +
                                ": a response through a node is not in this version for a multivariate distrib");
}

template <distrib::multivariate_distrib D, bool CompileSmooth, bool CompileResp, class RecursionLaw, bool CompileLatent>
void run_distrib(const row_model& m, const Kokkos::View<const double*, row_model_view::mem>& x, row_quantity q,
                 const row_model_view::dview& acc) {
  check_distrib<D>(m);
  const D law = model_instance<D>(m);
  switch (q) {
    case row_quantity::value: assemble_vector_rows<D, row_quantity::value>(m.view, law, x, acc); break;
    case row_quantity::gradient: assemble_vector_rows<D, row_quantity::gradient>(m.view, law, x, acc); break;
    case row_quantity::observed_information:
      assemble_vector_rows<D, row_quantity::observed_information>(m.view, law, x, acc);
      break;
    case row_quantity::expected_information:
      assemble_vector_rows<D, row_quantity::expected_information>(m.view, law, x, acc);
      break;
    case row_quantity::complete_data_information:
      assemble_vector_rows<D, row_quantity::complete_data_information>(m.view, law, x, acc);
      break;
  }
}

}  // namespace detail_rows

}  // namespace laplace::engine
