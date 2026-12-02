#pragma once

// The row kernels of the outer criterion (laplace::engine; plan, sections 7.9
// and 7.10): the passes over the units that the derivatives of the Laplace
// marginal criterion (marginal_criterion.hpp) read, one kernel for each
// derivative order, which computes that order and nothing above it.
//
// For the objective F(x) = -sum_i w_i l_i(x) + penalties, write T for the
// third derivatives of its first term in x and Q for the fourth (the
// penalties are quadratic, so they have none), Hi for a symmetric N x N
// matrix (the inverse of the Hessian, with the rows and columns of held
// coordinates zero) and v_1, ..., v_A for directions in x. A unit reads Hi
// only between coordinates of its own block, which are positions of the
// information layout, so Hi is given on that layout (one number per
// position): a dense inverse or a selected one gives it alike. The passes are
//
//   order 3   tau_c = sum_rs Hi_rs T_rsc                  (N numbers)
//   order 4   tau, and for each direction a and pair a <= b
//             T[v_a]_rs = sum_c T_rsc v_a,c               (on the information layout)
//             T[v_a, v_b]_c = sum_rs T_crs v_a,r v_b,s    (N numbers)
//             q_ab = sum_rstu Hi_rs Q_rstu v_a,t v_b,u    (one number)
//
// For one unit, with X the design row (X_sp the value of the entry of local
// slot s that feeds predictor p) and L3, L4 the third and fourth derivatives
// of -w_i l_i in the linear predictors, the contractions are taken once for
// the unit (plan, 7.9 point 4):
//
//   M_pq = sum_rs X_rp Hi_rs X_sq,   xi_a,p = sum_s X_sp v_a,s,
//   tau_c       += sum_t (sum_pq L3_pqt M_pq) X_ct
//   T[v_a]_rs   += sum_pq (sum_t L3_pqt xi_a,t) X_rp X_sq
//   T[v_a,v_b]_c += sum_t (sum_pq L3_pqt xi_a,p xi_b,q) X_ct
//   q_ab        += sum_tu (sum_pq L4_pqtu M_pq) xi_a,t xi_b,u
//
// Output, in one device vector: tau (N); then for order 4 the A matrices T[v_a]
// in the information layout of row_model.hpp, the A (A + 1) / 2 vectors
// T[v_a, v_b] (pairs a <= b in lexicographic order) and the A (A + 1) / 2
// numbers q_ab.
//
// Hi is read from device memory for each pair of design entries of a unit, at
// row_model_view::information_position() of the pair of local slots. The
// local sums of a block live on the thread's stack when the block has at most
// row_outer_stack_local_capacity local slots and there are at most
// row_outer_stack_direction_capacity directions, and otherwise in a buffer of
// their own size per thread in team scratch memory (row_accumulator_route).

#include <laplace/engine/row_kernels.hpp>

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace laplace::engine {

/**
 * \ingroup engine
 * \brief Largest number of local slots of a block whose sums the outer passes keep on the thread's stack; a block
 *        with more takes the scratch route.
 * \see row_accumulator_route, assemble_outer_rows(), \ref engine
 */
inline constexpr int row_outer_stack_local_capacity = 16;
/**
 * \ingroup engine
 * \brief Largest number of outer directions for which the order-4 pass keeps its sums on the thread's stack; more
 *        take the scratch route.
 * \see row_accumulator_route, assemble_outer_rows(), \ref engine
 */
inline constexpr int row_outer_stack_direction_capacity = 4;

/**
 * \ingroup engine
 * \brief Device matrix read by the outer passes: the directions (\f$N \times A\f$), column-major.
 * \see assemble_outer_rows(), \ref engine
 */
using outer_matrix_view = Kokkos::View<const double**, Kokkos::LayoutLeft, row_model_view::mem>;

/**
 * \ingroup engine
 * \brief Device vector read by the outer passes as \f$H^{-1}\f$ on the information layout: the entry at position \f$q\f$ is \f$H^{-1}_{rc}\f$ with \f$r\f$ = `row_model::information_row[q]` and \f$c\f$ = `information_column[q]`.
 * \see assemble_outer_rows(), \ref engine
 */
using outer_information_view = Kokkos::View<const double*, row_model_view::mem>;

/**
 * \ingroup engine
 * \brief Sizes of the output of an outer pass: \f$N\f$ coordinates, \f$A\f$ directions, the information layout.
 * \see assemble_outer_rows(), \ref engine
 */
struct outer_pass_layout {
  int n = 0, n_directions = 0, information = 0;
  /**
   * \ingroup engine
   * \brief Number of sorted pairs \f$0 \le a \le b < A\f$ of outer directions.
   * \return \f$A(A + 1)/2\f$, where \f$A = \f$ `n_directions`.
   */
  LAPLACE_HD int n_pairs() const { return n_directions * (n_directions + 1) / 2; }
  /**
   * \ingroup engine
   * \brief Offset of the vector \f$\tau\f$ of length \f$N\f$ in the pass output.
   * \return Zero.
   */
  LAPLACE_HD int tau() const { return 0; }
  /**
   * \ingroup engine
   * \brief Offset of the matrix \f$T[v_a]\f$, in the information layout, for direction `a` in an order-4 pass output.
   * \param a Direction index \f$0 \le a < \f$ `n_directions`.
   * \return Zero-based offset \f$N + a \cdot \f$ `information`.
   */
  LAPLACE_HD int third_direction(int a) const { return n + a * information; }
  /**
   * \ingroup engine
   * \brief Offset of the vector \f$T[v_a, v_b]\f$ of length \f$N\f$ for pair index `ab` in an order-4 pass output.
   * \param ab Lexicographic pair index \f$0 \le \mathrm{ab} < \f$ `n_pairs()`.
   * \return Zero-based offset \f$N + A \cdot \f$ `information` \f$+ \mathrm{ab} \cdot N\f$.
   */
  LAPLACE_HD int third_pair(int ab) const { return n + n_directions * information + ab * n; }
  /**
   * \ingroup engine
   * \brief Offset of the scalar \f$q_{ab}\f$ for pair index `ab` in an order-4 pass output.
   * \param ab Lexicographic pair index \f$0 \le \mathrm{ab} < \f$ `n_pairs()`.
   * \return Zero-based offset \f$N + A \cdot \f$ `information` \f$+ \f$ `n_pairs()` \f$\cdot N + \mathrm{ab}\f$.
   */
  LAPLACE_HD int fourth_pair(int ab) const { return n + n_directions * information + n_pairs() * n + ab; }
  /**
   * \ingroup engine
   * \brief Total number of scalars in the output of the outer pass of the given order.
   * \param order Pass order (`3` or `4`).
   * \return `n` when `order == 3`, otherwise `fourth_pair(n_pairs())`.
   */
  LAPLACE_HD int size(int order) const { return order == 3 ? n : fourth_pair(n_pairs()); }
};

namespace detail_outer {

template <class D, int R, int Order>
struct outer_sizes {
  static constexpr int P = D::n_params;
  static constexpr int LC = row_outer_stack_local_capacity;
  static constexpr int AC = row_outer_stack_direction_capacity;
  static constexpr int NH = Order == 4 ? LC * (LC + 1) / 2 : 1;
  static constexpr int NA = Order == 4 ? AC : 1;
  static constexpr int NAA = Order == 4 ? AC * (AC + 1) / 2 : 1;
};

// Bytes of team scratch one thread needs for one block of an outer pass on the scratch route: xl and tau (L each);
// at order 4 the matrices T[v_a] of the block (A L(L+1)/2), the vectors T[v_a, v_b] (A(A+1)/2 L) and the numbers
// q_ab (A(A+1)/2), the directions (A L) and the unit's xi (A R); then the global indices gi as ints.
inline std::size_t outer_block_scratch_bytes(int L, int A, int R, int order) {
  const std::size_t l = static_cast<std::size_t>(L), a = static_cast<std::size_t>(order == 4 ? A : 0);
  const std::size_t aa = a * (a + 1) / 2;
  return sizeof(double) * (2 * l + a * l * (l + 1) / 2 + aa * l + aa + a * l + a * static_cast<std::size_t>(R) + (l + 1) / 2);
}

// The route the outer passes of model m take with A directions.
inline row_accumulator_route outer_route(const row_model& m, int A) {
  return m.view.n_local() > row_outer_stack_local_capacity || A > row_outer_stack_direction_capacity ||
                 detail_scratch::force_scratch_route
             ? row_accumulator_route::scratch
             : row_accumulator_route::stack;
}

// Refuses an outer pass of order 4 with A directions on the scratch route whose buffers do not fit (row_model.hpp).
inline void check_outer_scratch(const std::string& who, const row_model& m, int A) {
  if (outer_route(m, A) != row_accumulator_route::scratch) return;
  detail_scratch::check_scratch(who, "order-four pass of this model (" + std::to_string(m.view.n_local()) + " local slots, " +
                                         std::to_string(A) + " outer directions, R = " + std::to_string(m.view.R) + ")",
                                outer_block_scratch_bytes(m.view.n_local(), A, m.view.R, 4), m.view.n_blocks,
                                m.n_coordinates(), m.scratch_memory_limit);
}

}  // namespace detail_outer

/**
 * \ingroup engine
 * \brief Executes the outer pass of order 3 or 4 for distribution `D` and \f$R\f$ predictors, adding into `acc`.
 *
 * \tparam D Distribution type satisfying \ref distrib_core, with log-density derivatives to order 4.
 * \tparam R Number of linear predictors (\f$1 \le R \le 4\f$).
 * \tparam Order 3 (the vector \f$\tau\f$) or 4 (also the direction terms of the header).
 * \param M Built device model view.
 * \param instance The distrib the model holds (distrib::distrib_at_unit()).
 * \param x Device coordinates, length \f$N\f$.
 * \param Hi Device \f$H^{-1}\f$ on the information layout (outer_information_view).
 * \param V Device \f$N \times A\f$ directions (read when `Order == 4`).
 * \param n_directions \f$A\f$ (0 when `Order == 3`).
 * \param acc Device accumulator of length outer_pass_layout::size().
 *
 * \see outer_pass_layout, assemble_outer_row_model(), \ref engine
 */
template <class D, int R, int Order>
void assemble_outer_rows(const row_model_view& M, const D& instance,
                         const Kokkos::View<const double*, row_model_view::mem>& x,
                         const outer_information_view& Hi,
                         const outer_matrix_view& V,
                         int n_directions, const row_model_view::dview& acc) {
  static_assert(Order == 3 || Order == 4, "an outer pass has order 3 or 4");
  using exec = row_model_view::exec;
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  using S = detail_outer::outer_sizes<D, R, Order>;
  using Val = predictor_value<R, Order>;
  static_assert(S::P <= row_param_capacity, "the distrib has more parameters than row_param_capacity");
  const outer_pass_layout out{M.n_coordinates(), n_directions, M.information_size};
  const int nA = n_directions;
  SV sv(acc);
  const int Lh = M.n_local();
  if (Lh <= S::LC && nA <= S::AC && !detail_scratch::force_scratch_route) {
    // the stack route: the block's sums in arrays of the outer stack capacities
#define LAPLACE_ENGINE_OUTER_XI double xi[S::NA][R];
    Kokkos::parallel_for(
        "laplace::engine::assemble_outer_rows", Kokkos::RangePolicy<exec>(0, M.n_blocks), KOKKOS_LAMBDA(const int b) {
          auto a = sv.access();
          (void)out, (void)nA, (void)V, (void)instance;  // captured here: nvcc refuses a first capture inside if constexpr
          const int L = M.n_local();
          int gi[S::LC];
          double xl[S::LC], tau[S::LC];
          for (int s = 0; s < L; ++s) {
            gi[s] = M.global_index(s, b);
            xl[s] = x(gi[s]);
            tau[s] = 0.0;
          }
          double hd[S::NA][S::NH], rh[S::NAA][S::LC], qq[S::NAA], vl[S::NA][S::LC];
#ifndef LAPLACE_DOXYGEN  // the body is not documented
#include <laplace/engine/detail/outer_block_body.inc>
#endif
        });
#undef LAPLACE_ENGINE_OUTER_XI
  } else {
    // the scratch route: one block per thread, its sums in a buffer of the block's own size in level-1 team scratch
    using team_policy = Kokkos::TeamPolicy<exec>;
    using member = typename team_policy::member_type;
    const std::size_t bytes = detail_outer::outer_block_scratch_bytes(Lh, nA, R, Order);
    const int ts = row_scratch_team_size(bytes);
    if (ts == 0) throw std::invalid_argument("assemble_outer_rows: a thread's scratch buffer exceeds a team's level-1 scratch");
    team_policy pol((M.n_blocks + ts - 1) / ts, ts);
    pol.set_scratch_size(1, Kokkos::PerThread(bytes));
#define LAPLACE_ENGINE_OUTER_XI const detail_rows::scratch_rows xi{xi_buf, R};
    Kokkos::parallel_for(
        "laplace::engine::assemble_outer_rows_scratch", pol, KOKKOS_LAMBDA(const member& t) {
          const int b = t.league_rank() * t.team_size() + t.team_rank();
          if (b >= M.n_blocks) return;
          auto a = sv.access();
          (void)out, (void)nA, (void)V, (void)instance, (void)bytes;
          const int L = M.n_local();
          const int LL = L * (L + 1) / 2, nAA = nA * (nA + 1) / 2;
          // the buffer: xl, tau, hd, rh, qq, vl, xi as doubles, then gi as ints (outer_block_scratch_bytes)
          double* const xl = static_cast<double*>(t.thread_scratch(1).get_shmem(bytes));
          double* const tau = xl + L;
          const detail_rows::scratch_rows hd{tau + L, LL};
          const detail_rows::scratch_rows rh{hd.p + (Order == 4 ? nA * LL : 0), L};
          double* const qq = rh.p + (Order == 4 ? nAA * L : 0);
          const detail_rows::scratch_rows vl{qq + (Order == 4 ? nAA : 0), L};
          double* const xi_buf = vl.p + (Order == 4 ? nA * L : 0);
          int* const gi = reinterpret_cast<int*>(xi_buf + (Order == 4 ? nA * R : 0));
          for (int s = 0; s < L; ++s) {
            gi[s] = M.global_index(s, b);
            xl[s] = x(gi[s]);
            tau[s] = 0.0;
          }
#ifndef LAPLACE_DOXYGEN  // the body is not documented
#include <laplace/engine/detail/outer_block_body.inc>
#endif
        });
#undef LAPLACE_ENGINE_OUTER_XI
  }
  Kokkos::Experimental::contribute(acc, sv);
}

namespace detail_outer {

template <class D, int R>
void run_order(const row_model& m, const D& instance, int order,
               const Kokkos::View<const double*, row_model_view::mem>& x,
               const outer_information_view& Hi,
               const outer_matrix_view& V, int nA,
               const row_model_view::dview& acc) {
  if (order == 3) assemble_outer_rows<D, R, 3>(m.view, instance, x, Hi, V, nA, acc);
  else assemble_outer_rows<D, R, 4>(m.view, instance, x, Hi, V, nA, acc);
}

template <class D>
void run_distrib(const row_model& m, int order, const Kokkos::View<const double*, row_model_view::mem>& x,
                 const outer_information_view& Hi,
                 const outer_matrix_view& V, int nA,
                 const row_model_view::dview& acc) {
  detail_rows::check_distrib<D>(m);
  const D instance = detail_rows::model_instance<D>(m);
  switch (m.view.R) {
    case 1: run_order<D, 1>(m, instance, order, x, Hi, V, nA, acc); break;
    case 2: run_order<D, 2>(m, instance, order, x, Hi, V, nA, acc); break;
    case 3: run_order<D, 3>(m, instance, order, x, Hi, V, nA, acc); break;
    case 4: run_order<D, 4>(m, instance, order, x, Hi, V, nA, acc); break;
    default: throw std::invalid_argument("assemble_outer_row_model: R must be 1 to 4");
  }
}

}  // namespace detail_outer

/**
 * \ingroup engine
 * \brief Runs the outer pass of order 3 or 4 and copies its output (outer_pass_layout) to the host.
 *
 * Switches on `m.distrib` within `List` and on \f$R\f$. Throws `std::invalid_argument` when the order is
 * not 3 or 4, when the number of directions is negative, or when the pass takes the scratch route and its
 * buffers do not fit the device (row_model_spec::scratch_memory_limit), with the bytes in the message.
 *
 * \tparam List distrib_list of the distribs the model may name.
 * \param m Built model.
 * \param order 3 or 4.
 * \param x Device coordinates.
 * \param Hi Device \f$H^{-1}\f$ on the information layout (outer_information_view).
 * \param V Device \f$N \times A\f$ directions (order 4).
 * \param n_directions \f$A\f$ (order 4; ignored at order 3).
 * \param out Host vector receiving outer_pass_layout::size() numbers.
 *
 * \see assemble_outer_rows(), outer_pass_layout, \ref engine
 */
template <class List>
void assemble_outer_row_model(const row_model& m, int order, const Kokkos::View<const double*, row_model_view::mem>& x,
                              const outer_information_view& Hi,
                              const outer_matrix_view& V,
                              int n_directions, std::vector<double>& out) {
  if (order != 3 && order != 4) throw std::invalid_argument("assemble_outer_row_model: the order must be 3 or 4");
  const int nA = order == 4 ? n_directions : 0;
  if (nA < 0) throw std::invalid_argument("assemble_outer_row_model: a negative number of directions");
  detail_outer::check_outer_scratch("assemble_outer_row_model", m, nA);
  const outer_pass_layout lo{m.n_coordinates(), nA, m.view.information_size};
  row_model_view::dview acc("laplace::engine::outer_pass", lo.size(order));
  bool found = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((k++ == m.distrib ? (detail_outer::run_distrib<Ds>(m, order, x, Hi, V, nA, acc), found = true) : false), ...);
  }(List{});
  if (!found) throw std::invalid_argument("assemble_outer_row_model: the distrib index is outside the list");
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
  out.assign(h.data(), h.data() + lo.size(order));
}

}  // namespace laplace::engine
