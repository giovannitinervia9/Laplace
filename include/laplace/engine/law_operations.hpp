#pragma once

// The table of operations per law (laplace::engine): what the engine asks of the law of a model, behind a host
// interface with one virtual call per pass over the data.
//
// The marginal criterion and the inner objectives are templates on a list of laws, and every function that needs the
// law folds over that list. law_table is an empty tag given in the place of the list: each of those functions has here
// an explicit specialization for it, which calls the operation of the law that the model carries (row_model::law). The
// criterion and its fits on law_table are therefore compiled once, in src/engine/law_criterion.cpp (Laplace::engine),
// and the kernels of a list are compiled where law_operations_on() is named with it.
//
// Every explicit specialization for law_table is declared in this header, which must come before the first use of a
// specialized function with law_table. A function that folds over its list and has no specialization here does not
// compile with law_table, because law_table is not a distrib_list.
//
// Host only: no kernel captures a law_operations object or a row_model.

#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/law_capabilities.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/quadrature_criterion.hpp>
#include <laplace/engine/nonlinear_start.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/engine/unit_scores.hpp>
#include <laplace/engine/unit_values.hpp>
#include <laplace/optimizers/newton.hpp>
#include <laplace/optimizers/proximal_newton.hpp>

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_law_table
 * \brief What the built model `m` needs of the kernels of its law.
 *
 * A built model has at most one of the smooths, the response through a node, the recursion, the chain and the latent
 * classes, since build_row_model() refuses them together. Two needs are not read here: the model does not record the
 * dimension of its response, and the cubic correction is chosen on the criterion; both have refusals of their own.
 * \param m Built model from build_row_model().
 * \return The set, with `rows` always on.
 */
inline law_capabilities required_capabilities(const row_model& m) {
  law_capabilities c{.rows = true};
  c.smooth_of_value = m.view.smooth_node >= 0;
  c.response_through_node = m.view.has_response;
  c.latent_classes = m.latent.n_classes;
  if (m.rec.n_series > 0) {
    if (m.rec.step == 3) c.hidden_states = 2;                          // recursion_step_kind::regime2
    else if (m.rec.step == 4) c.hidden_states = m.rec.n_states + 1;    // recursion_step_kind::regime
    else c.score_recursion = true;
  }
  return c;
}

/**
 * \ingroup engine_law_table
 * \brief What the engine asks of the law of a model: one virtual function per question or pass over the data.
 *
 * Every function takes the built model, whose `distrib` indexes the laws of the object. The functions run on the host
 * and throw `std::invalid_argument` where the function of the engine that they stand for does.
 * \see law_operations_of, law_operations_on(), attach_law(), \ref engine_law_table
 */
class law_operations {
 public:
  /// \brief Device vector of coordinates or of the numbers of a third cumulant.
  using vector_view = Kokkos::View<const double*, row_model_view::mem>;

  virtual ~law_operations() = default;

  /// \brief Number of laws that `row_model::distrib` indexes.
  virtual int n_laws() const = 0;

  /// \brief The type of law `k`, in \f$[0,\f$ n_laws()\f$)\f$: it tells whether two objects hold the same law.
  virtual const std::type_info& law_type(int k) const = 0;

  /// \brief What is compiled for law `k`, in \f$[0,\f$ n_laws()\f$)\f$.
  virtual law_capabilities capabilities(int k) const = 0;

  /// \brief Refuses a model that needs what its law does not compile (law_capability_error), then checks that `m` fits
  ///        its law (check_row_model_distrib()).
  virtual void check(const row_model& m) const = 0;

  /// \brief Whether the law of `m` has an expected information: a censored law and a multivariate one that declares none
  ///        do not.
  virtual bool has_expected_information(const row_model& m) const = 0;

  /// \brief Whether the response of a unit of `m` is a vector.
  virtual bool vector_response(const row_model& m) const = 0;

  /// \brief The row pass of quantity `q` at the coordinates `x`, before any coordinate chart (assemble_row_model()).
  virtual void assemble_rows(const row_model& m, const vector_view& x, row_quantity q, row_assembly& out) const = 0;

  /// \brief The outer pass of order 3, 4 or 5 at `x`, before any coordinate chart (assemble_outer_row_model()).
  virtual void assemble_outer_rows(const row_model& m, int order, const vector_view& x, const outer_information_view& Hi,
                                   const outer_matrix_view& V, int n_directions, std::vector<double>& out,
                                   marginal_determinant_information info, int n_cumulant_vectors,
                                   const vector_view& third_cumulant,
                                   const Kokkos::View<const int*, row_model_view::mem>& left_out) const = 0;

  /// \brief The start of the coordinates from the data, before any coordinate chart (row_model_start_value()).
  virtual std::vector<double> natural_start(const row_model& m) const = 0;

  /// \brief Refuses, naming `who`, a law with a vector response that has no pass against a third cumulant.
  virtual void check_cumulants(const row_model& m, const char* who) const = 0;

  /// \brief The filtered states of a recursive model at `x` (recursion_path()).
  virtual std::vector<double> recursion_path(const row_model& m, const std::vector<double>& x) const = 0;

  /// \brief The parameters and the log-density of every unit at `x`, before any coordinate chart
  ///        (row_model_unit_law_values()).
  virtual unit_law_values unit_law_values_at(const row_model& m, const vector_view& x) const = 0;

  /// \brief Draws of the responses of a model with a recursion or a hidden chain at `x`, before any coordinate chart
  ///        (row_model_simulated_responses()).
  virtual std::vector<double> simulated_responses_at(const row_model& m, const vector_view& x, std::uint64_t seed,
                                                     std::uint64_t first) const = 0;

  /// \brief The score of every unit at `x`, before any coordinate chart (row_model_unit_scores()).
  virtual unit_score_rows unit_scores_at(const row_model& m, const vector_view& x) const = 0;

  /// \brief The starting values of a model with a nonlinear curve (nonlinear_start_values()).
  virtual std::vector<nonlinear_start> nonlinear_start_values(const row_model& m, const row_model_spec& s, int curve,
                                                              const penalty_set& penalties,
                                                              const nonlinear_start_options& options) const = 0;
};

namespace detail_law {

// what list `List` compiles for its law D: the kind of the list, and the conditions of the engine on the law
template <class List, class D>
constexpr law_capabilities capabilities_in() {
  law_capabilities c{.rows = true};
  if constexpr (distrib::multivariate_distrib<D>) {  // a smooth needs no list of its own; the rest is refused
    c.smooth_of_value = c.vector_response = true;
    c.third_cumulant = distrib::mv_unit_has_triples<D>;
  } else {
    c.third_cumulant = true;
    c.smooth_of_value = distrib_list_compiles_smooth_v<List>;
    c.response_through_node = distrib_list_compiles_response_v<List> &&
                              D::kind == distrib::distrib_kind::continuous && !distrib::distrib_has_response_bounds<D>();
    c.score_recursion = distrib_list_compiles_recursion_v<List> && !distrib_list_hidden_chains_only_v<List>;
    if constexpr (distrib_list_compiles_recursion_v<List>) c.hidden_states = detail_recursion::regime_mixture_states<D>();
    if constexpr (distrib_list_compiles_latent_v<List> && detail_latent::latent_mixture_distrib<D>)
      c.latent_classes = D::n_components;
  }
  return c;
}

}  // namespace detail_law

/**
 * \ingroup engine_law_table
 * \brief The operations of the laws of `List`: each calls the function of the engine on that list.
 *
 * The kind of the list says which kernels are compiled (capabilities()), and a model that needs others is refused with
 * law_capability_error before any kernel runs or any start is looked for. The other refusals are those of the list.
 * \tparam List A distrib_list, smooth_distrib_list, response_distrib_list, recursive_distrib_list, hidden_chain_distrib_list or
 *         latent_class_distrib_list.
 * \see law_operations_on(), \ref engine_law_table
 */
template <class List>
class law_operations_of final : public law_operations {
 public:
  int n_laws() const override {
    return []<class... Ds>(distrib_list<Ds...>) { return static_cast<int>(sizeof...(Ds)); }(List{});
  }

  const std::type_info& law_type(int k) const override {
    const std::type_info* t = nullptr;
    [&]<class... Ds>(distrib_list<Ds...>) {
      int j = 0;
      ((t = j++ == k ? &typeid(Ds) : t), ...);
    }(List{});
    if (t == nullptr) throw std::out_of_range("law_operations: no law " + std::to_string(k));
    return *t;
  }

  law_capabilities capabilities(int k) const override {
    if (k < 0 || k >= law_operations_of::n_laws()) throw std::out_of_range("law_operations: no law " + std::to_string(k));
    law_capabilities c;
    [&]<class... Ds>(distrib_list<Ds...>) {
      int j = 0;
      ((c = j++ == k ? detail_law::capabilities_in<List, Ds>() : c), ...);
    }(List{});
    return c;
  }

  void check(const row_model& m) const override {
    check_compiled(m, "row model");
    check_row_model_distrib<List>(m);
  }

  bool has_expected_information(const row_model& m) const override {
    return detail_rows::model_distrib_has_expected_information<List>(m);
  }

  bool vector_response(const row_model& m) const override { return detail_rows::model_distrib_is_vector<List>(m); }

  void assemble_rows(const row_model& m, const vector_view& x, row_quantity q, row_assembly& out) const override {
    check_compiled(m, "assemble_row_model");
    detail_rows::assemble_row_model_x<List>(m, x, q, out);
  }

  void assemble_outer_rows(const row_model& m, int order, const vector_view& x, const outer_information_view& Hi,
                           const outer_matrix_view& V, int n_directions, std::vector<double>& out,
                           marginal_determinant_information info, int n_cumulant_vectors,
                           const vector_view& third_cumulant,
                           const Kokkos::View<const int*, row_model_view::mem>& left_out) const override {
    check_compiled(m, "assemble_outer_row_model");
    detail_outer::assemble_outer_row_model_x<List, 5>(m, order, x, Hi, V, n_directions, out, info, n_cumulant_vectors,
                                                      third_cumulant, left_out);
  }

  std::vector<double> natural_start(const row_model& m) const override {
    check_compiled(m, "row_model_start_value");
    return detail_inner_start::natural_start<List>(m);
  }

  void check_cumulants(const row_model& m, const char* who) const override {
    detail_vector::check_cumulant_model<List>(m, who);
  }

  std::vector<double> recursion_path(const row_model& m, const std::vector<double>& x) const override {
    check_compiled(m, "recursion_path");
    if constexpr (distrib_list_compiles_recursion_v<List>) {
      return laplace::engine::recursion_path<List>(m, x);
    } else {  // a model with a recursion was refused above
      (void)x;
      throw std::invalid_argument("recursion_path: the model has no recursion");
    }
  }

  unit_law_values unit_law_values_at(const row_model& m, const vector_view& x) const override {
    check_compiled(m, "row_model_unit_law_values");
    return detail_unit_values::unit_law_values_x<List>(m, x);
  }

  std::vector<double> simulated_responses_at(const row_model& m, const vector_view& x, std::uint64_t seed,
                                             std::uint64_t first) const override {
    check_compiled(m, "row_model_simulated_responses");
    return detail_unit_values::simulated_responses_x<List>(m, x, seed, first);
  }

  unit_score_rows unit_scores_at(const row_model& m, const vector_view& x) const override {
    check_compiled(m, "row_model_unit_scores");
    return detail_unit_scores::unit_scores_x<List>(m, x);
  }

  std::vector<nonlinear_start> nonlinear_start_values(const row_model& m, const row_model_spec& s, int curve,
                                                      const penalty_set& penalties,
                                                      const nonlinear_start_options& options) const override {
    check_compiled(m, "nonlinear_start_values");
    return laplace::engine::nonlinear_start_values<List>(m, s, curve, penalties, options);
  }

 private:
  // refuses by name what the list does not compile; an index outside the list is refused by the function of the list
  void check_compiled(const row_model& m, const char* who) const {
    if (m.distrib < 0 || m.distrib >= law_operations_of::n_laws()) return;
    const law_capabilities needed = required_capabilities(m), compiled = law_operations_of::capabilities(m.distrib);
    if (!law_capabilities_cover(compiled, needed)) throw law_capability_error(who, m.distrib, needed, compiled);
  }
};

/**
 * \ingroup engine_law_table
 * \brief The operations of the laws of `List`, one object with static storage per list.
 *
 * Naming this function with a list compiles the kernels of its laws in that translation unit.
 * \tparam List A distrib list type (law_operations_of).
 * \return The object, valid for the life of the program; give it to attach_law().
 * \see attach_law(), \ref engine_law_table
 */
template <class List>
const law_operations& law_operations_on() {
  static const law_operations_of<List> law{};
  return law;
}

/**
 * \ingroup engine_law_table
 * \brief Tag given in the place of a list of laws: the law is the one the model carries.
 *
 * laplace_marginal_criterion, row_model_objective, row_model_composite_objective and the functions on a list accept it.
 * They throw `std::invalid_argument` on a model without a law (attach_law()), and law_capability_error on a model that
 * needs what its law does not compile.
 * \see law_operations, law_criterion, law_objective, \ref engine_law_table
 */
struct law_table {};

namespace detail_law {

// the operations of the law of model m; `who` opens the message when it has none
inline const law_operations& model_law(const row_model& m, const char* who) {
  if (m.law == nullptr)
    throw std::invalid_argument(std::string(who) + ": the model has no law attached; call attach_law()");
  return *m.law;
}

}  // namespace detail_law

/// \cond LAPLACE_INTERNAL

// The constant guards the cold starts of a recursive model in the criterion's constructor, a branch that no other model
// enters; the inner objective, built before, has then refused a law that compiles no recursion.
template <>
inline constexpr bool distrib_list_compiles_recursion_v<law_table> = true;

template <>
inline void check_row_model_distrib<law_table>(const row_model& m) {
  detail_law::model_law(m, "row model").check(m);
}

namespace detail_rows {

template <>
inline bool model_distrib_has_expected_information<law_table>(const row_model& m) {
  return detail_law::model_law(m, "row model").has_expected_information(m);
}

template <>
inline bool model_distrib_is_vector<law_table>(const row_model& m) {
  return detail_law::model_law(m, "row model").vector_response(m);
}

template <>
inline void assemble_row_model_x<law_table>(const row_model& m, const law_operations::vector_view& x, row_quantity q,
                                            row_assembly& out) {
  detail_law::model_law(m, "assemble_row_model").assemble_rows(m, x, q, out);
}

}  // namespace detail_rows

namespace detail_outer {

template <>
inline void assemble_outer_row_model_x<law_table, 5>(const row_model& m, int order, const law_operations::vector_view& x,
                                                     const outer_information_view& Hi, const outer_matrix_view& V,
                                                     int n_directions, std::vector<double>& out,
                                                     marginal_determinant_information info, int n_cumulant_vectors,
                                                     const law_operations::vector_view& third_cumulant,
                                                     const Kokkos::View<const int*, row_model_view::mem>& left_out) {
  detail_law::model_law(m, "assemble_outer_row_model")
      .assemble_outer_rows(m, order, x, Hi, V, n_directions, out, info, n_cumulant_vectors, third_cumulant, left_out);
}

// a law compiles order 5; a caller that asks for order 4 at most is refused it, as on a list
template <>
inline void assemble_outer_row_model_x<law_table, 4>(const row_model& m, int order, const law_operations::vector_view& x,
                                                     const outer_information_view& Hi, const outer_matrix_view& V,
                                                     int n_directions, std::vector<double>& out,
                                                     marginal_determinant_information info, int n_cumulant_vectors,
                                                     const law_operations::vector_view& third_cumulant,
                                                     const Kokkos::View<const int*, row_model_view::mem>& left_out) {
  if (order == 5) throw std::invalid_argument("assemble_outer_row_model: order 5 is compiled only with MaxOrder = 5");
  assemble_outer_row_model_x<law_table, 5>(m, order, x, Hi, V, n_directions, out, info, n_cumulant_vectors,
                                           third_cumulant, left_out);
}

}  // namespace detail_outer

namespace detail_inner_start {

template <>
inline std::vector<double> natural_start<law_table>(const row_model& m) {
  return detail_law::model_law(m, "row_model_start_value").natural_start(m);
}

}  // namespace detail_inner_start

namespace detail_vector {

template <>
inline void check_cumulant_model<law_table>(const row_model& m, const char* who) {
  detail_law::model_law(m, who).check_cumulants(m, who);
}

}  // namespace detail_vector

namespace detail_unit_values {

template <>
inline unit_law_values unit_law_values_x<law_table>(const row_model& m, const xview& x) {
  return detail_law::model_law(m, "row_model_unit_law_values").unit_law_values_at(m, x);
}

template <>
inline std::vector<double> simulated_responses_x<law_table>(const row_model& m, const xview& x, std::uint64_t seed,
                                                            std::uint64_t first) {
  return detail_law::model_law(m, "row_model_simulated_responses").simulated_responses_at(m, x, seed, first);
}

}  // namespace detail_unit_values

namespace detail_unit_scores {

template <>
inline unit_score_rows unit_scores_x<law_table>(const row_model& m, const xview& x) {
  return detail_law::model_law(m, "row_model_unit_scores").unit_scores_at(m, x);
}

}  // namespace detail_unit_scores

template <>
inline std::vector<double> recursion_path<law_table>(const row_model& m, const std::vector<double>& x) {
  return detail_law::model_law(m, "recursion_path").recursion_path(m, x);
}

template <>
inline std::vector<nonlinear_start> nonlinear_start_values<law_table>(const row_model& m, const row_model_spec& s,
                                                                      int curve, const penalty_set& penalties,
                                                                      const nonlinear_start_options& options) {
  return detail_law::model_law(m, "nonlinear_start_values").nonlinear_start_values(m, s, curve, penalties, options);
}

/// \endcond

/**
 * \ingroup engine_law_table
 * \brief The marginal criterion of a model that carries its law, compiled in Laplace::engine.
 *
 * It can be evaluated at any outer vector, before a fit and after it, by code that does not name the law.
 * It is by the Laplace approximation until quadrature_criterion::integrate_by_points() is called.
 * \see quadrature_criterion, laplace_marginal_criterion, attach_law(), \ref engine_law_table
 */
using law_criterion = quadrature_criterion<law_table>;

/**
 * \ingroup engine_law_table
 * \brief The inner objective of a model that carries its law, compiled in Laplace::engine for both curvature matrices.
 * \tparam Curvature optimizers::dense_curvature_matrix or optimizers::sparse_curvature_matrix.
 * \see row_model_objective, attach_law(), \ref engine_law_table
 */
template <class Curvature = optimizers::dense_curvature_matrix>
using law_objective = row_model_objective<law_table, Curvature>;

/**
 * \ingroup engine_law_table
 * \brief The inner objective with kinked penalties of a model that carries its law, compiled in Laplace::engine for both
 *        curvature matrices.
 * \tparam Curvature optimizers::dense_curvature_matrix or optimizers::sparse_curvature_matrix.
 * \see row_model_composite_objective, attach_law(), \ref engine_law_table
 */
template <class Curvature = optimizers::sparse_curvature_matrix>
using law_composite_objective = row_model_composite_objective<law_table, Curvature>;

}  // namespace laplace::engine

// What is compiled once, in src/engine/law_criterion.cpp: the inner objectives of curvature matrix C and their fits with
// the default optimizers, and the criterion with its fit. EXT is `extern` here and empty there.
#define LAPLACE_LAW_TABLE_OBJECTIVE_INSTANCES(EXT, C)                                                             \
  EXT template class laplace::engine::row_model_objective<laplace::engine::law_table, C>;                         \
  EXT template class laplace::engine::row_model_composite_objective<laplace::engine::law_table, C>;               \
  EXT template laplace::engine::inner_fit_report laplace::engine::fit_inner(                                      \
      laplace::engine::law_objective<C>&, const laplace::optimizers::optimizer_point&,                            \
      const laplace::optimizers::newton_optimizer<>&);                                                            \
  EXT template laplace::engine::inner_fit_report laplace::engine::fit_inner(                                      \
      laplace::engine::law_objective<C>&, const laplace::optimizers::newton_optimizer<>&);                        \
  EXT template laplace::engine::inner_fit_report laplace::engine::fit_inner(                                      \
      laplace::engine::law_composite_objective<C>&, const laplace::optimizers::optimizer_point&,                  \
      const laplace::optimizers::proximal_newton_optimizer<>&);                                                   \
  EXT template laplace::engine::inner_fit_report laplace::engine::fit_inner(                                      \
      laplace::engine::law_composite_objective<C>&, const laplace::optimizers::proximal_newton_optimizer<>&);

#define LAPLACE_LAW_TABLE_INSTANCES(EXT)                                                                          \
  LAPLACE_LAW_TABLE_OBJECTIVE_INSTANCES(EXT, laplace::optimizers::sparse_curvature_matrix)                        \
  LAPLACE_LAW_TABLE_OBJECTIVE_INSTANCES(EXT, laplace::optimizers::dense_curvature_matrix)                         \
  EXT template class laplace::engine::laplace_marginal_criterion<laplace::engine::law_table>;                     \
  EXT template class laplace::engine::quadrature_criterion<laplace::engine::law_table>;                           \
  EXT template class laplace::engine::factorized_inner_curvature<laplace::engine::law_table>;                     \
  EXT template laplace::engine::marginal_fit_report laplace::engine::fit_marginal(                                \
      laplace::engine::law_criterion&, const laplace::optimizers::optimizer_point&,                               \
      const laplace::optimizers::newton_optimizer<>&);

LAPLACE_LAW_TABLE_INSTANCES(extern)
