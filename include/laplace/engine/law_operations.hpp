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
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/nonlinear_start.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/optimizers/newton.hpp>
#include <laplace/optimizers/proximal_newton.hpp>

#include <Kokkos_Core.hpp>

#include <stdexcept>
#include <string>
#include <vector>

namespace laplace::engine {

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

  /// \brief Checks that model `m` fits its law (check_row_model_distrib()).
  virtual void check(const row_model& m) const = 0;

  /// \brief Whether the law of `m` is censored, so that it has no expected information.
  virtual bool censored(const row_model& m) const = 0;

  /// \brief Whether the response of a unit of `m` is a vector.
  virtual bool vector_response(const row_model& m) const = 0;

  /// \brief The row pass of quantity `q` at the coordinates `x`, before any coordinate chart (assemble_row_model()).
  virtual void assemble_rows(const row_model& m, const vector_view& x, row_quantity q, row_assembly& out) const = 0;

  /// \brief The outer pass of order 3, 4 or 5 at `x`, before any coordinate chart (assemble_outer_row_model()).
  virtual void assemble_outer_rows(const row_model& m, int order, const vector_view& x, const outer_information_view& Hi,
                                   const outer_matrix_view& V, int n_directions, std::vector<double>& out,
                                   marginal_determinant_information info, int n_cumulant_vectors,
                                   const vector_view& third_cumulant) const = 0;

  /// \brief The start of the coordinates from the data, before any coordinate chart (row_model_start_value()).
  virtual std::vector<double> natural_start(const row_model& m) const = 0;

  /// \brief Refuses, naming `who`, a law with a vector response that has no pass against a third cumulant.
  virtual void check_cumulants(const row_model& m, const char* who) const = 0;

  /// \brief The filtered states of a recursive model at `x` (recursion_path()).
  virtual std::vector<double> recursion_path(const row_model& m, const std::vector<double>& x) const = 0;

  /// \brief The starting values of a model with a nonlinear curve (nonlinear_start_values()).
  virtual std::vector<nonlinear_start> nonlinear_start_values(const row_model& m, const row_model_spec& s, int curve,
                                                              const penalty_set& penalties,
                                                              const nonlinear_start_options& options) const = 0;
};

/**
 * \ingroup engine_law_table
 * \brief The operations of the laws of `List`: each calls the function of the engine on that list.
 *
 * The kind of the list says which kernels are compiled, and a model that needs others is refused with the text of the
 * list. One case differs from the list: recursion_path() is compiled only for a recursive_distrib_list and refused for
 * the other kinds.
 * \tparam List A distrib_list, smooth_distrib_list, response_distrib_list, recursive_distrib_list or
 *         latent_class_distrib_list.
 * \see law_operations_on(), \ref engine_law_table
 */
template <class List>
class law_operations_of final : public law_operations {
 public:
  void check(const row_model& m) const override { check_row_model_distrib<List>(m); }

  bool censored(const row_model& m) const override { return detail_rows::model_distrib_is_censored<List>(m); }

  bool vector_response(const row_model& m) const override { return detail_rows::model_distrib_is_vector<List>(m); }

  void assemble_rows(const row_model& m, const vector_view& x, row_quantity q, row_assembly& out) const override {
    detail_rows::assemble_row_model_x<List>(m, x, q, out);
  }

  void assemble_outer_rows(const row_model& m, int order, const vector_view& x, const outer_information_view& Hi,
                           const outer_matrix_view& V, int n_directions, std::vector<double>& out,
                           marginal_determinant_information info, int n_cumulant_vectors,
                           const vector_view& third_cumulant) const override {
    detail_outer::assemble_outer_row_model_x<List, 5>(m, order, x, Hi, V, n_directions, out, info, n_cumulant_vectors,
                                                      third_cumulant);
  }

  std::vector<double> natural_start(const row_model& m) const override {
    return detail_inner_start::natural_start<List>(m);
  }

  void check_cumulants(const row_model& m, const char* who) const override {
    detail_vector::check_cumulant_model<List>(m, who);
  }

  std::vector<double> recursion_path(const row_model& m, const std::vector<double>& x) const override {
    if constexpr (distrib_list_compiles_recursion_v<List>) {
      return laplace::engine::recursion_path<List>(m, x);
    } else {
      (void)m, (void)x;
      throw std::invalid_argument("recursion_path: the kernels of the path are compiled only for a "
                                  "recursive_distrib_list: name the distribs in a recursive_distrib_list");
    }
  }

  std::vector<nonlinear_start> nonlinear_start_values(const row_model& m, const row_model_spec& s, int curve,
                                                      const penalty_set& penalties,
                                                      const nonlinear_start_options& options) const override {
    return laplace::engine::nonlinear_start_values<List>(m, s, curve, penalties, options);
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
 * They throw `std::invalid_argument` on a model without a law (attach_law()).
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

// The law answers at run time whether it compiles a recursion. The constant guards the cold starts of a recursive model
// in the criterion's constructor, a branch that no other model enters.
template <>
inline constexpr bool distrib_list_compiles_recursion_v<law_table> = true;

template <>
inline void check_row_model_distrib<law_table>(const row_model& m) {
  detail_law::model_law(m, "row model").check(m);
}

namespace detail_rows {

template <>
inline bool model_distrib_is_censored<law_table>(const row_model& m) {
  return detail_law::model_law(m, "row model").censored(m);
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
                                                     const law_operations::vector_view& third_cumulant) {
  detail_law::model_law(m, "assemble_outer_row_model")
      .assemble_outer_rows(m, order, x, Hi, V, n_directions, out, info, n_cumulant_vectors, third_cumulant);
}

// a law compiles order 5; a caller that asks for order 4 at most is refused it, as on a list
template <>
inline void assemble_outer_row_model_x<law_table, 4>(const row_model& m, int order, const law_operations::vector_view& x,
                                                     const outer_information_view& Hi, const outer_matrix_view& V,
                                                     int n_directions, std::vector<double>& out,
                                                     marginal_determinant_information info, int n_cumulant_vectors,
                                                     const law_operations::vector_view& third_cumulant) {
  if (order == 5) throw std::invalid_argument("assemble_outer_row_model: order 5 is compiled only with MaxOrder = 5");
  assemble_outer_row_model_x<law_table, 5>(m, order, x, Hi, V, n_directions, out, info, n_cumulant_vectors,
                                           third_cumulant);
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
 * \see laplace_marginal_criterion, attach_law(), \ref engine_law_table
 */
using law_criterion = laplace_marginal_criterion<law_table>;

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
  EXT template laplace::engine::marginal_fit_report laplace::engine::fit_marginal(                                \
      laplace::engine::law_criterion&, const laplace::optimizers::optimizer_point&,                               \
      const laplace::optimizers::newton_optimizer<>&);

LAPLACE_LAW_TABLE_INSTANCES(extern)
