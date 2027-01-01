#pragma once

// One table of operations for the same laws compiled for several kinds of list (laplace::engine): a law that serves, for
// example, a smooth of a value and a recursion through one object. Host only.

#include <laplace/engine/law_operations.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_law_table
 * \brief The operations of the same laws compiled for several kinds of list, as one object.
 *
 * Each call goes to the first member that compiles what the model needs (required_capabilities()); when none does, the
 * call throws law_capability_error with what all the members compile together. A pass costs one more virtual call than
 * through the member itself.
 * \see law_operations_on(), \ref engine_law_table
 */
class law_operations_union final : public law_operations {
 public:
  /**
   * \brief Joins `members`, which it does not own: they must outlive it, as law_operations_on() objects do.
   *
   * Throws `std::invalid_argument` without members, with a null one, or when two members do not hold the same laws in the
   * same order, since `row_model::distrib` indexes them all.
   * \param members The objects, in the order in which they are tried.
   */
  explicit law_operations_union(std::vector<const law_operations*> members) : members_(std::move(members)) {
    if (members_.empty()) throw std::invalid_argument("law_operations_union: no members");
    for (const auto* a : members_)
      if (a == nullptr) throw std::invalid_argument("law_operations_union: a null member");
    const law_operations& first = *members_.front();
    for (const auto* a : members_) {
      if (a->n_laws() != first.n_laws())
        throw std::invalid_argument("law_operations_union: the members hold " + std::to_string(first.n_laws()) + " and " +
                                    std::to_string(a->n_laws()) + " laws; every member must hold the same laws");
      for (int k = 0; k < first.n_laws(); ++k)
        if (a->law_type(k) != first.law_type(k))
          throw std::invalid_argument("law_operations_union: law " + std::to_string(k) +
                                      " is not the same in every member; list the same laws in the same order");
    }
  }

  int n_laws() const override { return members_.front()->n_laws(); }

  const std::type_info& law_type(int k) const override { return members_.front()->law_type(k); }

  law_capabilities capabilities(int k) const override {
    law_capabilities c;
    for (const auto* a : members_) c = c | a->capabilities(k);
    return c;
  }

  void check(const row_model& m) const override { member(m, "row model").check(m); }

  bool has_expected_information(const row_model& m) const override {
    return members_.front()->has_expected_information(m);
  }

  bool vector_response(const row_model& m) const override { return members_.front()->vector_response(m); }

  void assemble_rows(const row_model& m, const vector_view& x, row_quantity q, row_assembly& out) const override {
    member(m, "assemble_row_model").assemble_rows(m, x, q, out);
  }

  void assemble_outer_rows(const row_model& m, int order, const vector_view& x, const outer_information_view& Hi,
                           const outer_matrix_view& V, int n_directions, std::vector<double>& out,
                           marginal_determinant_information info, int n_cumulant_vectors,
                           const vector_view& third_cumulant,
                           const Kokkos::View<const int*, row_model_view::mem>& left_out) const override {
    member(m, "assemble_outer_row_model")
        .assemble_outer_rows(m, order, x, Hi, V, n_directions, out, info, n_cumulant_vectors, third_cumulant, left_out);
  }

  std::vector<double> natural_start(const row_model& m) const override {
    return member(m, "row_model_start_value").natural_start(m);
  }

  void check_cumulants(const row_model& m, const char* who) const override { member(m, who).check_cumulants(m, who); }

  std::vector<double> recursion_path(const row_model& m, const std::vector<double>& x) const override {
    return member(m, "recursion_path").recursion_path(m, x);
  }

  unit_law_values unit_law_values_at(const row_model& m, const vector_view& x) const override {
    return member(m, "row_model_unit_law_values").unit_law_values_at(m, x);
  }

  std::vector<double> simulated_responses_at(const row_model& m, const vector_view& x, std::uint64_t seed,
                                             std::uint64_t first) const override {
    return member(m, "row_model_simulated_responses").simulated_responses_at(m, x, seed, first);
  }

  unit_score_rows unit_scores_at(const row_model& m, const vector_view& x) const override {
    return member(m, "row_model_unit_scores").unit_scores_at(m, x);
  }

  std::vector<nonlinear_start> nonlinear_start_values(const row_model& m, const row_model_spec& s, int curve,
                                                      const penalty_set& penalties,
                                                      const nonlinear_start_options& options) const override {
    return member(m, "nonlinear_start_values").nonlinear_start_values(m, s, curve, penalties, options);
  }

 private:
  // the first member that compiles what m needs; an index outside the table goes to the first, which refuses it
  const law_operations& member(const row_model& m, const char* who) const {
    if (m.distrib < 0 || m.distrib >= n_laws()) return *members_.front();
    const law_capabilities needed = required_capabilities(m);
    for (const auto* a : members_)
      if (law_capabilities_cover(a->capabilities(m.distrib), needed)) return *a;
    throw law_capability_error(who, m.distrib, needed, capabilities(m.distrib));
  }

  std::vector<const law_operations*> members_;
};

/**
 * \ingroup engine_law_table
 * \brief The operations of the same laws compiled for every kind of list named, one object with static storage.
 *
 * The lists name the same laws in the same order, for example
 * `law_operations_on<distrib_list<D>, recursive_distrib_list<D>>()`. Each kind compiles its kernels in the translation unit
 * that names this function; law_operations_union joins objects that were compiled in several.
 * \tparam List1 First list, tried first.
 * \tparam List2 Second list.
 * \tparam Lists The others.
 * \return The object, valid for the life of the program; give it to attach_law().
 * \see law_operations_union, attach_law(), \ref engine_law_table
 */
template <class List1, class List2, class... Lists>
const law_operations& law_operations_on() {
  static const law_operations_union law({&law_operations_on<List1>(), &law_operations_on<List2>(),
                                         &law_operations_on<Lists>()...});
  return law;
}

}  // namespace laplace::engine
