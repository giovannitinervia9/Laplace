// From the table of the law of a block to the penalty terms of the engine.
#include "penalty_units.hpp"
#include "structure_types.hpp"

#include "../name_list.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace laplace::model {
namespace {

using namespace detail_block;
using detail_names::number_text;

template <int Law>
penalty_pointer elliptical_law(const structure_description& s, const shared_numbers& n) {
  switch (group_of(s)) {
    case structure_group::general: return elliptical_penalty<Law, 0>(s, n);
    case structure_group::correlation: return elliptical_penalty<Law, 1>(s, n);
    case structure_group::scaled: return elliptical_penalty<Law, 2>(s, n);
    case structure_group::scaled_inverse:
      if constexpr (Law == 1 || Law == 3 || Law == 5) return elliptical_penalty<Law, 4>(s, n);
      else throw std::logic_error("block laws: scales over an inverse are compiled for the precision laws only");
    default: return elliptical_penalty<Law, 3>(s, n);
  }
}

penalty_pointer elliptical(const block_law_entry& e, const shared_numbers& n) {
  if (e.law == "mvgaussian1") return elliptical_law<0>(e.structure, n);
  if (e.law == "mvgaussian2") return elliptical_law<1>(e.structure, n);
  if (e.law == "mvpowerexp1") return elliptical_law<2>(e.structure, n);
  if (e.law == "mvpowerexp2") return elliptical_law<3>(e.structure, n);
  if (e.law == "mvstudent_t1") return elliptical_law<4>(e.structure, n);
  if (e.law == "mvstudent_t2") return elliptical_law<5>(e.structure, n);
  return nullptr;
}

penalty_pointer penalty_of(const block_law_entry& e, const shared_numbers& n, const std::vector<block_matrix>& matrices) {
  penalty_pointer p;
  switch (e.form) {
    case block_law_form::elliptical: p = elliptical(e, n); break;
    case block_law_form::quadratic: p = quadratic_penalty(matrices); break;
    case block_law_form::nonconvex: p = nonconvex_penalty(e.law, n); break;
    case block_law_form::independent:
      for (auto* unit : {gaussian_penalty, kinked_penalty, smooth_penalty, skewed_penalty})
        if (!p) p = unit(e.law, n);
  }
  if (!p) throw std::logic_error("block laws: the law " + e.law + " has no type");
  return p;
}

void check_count(std::size_t given, std::size_t needed, const std::string& what) {
  if (given != needed)
    throw model_error(model_error_code::length_mismatch, {},
                      "make_block_penalty_terms: " + std::to_string(given) + " " + what + " for " +
                          std::to_string(needed));
}

}  // namespace

std::vector<engine::penalty_term> make_block_penalty_terms(const block_law_table& table,
                                                           const std::vector<std::vector<int>>& replicates,
                                                           const std::vector<int>& outer,
                                                           const std::vector<double>& natural,
                                                           const std::vector<block_matrix>& matrices) {
  const std::size_t size = table.coordinates.size(), count = table.hyperparameters.size();
  for (const std::vector<int>& r : replicates) check_count(r.size(), size, "coefficients in a copy of the block");
  check_count(outer.size(), count, "outer coordinates");
  check_count(natural.size(), count, "values");
  check_count(matrices.size(), static_cast<std::size_t>(table.matrices), "matrices");
  for (const block_matrix& m : matrices) {
    check_count(m.size < 0 ? 0 : static_cast<std::size_t>(m.size), size, "rows of a matrix");
    check_count(m.entries.size(), size * size, "entries of a matrix");
  }
  for (std::size_t k = 0; k < count; ++k) {
    const block_hyperparameter& h = table.hyperparameters[k];
    if (outer[k] < -1)
      throw model_error(model_error_code::invalid_number, {.parameter = h.name},
                        detail_names::quoted(h.name) + ": the outer coordinate is -1 or counted from zero");
    if (outer[k] == -1 && !(natural[k] > h.lower && natural[k] < h.upper))
      throw model_error(model_error_code::invalid_number, {.parameter = h.name},
                        detail_names::quoted(h.name) + " cannot be held at " + number_text(natural[k]));
  }

  std::vector<engine::penalty_term> terms;
  const bool one_each = table.laws.size() > 1;
  for (std::size_t l = 0; l < table.laws.size(); ++l) {
    auto numbers = std::make_shared<penalty_numbers>();
    numbers->location = table.laws[l].location;
    if (!table.weights.empty())
      numbers->weights = one_each ? std::vector<double>{table.weights[l]} : table.weights;
    numbers->size = one_each ? 1 : static_cast<int>(size);
    numbers->difference_order = table.difference_order;

    engine::penalty_term term;
    term.penalty = penalty_of(table.laws[l], numbers, matrices);
    for (const std::vector<int>& r : replicates) term.replicates.push_back(one_each ? std::vector<int>{r[l]} : r);
    for (std::size_t k = 0; k < count; ++k) {
      const block_hyperparameter& h = table.hyperparameters[k];
      if (h.law != static_cast<int>(l)) continue;
      term.theta_source.push_back(outer[k]);
      term.theta_value.push_back(outer[k] == -1 ? hyperparameter_engine_value(h, natural[k]) : 0.0);
    }
    for (const double c : table.laws[l].constants) {
      term.theta_source.push_back(-1);
      term.theta_value.push_back(c);
    }
    if (static_cast<int>(term.theta_source.size()) != term.penalty->theta_size())
      throw std::logic_error("block laws: the table and the type of " + table.laws[l].law + " count different parameters");
    terms.push_back(std::move(term));
  }
  return terms;
}

}  // namespace laplace::model
