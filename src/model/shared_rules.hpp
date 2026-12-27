// What check() and the lowering decide alike, so that neither can accept or count what the other does not. It needs no
// header of the engine or of Kokkos, which Laplace::model does without. Private to src/model.
#pragma once

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace laplace::model::detail_shared {

// Whether a block of coefficients has the constant density, without a penalty or hyperparameters.
inline bool is_flat(const coefficient_block& b) { return b.law && b.law->name == "flat"; }

// The matrix of the data that a law reads as a precision over the coordinates of one copy; empty when it reads none.
inline std::string known_precision_matrix(const distrib_description& law) {
  return law.structure && law.structure->name == "known_precision" ? law.structure->matrix : std::string{};
}

// The labels of the coefficients of a block without a grouping, copy after copy.
inline std::vector<std::string> coefficient_labels(const coefficient_block& b) {
  std::vector<std::string> labels;
  for (int copy = 1; copy <= b.copies; ++copy) {
    const std::string prefix = b.copies > 1 ? "copy[" + std::to_string(copy) + "], " : "";
    for (int k = 1; k <= b.size; ++k) labels.push_back(prefix + std::to_string(k));
    for (const block_coordinate& c : b.coordinates) labels.push_back(prefix + c.name);
  }
  return labels;
}

// A basis with everything that its description leaves open.
struct chosen_basis {
  smooth_basis basis = smooth_basis::bspline;
  int dimension = 0, degree = 0;
  smooth_penalty penalty{};
};
// 10 functions (11 for Fourier, whose number is odd; 5 per direction of a `surface`), pieces of degree 3, the penalty on
// the second derivative; a statement that needs a higher degree or more functions gets them. Throws a model_error without a
// place for a basis that cannot be built.
chosen_basis choose_basis(const smooth_margin& said, bool surface);
// The same for a smooth of a value of the model, of which the engine takes fewer.
chosen_basis choose_value_basis(const smooth_of_term_options& said);

// The settings of one curve of a smooth under the names of the law `quadratic`. A smooth with one matrix has `lambda`, and
// `lambda[<level>]` is that of one level. A surface with one matrix per variable has `lambda[1]`, `lambda[2]`, also written
// `lambda[<variable>]`, and `lambda[<variable>, <level>]`. The more specific name wins. `variables` is empty with one
// matrix; `levels` are all the levels that have a curve of their own, and `level` is that of this one. Names that are none
// of these stay, for the law to refuse.
hyper_settings curve_settings(hyper_settings said, const std::vector<std::string>& variables,
                              const std::vector<std::string>& levels, const std::string& level);

// Every basis spans the constant. A smooth loses it when its equation has a constant or an earlier smooth without a
// factor; one that a number multiplies spans that number instead. One curve per level of a factor always loses it.
struct constant_use {
  bool constant = false;                          // the equation has one in the end
  std::vector<const model_term*> without_constant;  // the smooths that lose it
  std::vector<const model_term*> without_effect;    // those by a factor that has no coefficients in the equation
  std::set<std::string> spanned;                    // the numbers that multiply a free coefficient, "" for the constant
};
constant_use find_constant(const std::vector<const model_term*>& equation, const data_table& data);

// Refuses what the law of a Box-Cox response cannot have.
void check_box_cox(const response_description& r, const distrib_description& law);

// A term where it stands, with the equation that has its coefficients: that of a named value for the terms of one.
struct placed_term {
  const model_term* term;
  std::string equation;
};
// The terms of a sum, the named values replaced by their own.
std::vector<placed_term> placed_terms(const model_content& m, const term_sum& sum, const std::string& equation);

// What the engine holds with a break-point term (laplace/engine/break_point_subjects.hpp).
inline constexpr int break_point_predictor_limit = 4;

// The changes and the position of each break-point of a term, in the order in which the engine counts the effects.
struct break_point_part {
  std::string name;          // "change[1]", "jump[1]" beside a slope, "position[1]"
  const term_sum* equation;  // that of this break-point, or the one given to all of them; a constant when there is none
  bool is_position = false;
  bool for_every = false;    // the equation was given to all of them, and there is more than one
};
std::vector<break_point_part> break_point_parts(const break_point_content& c);

// Reports what a model with a break-point term cannot have in this version; nothing for a model without one.
void check_break_points(const model_content& m, const data_table& data, const std::vector<std::int64_t>& rows,
                        const std::function<void(const model_error&)>& report);

}  // namespace laplace::model::detail_shared
