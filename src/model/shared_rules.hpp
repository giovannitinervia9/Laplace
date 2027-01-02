// What check() and the lowering decide alike, so that neither can accept or count what the other does not. It needs no
// header of the engine or of Kokkos, which Laplace::model does without. Private to src/model.
#pragma once

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/model_plan.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_shared {

// Whether a block of coefficients has the constant density, without a penalty or hyperparameters.
inline bool is_flat(const coefficient_block& b) { return b.law && b.law->name == "flat"; }

// The links other than the logit that the probability of one point of mass can have. The law reads the log-odds of the probability, and
// log_odds_map() is the map from these to the value of the equation, which detail_lowering::engine_map() knows by its name.
// It is inline because link_value.cpp, which the law kit holds without shared_rules.cpp, calls it.
bool is_mass_link(const map_description& link);
inline map_description log_odds_map(const map_description& link) { return {link.name + "_log_odds", {}}; }
std::string refused_mass_link(const map_description& link);  // the reason, for a link that is none of them

// The number of observations of an information criterion, asked of the table or of the rule that chooses among candidates.
inline bool is_observation_count(double m) { return m > 0.0 && m <= std::numeric_limits<double>::max(); }
inline constexpr const char* observation_count_text = "the number of observations is positive";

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

// The name of the column of an effect of a grouping, from its coordinate label.
template <class Grouping, class Coordinate>
inline std::string effect_column(const Grouping& g, std::size_t level, const Coordinate& c) {
  const std::string prefix = g.factor + "[" + g.levels[level] + "]";
  return c.label.size() > prefix.size() + 2 ? c.label.substr(prefix.size() + 2) : "1";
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

// How many functions of a smooth its penalty leaves free, `period` being that of each margin (0: none). `without_constant`: the
// curve lost its constant. With an oscillator whose waves do not sum to zero over the rows it is one more than there are.
int free_function_count(const std::vector<chosen_basis>& margins, const std::vector<double>& period, bool without_constant);

// The name of the curve that a smooth shares with others; empty: none.
const std::string& shared_curve_of(const model_term& t);

// The smooths whose free part is on the criterion, by equation and term.
std::set<std::pair<std::string, std::string>> free_parts_of(const std::vector<planned_term>& terms);

// The settings of one curve of a smooth under the names of the law `quadratic`. A smooth with one matrix has `lambda`, and
// `lambda[<level>]` is that of one level. A surface with one matrix per variable has `lambda[1]`, `lambda[2]`, also written
// `lambda[<variable>]`, and `lambda[<variable>, <level>]`. The more specific name wins. `variables` is empty with one
// matrix; `levels` are all the levels that have a curve of their own, and `level` is that of this one. Names that are none
// of these stay, for the law to refuse.
hyper_settings curve_settings(hyper_settings said, const std::vector<std::string>& variables,
                              const std::vector<std::string>& levels, const std::string& level);

// The name of the response transform with an exponent, or nullptr when the response has none.
inline const char* transform_name(response_kind kind) {
  return kind == response_kind::box_cox       ? "Box-Cox"
         : kind == response_kind::yeo_johnson ? "Yeo-Johnson"
                                              : nullptr;
}

// Whether a response is an interval or censored, which takes two columns.
inline bool has_two_columns(response_kind kind) {
  return kind == response_kind::interval || kind == response_kind::right_censored || kind == response_kind::left_censored;
}

// Refuses what the law of a transformed response cannot have.
void check_transform(const response_description& r, const distrib_description& law);

// A term where it stands, with the equation that has its coefficients: that of a named value for the terms of one.
struct placed_term {
  const model_term* term;
  std::string equation;
  bool operator==(const placed_term&) const = default;
};
// The terms of a sum, the named values replaced by their own.
std::vector<placed_term> placed_terms(const model_content& m, const term_sum& sum, const std::string& equation);

// Whether this is the law of a positive variable, given without a transformation: the effect u with this law enters the
// predictor as it is, and the engine has the coefficient log(u).
bool is_positive_law(const distrib_description& law);
// The same for the effects of a term, whose law may be that of a block; false for a term without a law.
bool has_positive_effects(const model_content& m, const model_term& t);
// The most positive effects in one equation: the node of the engine reads 8 values, and the rest of the equation is one.
inline constexpr int positive_effect_limit = 7;

// The number of these rows that are linearly independent. A row has its entries that are not zero, by column.
template <class Column>
int rank_of(std::vector<std::map<Column, double>> rows) {
  int found = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    std::erase_if(rows[i], [](const auto& one) { return std::fabs(one.second) < 1e-9; });
    if (rows[i].empty()) continue;
    ++found;
    const auto [pivot, value] = *rows[i].begin();
    for (std::size_t j = i + 1; j < rows.size(); ++j) {
      const auto at = rows[j].find(pivot);
      if (at == rows[j].end()) continue;
      const double factor = at->second / value;
      for (const auto& [column, number] : rows[i]) rows[j][column] -= factor * number;
    }
  }
  return found;
}

// An equation with the terms of the values that it reads. `argument`: it is the argument of a smooth, whose curve can
// take up a shift of it.
struct read_equation {
  std::vector<placed_term> terms;
  bool argument = false;
};
// Every basis spans the constant, and beside a number that multiplies it, that number. The data see the sum of the
// constants of each equation, so a smooth loses its own when it is a combination, over all the equations, of the constants
// of the other terms and of the smooths before it; the smooths of a value of the model come last. An argument counts only
// for a smooth that no other equation has. One curve per level of a factor always loses it.
struct constant_use {
  std::vector<placed_term> without_constant;  // the smooths that lose it, each once
  std::vector<placed_term> without_effect;    // for each equation, those by a factor that has no coefficients in it
};
constant_use find_constants(const std::vector<read_equation>& equations, const data_table& data);

// What the engine holds with a break-point of each subject (laplace/engine/break_point_subjects.hpp), and what its search
// holds for the places common to all the rows (laplace/engine/common_break_points.hpp): break-points in a term.
inline constexpr int break_point_predictor_limit = 4;
inline constexpr int common_break_point_limit = 5;

// The changes and the position of each break-point of a term, in the order in which the engine counts the effects.
struct break_point_part {
  std::string name;          // "change[1]", "jump[1]" beside a slope, "position[1]"
  const term_sum* equation;  // that of this break-point, or the one given to all of them; a constant when there is none
  bool is_position = false;
  bool for_every = false;    // the equation was given to all of them, and there is more than one
};
std::vector<break_point_part> break_point_parts(const break_point_content& c);

// No position of the term has an effect of a grouping: its break-points are at places common to all the rows.
bool is_common(const model_content& m, const break_point_content& c);
// The model has a break-point term with effects in a position, which the fit integrates out subject by subject.
bool breaks_by_subject(const model_content& m);
// Whether the search takes these places: increasing, with at least `least_values` different values of the column before,
// between and after.
bool places_are_admissible(std::vector<double> column, const std::vector<double>& places, int least_values);

// Whether the start of a recursion takes the term: it is linear in its coefficients, and none of its hyperparameters is that of a
// curve. What the refusals of another term, and of a factor whose columns contain the constant, say after its name.
bool is_term_of_start(const model_term& t);
inline constexpr const char* not_a_term_of_start =
    " is not a constant, a linear term or a random effect, the kinds that a start takes";
inline constexpr const char* full_coding_in_start =
    " contains the constant, and only the whole equation of a start can be a factor with the coding `full`";
inline constexpr const char* full_coding_remedy = "Give the start a constant and the factor the coding `treatment` or `sum`";

// Reports what a model with a break-point term cannot have in this version; nothing for a model without one.
// `least_values`: the least number of different values of the column before, between and after places common to all the rows.
void check_break_points(const model_content& m, const data_table* data, const std::vector<std::int64_t>& rows,
                        int least_values, const std::function<void(const model_error&)>& report);

}  // namespace laplace::model::detail_shared
