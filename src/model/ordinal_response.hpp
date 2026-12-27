// The ordinal law in a model: its parameters, what its equations must say so that the thresholds of the cumulative
// type are in order, and where they meet. Private to src/model.
#pragma once

#include <laplace/model/description.hpp>
#include <laplace/model/distrib_catalogue.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace laplace::model::detail_ordinal {

inline bool is_ordinal(const distrib_description& law) { return law.name == "ordinal"; }
inline ordinal_options options_of(const distrib_description& law) { return law.ordinal.value_or(ordinal_options{}); }

// The K - 1 parameters `mu[1]`, `mu[2]`, ... of K categories, in their order. Throws a model_error for a link that
// the law does not have, fewer than two categories, and a reference.
std::vector<described_parameter> comparison_parameters(const distrib_parameter& entry, const distrib_description& law,
                                                       const std::vector<std::string>& categories);

// What one row says of the thresholds of the cumulative type: the smallest difference between two that follow each
// other, with the sign that must be positive.
struct threshold_gap {
  std::size_t row = 0;       // counted from zero among the rows given
  std::size_t category = 0;  // the category between the two thresholds, counted from zero
  double value = 0.0;
};

// `predictors` are the linear predictors row by row, `comparisons` for each row. None: another law or type, one
// comparison, or no finite difference.
std::optional<threshold_gap> smallest_threshold_gap(const distrib_description& law,
                                                    const std::vector<double>& predictors, std::size_t comparisons);

// Refuses a start with a row where two thresholds are not in order: the likelihood is zero there. `rows`: the rows of
// the data, from zero.
void check_threshold_start(const distrib_description& law, const std::vector<std::string>& categories,
                           const std::vector<std::int64_t>& rows, const std::vector<double>& predictors);

// Refuses two comparisons of the cumulative type that follow each other when nothing sets their thresholds apart.
// `table`: the parameters of the law.
void check_threshold_equations(const model_content& m, const std::vector<described_parameter>& table);

// The remark of a plan on comparisons of the cumulative type with coefficients of their own besides the constants;
// none: there is nothing to say.
std::optional<std::string> separate_coefficients_remark(const model_content& m,
                                                        const std::vector<described_parameter>& table);

// The sentence for a fit that ended without converging where two thresholds almost meet (a difference below 1e-6);
// none: they do not.
std::optional<std::string> meeting_thresholds_text(const distrib_description& law,
                                                   const std::vector<std::string>& categories,
                                                   const std::vector<std::int64_t>& rows,
                                                   const std::vector<double>& predictors);

}  // namespace laplace::model::detail_ordinal
