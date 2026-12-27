// The scalar parameters of the matrix of a vector law, from the description of its structure: their names, domains and
// links. Private to src/model. The order is that of the parameters of the structures in laplace/pdmat/.
#pragma once

#include <laplace/model/distrib_catalogue.hpp>

#include "name_list.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_structure {

using detail_names::listed_names;
using detail_names::quoted;

constexpr double infinity = std::numeric_limits<double>::infinity();

inline std::string copy_name(const std::string& bare, const std::string& label) { return bare + "[" + label + "]"; }

inline described_parameter structure_parameter(std::string name, std::string bare, double lower, map_description link,
                                               std::string meaning) {
  described_parameter p{{std::move(name), lower, infinity, false, std::move(link), std::move(meaning)}};
  p.bare_name = std::move(bare);
  p.of_matrix = true;
  return p;
}

inline void add_common_scale(std::vector<described_parameter>& table) {
  table.push_back(structure_parameter("sd", "", 0.0, log_map(),
                                      "scale common to the coordinates, the standard deviation if the law is Gaussian"));
}

// one standard deviation per coordinate
inline void add_scales(std::vector<described_parameter>& table, const std::string& bare, const std::string& meaning,
                       const std::vector<std::string>& coordinates) {
  for (const std::string& c : coordinates)
    table.push_back(structure_parameter(copy_name(bare, c), bare, 0.0, log_map(), c + ": " + meaning));
}

// free coordinates, numbered from one: they run over the whole line and are not entries of the matrix
inline void add_free(std::vector<described_parameter>& table, const std::string& bare,
                     const std::vector<std::string>& meanings) {
  for (std::size_t k = 0; k < meanings.size(); ++k)
    table.push_back(structure_parameter(copy_name(bare, std::to_string(k + 1)), bare, -infinity, identity_map(),
                                        "free coordinate" + meanings[k]));
}

inline void add_single_correlation(std::vector<described_parameter>& table, double lower, map_description link,
                                   std::string meaning) {
  table.push_back(structure_parameter("correlation", "", lower, std::move(link), std::move(meaning)));
  table.back().upper = 1.0;
}

// the pairs of a graph by rows of the lower triangle, counted from zero, the larger index first
inline std::set<std::pair<std::size_t, std::size_t>> graph_pairs(const structure_description& s, std::size_t size) {
  std::set<std::pair<std::size_t, std::size_t>> pairs;
  for (const auto& [a, b] : s.edges) {
    const std::string pair = "(" + std::to_string(a) + ", " + std::to_string(b) + ")";
    const auto [low, high] = std::minmax(a, b);
    if (low < 1 || low == high || static_cast<std::size_t>(high) > size)
      throw model_error(model_error_code::invalid_number, {},
                        "graph_correlation: " + pair + " is not a pair of two of the " + std::to_string(size) +
                            " coordinates");
    if (!pairs.emplace(static_cast<std::size_t>(high - 1), static_cast<std::size_t>(low - 1)).second)
      throw model_error(model_error_code::contradictory_statement, {},
                        "graph_correlation: the pair " + pair + " is given twice");
  }
  return pairs;
}

inline void add_correlation(std::vector<described_parameter>& table, const structure_description& s,
                            const std::vector<std::string>& coordinates) {
  const std::vector<std::string> correlations = {"ar1_correlation", "compound_symmetry_correlation",
                                                 "graph_correlation", "toeplitz_correlation",
                                                 "unstructured_correlation"};
  if (std::ranges::find(correlations, s.name) == correlations.end())
    throw model_error(model_error_code::not_applicable, {},
                      quoted(s.name) + " is not a correlation; the correlations are " +
                          listed_names(correlations, s.name));
  const std::size_t size = coordinates.size();
  const auto pairs = s.name == "graph_correlation" ? graph_pairs(s, size) : decltype(graph_pairs(s, size)){};
  if (size < 2) return;
  // of two coordinates it is one number, on the scale of the matrix in laplace/pdmat/; that of a graph is not its atanh
  if (size == 2 && s.name != "graph_correlation")
    return add_single_correlation(table, -1.0,
                                  s.name == "compound_symmetry_correlation" ? bounded_map(-1.0, 1.0) : atanh_map(),
                                  "correlation of " + coordinates[0] + " and " + coordinates[1]);
  if (s.name == "ar1_correlation")
    return add_single_correlation(table, -1.0, atanh_map(), "correlation of two consecutive coordinates");
  if (s.name == "compound_symmetry_correlation") {
    const double lower = -1.0 / static_cast<double>(size - 1);
    return add_single_correlation(table, lower, bounded_map(lower, 1.0), "correlation of any two coordinates");
  }
  std::vector<std::string> meanings;
  if (s.name == "toeplitz_correlation")
    for (std::size_t k = 1; k < size; ++k)
      meanings.push_back(": the atanh of the partial autocorrelation at distance " + std::to_string(k));
  else
    for (std::size_t i = 1; i < size; ++i)
      for (std::size_t j = 0; j < i; ++j)
        if (s.name == "unstructured_correlation" || pairs.contains({i, j}))
          meanings.push_back(" for " + coordinates[i] + " and " + coordinates[j] + ", not their correlation");
  add_free(table, "correlation", meanings);
}

inline void add_structure(std::vector<described_parameter>& table, const structure_description& s,
                          const std::vector<std::string>& coordinates) {
  const std::size_t size = coordinates.size();
  const std::string scale = "scale, the standard deviation if the law is Gaussian";
  if (s.name == "scaled") {
    if (s.correlation.size() != 1)
      throw model_error(model_error_code::missing_statement, {}, "scaled_structure: one correlation is needed");
    add_scales(table, "sd", scale, coordinates);
    add_correlation(table, s.correlation.front(), coordinates);
  } else if (s.name == "common_scale") {
    if (s.correlation.size() != 1)
      throw model_error(model_error_code::missing_statement, {}, "common_scale_structure: one correlation is needed");
    add_common_scale(table);
    add_correlation(table, s.correlation.front(), coordinates);
  } else if (s.name == "scaled_identity") {
    add_common_scale(table);
  } else if (s.name == "diagonal") {
    add_scales(table, "sd", scale, coordinates);
  } else if (s.name == "unstructured") {
    std::vector<std::string> meanings;
    for (std::size_t i = 0; i < size; ++i)
      for (std::size_t j = 0; j <= i; ++j)
        meanings.push_back(" of the factor of the matrix, for " + coordinates[i] +
                           (i == j ? "" : " and " + coordinates[j]));
    add_free(table, "covariance", meanings);
  } else if (s.name == "factor") {
    if (s.factors < 1 || static_cast<std::size_t>(s.factors) > size)
      throw model_error(model_error_code::invalid_number, {},
                        "factor_structure: " + std::to_string(s.factors) + " factors for " + std::to_string(size) +
                            " coordinates");
    // the loadings above the diagonal are zero and those on it positive, which makes the factors unique
    for (std::size_t i = 0; i < size; ++i)
      for (std::size_t j = 0; j <= i && j < static_cast<std::size_t>(s.factors); ++j) {
        const std::string factor = std::to_string(j + 1);
        table.push_back(structure_parameter(copy_name("loading", coordinates[i] + "," + factor), "loading",
                                            i == j ? 0.0 : -infinity, i == j ? log_map() : identity_map(),
                                            "loading of " + coordinates[i] + " on factor " + factor));
      }
    add_scales(table, "unique_sd", "scale of what the factors leave", coordinates);
  } else if (s.name == "random_walk" || s.name == "known_precision") {
    throw model_error(model_error_code::not_applicable, {},
                      quoted(s.name) + " is a structure of the levels of a grouping, not of the coordinates of a vector");
  } else if (s.name.ends_with("_correlation")) {  // a matrix with ones on its diagonal
    add_correlation(table, s, coordinates);
  } else {
    throw model_error(
        model_error_code::unknown_name, {},
        "there is no structure " + quoted(s.name) + "; the structures are " +
            listed_names({"common_scale", "diagonal", "factor", "scaled", "scaled_identity", "unstructured"}, s.name) +
            " and the correlations");
  }
}

// In a law whose matrix is a precision the same numbers are other quantities, and have other names; but the scales over a
// matrix whose inverse has unit diagonal are the standard deviations of the coordinates, and keep theirs.
inline void name_as_precision(std::vector<described_parameter>& table, bool inverse_scales = false) {
  static const std::map<std::string, std::pair<std::string, std::string>> names = {
      {"sd", {"root_precision", "square root of the diagonal of the precision matrix"}},
      {"correlation", {"precision_correlation", ""}},
      {"covariance", {"precision", ""}},
      {"loading", {"precision_loading", ""}},
      {"unique_sd", {"unique_root_precision", "square root of the precision that the factors leave"}}};
  for (described_parameter& p : table) {
    const std::string old = p.name.substr(0, p.name.find('['));
    if (inverse_scales && old == "sd") continue;
    const auto& [name, meaning] = names.at(old);
    const std::string label = p.name.substr(old.size());
    p.name = name + label;
    if (!p.bare_name.empty()) p.bare_name = name;
    if (old == "correlation")
      p.meaning +=
          ", in the precision scaled to ones on its diagonal, whose entries are minus the partial correlations";
    else if (meaning.empty())
      p.meaning += "; the matrix is the precision";
    else
      p.meaning = (label.empty() ? "" : label.substr(1, label.size() - 2) + ": ") + meaning;
  }
}

}  // namespace laplace::model::detail_structure
