// From the description of a matrix structure to its type in laplace/pdmat/: each function calls `f` with the structure.
// Private to src/model/block_laws. The names are those that describe_block_law() leaves in its table.
#pragma once

#include <laplace/model/block_laws.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/compound_symmetry.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/graph.hpp>
#include <laplace/pdmat/matrix_log_corr.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/pdmat/toeplitz.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_block {

// The groups in which the structures are compiled.
enum class structure_group : int { general = 0, correlation = 1, scaled = 2, inverse = 3, scaled_inverse = 4 };

inline structure_group group_of(const structure_description& s) {
  if (scales_an_inverse(s)) return structure_group::scaled_inverse;
  if (s.name == "scaled" || s.name == "common_scale") return structure_group::scaled;
  if (s.name == "correlation_inverse") return structure_group::inverse;
  return s.name.ends_with("_correlation") ? structure_group::correlation : structure_group::general;
}

template <class F>
auto with_general_structure(const structure_description& s, int d, F&& f) {
  if (s.name == "diagonal") return f(pdmat::diagonal_pdmat(d));
  if (s.name == "scaled_identity") return f(pdmat::scaled_identity_pdmat(d));
  if (s.name == "unstructured") return f(pdmat::unstructured_pdmat<bijector::log_cholesky_bijector>(d));
  if (s.name == "matrix_log") return f(pdmat::unstructured_pdmat<bijector::matrix_log_bijector>(d));
  if (s.name == "factor") return f(pdmat::factor_analytic_pdmat(d, s.factors));
  throw std::logic_error("block laws: the structure " + s.name + " has no type");
}

template <class F>
auto with_correlation(const structure_description& s, int d, F&& f) {
  if (s.name == "ar1_correlation") return f(pdmat::ar1_pdmat(d));
  if (s.name == "compound_symmetry_correlation") return f(pdmat::compound_symmetry_pdmat(d));
  if (s.name == "toeplitz_correlation") return f(pdmat::toeplitz_pdmat(d));
  if (s.name == "unstructured_correlation") return f(pdmat::unstructured_corr_pdmat(d));
  if (s.name == "matrix_log_correlation") return f(pdmat::matrix_log_corr_pdmat(d));
  if (s.name == "graph_correlation") {
    std::vector<std::pair<int, int>> edges;
    for (const auto& [a, b] : s.edges) edges.emplace_back(a - 1, b - 1);
    return f(pdmat::graph_pdmat(d, edges));
  }
  throw std::logic_error("block laws: the correlation " + s.name + " has no type");
}

template <structure_group G, class F>
auto with_structure_of(const structure_description& s, int d, F&& f) {
  if constexpr (G == structure_group::general) {
    return with_general_structure(s, d, f);
  } else if constexpr (G == structure_group::correlation) {
    return with_correlation(s, d, f);
  } else if constexpr (G == structure_group::scaled) {
    return with_correlation(s.correlation.at(0), d, [&]<class R>(const R& r) {
      return f(pdmat::unit_diagonal_scaled_pdmat<R>(r, s.name == "common_scale"));
    });
  } else if constexpr (G == structure_group::scaled_inverse) {
    return with_correlation(s.correlation.at(0).correlation.at(0), d, [&]<class R>(const R& r) {
      using inverse = pdmat::unit_diagonal_inverse_pdmat<R>;
      return f(pdmat::unit_diagonal_scaled_pdmat<inverse>(inverse(r), s.name == "common_scale"));
    });
  } else {
    return with_correlation(s.correlation.at(0), d,
                            [&]<class R>(const R& r) { return f(pdmat::unit_diagonal_inverse_pdmat<R>(r)); });
  }
}

template <class F>
auto with_structure(const structure_description& s, int d, F&& f) {
  switch (group_of(s)) {
    case structure_group::general: return with_structure_of<structure_group::general>(s, d, f);
    case structure_group::correlation: return with_structure_of<structure_group::correlation>(s, d, f);
    case structure_group::scaled: return with_structure_of<structure_group::scaled>(s, d, f);
    case structure_group::scaled_inverse: return with_structure_of<structure_group::scaled_inverse>(s, d, f);
    default: return with_structure_of<structure_group::inverse>(s, d, f);
  }
}

}  // namespace laplace::model::detail_block
