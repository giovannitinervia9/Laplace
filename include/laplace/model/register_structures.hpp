// The structures of a vector law beyond those of register_law.hpp, by the type in laplace/pdmat/: a unit that
// compiles one of them includes this header.
#pragma once

#include <utility>
#include <vector>

#include <laplace/model/register_law.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/compound_symmetry.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/graph.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/pdmat/toeplitz.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>

namespace laplace::model::detail_register {

template <>
struct structure_of<pdmat::ar1_pdmat> {
  static structure_description description() { return ar1_correlation(); }
};
template <>
struct structure_of<pdmat::compound_symmetry_pdmat> {
  static structure_description description() { return compound_symmetry_correlation(); }
};
template <>
struct structure_of<pdmat::toeplitz_pdmat> {
  static structure_description description() { return toeplitz_correlation(); }
};
template <>
struct structure_of<pdmat::graph_pdmat> {
  static structure_description description() { return graph_correlation({}); }
};
template <>
struct structure_of<pdmat::diagonal_pdmat> {
  static structure_description description() { return diagonal_structure(); }
};
template <>
struct structure_of<pdmat::scaled_identity_pdmat> {
  static structure_description description() { return scaled_identity_structure(); }
};
template <>
struct structure_of<pdmat::factor_analytic_pdmat> {
  static structure_description description() { return factor_structure(1); }
};
template <class C>
struct structure_of<pdmat::unit_diagonal_inverse_pdmat<C>> {
  static structure_description description() {
    return correlation_inverse_structure(structure_of<C>::description());
  }
};

template <>
struct structure_at<pdmat::graph_pdmat> {
  static pdmat::graph_pdmat make(const structure_description& s, int dimension) {
    std::vector<std::pair<int, int>> edges;
    for (const auto& [a, b] : s.edges) edges.emplace_back(a - 1, b - 1);
    return pdmat::graph_pdmat(dimension, edges);
  }
};
template <>
struct structure_at<pdmat::factor_analytic_pdmat> {
  static pdmat::factor_analytic_pdmat make(const structure_description& s, int dimension) {
    return pdmat::factor_analytic_pdmat(dimension, s.factors);
  }
};
template <class C>
struct structure_at<pdmat::unit_diagonal_inverse_pdmat<C>> {
  static pdmat::unit_diagonal_inverse_pdmat<C> make(const structure_description& s, int dimension) {
    return pdmat::unit_diagonal_inverse_pdmat<C>(structure_at<C>::make(s.correlation.at(0), dimension));
  }
};

}  // namespace laplace::model::detail_register
