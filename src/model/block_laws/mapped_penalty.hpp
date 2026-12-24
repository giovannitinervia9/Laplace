// A penalty on independent coordinates, given to the coefficients, to the coefficients times their weights or to their
// differences. Private to src/model/block_laws.
#pragma once

#include "penalty_units.hpp"

#include <laplace/penalty/independent_product_penalty.hpp>
#include <laplace/penalty/linear_map_penalty.hpp>

#include <stdexcept>

namespace laplace::model::detail_block {

// `inner` makes the penalty of a given number of coordinates.
template <class F>
penalty_pointer mapped_penalty(const shared_numbers& shared, F&& inner) {
  const penalty_numbers& n = *shared;
  const int rows = n.size - n.difference_order;
  switch (n.difference_order) {
    case 0:
      if (n.weights.empty()) return erased(inner(rows), shared);
      return erased(penalty::linear_map_penalty(inner(rows), penalty::diagonal_map(n.weights.data(), n.size)), shared);
    case 1: return erased(penalty::linear_map_penalty(inner(rows), penalty::difference_map<1>(n.size)), shared);
    case 2: return erased(penalty::linear_map_penalty(inner(rows), penalty::difference_map<2>(n.size)), shared);
    case 3: return erased(penalty::linear_map_penalty(inner(rows), penalty::difference_map<3>(n.size)), shared);
    default: throw std::logic_error("block laws: an order of differences above 3 has no type");
  }
}

// The same law D for every coordinate, with one set of parameters.
template <class D>
penalty_pointer repeated_law(const shared_numbers& n) {
  using one = distrib::univariate_as_multivariate<D>;
  using product = distrib::independent_product_distrib<one>;
  return mapped_penalty(n, [&](int rows) {
    return penalty::distrib_penalty<product>(product(distrib::independent_product_component<one>{one{}, rows, 1}),
                                             n->location_or_null());
  });
}

}  // namespace laplace::model::detail_block
