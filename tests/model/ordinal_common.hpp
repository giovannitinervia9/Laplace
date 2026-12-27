// Shared by the tests of the ordinal law: tables of counts by category and the ordinal model with row weights.
#pragma once

#include "fit_common.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace ordinal_test {

using namespace fit_test;

// One row for each value of x and each category with a positive count.
inline lm::data_table counts_table(const numbers& x, const std::vector<numbers>& counts, const labels& names) {
  numbers xs, ns;
  std::vector<int> cats;
  for (std::size_t i = 0; i < x.size(); ++i) {
    for (std::size_t k = 0; k < counts[i].size(); ++k) {
      if (counts[i][k] > 0.0) {
        xs.push_back(x[i]);
        ns.push_back(counts[i][k]);
        cats.push_back(static_cast<int>(k));
      }
    }
  }
  lm::data_table t;
  t.add_column("x", std::move(xs));
  t.add_column("n", std::move(ns));
  t.add_factor("pain", std::move(cats), names);
  return t;
}

inline lm::data_table oracle_table() {
  const numbers x{-1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4};
  const std::vector<numbers> counts{
      {12, 9, 5, 2},  {10, 10, 6, 3}, {9, 9, 8, 5},   {7, 10, 9, 6},
      {5, 8, 11, 9},  {4, 8, 10, 12}, {3, 5, 11, 14}, {1, 4, 9, 17}};
  return counts_table(x, counts, {"none", "mild", "moderate", "severe"});
}

inline lm::model_description ordinal_model(lm::ordinal_options o = {}) {
  lm::model_description m;
  m.response("pain", lm::ordinal_distrib(std::move(o)));
  m.weights("n");
  return m;
}

}  // namespace ordinal_test
