// Shared by the engine tests of a censored Gaussian copula: test_copula_censored.cpp (the inner fit) and
// test_copula_censored_criterion.cpp (the marginal criterion). The kernels are extern (censored_vector_instances.hpp).
#pragma once

#include "censored_vector_instances.hpp"
#include "vector_fit_common.hpp"

#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace copula_censored_test {

using namespace vector_fit_test;
using corr = lp::unstructured_corr_pdmat;
using cop_t = vector_test_inst::mixed_copula;
using law_t = vector_test_inst::censored_copula;
using cens_mvg_t = vector_test_inst::censored_mvg1;

inline const double inf = std::numeric_limits<double>::infinity();

// the upper ends of the units: one data column per component
inline void attach_upper(le::row_model_spec& s, const std::vector<double>& upper, int d) {
  const int n = static_cast<int>(upper.size()) / d;
  for (int j = 0; j < d; ++j) {
    std::vector<double> col(n);
    for (int i = 0; i < n; ++i) col[i] = upper[static_cast<std::size_t>(i) * d + j];
    s.data_column.push_back(std::move(col));
    s.distrib_data.push_back(j);
  }
}

}  // namespace copula_censored_test
