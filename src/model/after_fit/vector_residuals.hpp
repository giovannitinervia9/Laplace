// The quantile residuals of a response of several components. Private to src/model.
#pragma once

#include "../fit_setup.hpp"

#include <cstdint>
#include <vector>

namespace laplace::model::detail_fit {

// The standard Gaussian quantile of (1 - v) a + v b, from the logarithms of a and b and of their complements: the smaller of
// the two tails keeps its digits.
double gaussian_quantile_between(double a, double b, double a_above, double b_above, double v);

// Whether the law has them: a Gaussian, Student t or power exponential vector, or a copula.
bool has_vector_residuals(const lowered_model& model);

// `residual(<column>)` for each component, `joint`, and `no_joint_because`, one row for each row of the data. `read` as
// parameters_of_fit(). The uniform numbers of the discrete components are those of the stream of the row, one a component.
std::vector<result_column> vector_quantile_residuals(const fitted_model_data& f, const std::vector<numbers>& read,
                                                     std::uint64_t seed);

}  // namespace laplace::model::detail_fit
