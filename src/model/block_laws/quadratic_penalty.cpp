// The Gaussian whose precision is a weighted sum of given matrices.
#include "../matrix_factor.hpp"
#include "penalty_units.hpp"

#include <laplace/dense/dense.hpp>
#include <laplace/pdmat/weighted_sum.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_block {

namespace {

using quadratic_law_type = distrib::mvgaussian2_distrib<pdmat::weighted_sum_psdmat>;

using host_view = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;

// sum_j lambda_j |R_j b|^2 / 2 with S_j = R_j'R_j, and its gradient, in place of b'(sum_j lambda_j S_j) b / 2. The two are
// equal in exact arithmetic. In double the product of S_j and a direction that it leaves free is not zero but of the size of a
// rounding, which a weight without limit, as that of a smooth that is a straight line, multiplies; the square of R_j b is
// exact to the square of a rounding. The normalizing constant and the orders 2 and more in b are those of the law.
struct factored_quadratic_penalty : penalty::distrib_penalty<quadratic_law_type> {
  using base = penalty::distrib_penalty<quadratic_law_type>;
  std::vector<std::vector<double>> factors;  // by rows of dim() numbers, at most dim() rows

  factored_quadratic_penalty(const pdmat::weighted_sum_psdmat& m, std::vector<std::vector<double>> r)
      : base(quadratic_law_type(m)), factors(std::move(r)) {}

  int scratch_size() const { return base::scratch_size() + dim(); }
  double value(const state_type& st, const double* beta, double* w) const {
    double v = base::value(st, zeros(w), w);
    for (std::size_t j = 0; j < factors.size(); ++j) v += 0.5 * std::exp(st.theta[j]) * squared_length(factors[j], beta, nullptr);
    return v;
  }
  template <int J, int K>
  bool value_dbeta_dk(const state_type& st, const double* beta, const int* idx, double* out, double* w) const {
    if constexpr (J >= 2) {
      return base::template value_dbeta_dk<J, K>(st, beta, idx, out, w);
    } else {
      if (!base::template value_dbeta_dk<J, K>(st, zeros(w), idx, out, w)) return false;
      for (std::size_t j = 0; j < factors.size(); ++j) {
        // the derivatives in the logarithms of the weights: lambda_j for j alone, 0 for a mixed one
        if (!std::all_of(idx, idx + K, [&](int k) { return k == static_cast<int>(j); })) continue;
        const double lambda = std::exp(st.theta[j]);
        if constexpr (J == 0) {
          out[0] += 0.5 * lambda * squared_length(factors[j], beta, nullptr);
        } else {
          double* const gradient = zeros(w);
          squared_length(factors[j], beta, gradient);
          for (int i = 0; i < dim(); ++i) out[i] += lambda * gradient[i];
        }
      }
      return true;
    }
  }

 private:
  // the last dim() numbers of the scratch
  double* zeros(double* w) const {
    double* const z = w + base::scratch_size();
    std::fill(z, z + dim(), 0.0);
    return z;
  }
  // |R b|^2; adds R'R b to gradient where there is one
  double squared_length(const std::vector<double>& r, const double* b, double* gradient) const {
    const std::size_t p = static_cast<std::size_t>(dim());
    double sum = 0.0;
    for (const double *row = r.data(), *end = row + r.size(); row != end; row += p) {
      double s = 0.0;
      for (std::size_t i = 0; i < p; ++i) s += row[i] * b[i];
      sum += s * s;
      if (gradient != nullptr)
        for (std::size_t i = 0; i < p; ++i) gradient[i] += s * row[i];
    }
    return sum;
  }
};

// the factor given with the matrix or that of its eigenvectors; the gradient reads it and the Hessian the matrix, so they must agree
std::vector<double> factor_of(const block_matrix& m, double top) {
  const std::size_t p = static_cast<std::size_t>(m.size);
  if (m.factor.size() % p != 0)
    throw model_error(model_error_code::invalid_number, {}, "the factor of a matrix of the law of a block has rows of another length");
  const std::vector<double> r = m.factor.empty() ? factor_by_eigenvectors(m).rows : at_most_square(m.factor, m.size);
  for (std::size_t i = 0; i < p; ++i)
    for (std::size_t j = i; j < p; ++j) {
      double s = 0.0;
      for (std::size_t k = 0; k < r.size(); k += p) s += r[k + i] * r[k + j];
      if (!(std::fabs(s - m.entries[j * p + i]) <= 1e-10 * top))
        throw model_error(model_error_code::invalid_number, {},
                          m.factor.empty() ? "a matrix of the law of a block cannot be a precision: it is not positive semidefinite"
                                           : "the factor of a matrix of the law of a block is not a factor of it");
    }
  return r;
}

}  // namespace

penalty_pointer quadratic_penalty(const std::vector<block_matrix>& matrices) {
  std::vector<host_view> views;
  std::vector<double> tops;
  for (const block_matrix& m : matrices) {
    double top = 0.0;
    for (const double v : m.entries) top = std::fmax(top, std::fabs(v));
    host_view view("block matrix", static_cast<std::size_t>(m.size), static_cast<std::size_t>(m.size));
    for (int i = 0; i < m.size; ++i)
      for (int j = 0; j < m.size; ++j) {
        const double v = m.entries[static_cast<std::size_t>(i * m.size + j)];
        const double mirrored = m.entries[static_cast<std::size_t>(j * m.size + i)];
        // a product of matrices is symmetric up to rounding; the structure reads one triangle
        if (!(std::fabs(v - mirrored) <= 1e-10 * top))
          throw model_error(model_error_code::invalid_number, {},
                            "a matrix of the law of a block is not symmetric: rows " + std::to_string(i + 1) + " and " +
                                std::to_string(j + 1));
        view(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) = v;
      }
    views.push_back(view), tops.push_back(top);
  }
  try {
    // the views share the ownership of the matrices
    const pdmat::weighted_sum_psdmat sum(views);  // first: it refuses a matrix that is not a precision
    std::vector<std::vector<double>> factors;
    for (std::size_t j = 0; j < matrices.size(); ++j) factors.push_back(factor_of(matrices[j], tops[j]));
    return std::make_shared<engine::penalty_evaluator_of<factored_quadratic_penalty>>(
        factored_quadratic_penalty(sum, std::move(factors)));
  } catch (const std::invalid_argument& error) {
    throw model_error(model_error_code::invalid_number, {},
                      std::string("a matrix of the law of a block cannot be a precision: ") + error.what());
  }
}

}  // namespace laplace::model::detail_block
