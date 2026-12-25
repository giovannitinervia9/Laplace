// The Gaussian whose precision is a weighted sum of given matrices.
#include "penalty_units.hpp"

#include <laplace/pdmat/weighted_sum.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace laplace::model::detail_block {

namespace {

using quadratic_law_type = distrib::mvgaussian2_distrib<pdmat::weighted_sum_psdmat>;

// The penalty of the law at b - N N'b, with N an orthonormal basis of the directions that no matrix penalizes. In exact
// arithmetic it is the penalty at b. In double the product of the matrix and N is not zero but of the size of a rounding,
// and a weight without limit, as that of a smooth that is a straight line, would multiply it.
// ponytail: the directions that every matrix leaves free only; a surface flat in one direction keeps the rounding of its own
struct projected_quadratic_penalty : penalty::distrib_penalty<quadratic_law_type> {
  using base = penalty::distrib_penalty<quadratic_law_type>;
  pdmat::weighted_sum_psdmat::host_matrix free_directions;

  explicit projected_quadratic_penalty(const pdmat::weighted_sum_psdmat& m)
      : base(quadratic_law_type(m)), free_directions(m.null_space_basis()) {}

  int scratch_size() const { return base::scratch_size() + dim(); }
  double value(const state_type& st, const double* beta, double* w) const { return base::value(st, penalized_part(beta, w), w); }
  template <int J, int K>
  bool value_dbeta_dk(const state_type& st, const double* beta, const int* idx, double* out, double* w) const {
    return base::template value_dbeta_dk<J, K>(st, penalized_part(beta, w), idx, out, w);
  }

 private:
  // in the last dim() numbers of the scratch
  const double* penalized_part(const double* beta, double* w) const {
    double* const b = w + base::scratch_size();
    std::copy(beta, beta + dim(), b);
    for (std::size_t k = 0; k < free_directions.extent(1); ++k) {
      double s = 0.0;
      for (int i = 0; i < dim(); ++i) s += free_directions(i, k) * beta[i];
      for (int i = 0; i < dim(); ++i) b[i] -= s * free_directions(i, k);
    }
    return b;
  }
};

}  // namespace

penalty_pointer quadratic_penalty(const std::vector<block_matrix>& matrices) {
  using host_view = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  std::vector<host_view> views;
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
    views.push_back(view);
  }
  try {
    // the views share the ownership of the matrices
    return std::make_shared<engine::penalty_evaluator_of<projected_quadratic_penalty>>(
        projected_quadratic_penalty(pdmat::weighted_sum_psdmat(views)));
  } catch (const std::invalid_argument& error) {
    throw model_error(model_error_code::invalid_number, {},
                      std::string("a matrix of the law of a block cannot be a precision: ") + error.what());
  }
}

}  // namespace laplace::model::detail_block
