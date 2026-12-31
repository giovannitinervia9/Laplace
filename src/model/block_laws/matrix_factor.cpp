// The factor of a penalty matrix from its eigenvectors.
#include "../matrix_factor.hpp"

#include <laplace/dense/dense.hpp>
#include <laplace/model/model_error.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace laplace::model {

eigen_factor factor_by_eigenvectors(const block_matrix& s) {
  using host_matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  const int p = s.size;
  const auto entry = [&](int i, int j) { return s.entries[static_cast<std::size_t>(i * p + j)]; };
  double top = 0.0;
  for (const double v : s.entries) top = std::fmax(top, std::fabs(v));
  const double rounding = 4.0 * p * std::numeric_limits<double>::epsilon();
  std::vector<double> d(static_cast<std::size_t>(p));
  for (int i = 0; i < p; ++i) d[static_cast<std::size_t>(i)] = std::sqrt(std::fmax(entry(i, i), rounding * top));

  host_matrix c("scaled block matrix", p, p), vectors("eigenvectors", p, p);
  Kokkos::View<double*, Kokkos::HostSpace> values("eigenvalues", p);
  for (int j = 0; j < p; ++j)
    for (int i = 0; i < p; ++i)
      c(i, j) = entry(std::max(i, j), std::min(i, j)) / d[static_cast<std::size_t>(i)] / d[static_cast<std::size_t>(j)];  // the triangle of the law
  if (!(top > 0.0) || !dense::symmetric_eigen_decomposition(c, values, vectors).success)
    throw model_error(model_error_code::invalid_number, {}, "a matrix of the law of a block is zero or not finite");

  eigen_factor r;
  std::vector<double> row(static_cast<std::size_t>(p));
  for (int k = 0; k < p; ++k) {
    const auto leave_out = [&] {  // S = D C D, so that S (D^-1 v) = 0 when C v = 0
      double norm = 0.0;
      for (int i = 0; i < p; ++i) row[static_cast<std::size_t>(i)] = vectors(i, k) / d[static_cast<std::size_t>(i)], norm = std::hypot(norm, row[static_cast<std::size_t>(i)]);
      for (double& v : row) v /= norm;
      r.free.push_back(row);
    };
    if (!(values(k) > rounding)) {
      leave_out();
      continue;
    }
    double length = 0.0;  // squared
    for (int i = 0; i < p; ++i) {
      const double v = std::sqrt(values(k)) * vectors(i, k) * d[static_cast<std::size_t>(i)];
      row[static_cast<std::size_t>(i)] = v, length += v * v;
    }
    if (length <= rounding * top) {
      leave_out();
      continue;
    }
    r.nearly_free += length <= 1e-10 * top;
    r.rows.insert(r.rows.end(), row.begin(), row.end());
  }
  return r;
}

std::vector<double> at_most_square(const std::vector<double>& r, int p) {
  const int m = static_cast<int>(r.size()) / p;
  if (m <= p) return r;
  using host_matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  host_matrix a("factor", m, p), q("q", m, p), t("triangle", p, p);
  Kokkos::View<int*, Kokkos::HostSpace> order("order", p);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < p; ++j) a(i, j) = r[static_cast<std::size_t>(i * p + j)];
  const auto status = dense::pivoted_qr_decomposition(a, q, t, order);
  if (!status.success) throw model_error(model_error_code::invalid_number, {}, "the factor of a matrix of the law of a block is not finite");
  std::vector<double> out(static_cast<std::size_t>(status.rank * p), 0.0);
  for (int i = 0; i < status.rank; ++i)
    for (int j = i; j < p; ++j) out[static_cast<std::size_t>(i * p + order(j))] = t(i, j);
  return out;
}

}  // namespace laplace::model
