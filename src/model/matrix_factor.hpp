// A factor of a penalty matrix that comes without one. Private to src/model.
#pragma once

#include <laplace/model/block_penalties.hpp>

#include <vector>

namespace laplace::model {

struct eigen_factor {
  std::vector<double> rows;  // by rows, as block_matrix::factor
  // directions kept whose penalty is at most 1e-10 of the largest entry: in a matrix given by the user they may have been meant to be free
  int nearly_free = 0;
  std::vector<std::vector<double>> free;  // a basis of what the rows leave out, each of norm one: S v = 0 up to rounding
};

// R with R'R = S, S symmetric and positive semidefinite, both of size p. S = D C D, D_i = sqrt(S_ii) and at least
// sqrt(t max|S|), t = 4 p eps; the rows of R are sqrt(w_k) v_k' D over the eigenpairs of C, so that a small block of S keeps its
// digits beside a large one. A row is dropped where w_k <= t or its squared length is at most t max|S|: rounding.
eigen_factor factor_by_eigenvectors(const block_matrix& s);

// The same R'R from at most p rows of p numbers: the triangle of a QR where there are more, else the rows as they are.
std::vector<double> at_most_square(const std::vector<double>& r, int p);

}  // namespace laplace::model
