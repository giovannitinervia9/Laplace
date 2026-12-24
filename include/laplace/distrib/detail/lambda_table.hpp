// The log-Cholesky vector lambda(eta) of a structured matrix and its derivatives, kept in a unit
// kernel's workspace from one unit to the next while the parameters eta do not change.
#pragma once

#include <laplace/core/config.hpp>

namespace laplace::distrib {

namespace detail_mv_unit {

// The key of a table is the first slice of the workspace: the order of the table plus 1 (0: no
// table), then the q numbers eta it was filled at.
LAPLACE_HD int lambda_key_size(int q) { return q + 1; }

// Fills `table` with map.fill(eta, order, table, w), unless `reuse` is true and the key says that the
// table already holds that order at the same eta. A NaN in eta never matches.
template <class Map>
LAPLACE_HD void fill_lambda_table(const Map& map, const double* eta, int order, double* key, double* table, double* w,
                                  bool reuse) {
  const int q = map.cols();
  bool same = reuse && key[0] == static_cast<double>(order + 1);
  for (int j = 0; same && j < q; ++j) same = key[1 + j] == eta[j];
  if (same) return;
  map.fill(eta, order, table, w);
  key[0] = static_cast<double>(order + 1);
  for (int j = 0; j < q; ++j) key[1 + j] = eta[j];
}

// Kernels whose prepare() takes a last argument `reuse` and whose workspace starts with such a key.
template <class K>
concept keeps_lambda_table = requires { K::keeps_table; };

}  // namespace detail_mv_unit

}  // namespace laplace::distrib
