// The log-Cholesky vector lambda(eta) of a structured matrix and its derivatives, kept in a unit
// kernel's workspace from one unit to the next while the parameters eta do not change.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/pdmat/log_cholesky_rows.hpp>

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

// lambda(eta) as blocks of the chain rule: one block and one table for the whole vector, or, for a
// free correlation from pdmat::log_cholesky_rows_from<S> components on, one block and one table for
// each row of the Cholesky factor. In both cases the table starts with lambda.
template <class S>
struct lambda_blocks {
  pdmat::log_cholesky_map<S> map;

  static constexpr bool may_split = pdmat::log_cholesky_rows_from<S> < INT_MAX;

  // Blocks of a matrix of dimension at most max_dim.
  static constexpr int capacity(int max_dim) { return may_split ? max_dim : 1; }

  LAPLACE_HD explicit lambda_blocks(const S& s) : map(s) {}

  LAPLACE_HD int dim() const { return map.structure.dim; }
  LAPLACE_HD int cols() const { return map.cols(); }
  LAPLACE_HD bool by_rows() const { return may_split && dim() >= pdmat::log_cholesky_rows_from<S>; }

  LAPLACE_HD int table_size(int order) const {
    if (!by_rows()) return map.table_size(order);
    int s = map.rows();
    for (int a = 0; a < dim(); ++a) s += pdmat::detail_log_cholesky_rows::table_size(a, order);
    return s;
  }

  LAPLACE_HD int scratch_size(int order) const { return by_rows() ? 10 * dim() : map.scratch_size(order); }

  LAPLACE_HD void fill(const double* eta, int order, double* table, double* w) const {
    if constexpr (may_split) {
      if (by_rows()) {
        pdmat::detail_log_cholesky_rows::fill(dim(), eta, order, table, w);
        return;
      }
    }
    map.fill(eta, order, table, w);
  }

  // Appends the blocks to those of the unit.
  template <class Chain>
  LAPLACE_HD void add(typename Chain::unit_type& u, int order) const {
    if (!by_rows()) {
      Chain::add_block(u, map.rows(), map.cols(), order);
      return;
    }
    for (int a = 0; a < dim(); ++a) Chain::add_block(u, a + 1, a, order);
  }

  // Points the blocks from `first` on at their tables.
  template <class Unit>
  LAPLACE_HD void attach(Unit& u, int first, double* table, int order) const {
    double* g = table + map.rows();
    u.G[first] = g;
    if (!by_rows()) return;
    for (int a = 1; a < dim(); ++a) {
      g += pdmat::detail_log_cholesky_rows::table_size(a - 1, order);
      u.G[first + a] = g;
    }
  }
};

// Kernels whose prepare() takes a last argument `reuse` and whose workspace starts with such a key.
template <class K>
concept keeps_lambda_table = requires { K::keeps_table; };

}  // namespace detail_mv_unit

}  // namespace laplace::distrib
