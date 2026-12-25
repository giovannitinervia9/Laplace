// Shared by the tests of lower_new_rows(): a table of which any rows can be taken, with the levels of its factors in the
// order and with the codes of the fit or in others, and the comparison of two designs row by row.
#pragma once

#include "lower_common.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace new_rows_test {

using namespace lower_test;
using validate_test::with_law;
using row_list = std::vector<int>;

inline const row_list& every_row() {
  static const row_list all{0, 1, 2, 3, 4, 5, 6, 7};
  return all;
}

// The factor's column for these rows. With other codes the labels are reversed after one that no row has.
inline void add_levels(lm::data_table& t, const std::string& name, const labels& levels, const codes& code, const row_list& rows,
                       bool other_codes) {
  codes c;
  labels l = levels;
  const int last = static_cast<int>(levels.size());
  for (const int i : rows) c.push_back(other_codes ? last - code[static_cast<std::size_t>(i)] : code[static_cast<std::size_t>(i)]);
  if (other_codes) {
    std::ranges::reverse(l);
    l.insert(l.begin(), "unused");
  }
  t.add_factor(name, std::move(c), std::move(l));  // the table views what is not moved into it
}

// The explanatory variables of eight rows; no row has the level `d` of g, nor `s` of player.
inline lm::data_table explanatory(const row_list& rows = every_row(), bool other_codes = false) {
  lm::data_table t;
  const auto add = [&](const std::string& name, const numbers& all) {
    numbers v;
    for (const int i : rows) v.push_back(all[static_cast<std::size_t>(i)]);
    t.add_column(name, std::move(v));
  };
  add("x", {1, 2.5, 3, 4.25, 5, 6, 7, 9});
  add("z", {0.5, -1.0, 2.0, 0.25, 1.0, -0.5, 3.0, 0.75});
  add("size", {9, 4, 5, 6, 7, 8, 9, 10});
  add_levels(t, "g", {"a", "b", "c", "d"}, {0, 0, 1, 1, 2, 2, 1, 0}, rows, other_codes);
  add_levels(t, "h", {"u", "v"}, {0, 1, 0, 1, 1, 0, 0, 1}, rows, other_codes);
  add_levels(t, "first", {"r", "p"}, {0, 1, 1, 0, 0, 1, 0, 1}, rows, other_codes);
  add_levels(t, "second", {"q", "p"}, {0, 0, 0, 1, 1, 0, 0, 0}, rows, other_codes);
  const numbers all{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, 2, 3, 0.5, 0.25, 1};
  numbers X, values;
  std::vector<int> offsets{0}, indices;
  for (const int i : rows) {
    for (int j = 0; j < 2; ++j) X.push_back(all[static_cast<std::size_t>(2 * i + j)]);
    // of three columns, row i has the entries of i + 1 written in base two
    for (int j = 0; j < 3; ++j)
      if (((i + 1) >> j) & 1) indices.push_back(j), values.push_back(0.5 + i + j);
    offsets.push_back(static_cast<int>(indices.size()));
  }
  const auto n = static_cast<std::int64_t>(rows.size());
  t.add_matrix("X", std::move(X), n, 2, lm::matrix_order::row_major);
  t.add_sparse_matrix("S", {lm::sparse_format::compressed_rows, n, 3, std::move(offsets), std::move(indices), std::move(values)});
  return t;
}

inline lm::data_table fit_table() {
  lm::data_table t = explanatory();
  t.add_column("y", numbers{1.5, 2.0, 0.5, 3.0, 2.5, 1.0, 4.0, 0.75});
  t.add_column("count", numbers{8, 3, 1, 2, 5, 4, 0, 6});
  t.add_column("event", numbers{1, 0, 1, 0, 1, 1, 1, 0});
  t.add_column("weight", numbers{1, 2, 1, 2, 1, 2, 1, 2});
  t.add_factor("player", codes{0, 1, 2, 0, 1, 2, 0, 1}, labels{"p", "q", "r", "s"});
  return t;
}

inline std::vector<std::int64_t> all_of(const lm::data_table& t) {
  std::vector<std::int64_t> rows(static_cast<std::size_t>(t.rows()));
  std::iota(rows.begin(), rows.end(), std::int64_t{0});
  return rows;
}

// By predictor, then by coordinate: what row i of the design multiplies each coordinate by.
inline numbers dense_row(const lm::lowered_model& m, std::size_t i) {
  const std::size_t N = m.coordinates.size();
  numbers all(static_cast<std::size_t>(m.spec.n_predictors) * N, 0.0);
  for (const le::design_entries& d : m.spec.design)
    for (std::size_t e = i * static_cast<std::size_t>(d.width); e < (i + 1) * static_cast<std::size_t>(d.width); ++e)
      if (d.coefficient[e] >= 0) all[static_cast<std::size_t>(d.predictor) * N + static_cast<std::size_t>(d.coefficient[e])] += d.value[e];
  return all;
}

inline numbers offsets_of(const lm::lowered_model& m, std::size_t i) {
  numbers all;
  for (const numbers& o : m.spec.offset) all.push_back(o.empty() ? 0.0 : o[i]);
  return all;
}

inline void check_records(const lm::lowered_model& a, const lm::lowered_model& b) {
  CHECK(a.law == b.law);
  CHECK(a.windowed == b.windowed);
  CHECK(a.parameters == b.parameters);
  CHECK(a.coordinates == b.coordinates);
  CHECK(a.terms == b.terms);
  CHECK(a.groupings == b.groupings);
  CHECK(a.smooths == b.smooths);
  CHECK(a.factors == b.factors);
  CHECK(a.columns == b.columns);
  CHECK(a.nonlinear_terms == b.nonlinear_terms);
  CHECK(a.held == b.held);
  CHECK(a.decisions == b.decisions);
}

// The rows of the fit give the design of the fit, whichever of them are taken and however the levels are coded.
inline void check_rows_of_fit(const lm::model_description& d) {
  const lm::data_table data = fit_table();
  const auto fit = lowered(d, data);
  const auto same = lm::lower_new_rows(d, fit, data, all_of(data));
  auto expected = fit.spec;
  expected.y = same.spec.y, expected.weight.clear();  // of the response, and not read
  check_same_spec(same.spec, expected);
  check_records(same, fit);
  // one row alone; rows repeated and out of order; the levels coded in another way; no column of the response in any
  for (const bool other_codes : {false, true})
    for (const row_list& rows : {every_row(), row_list{4}, row_list{7}, row_list{6, 1, 1, 2}}) {
      CAPTURE(other_codes);
      CAPTURE(rows.size());
      const lm::data_table t = explanatory(rows, other_codes);
      const auto m = lm::lower_new_rows(d, fit, t, all_of(t));
      check_records(m, fit);
      // all that does not go by row: the nodes, the formulas, the smooths of a value
      auto rest = fit.spec;
      rest.y = m.spec.y, rest.weight.clear(), rest.offset = m.spec.offset, rest.design = m.spec.design;
      rest.data_column = m.spec.data_column, rest.group = m.spec.group;
      REQUIRE(rest.crossed.size() == m.spec.crossed.size());
      for (std::size_t k = 0; k < rest.crossed.size(); ++k) rest.crossed[k].group = m.spec.crossed[k].group;
      check_same_spec(m.spec, rest);
      REQUIRE(m.spec.data_column.size() == fit.spec.data_column.size());
      for (std::size_t i = 0; i < rows.size(); ++i) {
        CHECK(dense_row(m, i) == dense_row(fit, static_cast<std::size_t>(rows[i])));
        CHECK(offsets_of(m, i) == offsets_of(fit, static_cast<std::size_t>(rows[i])));
        for (std::size_t k = 0; k < m.spec.data_column.size(); ++k)
          CHECK(m.spec.data_column[k][i] == fit.spec.data_column[k][static_cast<std::size_t>(rows[i])]);
      }
      CHECK_NOTHROW(le::build_row_model(m.spec, static_cast<int>(m.spec.param_value.size())));
    }
}

// The refusal of `call`: its code, its whole text, and the column, level and row of its place.
template <class F>
void check_new_refused(code expected, const std::string& text, const lm::model_error_place& place, F&& call) {
  try {
    std::forward<F>(call)();
  } catch (const lm::model_error& error) {
    CHECK(static_cast<int>(error.code()) == static_cast<int>(expected));
    CHECK(std::string(error.what()) == text);
    CHECK(error.place().column == place.column);
    CHECK(error.place().level == place.level);
    CHECK(error.place().row == place.row);
    return;
  }
  FAIL_CHECK("nothing was refused; expected: " << text);
}

}  // namespace new_rows_test
