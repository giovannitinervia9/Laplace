// Shared by the tests of the choice among candidate values: the references of tools/reference/model_selection.py and the
// rows of the tables.
#pragma once

#include "fit_common.hpp"

#include <fstream>
#include <map>
#include <sstream>

namespace selection_test {

using namespace fit_test;

inline std::vector<std::string> split(const std::string& line, char at) {
  std::vector<std::string> out;
  std::stringstream s(line);
  for (std::string field; std::getline(s, field, at);) out.push_back(field);
  return out;
}
inline double number(const std::string& text) { return std::strtod(text.c_str(), nullptr); }

inline std::vector<std::vector<std::string>> reference_rows(const std::string& file, const std::string& problem) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + file);
  REQUIRE(f.good());
  std::vector<std::vector<std::string>> out;
  for (std::string line; std::getline(f, line);)
    if (auto fields = split(line, ','); fields.front() == problem) out.push_back(std::move(fields));
  REQUIRE(!out.empty());
  return out;
}

// the data of a problem, and its reference values by strength, quantity and position
struct path_reference {
  numbers y, x;
  int n = 0, p = 0;
  labels parts;  // the part of each row, as a label
  lm::data_table table;
  numbers strengths;  // decreasing
  std::map<double, std::map<std::pair<std::string, int>, double>> value;

  path_reference(const std::string& problem, const std::string& law) {
    std::vector<int> part;
    for (const auto& r : reference_rows("selection_path_data.csv", problem)) {
      part.push_back(std::stoi(r[2])), y.push_back(number(r[3]));
      const auto columns = split(r[4], ';');
      p = static_cast<int>(columns.size()), ++n;
      for (const std::string& v : columns) x.push_back(number(v));
    }
    table.add_column("y", y);
    table.add_matrix("X", x, n, p, lm::matrix_order::row_major);
    table.add_factor("part", std::move(part), labels{"a", "b", "c"});
    for (const auto& r : reference_rows("selection_path_values.csv", problem)) {
      if (r[1] != law) continue;
      value[number(r[2])][{r[3], std::stoi(r[4])}] = number(r[5]);
    }
    for (auto v = value.rbegin(); v != value.rend(); ++v) strengths.push_back(v->first);
    REQUIRE(strengths.size() == 8);
  }
  double at(std::size_t row, const std::string& quantity, int position = 0) const {
    return value.at(strengths.at(row)).at({quantity, position});
  }
  // in an order that is not that of the path
  numbers shuffled() const {
    numbers v = strengths;
    std::rotate(v.begin(), v.begin() + 3, v.end());
    std::swap(v[0], v[5]);
    return v;
  }
};

inline lm::model_description penalized_model(lm::distrib_description response, lm::distrib_description law) {
  lm::model_description m;
  m.response("y", std::move(response));
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", std::move(law));
  return m;
}

inline lm::fit_options by_rule(lm::selection_rule rule) {
  lm::fit_options o;
  o.selection = std::move(rule);
  o.inner_tolerance = o.outer_tolerance = 1e-12;
  return o;
}

inline std::size_t chosen_row(const lm::fitted_model& f) {
  REQUIRE(f.selection().has_value());
  REQUIRE(f.selection()->chosen_row >= 0);
  return static_cast<std::size_t>(f.selection()->chosen_row);
}

// the estimates at candidate `row`, in the order of the coefficients
inline numbers path_coefficients(const lm::fitted_model& f, std::size_t row) {
  const lm::result_table& t = f.selection_coefficient_table();
  numbers out;
  for (std::size_t i = 0; i < t.row_count(); ++i)
    if (t.numbers("candidate")[i] == static_cast<double>(row + 1)) out.push_back(t.numbers("estimate")[i]);
  return out;
}

inline numbers own_coefficients(const lm::fitted_model& f, int p) {
  numbers out;
  for (int j = 1; j <= p; ++j) out.push_back(coefficient(f, "mu", "X[" + std::to_string(j) + "]"));
  return out;
}

// every candidate against the reference: the strengths, the coefficients, their number and the log-likelihood
inline void check_path(const lm::fitted_model& f, const path_reference& r, const std::string& strength, double bound) {
  const lm::result_table& t = f.selection_table();
  REQUIRE(t.row_count() == r.strengths.size());
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    CAPTURE(i);
    CHECK(t.numbers(strength)[i] == r.strengths[i]);
    CHECK(t.text("state")[i] == "converged");
    const numbers b = path_coefficients(f, i);
    REQUIRE(b.size() == static_cast<std::size_t>(r.p));
    for (int j = 0; j < r.p; ++j) check_close("coefficient", b[static_cast<std::size_t>(j)], r.at(i, "coefficient", j), bound);
    CHECK(t.numbers("nonzero")[i] == r.at(i, "nonzero"));
    check_close("log-likelihood", t.numbers("log_likelihood")[i], r.at(i, "log_likelihood"), bound);
  }
}

}  // namespace selection_test
