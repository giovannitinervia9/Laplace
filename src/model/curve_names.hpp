// The curves that curve_term() can name, with their parameters. Private to src/model; a test compares the table with that
// of laplace/engine/nonlinear_models.hpp.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace laplace::model::detail_curves {

struct named_curve {
  std::vector<std::string> parameters;
  std::vector<std::string> data;   // the columns it is a function of
  bool from_zero = false;          // the column may not be negative
};

inline const std::map<std::string, named_curve>& curve_table() {
  static const std::map<std::string, named_curve> table = {
      {"logistic3", {{"A", "xm", "s"}, {"t"}}},
      {"logistic4", {{"L", "A", "xm", "s"}, {"t"}}},
      {"richards5", {{"L", "A", "xm", "s", "nu"}, {"t"}}},
      {"gompertz", {{"A", "xm", "s"}, {"t"}}},
      {"weibull_growth", {{"L", "A", "b", "h"}, {"t"}, true}},
      {"michaelis_menten", {{"A", "K"}, {"x"}}},
      {"hill", {{"L", "A", "K", "h"}, {"x"}, true}},
      {"asymptotic_exponential", {{"L", "A", "r"}, {"t"}}},
      {"von_bertalanffy", {{"A", "r", "t0"}, {"t"}}},
      {"biexponential", {{"A1", "r1", "A2", "r2"}, {"t"}}},
      {"compartment1", {{"ka", "Cl", "V"}, {"D", "t"}}},
      {"gamma_pulse", {{"A", "tm", "h"}, {"t"}, true}}};
  return table;
}

}  // namespace laplace::model::detail_curves
