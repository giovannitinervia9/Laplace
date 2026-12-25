// The reference cases of tests/data/reference/weighted_chi_square.csv (tools/reference/weighted_chi_square.py).
#pragma once

#include "measure.hpp"

#include <sstream>

namespace bench {

struct weighted_chi_square_case {
  std::string set;
  double q;
  double log_cdf[2], log_ccdf[2];  // hi, lo
  std::vector<double> weight, df;
  int m() const { return static_cast<int>(weight.size()); }
  std::string show() const {
    std::ostringstream s;
    s << set << " m=" << m() << " q=" << q << " (w, nu) =";
    for (int j = 0; j < std::min(m(), 3); ++j) s << " (" << weight[j] << ", " << df[j] << ")";
    return s.str();
  }
};

inline std::vector<weighted_chi_square_case> read_weighted_chi_square_cases(const std::string& dir) {
  const std::string path = dir + "/weighted_chi_square.csv";
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(2);
  }
  std::vector<weighted_chi_square_case> out;
  std::string line, cell;
  std::getline(in, line);
  while (std::getline(in, line)) {
    std::istringstream s(line);
    weighted_chi_square_case c;
    const auto number = [&] {
      std::getline(s, cell, ',');
      return std::strtod(cell.c_str(), nullptr);
    };
    std::getline(s, c.set, ',');
    c.q = number();
    for (double* v : {c.log_cdf, c.log_cdf + 1, c.log_ccdf, c.log_ccdf + 1}) *v = number();
    const int m = static_cast<int>(number());
    for (int j = 0; j < m; ++j) {
      c.weight.push_back(number());
      c.df.push_back(number());
    }
    out.push_back(c);
  }
  return out;
}

}  // namespace bench
