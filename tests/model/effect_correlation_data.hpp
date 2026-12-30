// Shared synthetic datasets for the tests of correlation_table() on blocks of effects.
#pragma once

#include "after_fit_common.hpp"

namespace after_fit_test {

struct two_col_data {
  numbers y, x;
  std::vector<int> g;
  labels names;
  lm::data_table table;

  two_col_data() {
    et::rng r(81);
    for (int k = 0; k < 30; ++k) {
      names.push_back("g" + std::to_string(k));
      const double z0 = r.norm(), z1 = r.norm();
      const double b0 = 0.9 * z0;
      const double b1 = 0.7 * (0.5 * z0 + std::sqrt(0.75) * z1);
      for (int m = 0; m < 8; ++m) {
        const double xi = r.norm();
        g.push_back(k);
        x.push_back(xi);
        y.push_back(1.0 + 0.4 * xi + b0 + b1 * xi + 0.4 * r.norm());
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("g", g, names);
  }
};

struct three_col_data {
  numbers y, x1, x2;
  std::vector<int> g;
  labels names;
  lm::data_table table;

  three_col_data() {
    et::rng r(82);
    for (int k = 0; k < 40; ++k) {
      names.push_back("g" + std::to_string(k));
      const double z0 = r.norm(), z1 = r.norm(), z2 = r.norm();
      const double b0 = 0.9 * z0;
      const double b1 = 0.7 * (0.4 * z0 + std::sqrt(0.84) * z1);
      const double b2 = 0.8 * (-0.3 * z0 + 0.4 * z1 + std::sqrt(0.75) * z2);
      for (int m = 0; m < 12; ++m) {
        const double a = r.norm(), b = r.norm();
        g.push_back(k);
        x1.push_back(a);
        x2.push_back(b);
        y.push_back(0.5 + 0.3 * a - 0.2 * b + b0 + b1 * a + b2 * b + 0.4 * r.norm());
      }
    }
    table.add_column("y", y);
    table.add_column("x1", x1);
    table.add_column("x2", x2);
    table.add_factor("g", g, names);
  }
};

}  // namespace after_fit_test
