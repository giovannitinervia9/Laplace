// Reference check of the recursive row model (gas(1, 1) Student t) against mpmath values for both charts
// and two block sizes.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace le = laplace::engine;
using namespace engine_test;

}  // namespace

TEST_CASE("engine: recursion gas(1, 1) against mpmath") {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gas.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  std::vector<double> x0(8, 0.0);
  double tau = 0.0, pen = 0.0;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    const double v = detail::parse_hex(c[4]) + detail::parse_hex(c[5]);
    if (c[1] == "x0") x0[std::stoi(c[2])] = v;
    else if (c[1] == "tau") tau = v;
    else if (c[1] == "penalty") pen = v;
    else ref[{c[0], c[1], std::stoi(c[2]), std::stoi(c[3])}] = v;
  }

  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  constexpr double bound = 2e-14;

  for (const char* chart : {"identity", "atanh"}) {
    double worst_ev = 0.0, worst_eg = 0.0, worst_eh = 0.0;
    for (const int rows_per_block : {3, 16}) {
      const le::row_model m = le::build_row_model(gas_reference_spec(std::string(chart) == "atanh"), 2, rows_per_block);
      const auto v = run(m, x0, le::row_quantity::value);
      const auto g = run(m, x0, le::row_quantity::gradient);
      const auto H = run(m, x0, le::row_quantity::observed_information);

      const double rv = ref.at({chart, "value", -1, -1});
      const double ev = std::fabs(v.value + pen - rv) / std::max(1.0, std::fabs(rv));

      double eg = 0.0;
      for (int i = 0; i < 8; ++i) {
        const double r = ref.at({chart, "grad", i, -1});
        const double mine = g.gradient[i] + (i >= 6 ? x0[i] / (tau * tau) : 0.0);
        eg = std::max(eg, std::fabs(mine - r) / std::max(1.0, std::fabs(r)));
      }

      const std::vector<double> Hd = dense_information(m, H);
      double eh = 0.0;
      for (int i = 0; i < 8; ++i)
        for (int j = i; j < 8; ++j) {
          const double r = ref.at({chart, "hess", i, j});
          const double mine = Hd[static_cast<std::size_t>(i) * 8 + j] + (i == j && i >= 6 ? 1.0 / (tau * tau) : 0.0);
          eh = std::max(eh, std::fabs(mine - r) / std::max(1.0, std::fabs(r)));
        }

      worst_ev = std::max(worst_ev, ev);
      worst_eg = std::max(worst_eg, eg);
      worst_eh = std::max(worst_eh, eh);

      CHECK(ev <= bound);
      CHECK(eg <= bound);
      CHECK(eh <= bound);
    }
    if (print_errors) {
      MESSAGE(std::string(chart), ": value ", worst_ev, ", gradient ", worst_eg, ", observed information ", worst_eh);
    }
  }
}
