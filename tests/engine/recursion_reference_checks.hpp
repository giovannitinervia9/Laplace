// A recursive model against a reference file with the rows model,kind,i,j,hi,lo of tools/reference/engine_recursive_coef.py:
// the value, gradient and observed information (F, g, H) at the reference's x0. The bound is the caller's.
#pragma once

#include "recursion_outer4_common.hpp"

#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace recursion_reference {

namespace le = laplace::engine;

struct model_reference {
  std::map<std::tuple<std::string, int, int>, double> value;
  std::vector<double> x0;
};

inline model_reference read_model(const std::string& file, const std::string& model) {
  model_reference r;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + file);
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    const auto c = engine_test::detail::split_csv(line);
    if (c.size() < 6 || c[0] != model) continue;
    const double v = engine_test::detail::parse_hex(c[4]) + engine_test::detail::parse_hex(c[5]);
    if (c[1] == "x0") r.x0.push_back(v);
    else r.value[{c[1], std::stoi(c[2]), std::stoi(c[3])}] = v;
  }
  REQUIRE(!r.x0.empty());
  return r;
}

inline double relative_to_one(double got, double ref) { return std::fabs(got - ref) / std::max(1.0, std::fabs(ref)); }

template <class List>
void check_inner(const std::string& label, const le::row_model& m, const model_reference& ref, double bound) {
  const int N = m.n_coordinates();
  REQUIRE(static_cast<int>(ref.x0.size()) == N);
  const auto F = outer4_test::run_list<List>(m, ref.x0, le::row_quantity::value);
  const auto g = outer4_test::run_list<List>(m, ref.x0, le::row_quantity::gradient);
  const auto H = outer4_test::run_list<List>(m, ref.x0, le::row_quantity::observed_information);
  const std::vector<double> dense = engine_test::dense_information(m, H);
  const double err_F = relative_to_one(F.value, ref.value.at({"F", 0, 0}));
  double err_g = 0.0, err_H = 0.0;
  for (int i = 0; i < N; ++i) {
    err_g = std::max(err_g, relative_to_one(g.gradient[static_cast<std::size_t>(i)], ref.value.at({"g", i, 0})));
    for (int j = 0; j <= i; ++j)
      err_H = std::max(err_H, relative_to_one(dense[static_cast<std::size_t>(i) * N + j], ref.value.at({"H", i, j})));
  }
  MESSAGE(label, " against mpmath: F ", err_F, ", g ", err_g, ", H ", err_H);
  CHECK(err_F <= bound);
  CHECK(err_g <= bound);
  CHECK(err_H <= bound);
}

}  // namespace recursion_reference
