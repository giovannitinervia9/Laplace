// A recursive model against a reference file with the rows model,kind,i,j,hi,lo of tools/reference/engine_recursive_coef.py
// and engine_recursive_state_formula.py: the value, gradient and observed information (F, g, H) at the reference's x0, and
// the outer objects tau, T[v_a], T[v_a, v_b] and q_ab for the script's W and directions. The bounds are the caller's.
#pragma once

#include "recursion_outer4_common.hpp"

#include <array>
#include <limits>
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

// infinity for a NaN, which std::max would drop from the largest error
inline double relative_to_one(double got, double ref) {
  const double e = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
  return e == e ? e : std::numeric_limits<double>::infinity();
}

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

template <class List>
void check_outer(const std::string& label, const le::row_model& m, const model_reference& ref, double bound) {
  const int N = m.n_coordinates();
  REQUIRE(static_cast<int>(ref.x0.size()) == N);
  std::vector<double> w1, w2, v1, v2;
  outer4_test::make_w_vectors(N, w1, w2);
  for (int c = 0; c < N; ++c) w1[static_cast<std::size_t>(c)] = 0.3 * (c + 1) / N;  // as the script rounds it
  outer4_test::make_v_vectors(N, v1, v2);
  const std::vector<double> out =
      outer4_test::run_outer_order4<List>(m, ref.x0, outer4_test::dense_outer_w(w1, w2), {v1, v2});
  const le::outer_pass_layout lo{N, 2, m.view.information_size};
  REQUIRE(static_cast<int>(out.size()) == lo.size(4));
  std::array<double, 4> err{};
  auto upd = [&](int k, int at, double r) {
    err[static_cast<std::size_t>(k)] =
        std::max(err[static_cast<std::size_t>(k)], relative_to_one(out[static_cast<std::size_t>(at)], r));
  };
  for (int c = 0; c < N; ++c) upd(0, lo.tau() + c, ref.value.at({"tau", c, 0}));
  for (int a = 0; a < 2; ++a)
    for (std::size_t q = 0; q < m.information_row.size(); ++q) {
      const int r = std::max(m.information_row[q], m.information_column[q]);
      const int c = std::min(m.information_row[q], m.information_column[q]);
      upd(1, lo.third_direction(a) + static_cast<int>(q), ref.value.at({"T", a, r * N + c}));
    }
  for (int ab = 0; ab < 3; ++ab) {
    for (int c = 0; c < N; ++c) upd(2, lo.third_pair(ab) + c, ref.value.at({"TT", ab, c}));
    upd(3, lo.fourth_pair(ab), ref.value.at({"q", ab, 0}));
  }
  MESSAGE(label, " outer against mpmath: tau ", err[0], ", T ", err[1], ", TT ", err[2], ", q ", err[3]);
  for (double e : err) CHECK(e <= bound);
}

}  // namespace recursion_reference
