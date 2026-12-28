// The lowering of a smooth whose part without a penalty is on the criterion: its functions, orthogonal over the rows, its penalties,
// new rows, the levels of a factor, and the plan that asks for it.
#include "lower_common.hpp"
#include "plan_common.hpp"

#include <laplace/model/penalty_lowering.hpp>
#include <laplace/model/start_values.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace lower_test;

namespace {

constexpr int rows = 90;
constexpr double bound_orthogonal = 1e-13;
constexpr double bound_same = 1e-12;

lm::data_table curve_table(bool every_level = true) {
  numbers x, z, w, y;
  std::vector<int> g;
  for (int i = 0; i < rows; ++i) {
    x.push_back((0.5 + (i * 37) % rows) / rows), z.push_back((0.5 + (i * 53) % rows) / rows), w.push_back(0.5 + (i * 7) % 11 / 10.0);
    y.push_back(std::sin(5.0 * x.back()) + 0.1 * ((i * 13) % 7)), g.push_back((i * 5) % 7 % 3);
  }
  if (!every_level)
    for (int i = 0; i < rows; ++i)
      if (g[static_cast<std::size_t>(i)] == 1) x[static_cast<std::size_t>(i)] = 0.5;  // this level has one value of x
  lm::data_table t;
  t.add_column("x", std::move(x)), t.add_column("z", std::move(z)), t.add_column("w", std::move(w)), t.add_column("y", std::move(y));
  t.add_factor("g", std::move(g), labels{"a", "b", "c"});
  return t;
}

std::vector<std::int64_t> all_rows() {
  std::vector<std::int64_t> r(rows);
  std::iota(r.begin(), r.end(), 0);
  return r;
}

lm::lowered_model apart(const lm::model_term& smooth, const lm::data_table& t, lm::term_sum rest = lm::intercept_term()) {
  const lm::model_description m = gaussian(std::move(rest) + smooth);
  return lm::lower_model_with_ranges(m, t, lm::validate(m, t), nullptr, {{"mu", lm::term_identifier(smooth)}});
}

// the values of a coefficient on the rows, for each coefficient of the smooth
std::vector<numbers> functions_of(const lm::lowered_model& m) {
  const lm::lowered_smooth& s = m.smooths.at(0);
  std::vector<numbers> f(static_cast<std::size_t>(s.columns * s.curves), numbers(rows, 0.0));
  for (const le::design_entries& d : m.spec.design)
    for (std::size_t e = 0; e < d.value.size(); ++e)
      if (const int j = d.coefficient[e] - s.first; j >= 0 && j < s.columns * s.curves)
        f[static_cast<std::size_t>(j)][e / static_cast<std::size_t>(d.width)] += d.value[e];
  return f;
}

double product(const numbers& a, const numbers& b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.0); }

// Each curve has `free` functions that are orthogonal to one another and to the others over its rows, with mean square one; no
// penalty sees them, and the matrices of the law are what is left of the penalties.
void check_apart(const std::string& what, const lm::model_term& smooth, int free, lm::term_sum rest = lm::intercept_term(),
                 bool centred = true) {
  CAPTURE(what);
  const lm::data_table t = curve_table();
  const lm::model_description d = gaussian(rest + smooth);
  const lm::lowered_model m = apart(smooth, t, std::move(rest));
  const lm::lowered_smooth& s = m.smooths.at(0);
  REQUIRE(s.free_columns == free);
  CHECK(s.dropped_column == -1);
  const std::vector<numbers> f = functions_of(m);
  const auto k = static_cast<std::size_t>(s.columns), q = static_cast<std::size_t>(free);
  double off = 0.0, mean = 0.0;
  for (std::size_t c = 0; c < static_cast<std::size_t>(s.curves); ++c) {
    double count = rows;
    if (s.curves > 1) {
      count = 0.0;
      for (int i = 0; i < rows; ++i) count += f[c * k][static_cast<std::size_t>(i)] != 0.0;
    }
    for (std::size_t a = 0; a < k; ++a) {
      const numbers& other = f[c * k + a];
      for (std::size_t b = 0; b < q; ++b) off = std::max(off, std::fabs(product(f[c * k + b], other) / count - (a == b ? 1.0 : 0.0)));
      if (centred && s.curves == 1) mean = std::max(mean, std::fabs(std::accumulate(other.begin(), other.end(), 0.0) / count));
    }
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) std::printf("%-40s orthogonal %.2g mean %.2g\n", what.c_str(), off, mean);
  CHECK(off <= bound_orthogonal);
  CHECK(mean <= bound_orthogonal);
  for (const numbers& p : s.penalty)
    for (std::size_t a = 0; a < k; ++a)
      for (std::size_t b = 0; b < q; ++b) CHECK((p[a + b * k] == 0.0 && p[b + a * k] == 0.0));
  // the law
  const lm::lowered_penalties law = lm::lower_penalties(d, t, m);
  REQUIRE(law.blocks.size() == static_cast<std::size_t>(s.curves));
  double factor_error = 0.0;
  for (std::size_t c = 0; c < law.blocks.size(); ++c) {
    CHECK(law.blocks[c].replicates.at(0).front() == s.first + static_cast<int>(c * k + q));
    CHECK(law.blocks[c].replicates.at(0).size() == k - q);
    for (std::size_t p = 0; p < s.penalty.size(); ++p) {
      const lm::block_matrix& M = law.blocks[c].matrices.at(p);
      const std::size_t size = k - q;
      REQUIRE(M.size == static_cast<int>(size));
      double largest = 0.0;
      for (const double v : M.entries) largest = std::max(largest, std::fabs(v));
      for (std::size_t a = 0; a < size; ++a)
        for (std::size_t b = 0; b < size; ++b) {
          CHECK(M.entries[a + b * size] == s.penalty[p][(q + a) + (q + b) * k]);
          double sum = 0.0;
          for (std::size_t r = 0; r < M.factor.size(); r += size) sum += M.factor[r + a] * M.factor[r + b];
          factor_error = std::max(factor_error, std::fabs(sum - M.entries[a + b * size]) / largest);
        }
    }
  }
  CHECK(factor_error <= 1e-12);
  // new rows have the same functions
  const std::vector<numbers> again = functions_of(lm::lower_new_rows(d, m, t, all_rows()));
  double moved = 0.0;
  for (std::size_t j = 0; j < f.size(); ++j)
    for (std::size_t i = 0; i < rows; ++i) moved = std::max(moved, std::fabs(f[j][i] - again[j][i]));
  if (std::getenv("LAPLACE_PRINT_ERRORS")) std::printf("%-40s factor %.2g new rows %.2g\n", what.c_str(), factor_error, moved);
  CHECK(moved <= bound_same);
}

lm::model_term surface(bool common = false) {
  lm::tensor_smooth_options o;
  o.margins = {{.dimension = 5}, {.dimension = 6}};
  o.common_to_margins = common;
  return lm::tensor_smooth_term({"x", "z"}, o);
}

}  // namespace

TEST_CASE("lowering, free part: the functions of a curve") {
  check_apart("derivative of order 2", lm::smooth_term("x"), 1);
  check_apart("derivative of order 3", lm::smooth_term("x", {.dimension = 12, .penalty = lm::derivative_penalty(3)}), 2);
  check_apart("40 functions", lm::smooth_term("x", {.dimension = 40}), 1);
  check_apart("differences of order 1", lm::smooth_term("x", {.penalty = lm::difference_penalty(1)}), 0);
  check_apart("differences of order 3", lm::smooth_term("x", {.penalty = lm::difference_penalty(3)}), 2);
  check_apart("Legendre", lm::smooth_term("x", {.basis = lm::smooth_basis::legendre, .dimension = 7}), 1);
  check_apart("periodic", lm::smooth_term("x", {.basis = lm::smooth_basis::cyclic, .period = 1.0}), 0);
  check_apart("Fourier, two waves", lm::smooth_term("x", {.basis = lm::smooth_basis::fourier, .penalty = lm::harmonic_penalty(1.0, 2), .period = 1.0}), 4);
  check_apart("surface", surface(), 3);
  check_apart("surface, one parameter", surface(true), 3);
}

TEST_CASE("lowering, free part: levels of a factor and a number") {
  check_apart("by a factor", lm::smooth_term("x", {.penalty = lm::difference_penalty(3), .by = "g"}), 2, lm::intercept_term() + lm::linear_term("g"));
  // with no linear term of the number the curve keeps its constant, which no penalty reaches either
  check_apart("by a number", lm::smooth_term("x", {.by = "w"}), 2, lm::intercept_term(), false);
  check_apart("by a number in the equation", lm::smooth_term("x", {.by = "w"}), 1, lm::intercept_term() + lm::linear_term("w"), false);
}

TEST_CASE("lowering, free part: the names, the levels with one parameter, and a level with one value") {
  const lm::model_term smooth = lm::smooth_term("x", {.dimension = 5, .by = "g", .common_to_levels = true});
  const lm::data_table t = curve_table();
  const lm::lowered_model m = apart(smooth, t, lm::intercept_term() + lm::linear_term("g"));
  const labels lines = coordinate_lines(m);
  const auto first = static_cast<std::size_t>(m.smooths.at(0).first);
  const std::string term = "mu | " + lm::term_identifier(smooth) + " | ";
  CHECK(lines.at(first) == term + "g[a], free[1]");
  CHECK(lines.at(first + 1) == term + "g[a], basis[1]");
  CHECK(lines.at(first + 4) == term + "g[b], free[1]");
  CHECK(lm::lower_penalties(gaussian(lm::intercept_term() + lm::linear_term("g") + smooth), t, m).blocks.at(0).replicates.size() == 3);
  const auto text = "Its penalty leaves one function free: its coefficient is on the criterion, and the other functions are orthogonal to "
                    "it over the rows of each level.";
  CHECK(decided(m, "mu", lm::term_identifier(smooth), text));
  // where x has one value the surfaces x, z and x z are two
  lm::tensor_smooth_options o;
  o.margins = {{.dimension = 5}, {.dimension = 5}}, o.by = "g";
  try {
    apart(lm::tensor_smooth_term({"x", "z"}, o), curve_table(false), lm::intercept_term() + lm::linear_term("g"));
    FAIL("a level whose rows do not tell the free functions apart is accepted");
  } catch (const lm::model_error& e) {
    CHECK(e.code() == code::not_identified);
    CAPTURE(e.what());
    CHECK(std::string(e.what()).find("the rows of the level `b` do not tell apart the functions that the penalty leaves free") != std::string::npos);
  }
}
