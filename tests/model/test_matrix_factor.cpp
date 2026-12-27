// The factors of the quadratic penalties: R'R against the matrix, also badly scaled, what is dropped and what is counted, a
// factor given with the matrix, and the value of the penalty where the weight is heavy.
#include "block_common.hpp"

#include "../../src/model/matrix_factor.hpp"

#include <array>

using namespace block_test;

namespace {

using numbers = std::vector<double>;

std::size_t at(int i, int j, int p) { return static_cast<std::size_t>(i * p + j); }

lm::block_matrix cross_product(const numbers& r, int p) {
  lm::block_matrix m{p, numbers(at(p, 0, p), 0.0)};
  for (std::size_t k = 0; k < r.size(); k += static_cast<std::size_t>(p))
    for (int i = 0; i < p; ++i)
      for (int j = 0; j < p; ++j) m.entries[at(i, j, p)] += r[k + static_cast<std::size_t>(i)] * r[k + static_cast<std::size_t>(j)];
  return m;
}

// the differences of order 2 of p numbers, by rows
numbers second_differences(int p) {
  numbers r(at(p - 2, 0, p), 0.0);
  for (int k = 0; k + 2 < p; ++k) r[at(k, k, p)] = 1.0, r[at(k, k + 1, p)] = -2.0, r[at(k, k + 2, p)] = 1.0;
  return r;
}

lm::block_matrix scaled(lm::block_matrix m, const numbers& d) {
  for (int i = 0; i < m.size; ++i)
    for (int j = 0; j < m.size; ++j) m.entries[at(i, j, m.size)] *= d[static_cast<std::size_t>(i)] * d[static_cast<std::size_t>(j)];
  return m;
}

// the largest |R'R - S|_ij over sqrt(S_ii S_jj), in units of 2^-52
double worst_entry(const numbers& r, const lm::block_matrix& s) {
  const auto back = cross_product(r, s.size);
  double worst = 0.0;
  for (int i = 0; i < s.size; ++i)
    for (int j = 0; j < s.size; ++j)
      worst = std::fmax(worst, std::fabs(back.entries[at(i, j, s.size)] - s.entries[at(i, j, s.size)]) /
                                   std::sqrt(s.entries[at(i, i, s.size)] * s.entries[at(j, j, s.size)]));
  return worst / std::ldexp(1.0, -52);
}

lm::block_law_table law_of(int d, int matrices) {
  std::vector<std::string> names;
  for (int i = 0; i < d; ++i) names.push_back("b" + std::to_string(i));
  lm::block_description block{{lm::quadratic_law("S")}, names};
  block.matrices = matrices;
  return lm::describe_block_law(block);
}

std::vector<le::penalty_term> terms_of(const std::vector<lm::block_matrix>& s) {
  std::vector<int> all(static_cast<std::size_t>(s[0].size)), outer(s.size());
  std::iota(all.begin(), all.end(), 0), std::iota(outer.begin(), outer.end(), 0);
  return lm::make_block_penalty_terms(law_of(s[0].size, static_cast<int>(s.size())), {all}, outer, numbers(s.size(), 0.0), s);
}

std::string refusal(const std::vector<lm::block_matrix>& s) {
  try {
    terms_of(s);
  } catch (const lm::model_error& e) {
    return e.what();
  }
  return "";
}

}  // namespace

TEST_CASE("matrix factor: R'R is the matrix entry by entry, also where the entries go from 1e-6 to 1e6") {
  const int p = 9;
  const auto smooth = cross_product(second_differences(p), p);
  numbers d(p), coupled(at(p, 0, p));
  for (int i = 0; i < p; ++i) d[static_cast<std::size_t>(i)] = std::pow(10.0, 0.75 * i - 3.0);  // squares from 1e-6 to 1e6
  for (int i = 0; i < p; ++i)
    for (int j = 0; j < p; ++j) coupled[at(i, j, p)] = i == j ? 2.0 : 1.0 / (1.0 + i + j);
  numbers turned = d;
  std::reverse(turned.begin(), turned.end());
  const auto full = cross_product(coupled, p);
  const std::vector<std::tuple<std::string, lm::block_matrix, int>> cases = {
      {"differences", smooth, p - 2}, {"differences, badly scaled", scaled(smooth, d), p - 2}, {"full rank", full, p},
      {"full rank, badly scaled", scaled(full, d), p}, {"the same, turned", scaled(full, turned), p}};
  for (const auto& [name, s, rank] : cases) {
    CAPTURE(name);
    const auto r = lm::factor_by_eigenvectors(s);
    CHECK(static_cast<int>(r.rows.size()) == rank * p);
    const double worst = worst_entry(r.rows, s);
    print_error("matrix factor, " + name, worst);
    CHECK(worst <= 30.0);
  }
}

TEST_CASE("matrix factor: a rounding is dropped, a direction just above it is kept and counted") {
  const auto diagonal = [](double last) { return lm::block_matrix{3, {1.0, 0, 0, 0, 2.0, 0, 0, 0, last}}; };
  for (const auto& [last, rows, counted] : {std::tuple{1e-3, 3, 0}, {1e-9, 3, 0}, {1e-11, 3, 1}, {1e-14, 3, 1}, {1e-16, 2, 0}, {0.0, 2, 0}}) {
    CAPTURE(last);
    const auto r = lm::factor_by_eigenvectors(diagonal(last));
    CHECK(static_cast<int>(r.rows.size()) == 3 * rows);
    CHECK(r.nearly_free == counted);
  }
}

TEST_CASE("matrix factor: a factor given with the matrix, square or with more rows, and one that is not its factor") {
  const int p = 6;
  numbers tall = second_differences(p);
  const numbers again = tall;
  tall.insert(tall.end(), again.begin(), again.end());  // 8 rows of 6
  const numbers b = some_coefficients(p);
  for (const numbers& r : {second_differences(p), tall}) {
    auto with = cross_product(r, p);
    const auto without = with;
    with.factor = r;
    const auto a = terms_of({with})[0].penalty->clone(), c = terms_of({without})[0].penalty->clone();
    const numbers theta = {0.4};
    a->set_theta(theta.data()), c->set_theta(theta.data());
    CHECK(difference(a->value(b.data()), c->value(b.data())) <= same_formula_bound);
    numbers ga(p, 0.0), gc(p, 0.0);
    const int none[] = {0};
    a->derivative(1, 0, none, b.data(), ga.data()), c->derivative(1, 0, none, b.data(), gc.data());
    for (std::size_t i = 0; i < b.size(); ++i) CHECK(difference(ga[i], gc[i]) <= same_formula_bound);
  }
  auto wrong = cross_product(second_differences(p), p);
  wrong.factor = second_differences(p), wrong.factor[0] = 1.001;
  CHECK(refusal({wrong}).find("is not a factor of it") != std::string::npos);
  wrong.factor.pop_back();
  CHECK(refusal({wrong}).find("rows of another length") != std::string::npos);
}

// A surface on 5 x 5 coefficients: S_1 leaves free what is a line in the first direction, S_2 a line in the second.
TEST_CASE("matrix factor: a heavy weight does not multiply the rounding of a direction that its matrix leaves free") {
  const int m = 5, p = m * m;
  const numbers d2 = second_differences(m);
  numbers first, second;
  for (int k = 0; k < m - 2; ++k)
    for (int other = 0; other < m; ++other) {
      numbers a(static_cast<std::size_t>(p), 0.0), b = a;
      for (int i = 0; i < m; ++i) a[at(i, other, m)] = d2[at(k, i, m)], b[at(other, i, m)] = d2[at(k, i, m)];
      first.insert(first.end(), a.begin(), a.end()), second.insert(second.end(), b.begin(), b.end());
    }
  numbers line(static_cast<std::size_t>(p)), zero(static_cast<std::size_t>(p), 0.0);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j) line[at(i, j, m)] = (0.3 + 0.1 * i) * std::sin(1.0 + j);
  double other_part = 0.0;  // |R_2 b|^2 / 2
  for (std::size_t k = 0; k < second.size(); k += static_cast<std::size_t>(p)) {
    double s = 0.0;
    for (std::size_t i = 0; i < line.size(); ++i) s += second[k + i] * line[i];
    other_part += 0.5 * s * s;
  }
  const auto penalty = terms_of({cross_product(first, p), cross_product(second, p)})[0].penalty->clone();
  const numbers theta = {28.0, 0.0};
  penalty->set_theta(theta.data());
  const double error = std::fabs(penalty->value(line.data()) - penalty->value(zero.data()) - other_part);
  print_error("matrix factor, surface at weight exp(28)", error);
  CHECK(error <= 1e-14);
}
