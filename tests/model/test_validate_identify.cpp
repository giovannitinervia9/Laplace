// validate(), terms of an equation that contain the same function. The decision, which reads names, is compared with the
// matrix that the fit would have: the rows of the lowered model and the penalties together leave a direction free exactly
// where the model is refused.
#include "lower_common.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

namespace lm = laplace::model;
using lm::derivative_penalty;
using lm::intercept_term;
using lm::linear_term;
using lm::random_term;
using lm::smooth_basis;
using lm::smooth_term;
using lm::tensor_smooth_term;
using lower_test::code;
using lower_test::codes;
using lower_test::gaussian;
using lower_test::labels;
using lower_test::numbers;
using validate_test::check_error;
using validate_test::check_valid;

namespace {

constexpr int n = 90;

// x, z and w fill a cube without a pattern; `two` has two values; x_one is constant in the level `a` of g
lm::data_table cube() {
  const auto part = [](double v) { return v - std::floor(v); };
  numbers y(n), x(n), z(n), w(n), two(n), x_one(n);
  codes g(n);
  for (int i = 0; i < n; ++i) {
    x[i] = part(0.8191725133961645 * (i + 1)), z[i] = part(0.6710436067037893 * (i + 1));
    w[i] = part(0.5497004779019703 * (i + 1)), g[i] = i % 3, two[i] = i % 2, x_one[i] = g[i] == 0 ? 0.5 : x[i];
    y[i] = x[i] + z[i];
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("x", std::move(x));
  t.add_column("z", std::move(z));
  t.add_column("w", std::move(w));
  t.add_column("two", std::move(two));
  t.add_column("x_one", std::move(x_one));
  t.add_factor("g", std::move(g), labels{"a", "b", "c"});
  return t;
}

// The smallest pivot of R'R plus the penalties, scaled to a unit diagonal, where R are the rows of the mean and those of
// the scale, one under the other, and a held coefficient is fixed by a penalty of its own.
double smallest_pivot(const lm::model_description& d, const lm::data_table& t) {
  std::vector<std::int64_t> rows(n);
  for (int i = 0; i < n; ++i) rows[i] = i;
  const lm::lowered_model m = lm::lower_plain_model(d, t, rows);
  const int size = static_cast<int>(m.coordinates.size());
  std::vector<numbers> r(2 * n, numbers(size)), a(size, numbers(size));
  for (const auto& e : m.spec.design)
    for (std::size_t k = 0; k < e.value.size(); ++k)
      if (e.coefficient[k] >= 0) r.at(e.predictor * n + k / e.width).at(e.coefficient[k]) += e.value[k];
  for (const numbers& row : r)
    for (int j = 0; j < size; ++j)
      for (int k = 0; k < size; ++k) a[j][k] += row[j] * row[k];
  for (const auto& s : m.smooths)
    for (const numbers& p : s.penalty) {
      const double scale = n / *std::ranges::max_element(p);
      for (int c = 0; c < s.curves; ++c)
        for (int j = 0; j < s.columns; ++j)
          for (int k = 0; k < s.columns; ++k)
            a[s.first + c * s.columns + j][s.first + c * s.columns + k] += scale * p[j + k * s.columns];
    }
  for (const auto& h : m.held) a[h.coordinate][h.coordinate] += n;
  numbers root(size);
  for (int j = 0; j < size; ++j) root[j] = std::sqrt(a[j][j]);
  for (int j = 0; j < size; ++j)
    for (int k = 0; k < size; ++k) a[j][k] /= root[j] * root[k];
  double smallest = 1.0;
  std::vector<bool> done(size);
  for (int step = 0; step < size; ++step) {  // Cholesky, the largest pivot first
    int p = -1;
    for (int j = 0; j < size; ++j)
      if (!done[j] && (p < 0 || a[j][j] > a[p][p])) p = j;
    smallest = std::min(smallest, a[p][p]);
    if (smallest <= 0.0) return smallest;
    done[p] = true;
    for (int j = 0; j < size; ++j)
      for (int k = 0; !done[j] && k < size; ++k)
        if (!done[k]) a[j][k] -= a[j][p] * a[p][k] / a[p][p];
  }
  return smallest;
}

struct compared_model {
  lm::model_description model;
  bool refused;
};
struct one_equation {
  lm::term_sum mean;
  bool refused;
};

void compare_with_matrix(const std::vector<compared_model>& models) {
  const lm::data_table t = cube();
  double free = 0.0, fixed = 1.0;
  for (std::size_t k = 0; k < models.size(); ++k) {
    CAPTURE(k);
    const auto& [d, expected] = models[k];
    bool refused = false;
    try {
      lm::validate(d, t);
    } catch (const lm::model_validation_error& e) {
      refused = true;
      for (const lm::model_error& one : e.errors()) CHECK(static_cast<int>(one.code()) == static_cast<int>(code::not_identified));
    }
    CHECK(refused == expected);
    const double pivot = smallest_pivot(d, t);
    CAPTURE(pivot);
    CHECK((pivot < 1e-11) == expected);
    (expected ? free : fixed) = expected ? std::max(free, pivot) : std::min(fixed, pivot);
  }
  MESSAGE("largest pivot of a refused model " << free << ", smallest of an accepted one " << fixed);
}
void compare_with_matrix(const std::vector<one_equation>& equations) {
  std::vector<compared_model> models;
  for (const one_equation& e : equations) models.push_back({gaussian(intercept_term() + e.mean), e.refused});
  compare_with_matrix(models);
}

// the mean and the scale, each a function of the value eta
using reader = std::function<lm::term_sum(const lm::term_sum&)>;
lm::model_description reading(const lm::term_sum& value, const reader& mean, const reader& scale) {
  lm::model_description m;
  const lm::term_sum eta = m.value("eta", value);
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = mean(eta);
  m.parameter("sigma") = scale(eta);
  return m;
}

const lm::smooth_options five{.dimension = 5}, five_by_g{.dimension = 5, .by = "g"}, five_by_z{.dimension = 5, .by = "z"};
const lm::smooth_options first{.dimension = 5, .penalty = derivative_penalty(1)};
const lm::smooth_options first_by_g{.dimension = 5, .penalty = derivative_penalty(1), .by = "g"};
const lm::smooth_margin four{.dimension = 4}, four_first{.dimension = 4, .penalty = derivative_penalty(1)};

lm::model_term surface(const std::string& a, const std::string& b, lm::smooth_margin of_a = four,
                       lm::smooth_margin of_b = four) {
  return tensor_smooth_term({a, b}, {.margins = {of_a, of_b}});
}

}  // namespace

TEST_CASE("identify: columns, smooths and surfaces against the matrix of the fit") {
  compare_with_matrix({
      {linear_term("x") + smooth_term("x", five), true},
      {linear_term("z") + smooth_term("x", five), false},
      {linear_term("x") + smooth_term("x", first), false},
      {linear_term("x").hold("x", 1.0) + smooth_term("x", five), false},
      {smooth_term("x", five) + smooth_term("x", {.basis = smooth_basis::legendre, .dimension = 4}), true},
      {smooth_term("x", five) + smooth_term("z", five) + surface("x", "z"), true},
      {smooth_term("x", five) + smooth_term("z", five) + surface("x", "z", four_first, four_first), false},
      {smooth_term("x", first) + smooth_term("z", first) + surface("x", "z"), false},
      {smooth_term("x", five) + surface("x", "z"), true},
      {smooth_term("x", five) + surface("x", "z", four_first, four), false},
      {smooth_term("z", five) + surface("x", "z", four_first, four), true},
      {linear_term({"x", "z"}) + surface("x", "z"), true},
      {surface("x", "z") + surface("x", "w"), true},
      {surface("x", "z", four_first, four) + surface("x", "w", four_first, four), false},
      {smooth_term("x", five) + smooth_term("z", five) + smooth_term("w", five), false},
  });
}

TEST_CASE("identify: smooths by a factor or by a number against the matrix of the fit") {
  compare_with_matrix({
      {linear_term("x") + smooth_term("x", five_by_g), true},
      {smooth_term("x", five) + smooth_term("x", five_by_g), true},
      {smooth_term("x", five) + smooth_term("x", first_by_g), false},
      {smooth_term("x", first) + smooth_term("x", five_by_g), false},
      {linear_term("g") + smooth_term("x", five_by_g), false},
      {linear_term("z") + smooth_term("x", five_by_z), false},
      {linear_term("x") + smooth_term("x", five_by_z), false},
      {smooth_term("x", five) + smooth_term("x", five_by_z), false},
      {smooth_term("z", five) + smooth_term("x", five_by_z), true},
      {smooth_term("z", first) + smooth_term("x", five_by_z), false},
      {smooth_term("x", five_by_z) + smooth_term("z", {.dimension = 5, .by = "x"}), true},
      {smooth_term("x", five_by_z) + smooth_term("w", five_by_z), false},
      {smooth_term("x", {.dimension = 5, .penalty = derivative_penalty(3)}) +
           smooth_term("x", {.dimension = 5, .penalty = derivative_penalty(2), .by = "x"}), true},
      {linear_term("x") + smooth_term("x", {.dimension = 5, .by = "x"}), false},
      {surface("x", "z") + smooth_term("x", five_by_z), true},
  });
}

TEST_CASE("identify: periodic bases, waves and few values against the matrix of the fit") {
  const auto fourier = [](lm::smooth_penalty p, int dimension, std::string by = {}) {
    return smooth_term("x", {.basis = smooth_basis::fourier, .dimension = dimension, .penalty = p, .period = 1.0, .by = by});
  };
  compare_with_matrix({
      {linear_term("x") + smooth_term("x", {.basis = smooth_basis::cyclic, .dimension = 6, .period = 1.0}), false},
      {smooth_term("x", five) + fourier(lm::harmonic_penalty(1.0), 7), false},
      {fourier(lm::harmonic_penalty(1.0), 7) + fourier(lm::oscillator_penalty(1.0), 5), true},
      {fourier(lm::harmonic_penalty(1.0), 7) + fourier(lm::harmonic_penalty(1.0), 7, "g"), true},
      {fourier(lm::harmonic_penalty(1.0), 7) + fourier(lm::harmonic_penalty(0.5), 7), false},
      {fourier(lm::harmonic_penalty(1.0, 2), 7) + fourier(lm::harmonic_penalty(0.5), 5), true},
      {smooth_term("two", five), false},
      {smooth_term("two", {.dimension = 5, .penalty = derivative_penalty(3)}), true},
      {smooth_term("x_one", five), false},
      // without an effect of g the line of the level `a` is that level's mean
      {smooth_term("x_one", five_by_g), false},
      {linear_term("g") + smooth_term("x_one", five_by_g), true},
      {linear_term("g") + smooth_term("x_one", first_by_g), false},
      {smooth_term("x_one", {.dimension = 5, .penalty = derivative_penalty(3), .by = "g"}), true},
  });
}

TEST_CASE("identify: a value that two equations read, against the matrix of the fit") {
  const lm::term_sum one = intercept_term(), x = linear_term("x"), z = linear_term("z"), s = smooth_term("x", five);
  const reader itself = [](const lm::term_sum& eta) { return eta; }, constant = [&](const lm::term_sum&) { return one; };
  const auto beside = [](const lm::term_sum& terms) -> reader {
    return [terms](const lm::term_sum& eta) { return terms + eta; };
  };
  compare_with_matrix(std::vector<compared_model>{
      {reading(one + x, itself, beside(one + s)), false},
      {reading(x, constant, beside(one + s)), true},
      {reading(one + s, itself, beside(x)), false},
      {reading(s, beside(one + x), beside(one + x)), true},
      {reading(s, beside(one), beside(one + x)), false},
      // the same curve in the equation and in the value
      {reading(one + s, itself, beside(s)), false},
      {reading(s, constant, beside(one + s)), true},
      // some functions of a surface, and a line that all the levels share
      {reading(surface("x", "z"), beside(one), beside(one + x + z)), false},
      {reading(surface("x", "z"), constant, beside(one + x + z)), true},
      {reading(surface("x", "z"), beside(one + x), beside(one + x + z)), true},
      {reading(smooth_term("x", five_by_g), beside(one + linear_term("g")), beside(one + x + linear_term("g"))), false},
      {reading(smooth_term("x", five_by_g), constant, beside(one + x + linear_term("g"))), true},
  });
}

TEST_CASE("identify: what is said of a term that comes from a value") {
  const std::string apart = ", and the other equations do not tell the coefficients apart. ";
  const lm::term_sum one = intercept_term();
  const reader constant = [&](const lm::term_sum&) { return one; };
  const auto beside = [&](const lm::model_term& t) -> reader { return [=](const lm::term_sum& eta) { return one + t + eta; }; };
  check_error(reading(linear_term("x"), constant, beside(smooth_term("x"))), code::not_identified,
              "parameter `sigma`: `x` enters more than once without a penalty, in `smooth(x)`, `linear(x)` of `eta`" + apart +
                  "Take `x` out of `linear(x)` of `eta`, or give the smooths a penalty on the derivative of order 1, in each "
                  "margin of a surface: it leaves only the constant of a curve without a penalty");
  check_error(reading(smooth_term("x"), constant, beside(smooth_term("x"))), code::not_identified,
              "parameter `sigma`: `smooth(x)` and `smooth(x)` of `eta` are the same smooth: the data cannot divide the curve "
              "between them. Keep one of them");
  const lm::term_sum levels = random_term("g");
  check_error(reading(levels, constant, beside(random_term("g"))), code::not_identified,
              "parameter `sigma`: `random(g)` and `random(g)` of `eta` both give each level of `g` an effect that multiplies "
              "`1`, with the same law: the data cannot divide the variance between them. Keep `1` in one of them");
  check_valid(reading(levels, [&](const lm::term_sum& eta) { return one + eta; }, beside(random_term("g"))));
}

TEST_CASE("identify: what is said") {
  const std::string at = "parameter `mu`: ";
  const std::string remedy =
      " the smooths a penalty on the derivative of order 1, in each margin of a surface: it leaves only the constant of a "
      "curve without a "
      "penalty";
  const std::string others =
      " the smooths among the others a penalty on the derivative of order 1, in each margin of a surface: it leaves only the "
      "constant of a "
      "curve without a penalty";
  const auto place = check_error(gaussian(intercept_term() + linear_term({"x", "z"}) + smooth_term("x")), code::not_identified,
                                 at + "`x` enters more than once without a penalty, in `linear(x, z)`, `smooth(x)`. "
                                      "Take `x` out of `linear(x, z)`, or give" + remedy);
  CHECK(place.parameter == "mu");
  check_error(gaussian(tensor_smooth_term({"x", "z"}) + tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 4}, {}}})),
              code::not_identified,
              at + "`x`, `x` * `z`, `z` enter more than once without a penalty, in `tensor_smooth(x, z)`, "
                   "`tensor_smooth(x, z)`. Leave them to one term, and give" + others);
  check_error(gaussian(smooth_term("x", {.penalty = derivative_penalty(3)}) + smooth_term("x", {.penalty = derivative_penalty(4)})),
              code::not_identified,
              at + "`x`, `x`^2 enter more than once without a penalty, in `smooth(x)`, `smooth(x)`. "
                   "Leave them to one term, and give" + others);
  check_error(gaussian(smooth_term("x") + smooth_term("x", {.hyper = {{"smoothing", lm::hold_value(2.0)}}})),
              code::not_identified,
              at + "`smooth(x)` and `smooth(x)` are the same smooth: the data cannot divide the curve between them. "
                   "Keep one of them");
  check_error(gaussian(intercept_term() + random_term("g", {"1", "x"}) + random_term("g")), code::not_identified,
              at + "`random(g: 1, x)` and `random(g)` both give each level of `g` an effect that multiplies `1`, with the same "
                   "law: the data cannot divide the variance between them. Keep `1` in one of them");
  auto t = lower_test::small_table();
  t.add_column("still", numbers{4, 4, 1, 2, 3, 5});
  const auto level = check_error(gaussian(intercept_term() + linear_term("g") + smooth_term("still", {.by = "g"})), t, code::not_identified,
                                 "parameter `mu`, term `smooth(still, by = g)`: column `still` has 1 value in the level `a` of "
                                 "`g`, and a curve whose penalty is on the derivative of order 2 needs at least 2. "
                                 "Penalize its derivative of order 1 instead");
  CHECK(level.column == "still");
  CHECK(level.level == "a");
  // without an effect of `g` one value is enough for the slope of a level, unless it is the mean of all the rows
  t.add_column("central", numbers{3, 3, 1, 2, 4, 5});
  t.add_column("beside", numbers{3, 3, 1, 2, 4, 6});
  check_valid(gaussian(intercept_term() + smooth_term("beside", {.by = "g"})), t);
  check_error(gaussian(intercept_term() + smooth_term("central", {.by = "g"})), t, code::not_identified,
              "parameter `mu`, term `smooth(central, by = g)`: column `central` has 1 value in the level `a` of `g`, and a curve "
              "whose penalty is on the derivative of order 2 needs at least 2. Penalize its derivative of order 1 instead");
  t.add_column("switch", numbers{1, 1, 0, 0, 0, 0});
  check_error(gaussian(intercept_term() + smooth_term("still", {.by = "switch"})), t, code::not_identified,
              "parameter `mu`, term `smooth(still, by = switch)`: column `still` has 1 value where `switch` is not zero, and a "
              "curve whose penalty is on the derivative of order 2 needs at least 2. Penalize its derivative of order 1 "
              "instead");
}

TEST_CASE("identify: what is accepted, and what is found without data and through values") {
  check_valid(gaussian(intercept_term() + linear_term("x") + random_term("g", {"1", "x"})));
  check_valid(gaussian(intercept_term() + random_term("g") + random_term("g", {"x"}) + random_term("h")));
  check_valid(gaussian(intercept_term() + random_term("g") + random_term("g", {"1"}, {.law = lm::mvstudent_distrib()})));
  check_valid(gaussian(intercept_term() + linear_term("x") + smooth_term("x").hold(0.0)));

  const auto text = [](const lm::model_description& m) -> std::string {
    try {
      lm::validate(m);
    } catch (const lm::model_validation_error& e) {
      return e.errors().size() == 1 ? e.sentence() : "several";
    }
    return "";
  };
  CHECK(text(gaussian(linear_term("x") + smooth_term("x"))) ==
        "parameter `mu`: `x` enters more than once without a penalty, in `linear(x)`, `smooth(x)`");
  // without data nothing says whether `g` is a factor
  CHECK(text(gaussian(linear_term("x") + smooth_term("x", {.by = "g"}))) == "");

  // two parameters may have the same function, and a value that is read twice has one set of coefficients
  lm::model_description m;
  const auto eta = m.value("eta", smooth_term("x"));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = intercept_term() + eta;
  m.parameter("sigma") = intercept_term() + linear_term("x");
  CHECK(text(m) == "");
  m.parameter("sigma") = intercept_term() + linear_term("x") + eta;
  CHECK(text(m) == "");  // the mean has the smooth without the column
  m.parameter("mu") = intercept_term();
  CHECK(text(m) == "parameter `sigma`: `x` enters more than once without a penalty, in `linear(x)`, `smooth(x)` of `eta`, "
                   "and the other equations do not tell the coefficients apart");
}
