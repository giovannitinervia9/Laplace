// lower_penalties(), smooths and penalized terms: against penalties written by hand with the engine's types.
#include "../engine/engine_models.hpp"
#include "penalty_common.hpp"

#include <laplace/penalty/nonconvex_penalty.hpp>

using namespace penalty_test;
namespace et = engine_test;

namespace {

lm::distrib_description held(lm::distrib_description law, const std::string& name, double value) {
  law.hyper(name, lm::hold_value(value));
  return law;
}

lm::data_table six_columns() {
  lm::data_table t = small_table();
  numbers m(6 * 6);
  for (std::size_t k = 0; k < m.size(); ++k) m[k] = std::cos(2.1 * static_cast<double>(k * k) + 0.3);
  t.add_matrix("W", std::move(m), 6, 6, lm::matrix_order::row_major);
  return t;
}

double norm_of(const numbers& x, const std::vector<int>& c) {
  double s = 0.0;
  for (const int k : c) s += x[static_cast<std::size_t>(k)] * x[static_cast<std::size_t>(k)];
  return std::sqrt(s);
}

}  // namespace

TEST_CASE("lowered penalties: a smooth, against the improper Gaussian of the engine's tests") {
  const auto d = gaussian(lm::intercept_term() + lm::smooth_term("x", {.dimension = 5}));
  const auto low = lowered(d);
  const auto p = lm::lower_penalties(d, small_table(), low);
  REQUIRE(low.smooths.size() == 1);
  CHECK(coordinate_names(p) == labels{"lambda"});
  const lm::lowered_smooth& s = low.smooths[0];
  check_same_penalty("a smooth", terms_at(p, {2.5}), low.coordinates.size(),
                     {et::smooth_prior(s.first, s.columns, s.penalty.at(0), -1, std::log(2.5))});
}

TEST_CASE("lowered penalties: a smooth of a value, against the improper Gaussian of the engine's tests") {
  for (const auto basis : {lm::smooth_basis::bspline, lm::smooth_basis::legendre}) {
    const lm::smooth_of_term_options o{.basis = basis, .dimension = 6, .range = lm::value_range{1.0, 6.0}};
    const auto d = gaussian(lm::smooth_of_term(lm::linear_term("x"), o));
    const auto low = lowered(d);
    const auto p = lm::lower_penalties(d, small_table(), low);
    REQUIRE(low.smooths.size() == 1);
    REQUIRE(p.blocks.size() == 1);
    CHECK(coordinate_names(p) == labels{"lambda"});
    const lm::lowered_smooth& s = low.smooths[0];
    CHECK(p.blocks[0].replicates == std::vector<std::vector<int>>{{2, 3, 4, 5, 6, 7}});
    const auto by_hand = [&](const numbers& x) {
      return sum_of({et::smooth_prior(s.first, s.columns, s.penalty.at(0), -1, std::log(2.5))}, x);
    };
    // The largest entry of the Legendre matrix is some hundred times the smallest number of the gradient, and the two sides
    // round apart: from the factor of the matrix here, from the matrix there. Measured 4.4e-14, and 1.9e-15 for the splines.
    check_same_penalty("a smooth of a value", terms_at(p, {2.5}), low.coordinates.size(), by_hand,
                       basis == lm::smooth_basis::legendre ? 2e-13 : 1e-14);
  }
}

TEST_CASE("lowered penalties: the smoothing parameter of two smooths of a value, and of one that is read twice") {
  const auto curve = [](const char* column, lm::hyper_settings hyper) {
    return lm::smooth_of_term(lm::linear_term(column),
                              {.dimension = 5, .range = lm::value_range{-2.0, 7.0}, .hyper = std::move(hyper)});
  };
  const auto two = [&](const lm::hyper_settings& hyper) {
    lm::model_description d = gaussian(curve("x", hyper));
    d.parameter("sigma") = curve("z", hyper);
    return penalties_of(d);
  };
  CHECK(two({}).blocks.size() == 2);
  CHECK(coordinate_names(two({})) == labels{"lambda", "lambda"});
  CHECK(two({{"lambda", lm::shared("both")}}).blocks.size() == 2);
  CHECK(coordinate_names(two({{"lambda", lm::shared("both")}})) == labels{"both"});
  CHECK(two({{"lambda", lm::hold_value(2.0)}}).coordinates.empty());

  lm::model_description d;
  const auto f = d.value("f", curve("x", {}));
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = f;
  d.parameter("sigma") = f;
  const auto once = penalties_of(d);
  CHECK(once.blocks.size() == 1);
  CHECK(coordinate_names(once) == labels{"lambda"});
}

#ifdef LAPLACE_TEST_HAS_FORMULA
// The coefficient held at zero stays in the block. At zero the penalty is that of the matrix without its row and column,
// up to a constant that does not depend on the smoothing parameter: both matrices have the same rank.
TEST_CASE("lowered penalties: a smooth of a value beside a constant") {
  const auto d = gaussian(lm::intercept_term() +
                          lm::smooth_of_term(lm::linear_term("z"), {.dimension = 6, .range = lm::value_range{-2.0, 2.0}}));
  const auto low = lowered(d);
  const auto p = lm::lower_penalties(d, small_table(), low);
  const lm::lowered_smooth& s = low.smooths.at(0);
  REQUIRE(low.held == std::vector<lm::held_coordinate>{{s.first + 5, 0.0}});
  REQUIRE(p.blocks.size() == 1);
  CHECK(p.blocks[0].replicates.at(0).size() == 6);
  CHECK(p.held.empty());
  numbers smaller;
  for (std::size_t j = 0; j < 5; ++j)
    for (std::size_t i = 0; i < 5; ++i) smaller.push_back(s.penalty.at(0)[i + 6 * j]);
  numbers x(low.coordinates.size());
  for (std::size_t k = 0; k < x.size(); ++k) x[k] = std::sin(1.3 * static_cast<double>(k) + 0.4);
  x[static_cast<std::size_t>(s.first + 5)] = 0.0;
  double constant = 0.0;
  for (const double lambda : {0.01, 2.5, 400.0}) {
    CAPTURE(lambda);
    const penalty_sum a = sum_of(terms_at(p, {lambda}), x);
    const penalty_sum b = sum_of({et::smooth_prior(s.first, 5, smaller, -1, std::log(lambda))}, x);
    if (lambda == 0.01) constant = a.value - b.value;
    CHECK(std::fabs(a.value - b.value - constant) <= 1e-12 * (1.0 + std::fabs(a.value)));
    for (int k = 0; k < 5; ++k) {
      const auto at = static_cast<std::size_t>(s.first + k);
      CHECK(relative(a.gradient[at], b.gradient[at]) <= 1e-13);
    }
  }
}
#endif

TEST_CASE("lowered penalties: the curves of a factor have a smoothing parameter each, or one that is shared") {
  const auto with = [](lm::hyper_settings hyper) {
    return gaussian(lm::intercept_term() +
                    lm::smooth_term("x", {.dimension = 4, .by = "h", .hyper = std::move(hyper)}));
  };
  const auto d = with({});
  const auto low = lowered(d);
  const auto p = lm::lower_penalties(d, small_table(), low);
  const lm::lowered_smooth& s = low.smooths.at(0);
  REQUIRE(p.blocks.size() == 2);
  CHECK(p.blocks[0].part == "h[u]");
  CHECK(p.blocks[1].part == "h[v]");
  CHECK(coordinate_names(p) == labels{"lambda", "lambda"});
  CHECK(decided(p, "Each of the 2 curves has a smoothing parameter of its own, unless its setting is shared."));
  check_same_penalty("two curves", terms_at(p, {2.5, 0.3}), low.coordinates.size(),
                     {et::smooth_prior(s.first, s.columns, s.penalty.at(0), -1, std::log(2.5)),
                      et::smooth_prior(s.first + s.columns, s.columns, s.penalty.at(0), -1, std::log(0.3))});
  CHECK(coordinate_names(penalties_of(with({{"lambda", lm::shared("both")}}))) == labels{"both"});
}

TEST_CASE("lowered penalties: a surface has a smoothing parameter per direction") {
  const auto d = gaussian(lm::intercept_term() +
                          lm::tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 4}, {.dimension = 5}}}));
  const auto low = lowered(d);
  const auto p = lm::lower_penalties(d, small_table(), low);
  const lm::lowered_smooth& s = low.smooths.at(0);
  REQUIRE(s.penalty.size() == 2);
  CHECK(coordinate_names(p) == labels{"lambda[1]", "lambda[2]"});
  // the gradient is the sum of the two matrices times the coefficients; the constant of the density is not compared
  const auto terms = terms_at(p, {2.0, 0.25});
  numbers x(low.coordinates.size());
  for (std::size_t k = 0; k < x.size(); ++k) x[k] = std::sin(1.1 * static_cast<double>(k));
  const penalty_sum e = sum_of(terms, x);
  const auto first = static_cast<std::size_t>(s.first), q = static_cast<std::size_t>(s.columns);
  for (std::size_t i = 0; i < q; ++i) {
    double g = 0.0;
    for (std::size_t j = 0; j < q; ++j) g += (2.0 * s.penalty[0][i + q * j] + 0.25 * s.penalty[1][i + q * j]) * x[first + j];
    CHECK(relative(e.gradient[first + i], g) <= 1e-12);
  }
}

TEST_CASE("lowered penalties: a lasso, its weights and a coefficient without a penalty") {
  const auto lasso = held(lm::named_distrib("laplace1"), "sigma", 0.4);
  const auto by_hand = [](std::vector<int> c, numbers scale) {
    return [c = std::move(c), scale = std::move(scale)](const numbers& x) {
      penalty_sum e{0.0, numbers(x.size(), 0.0)};
      for (std::size_t k = 0; k < c.size(); ++k) {
        const double b = x[static_cast<std::size_t>(c[k])];
        e.value += std::fabs(b) / scale[k];
      }
      return e;
    };
  };
  // the density is exp(-|b| / sigma) / (2 sigma)
  const double constant = std::log(0.8);
  const auto value = [&](const lm::lowered_penalties& p, const numbers& x) { return sum_of(terms_at(p, {}), x).value; };
  numbers x(8);
  for (std::size_t k = 0; k < x.size(); ++k) x[k] = std::sin(1.3 * static_cast<double>(k) + 0.4);

  const auto plain = penalties_of(gaussian(lm::intercept_term() + lm::penalized_term("W", lasso)), six_columns());
  CHECK(plain.blocks.at(0).replicates == std::vector<std::vector<int>>{{1, 2, 3, 4, 5, 6}});
  CHECK(relative(value(plain, x), by_hand({1, 2, 3, 4, 5, 6}, numbers(6, 0.4))(x).value + 6 * constant) <= 1e-14);

  const auto weighted = penalties_of(
      gaussian(lm::intercept_term() + lm::penalized_term("W", lasso, {.weights = {1.0, 2.0, 0.0, 0.5, 1.0, 4.0}})),
      six_columns());
  CHECK(weighted.blocks.at(0).replicates == std::vector<std::vector<int>>{{1, 2, 4, 5, 6}});
  CHECK(decided(weighted, "The coefficient of `W[3]` has weight 0 and no penalty."));
  // the constant of the density depends on no coefficient and on no hyperparameter that is estimated
  const numbers zero(8, 0.0);
  CHECK(relative(value(weighted, x) - value(weighted, zero),
                 by_hand({1, 2, 4, 5, 6}, {0.4, 0.2, 0.8, 0.4, 0.1})(x).value) <= 1e-14);
}

TEST_CASE("lowered penalties: a group lasso with groups of two sizes has one scale") {
  const auto with_groups = [](std::vector<int> groups) {
    const auto law = held(lm::group_lasso_law(), "sigma", 0.3);
    return penalties_of(gaussian(lm::intercept_term() + lm::penalized_term("W", law, {.groups = std::move(groups)})),
                        six_columns());
  };
  const auto p = with_groups({1, 2, 2, 1, 3, 3});
  REQUIRE(p.blocks.size() == 1);
  CHECK(p.blocks[0].replicates == std::vector<std::vector<int>>{{1, 4}, {2, 3}, {5, 6}});
  CHECK(p.blocks[0].replicate_labels == labels{"group[1]", "group[2]", "group[3]"});

  const auto two = with_groups({1, 2, 2, 1, 2, 3});
  REQUIRE(two.blocks.size() == 3);
  CHECK(two.blocks[2].part == "groups of 3");
  CHECK(two.blocks[2].replicates == std::vector<std::vector<int>>{{2, 3, 5}});
  const auto terms = terms_at(two, {});
  numbers x(8), zero(8, 0.0);
  for (std::size_t k = 0; k < x.size(); ++k) x[k] = std::sin(1.3 * static_cast<double>(k) + 0.4);
  const double norms = norm_of(x, {1, 4}) + norm_of(x, {2, 3, 5}) + norm_of(x, {6});
  CHECK(relative(sum_of(terms, x).value - sum_of(terms, zero).value, norms / 0.6) <= 1e-13);
}

TEST_CASE("lowered penalties: scad and a penalty on differences") {
  const auto scad = held(held(lm::scad_law(), "lambda", 0.8), "a", 3.7);
  const auto p = penalties_of(gaussian(lm::intercept_term() + lm::penalized_term("W", scad)), six_columns());
  check_same_penalty("scad", terms_at(p, {}), 8,
                     {le::make_penalty_term(laplace::penalty::scad_penalty{6}, {{1, 2, 3, 4, 5, 6}}, {-1, -1}, {0.8, 3.7})});

  const auto ridge = penalties_of(
      gaussian(lm::intercept_term() + lm::penalized_term("W", lm::ridge_law(), {.difference_order = 1})), six_columns());
  REQUIRE(ridge.coordinates.size() == 1);
  check_same_penalty("ridge on differences", terms_at(ridge, {0.7}), 8, [](const numbers& x) {
    penalty_sum e{0.0, numbers(x.size(), 0.0)};
    add_gaussian_differences(e, x, {1, 2, 3, 4, 5, 6}, 0.7);
    return e;
  });
}

TEST_CASE("lowered penalties: the constant of a law on differences") {
  // three coefficients: D D' = (2, -1; -1, 2), whose determinant is 2 * 2 - 1 = 3; for n coefficients it is n
  CHECK(difference_gram(3) == numbers{2.0, -1.0, -1.0, 2.0});
  for (const std::size_t n : {2, 3, 6})
    CHECK(relative(std::exp(log_determinant(difference_gram(n), n - 1)), static_cast<double>(n)) <= 1e-14);

  // two coefficients along (-1, 1) / sqrt(2), the direction that the law sees: exp(-penalty) integrates to one
  const auto p = penalties_of(
      gaussian(lm::intercept_term() + lm::penalized_term("X", lm::ridge_law(), {.difference_order = 1})));
  REQUIRE(p.blocks.at(0).replicates == std::vector<std::vector<int>>{{1, 2}});
  const auto terms = terms_at(p, {0.7});
  const double step = 0.05;
  double integral = 0.0;
  for (int k = -160; k <= 160; ++k) {
    const double z = step * k;
    integral += step * std::exp(-sum_of(terms, {0.0, -z / std::sqrt(2.0), z / std::sqrt(2.0), 0.0}).value);
  }
  CHECK(std::fabs(integral - 1.0) <= 1e-13);
}

TEST_CASE("lowered penalties: terms joined by a name have one copy of the law per column") {
  const auto term = [] { return lm::penalized_term("X", lm::mvgaussian_distrib()).joined("both"); };
  auto d = gaussian(lm::intercept_term() + term());
  d.parameter("sigma") = lm::intercept_term() + term();
  const auto p = penalties_of(d);
  REQUIRE(p.blocks.size() == 1);
  CHECK(p.blocks[0].owner == lm::block_owner_kind::joined_terms);
  CHECK(p.blocks[0].term == "both");
  CHECK(p.blocks[0].table.coordinates == labels{"mu", "sigma"});
  CHECK(p.blocks[0].replicates == std::vector<std::vector<int>>{{1, 4}, {2, 5}});
  CHECK(p.blocks[0].replicate_labels == labels{"X[1]", "X[2]"});
}
