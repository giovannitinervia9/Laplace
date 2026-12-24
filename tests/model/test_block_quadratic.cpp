// The Gaussian whose precision is a weighted sum of given matrices, the structures of the levels of a grouping that
// lower to it or to differences, the group lasso, one law per coordinate, and what a term keeps of its arguments.
#include "block_common.hpp"

#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/pdmat/weighted_sum.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>
#include <laplace/penalty/linear_map_penalty.hpp>

using namespace block_test;
namespace ld = laplace::distrib;
namespace lpd = laplace::pdmat;

namespace {

const double log_two_pi = 1.8378770664093453;

// D'D for the differences of order 1 of d numbers, and the identity
lm::block_matrix first_differences(int d) {
  lm::block_matrix m{d, std::vector<double>(static_cast<std::size_t>(d * d), 0.0)};
  for (int i = 0; i + 1 < d; ++i)
    for (const auto& [r, c, v] : {std::tuple{i, i, 1.0}, {i + 1, i + 1, 1.0}, {i, i + 1, -1.0}, {i + 1, i, -1.0}})
      m.entries[static_cast<std::size_t>(r * d + c)] += v;
  return m;
}
lm::block_matrix identity(int d) {
  lm::block_matrix m{d, std::vector<double>(static_cast<std::size_t>(d * d), 0.0)};
  for (int i = 0; i < d; ++i) m.entries[static_cast<std::size_t>(i * d + i)] = 1.0;
  return m;
}

lpen::distrib_penalty<ld::mvgaussian2_distrib<lpd::weighted_sum_psdmat>> by_hand(const std::vector<lm::block_matrix>& ms) {
  std::vector<Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>> views;
  for (const lm::block_matrix& m : ms) {
    views.emplace_back("m", m.size, m.size);
    for (int i = 0; i < m.size; ++i)
      for (int j = 0; j < m.size; ++j) views.back()(i, j) = m.entries[static_cast<std::size_t>(i * m.size + j)];
  }
  using law = ld::mvgaussian2_distrib<lpd::weighted_sum_psdmat>;
  return lpen::distrib_penalty<law>(law(lpd::weighted_sum_psdmat(views)));
}

double gaussian(double r, double sd) { return 0.5 * r * r / (sd * sd) + std::log(sd) + 0.5 * log_two_pi; }

double held_value(const lm::block_law_table& t, const std::vector<double>& natural, const std::vector<double>& beta,
                  const std::vector<lm::block_matrix>& matrices = {}) {
  std::vector<int> c(beta.size());
  std::iota(c.begin(), c.end(), 0);
  const auto terms =
      lm::make_block_penalty_terms(t, {c}, std::vector<int>(natural.size(), -1), natural, matrices);
  double sum = 0.0;
  for (const auto& term : terms) {
    std::vector<double> own;
    for (const int k : term.replicates[0]) own.push_back(beta[static_cast<std::size_t>(k)]);
    sum += evaluate(term, engine_theta(t, term, {}), own).value;
  }
  return sum;
}

}  // namespace

TEST_CASE("block laws: a quadratic penalty with one and with two matrices") {
  const int d = 5;
  const auto one = lm::describe_block_law({{lm::quadratic_law("S")}, labels(d)});
  REQUIRE(one.hyperparameters.size() == 1);
  CHECK(one.hyperparameters[0].name == "lambda");
  CHECK(one.matrices == 1);
  check_against_type("quadratic, one matrix", one, by_hand({first_differences(d)}), {first_differences(d)});

  lm::block_description block{{lm::quadratic_law("S")}, labels(d)};
  block.matrices = 2;
  const auto two = lm::describe_block_law(block);
  REQUIRE(two.hyperparameters.size() == 2);
  CHECK(two.hyperparameters[1].name == "lambda[2]");
  CHECK(two.hyperparameters[1].bare_name == "lambda");
  check_against_type("quadratic, two matrices", two, by_hand({first_differences(d), identity(d)}),
                     {first_differences(d), identity(d)});
}

TEST_CASE("block laws: a known precision has the scale of its coefficients as hyperparameter") {
  const auto t = describe(lm::mvgaussian_distrib(lm::known_precision("K")), 3);
  REQUIRE(t.hyperparameters.size() == 1);
  CHECK(t.hyperparameters[0].name == "sd");
  const std::vector<double> beta = {0.4, -1.1, 0.3};
  double expected = 0.0;
  for (const double b : beta) expected += gaussian(b, 0.7);
  CHECK(held_value(t, {0.7}, beta, {identity(3)}) == doctest::Approx(expected).epsilon(1e-14));
  // the same number through an outer coordinate, whose free value is the logarithm of the scale
  const auto terms = lm::make_block_penalty_terms(t, {{0, 1, 2}}, {0}, {0.0}, {identity(3)});
  const auto theta = engine_theta(t, terms[0], {std::log(0.7)});
  CHECK(evaluate(terms[0], theta, beta).value == doctest::Approx(expected).epsilon(1e-14));
}

TEST_CASE("block laws: a random walk is a Gaussian on the differences") {
  const std::vector<double> beta = {0.2, 0.5, -0.3, 0.9, 1.0};
  using one = ld::univariate_as_multivariate<ld::gaussian1_distrib>;
  using product = ld::independent_product_distrib<one>;
  const auto t = describe(lm::mvgaussian_distrib(lm::random_walk_structure(2)), 5);
  CHECK(t.difference_order == 2);
  REQUIRE(t.hyperparameters.size() == 1);
  CHECK(t.hyperparameters[0].name == "sd");
  check_against_type("random walk of order 2", t,
                     lpen::linear_map_penalty(
                         lpen::distrib_penalty<product>(product(ld::independent_product_component<one>{one{}, 3, 1})),
                         lpen::difference_map<2>(5)));
}

TEST_CASE("block laws: the group lasso is the norm over twice sigma") {
  const auto t = describe(lm::named_distrib("group_lasso").hold("sigma", 0.8), 3);
  REQUIRE(t.hyperparameters.size() == 1);
  CHECK(t.hyperparameters[0].name == "sigma");
  const std::vector<double> x = {0.3, -0.4, 1.2}, y = {1.0, 2.0, -2.0};
  const auto norm = [](const std::vector<double>& v) { return std::hypot(v[0], v[1], v[2]); };
  CHECK(held_value(t, {0.8}, x) - held_value(t, {0.8}, y) == doctest::Approx((norm(x) - norm(y)) / 1.6).epsilon(1e-13));
}

TEST_CASE("block laws: one law per coordinate") {
  lm::distrib_description heavy = lm::named_distrib("laplace1");
  heavy.hold("sigma", 0.5).hold("mu", 0.25);
  const auto t = lm::describe_block_law({{lm::named_distrib("gaussian1"), heavy}, {"x", "z"}, 0, {2.0, 3.0}});
  REQUIRE(t.hyperparameters.size() == 2);
  CHECK(t.hyperparameters[0].name == "x.sigma");
  CHECK(t.hyperparameters[1].name == "z.sigma");
  CHECK(t.hyperparameters[1].law == 1);
  const auto terms = lm::make_block_penalty_terms(t, {{4, 7}, {5, 8}}, {0, -1}, {0.0, 0.5});
  REQUIRE(terms.size() == 2);
  CHECK(terms[1].replicates == std::vector<std::vector<int>>{{7}, {8}});
  CHECK(terms[0].penalty->kinks() == lpen::penalty_kink_geometry::none);
  CHECK(terms[1].penalty->kinks() == lpen::penalty_kink_geometry::per_coordinate);
  // the density of a coefficient is that of the law at weight times coefficient, times the weight
  const double expected = gaussian(2.0 * 0.6, 1.3) - std::log(2.0) + std::fabs(3.0 * -0.2 - 0.25) / 0.5 +
                          std::log(2.0 * 0.5) - std::log(3.0);
  CHECK(held_value(t, {1.3, 0.5}, {0.6, -0.2}) == doctest::Approx(expected).epsilon(1e-14));
}

TEST_CASE("block laws: the copy of a penalty owns its location and weights") {
  std::vector<le::penalty_term> terms;
  {
    lm::distrib_description law = lm::named_distrib("gaussian1");
    law.hold("mu", 0.5);
    const auto t = describe(law, 2, 0, {2.0, 4.0});
    terms = lm::make_block_penalty_terms(t, {{0, 1}}, {-1}, {1.5});
  }
  const double expected = gaussian(2.0 * 0.6 - 0.5, 1.5) + gaussian(4.0 * -0.3 - 0.5, 1.5) - std::log(8.0);
  CHECK(evaluate(terms[0], terms[0].theta_value, {0.6, -0.3}).value == doctest::Approx(expected).epsilon(1e-14));
  // the copy outlives the term, and its own copy outlives it
  const std::vector<double> theta = terms[0].theta_value, beta = {0.6, -0.3};
  auto copy = terms[0].penalty->clone();
  terms.clear();
  copy = copy->clone();
  const std::vector<double> reuse(2, 1e6);  // likely to take the place of numbers that were freed
  copy->set_theta(theta.data());
  CHECK(copy->value(beta.data()) == doctest::Approx(expected).epsilon(1e-14));
  CHECK(reuse[0] == 1e6);

  lm::distrib_description joint = lm::mvgaussian_distrib(lm::diagonal_structure());
  joint.hold("mu", 1.0).hold("b.mu", -2.0);
  const auto t = describe(joint, 2);
  CHECK(t.laws[0].location == std::vector<double>{1.0, -2.0});
  CHECK(held_value(t, {0.5, 2.0}, {0.3, 0.1}) ==
        doctest::Approx(gaussian(0.3 - 1.0, 0.5) + gaussian(0.1 + 2.0, 2.0)).epsilon(1e-14));
}
