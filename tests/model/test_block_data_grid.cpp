// grid_from_data(): the weakest penalty at which a block is zero, against values computed from the definition by
// tools/reference/model_selection.py and against the slope of the engine's penalties at zero, and what is refused.
#include "block_common.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>

#include "refusal_common.hpp"

using namespace block_test;
using code = lm::model_error_code;

namespace {

struct strongest_case {
  std::string gradient_of, law;
  int copies = 1;
  std::vector<double> natural, weights, gradient;
  double strongest = 0.0;
};

std::vector<double> numbers_of(const std::string& text) {
  std::vector<double> v;
  std::stringstream s(text);
  for (std::string one; std::getline(s, one, ';');) v.push_back(std::strtod(one.c_str(), nullptr));
  return v;
}

std::vector<strongest_case> read_cases() {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/model_strongest_value.csv");
  REQUIRE(f.good());
  std::vector<strongest_case> all;
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    std::stringstream s(line);
    std::vector<std::string> c;
    for (std::string one; std::getline(s, one, ',');) c.push_back(one);
    REQUIRE(c.size() == 7);
    all.push_back({c[0], c[1], std::stoi(c[2]), numbers_of(c[3]), numbers_of(c[4]), numbers_of(c[5]),
                   std::strtod(c[6].c_str(), nullptr)});
  }
  return all;
}

const lm::hyper_setting from_data = lm::candidate_values(lm::grid_from_data(5, 1e-2));

lm::distrib_description law_of(const strongest_case& c) {
  const auto held = [&](std::size_t k) { return lm::hold_value(c.natural[k]); };
  if (c.law == "lasso") return lm::lasso_law({.lambda = from_data});
  if (c.law == "elastic_net") return lm::elastic_net_law({.lambda = from_data, .alpha = held(1)});
  if (c.law == "scad") return lm::scad_law({.lambda = from_data, .a = held(1)});
  if (c.law == "mcp") return lm::mcp_law({.lambda = from_data, .gamma = held(1)});
  if (c.law == "group_lasso") return lm::group_lasso_law({.sigma = from_data});
  return lm::named_distrib(c.law).hyper(c.law == "laplace1" ? "sigma" : "lambda", from_data);
}

std::vector<std::vector<double>> copies_of(const strongest_case& c) {
  const std::size_t size = c.gradient.size() / static_cast<std::size_t>(c.copies);
  std::vector<std::vector<double>> g;
  for (std::size_t k = 0; k < c.gradient.size(); k += size)
    g.emplace_back(c.gradient.begin() + static_cast<std::ptrdiff_t>(k),
                   c.gradient.begin() + static_cast<std::ptrdiff_t>(k + size));
  return g;
}

}  // namespace

TEST_CASE("data grid: the strongest value against the definition, and the spacing") {
  const std::vector<strongest_case> cases = read_cases();
  REQUIRE(cases.size() == 42);
  double worst = 0.0;
  for (const strongest_case& c : cases) {
    CAPTURE(c.gradient_of);
    CAPTURE(c.law);
    const auto gradients = copies_of(c);
    const lm::block_law_table t = describe(law_of(c), static_cast<int>(gradients[0].size()), 0, c.weights);
    REQUIRE(t.hyperparameters.size() == c.natural.size());
    const std::vector<double> grid = lm::block_data_grid(t, gradients, c.natural);
    REQUIRE(grid.size() == 5);
    worst = std::fmax(worst, std::fabs(grid[0] / c.strongest - 1.0));
    const bool scale = c.law == "laplace1" || c.law == "group_lasso";
    CHECK(grid[4] / grid[0] == doctest::Approx(scale ? 1e2 : 1e-2).epsilon(1e-13));
    for (std::size_t k = 1; k < grid.size(); ++k)
      CHECK(grid[k] / grid[k - 1] == doctest::Approx(std::pow(10.0, scale ? 0.5 : -0.5)).epsilon(1e-13));
  }
  print_error("strongest value", worst);
  CHECK(worst <= 1e-15);
}

TEST_CASE("data grid: at the strongest value the engine's penalty rises from zero as fast as the log-likelihood") {
  const double step = 1e-7;
  for (const strongest_case& c : read_cases()) {
    CAPTURE(c.gradient_of);
    CAPTURE(c.law);
    const auto gradients = copies_of(c);
    const int d = static_cast<int>(gradients[0].size());
    const lm::block_law_table t = describe(law_of(c), d, 0, c.weights);
    std::vector<double> natural = c.natural;
    natural[0] = lm::block_data_grid(t, gradients, natural)[0];
    std::vector<int> coordinates(static_cast<std::size_t>(d));
    std::iota(coordinates.begin(), coordinates.end(), 0);
    const auto terms = lm::make_block_penalty_terms(t, {coordinates}, std::vector<int>(natural.size(), -1), natural);
    REQUIRE(terms.size() == 1);
    const auto penalty = terms[0].penalty->clone();
    penalty->set_theta(terms[0].theta_value.data());
    const std::vector<double> zero(static_cast<std::size_t>(d), 0.0);
    const double at_zero = penalty->value(zero.data());
    double steepest = -std::numeric_limits<double>::infinity();  // of the log-likelihood minus the penalty
    const auto try_direction = [&](std::vector<double> b, const std::vector<double>& g) {
      double rise = 0.0;
      for (std::size_t i = 0; i < b.size(); ++i) rise += g[i] * b[i], b[i] *= step;
      steepest = std::fmax(steepest, rise - (penalty->value(b.data()) - at_zero) / step);
    };
    for (const std::vector<double>& g : gradients) {
      double norm = 0.0;
      for (const double v : g) norm = std::hypot(norm, v);
      std::vector<double> along = g;
      for (double& v : along) v /= norm;
      try_direction(along, g);
      for (std::size_t i = 0; i < g.size(); ++i) {
        std::vector<double> one = zero;
        one[i] = g[i] < 0.0 ? -1.0 : 1.0;
        try_direction(one, g);
      }
    }
    // the elastic net has curvature lambda (1 - alpha) at zero, which a step of 1e-7 sees
    CHECK(std::fabs(steepest) <= 1e-6 * std::fmax(1.0, natural[0]));
  }
}

TEST_CASE("data grid: before the data are read the strength starts at 1") {
  const std::vector<double> sd = {0.2, 0.2, 0.2};
  CHECK(lm::block_start_values(describe(lm::lasso_law({.lambda = from_data}), 3), sd) == std::vector<double>{0.0});
}

TEST_CASE("data grid: laws and hyperparameters that take none") {
  const auto refused = [](const std::string& who, const std::string& why, const lm::block_description& block) {
    check_refused(code::not_applicable, "",
                  who + " takes no grid from the data: " + why + ". Give the candidates as numbers",
                  [&] { lm::describe_block_law(block); });
  };
  const lm::hyper_setting one = lm::hold_value(1.0), half = lm::hold_value(0.5);
  const std::string no_strength = "no strength of this law sets the coefficients to zero";
  refused("`sigma` of `ridge`", no_strength, {{lm::ridge_law({.sigma = from_data})}, labels(3)});
  refused("`sigma` of `powerexp`", no_strength,
          {{lm::named_distrib("powerexp").hyper("sigma", from_data).hyper("p", one)}, labels(3)});
  refused("`alpha` of `elastic_net`", "it is not the strength of the law, which is `lambda`",
          {{lm::elastic_net_law({.lambda = one, .alpha = from_data})}, labels(3)});
  refused("`lambda` of `lasso`", "the law is on differences, and does not set the coefficients to zero",
          {{lm::lasso_law({.lambda = from_data})}, labels(3), 1});
  refused("`sigma` of `laplace1`", "the law is centred at a value that is not zero",
          {{lm::named_distrib("laplace1").hyper("sigma", from_data).hold("mu", 0.5)}, labels(3)});
  refused("`a.lambda` of `lasso`", "each coordinate of the block has a law of its own",
          {{lm::lasso_law({.lambda = from_data}), lm::lasso_law({.lambda = half})}, labels(2)});
}

TEST_CASE("data grid: what the computation refuses") {
  const lm::block_law_table t = describe(lm::lasso_law({.lambda = from_data}), 2);
  const auto refused = [](code c, const std::string& text, const lm::block_law_table& table,
                          const std::vector<std::vector<double>>& g, const std::vector<double>& natural) {
    check_refused(c, "", text, [&] { lm::block_data_grid(table, g, natural); });
  };
  refused(code::not_applicable, "block_data_grid: no hyperparameter has a grid from the data",
          describe(lm::lasso_law({.lambda = lm::hold_value(1.0)}), 2), {{1.0, 2.0}}, {1.0});
  refused(code::length_mismatch, "block_data_grid: 2 values for 1 hyperparameters", t, {{1.0, 2.0}}, {1.0, 1.0});
  refused(code::length_mismatch, "block_data_grid: 3 derivatives for 2 coordinates", t, {{1.0, 2.0, 3.0}}, {1.0});
  refused(code::invalid_number, "block_data_grid: a derivative is not finite", t, {{1.0, std::nan("")}}, {1.0});
  refused(code::not_applicable,
          "`lambda` takes no grid from the data: with every coefficient at zero the log-likelihood has no slope in them, and "
          "any strength leaves them there. Give the candidates as numbers",
          t, {{0.0, 0.0}}, {1.0});
}
