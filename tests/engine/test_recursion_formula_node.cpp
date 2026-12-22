// Tests of recursive row models with formula nodes replacing log-link nodes:
// gas(1, 1) Student t with group effect, scaled-score Student t and gamma models, and
// crossed-panel gas(1, 1) Student t, up to outer order 4.

#include <doctest/doctest.h>

#include "formula_models.hpp"
#include "recursion_models.hpp"

#include <cmath>
#include <vector>

namespace recursion_formula_node_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using namespace engine_test;
using namespace formula_node_test;

constexpr double bound_recursion = 5e-15;  // equal on gcc

namespace {

std::vector<double> perturbed(std::vector<double> x) {
  for (std::size_t j = 0; j < x.size(); ++j) x[j] += 0.05 * std::sin(0.7 * static_cast<double>(j + 1));
  return x;
}

}  // namespace

TEST_CASE("engine: recursion with formula nodes") {
  {
    std::vector<double> truth;
    const auto s = gas_simulated_spec(6, 40, true, 11u, &truth);
    check_twin<recursive_distribs>("gas_t", s, 2, perturbed(truth), 4, true, bound_recursion, false);
  }
  {
    std::vector<double> truth;
    const auto s = score_simulated_spec("t", 6, 40, 1.0, 23u, &truth);
    check_twin<recursive_distribs>("score_t", s, 2, perturbed(truth), 4, true, bound_recursion, false);
  }
  {
    std::vector<double> truth;
    const auto s = score_simulated_spec("gamma", 6, 40, 1.0, 29u, &truth);
    check_twin<only_distrib<ld::gamma1_distrib>>("score_gamma", s, 2, perturbed(truth), 4, true, bound_recursion,
                                                 false);
  }
  {
    std::vector<double> truth;
    const auto s = gas_crossed_spec(10, 20, 3, 10, true, 47u, &truth);
    check_twin<recursive_distribs>("gas_crossed", s, 2, perturbed(truth), 4, true, bound_recursion, false);
  }
}

}  // namespace recursion_formula_node_test
