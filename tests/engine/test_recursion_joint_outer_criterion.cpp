// Tests for the order-3 and order-4 outer passes and the Laplace marginal criterion of gas_joint
// recursive row models (Student t, nu = 5): mpmath reference (nested and crossed routes), central
// finite differences, K = 1 identity with gas_pq, nested vs crossed and scratch vs stack route
// agreement, and the marginal criterion against central differences on a simulated panel with a random intercept.
// Host code: the kernels are launched by the library's functions.
// This unit: the criterion of a gas_joint model on a simulated panel (distrib index 0, recursive_distribs).

#include "recursion_joint_outer_common.hpp"

using namespace joint_outer_test;

TEST_CASE("engine: gas_joint criterion against differences") {
  std::vector<double> x0;
  const auto s = joint_criterion_spec(&x0);
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  check_recursion_differences<recursive_distribs>("u=(log tau)", m, pen, hyper, {}, x0, {std::log(0.3)});
  check_recursion_differences<recursive_distribs>("u=(log tau, g0, g1)", m, pen, hyper, {2, 3}, x0, {std::log(0.3), -0.2, 0.25});
}


// The DAX-shaped model with the joint score I^(-d) s over (log sigma, log nu), d = 1 and 0.5
// (tools/reference/engine_recursive_joint_scaled.py)
