// The value of a gamma effect from its normal score: the tails of its law, and the exact mean of exp(b).
#include "fit_common.hpp"

#include <laplace/distrib/log_gamma1.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/block_penalties.hpp>

#include <cmath>
#include <numbers>
#include <string>

using namespace fit_test;

TEST_CASE("gamma effects: the value of a normal score") {
  for (const double phi : {0.01, 0.1, 0.5, 1.0, 2.0, 10.0})
    for (const double m : {0.0, std::log(2.0)}) {
      const std::string label = "phi " + std::to_string(phi);
      const laplace::distrib::log_gamma1_distrib law{m, phi};
      for (const double z : {-35.0, -12.0, -6.0, -2.0, -0.3, 0.0, 0.3, 2.0, 6.0, 12.0, 35.0}) {
        const double b = lm::effect_quantile("log_gamma1", m, {phi}, z);
        check_close(label + " z " + std::to_string(z), z <= 0.0 ? law.log_cdf(b) : law.log_ccdf(b),
                    laplace::math::log_Phi(-std::fabs(z)), 1e-13);
      }
      // the mean of exp(b) is exp(m), by the trapezoidal rule in the score
      double mean = 0.0;
      for (int k = -1400; k <= 1400; ++k) {
        const double z = 0.01 * k;
        mean += 0.01 * std::exp(lm::effect_quantile("log_gamma1", m, {phi}, z) - 0.5 * z * z);
      }
      check_close(label + " mean", mean / std::sqrt(2.0 * std::numbers::pi), std::exp(m), 1e-13);
    }
}
