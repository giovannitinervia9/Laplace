// A one-factor Gaussian fit whose 6 variables have standard deviations from 1 to 1000: the Hessian is indefinite on the way,
// and a step bounded at 1 in the raw parameters ends on the budget of iterations (optimizers/newton.hpp).
#include "vector_start_scales.hpp"

#include <laplace/pdmat/factor_analytic.hpp>

namespace {
namespace lp = laplace::pdmat;
using gaussian_factor = laplace::distrib::mvgaussian1_distrib<lp::factor_analytic_pdmat>;
}  // namespace

TEST_CASE("engine: one factor over variables in different units needs the growing bound of a modified step") {
  using namespace start_scales_test;
  using list = le::distrib_list<gaussian_factor>;
  constexpr int n = 200, d = 6;
  std::mt19937_64 gen(20261226);
  std::normal_distribution<double> normal;
  sample raw, same_unit;
  double log_units = 0.0;
  for (int a = 0; a < d; ++a) log_units += n * std::log(std::pow(1e3, double(a) / (d - 1)));
  for (int i = 0; i < n; ++i) {
    const double x = normal(gen), common = normal(gen);
    raw.x.push_back(x), same_unit.x.push_back(x);
    for (int a = 0; a < d; ++a) {
      const double y = 0.4 + (0.5 - 0.3 * a) * x + 0.7 * common + 0.7 * normal(gen);
      same_unit.y.push_back(y), raw.y.push_back(std::pow(1e3, double(a) / (d - 1)) * y);
    }
  }
  const auto fit = [&](const sample& data, double growth) {
    const le::row_model m = make_model<gaussian_factor, false>(gaussian_factor(lp::factor_analytic_pdmat(d, 1)), data.y, data.x);
    le::row_model_objective<list> o(m, {});
    lo::newton_optimizer<> newton;
    newton.modified_step_growth = growth;
    return newton.run(o, vector_fit_test::vec(le::row_model_start_value<list>(m)));
  };
  const auto reference = fit(same_unit, 1.0), growing = fit(raw, lo::newton_optimizer<>{}.modified_step_growth), fixed = fit(raw, 1.0);
  MESSAGE("iterations: one unit ", reference.iterations, ", growing ", growing.iterations, ", fixed ", fixed.iterations,
          "; objective ", growing.value - log_units - reference.value);
  CHECK(lo::optimizer_succeeded(reference.status));
  CHECK(lo::optimizer_succeeded(growing.status));
  CHECK(std::abs(growing.value - log_units - reference.value) <= 1e-9 * std::abs(reference.value));
  CHECK(fixed.status == lo::optimizer_status::iteration_budget);
}
