// Starting values of a Gaussian copula from the data: each component's law from its own column and
// correlations 0; the fit without x0 against the fit from the simulation's coefficients.
#include <doctest/doctest.h>

#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>

#include "copula_instances.hpp"
#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace lp = laplace::pdmat;

using copula_test_inst::copula_law;
using copula_test_inst::corr;
using precision_law = ld::elliptical_copula_distrib<ld::mvgaussian2_distrib<lp::unit_diagonal_inverse_pdmat<corr>>,
                                                    ld::gaussian1_distrib, ld::gamma1_distrib, ld::weibull_distrib>;

// Every parameter of the law has its own predictor with an intercept, coordinate p; the first parameter of
// component k reads x too, coordinate P + k. Laws of the list: 0 gaussian1 (identity, log), 1 gamma1 and
// 2 weibull (log, log). truth holds the P + d coordinates.
template <class Law>
le::row_model copula_model(const Law& law, const std::vector<double>& truth, int n, std::uint64_t seed) {
  const int d = law.dim(), P = law.param_size(0), M = law.margin_param_offset(d);
  std::mt19937_64 gen(seed);
  std::normal_distribution<double> normal;
  std::vector<double> x(n), y(static_cast<std::size_t>(n) * d), par(P), w(law.rng_scratch_size());
  const auto identity = [&](int p) { return p >= M || (p % 2 == 0 && law.margin[p / 2] == 0); };
  for (int i = 0; i < n; ++i) {
    x[i] = normal(gen);
    for (int p = 0; p < P; ++p) {
      const double eta = truth[p] + (p < M && p % 2 == 0 ? truth[P + p / 2] * x[i] : 0.0);
      par[p] = identity(p) ? eta : std::exp(eta);
    }
    law.rng(par.data(), seed, static_cast<std::uint64_t>(i), &y[static_cast<std::size_t>(i) * d], w.data());
  }
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = P;
  s.distrib = 0;
  s.response_dimension = d;
  s.y = y;
  s.n_global = P + d;
  for (int p = 0; p < P; ++p) {
    s.design.push_back(le::design_column(p, one, p));
    if (p < M && p % 2 == 0) s.design.push_back(le::design_column(p, x, P + p / 2));
    s.param_value.push_back(p);
    if (!identity(p)) {
      s.param_value.back() = P + static_cast<int>(s.nodes.size());
      s.nodes.push_back(engine_test::link_node(p));
    }
  }
  s.distrib_instance = le::make_row_distrib_instance(law);
  return le::build_row_model(s, P, 16);
}

lo::optimizer_vector to_vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

template <class Law>
void check_start(const char* name, const Law& law, const std::vector<double>& truth, int n, std::uint64_t seed) {
  using list = le::distrib_list<Law>;
  const int d = law.dim(), P = law.param_size(0), M = law.margin_param_offset(d);
  const le::row_model m = copula_model(law, truth, n, seed);

  // the start: each law's own on its column, through the link; correlations and slopes 0
  const std::vector<double> start = le::row_model_start_value<list>(m);
  REQUIRE(static_cast<int>(start.size()) == P + d);
  const auto rec = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.view.unit_record);
  for (int k = 0; k < d; ++k) {
    std::vector<double> column(n);
    for (int i = 0; i < n; ++i) column[i] = rec(i, k);
    const auto one = [&](const auto& proto) {
      const auto a = ld::distrib_param_values(ld::distrib_start_value(proto, column));
      const double first = law.margin[k] == 0 ? a[0] : std::log(a[0]);
      CHECK(std::abs(start[2 * k] - first) <= 1e-14 * (1.0 + std::abs(first)));
      CHECK(std::abs(start[2 * k + 1] - std::log(a[1])) <= 1e-14 * (1.0 + std::abs(std::log(a[1]))));
    };
    if (law.margin[k] == 0) one(ld::gaussian1_distrib{});
    if (law.margin[k] == 1) one(ld::gamma1_distrib{});
    if (law.margin[k] == 2) one(ld::weibull_distrib{});
  }
  for (int j = M; j < P + d; ++j) CHECK(start[j] == 0.0);

  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-8;
  le::row_model_objective<list, lo::dense_curvature_matrix> obj(m, {}, {}, le::row_curvature::observed);
  const auto ref = le::fit_inner(obj, to_vec(truth), nt);
  const auto fit = le::fit_inner(obj, nt);
  REQUIRE(lo::optimizer_succeeded(ref.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(fit.optimizer.status));
  double worst = 0.0;
  for (int j = 0; j < P + d; ++j) worst = std::max(worst, std::abs(fit.optimizer.point(j) - ref.optimizer.point(j)));
  MESSAGE(std::string(name), ": ", fit.optimizer.iterations, " iterations from the start, ", ref.optimizer.iterations,
          " from the simulation's coefficients, largest difference ", worst);
  CHECK(worst <= 1e-8);
}

}  // namespace

TEST_CASE("engine copula start: gamma and Gaussian components that grow together, correlation -0.5") {
  // mean exp(3 + 0.8 x) and phi 1/4; mean 10 + 2 x and sd 1.5
  check_start("two components", copula_law(corr(2), {1, 0}),
              {3.0, std::log(0.25), 10.0, std::log(1.5), std::atanh(-0.5), 0.8, 2.0}, 200, 2026122401ULL);
}

TEST_CASE("engine copula start: three components, covariance and precision form") {
  const std::vector<double> truth = {0.5, -0.2, 0.6, -0.7, 0.4, 0.35, 0.3, -0.25, 0.2, 0.7, 0.4, -0.5};
  check_start("covariance", copula_law(corr(3), {0, 1, 2}), truth, 400, 2026122402ULL);
  check_start("precision", precision_law(lp::unit_diagonal_inverse_pdmat<corr>(corr(3)), {0, 1, 2}), truth, 400,
              2026122403ULL);
}

TEST_CASE("engine copula start: a component whose law declares no start is refused by position") {
  using mixture = ld::finite_mixture_distrib<ld::gaussian1_distrib, 2>;
  using law_type = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib, mixture>;
  const law_type law(corr(2), {0, 1});
  const std::vector<double> y = {0.1, 1.0, 0.4, 2.0, -0.3, 1.5};
  std::vector<double> par(law.param_size(0));
  std::string message;
  try {
    law.start_value(y.data(), 3, par.data());
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  CHECK(message.find("component 1 has law 1 of the list, which declares no start; give x0") != std::string::npos);
  // the same list without that component has a start
  const law_type plain(corr(2), {0, 0});
  par.assign(plain.param_size(0), -1.0);
  plain.start_value(y.data(), 3, par.data());
  CHECK(par[4] == 0.0);
}
