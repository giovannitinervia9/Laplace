// The marginal criterion without outer coordinates (engine/marginal_criterion.hpp): its value and mode against the same
// model with a hyperparameter or a coordinate on the criterion, and against mpmath on a Poisson lasso
// (tools/reference/engine_criterion_empty_outer.py). Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/poisson.hpp>

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

namespace ld = laplace::distrib;
namespace lo = laplace::optimizers;
using namespace engine_test;
using fit_accessor_test::tight;
using criterion = le::laplace_marginal_criterion<le::distrib_list<ld::poisson_distrib>>;
static_assert(le::detail_marginal_fit::has_outer_count<criterion>);  // the refusal of fit_marginal() depends on it
// the criterion keeps the address of the model: a temporary one is refused by the compiler, a named one is not
template <class Model, class... Start>
constexpr bool takes = std::is_constructible_v<criterion, Model, std::vector<le::penalty_term>, std::vector<le::penalty_hyperparameter>,
                                               std::vector<int>, std::vector<int>, Start...>;
static_assert(takes<const le::row_model&> && !takes<le::row_model>);
static_assert(takes<const le::row_model&, std::vector<double>> && !takes<le::row_model, std::vector<double>>);

struct reference_case {
  double lambda = 0, near = 0, b0 = 0, b1 = 0, v_b = 0, c3 = 0, v_exact = 0;
  std::vector<double> y, x;
};

std::vector<std::vector<std::string>> read_rows(const char* file) {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/" + file);
  std::vector<std::vector<std::string>> rows;
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line[0] == '#') continue;
    rows.emplace_back();
    std::stringstream s(line);
    for (std::string f; std::getline(s, f, ',');) rows.back().push_back(f);
  }
  return rows;
}

std::map<std::string, reference_case> read_cases() {
  std::map<std::string, reference_case> cases;
  for (const auto& f : read_rows("engine_criterion_empty_outer.csv")) {
    auto& c = cases[f.at(0)];
    c.lambda = std::stod(f.at(2)), c.near = std::stod(f.at(3)), c.b0 = std::stod(f.at(4)), c.b1 = std::stod(f.at(5));
    c.v_b = std::stod(f.at(6)), c.c3 = std::stod(f.at(7)), c.v_exact = std::stod(f.at(8));
  }
  for (const auto& f : read_rows("engine_criterion_empty_outer_data.csv")) {
    auto& c = cases.at(f.at(0));
    c.y.push_back(std::stod(f.at(1))), c.x.push_back(std::stod(f.at(2)));
  }
  return cases;
}

// y ~ Poisson(exp(b0 + b1 x))
le::row_model poisson_model(const reference_case& c) {
  le::row_model_spec s;
  s.n_predictors = 1, s.n_global = 2, s.y = c.y;
  s.design = {le::design_column(0, std::vector<double>(c.y.size(), 1.0), 0), le::design_column(0, c.x, 1)};
  s.nodes = {link_node(0)};
  s.param_value = {1};
  return le::build_row_model(s, 1);
}

lo::optimizer_vector point(const std::vector<double>& u) {
  lo::optimizer_vector v("u", u.size());
  for (std::size_t a = 0; a < u.size(); ++a) v(a) = u[a];
  return v;
}

double relative(double a, double b) { return std::abs(a - b) / std::max(1.0, std::abs(b)); }

// V and the mode of `none` (no outer coordinate) against those of `one` at u; the requests for derivatives; the refusal
void check_empty(const std::string& what, criterion& none, criterion& one, double u) {
  INFO(what);
  REQUIRE(none.n_outer() == 0);
  const auto empty = point({});
  const double v = none.value(empty), w = one.value(point({u}));
  REQUIRE(std::isfinite(v));
  double mode = 0.0;
  for (std::size_t j = 0; j < none.inner_point().size(); ++j)
    mode = std::max(mode, std::abs(none.inner_point()[j] - one.inner_point()[j]));
  MESSAGE(what, ": V ", v, ", difference ", relative(v, w), " relative, of the mode ", mode);
  CHECK(relative(v, w) <= 1e-14);
  CHECK(mode <= 1e-14);
  CHECK(none.has_point());

  const long fits = none.counts().inner_fits;
  const auto g = point({});
  lo::dense_curvature_matrix H("H", 0, 0);
  CHECK(none.value_gradient(empty, g) == v);
  CHECK(none.value_gradient_curvature(empty, g, H) == v);
  CHECK(none.counts().inner_fits == fits);  // the point is kept
  std::string message;
  try {
    le::fit_marginal(none, empty);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  CHECK(message == "fit_marginal: the criterion has no outer coordinate to estimate; call its value()");
}

}  // namespace

TEST_CASE("criterion without outer coordinates: a smooth penalty held entirely") {
  const auto c = read_cases().at("near");
  const auto m = poisson_model(c);
  const double tau = 0.3;
  const std::vector<double> x0 = {0.0, 0.0};
  criterion none(m, {univariate_prior(ld::gaussian1_distrib{}, 1, 1, 1, {-1}, {tau})}, {}, {}, {}, x0, tight());
  criterion one(m, {univariate_prior(ld::gaussian1_distrib{}, 1, 1, 1, {0}, {1.0})}, {{log_link()}}, {}, {}, x0, tight());
  check_empty("Gaussian prior, its scale on the criterion or held", none, one, std::log(tau));
}

TEST_CASE("criterion without outer coordinates: a kinked penalty") {
  const auto c = read_cases().at("near");
  const auto m = poisson_model(c);
  const std::vector<le::penalty_term> lasso = {univariate_prior(ld::laplace1_distrib{}, 1, 1, 1, {-1}, {1.0 / c.lambda})};
  const double b0 = 0.4;
  for (const auto correction : {le::marginal_kink_correction::none, le::marginal_kink_correction::cubic}) {
    criterion none(m, lasso, {}, {}, {0}, {b0, 0.0}, tight()), one(m, lasso, {}, {0}, {}, {b0, 0.0}, tight());
    none.set_kink_correction(correction), one.set_kink_correction(correction);
    check_empty("lasso, the intercept on the criterion or held", none, one, b0);
  }
}

TEST_CASE("criterion without outer coordinates: a Poisson lasso against mpmath") {
  const auto cases = read_cases();
  REQUIRE(cases.size() == 2);
  for (const auto& [name, c] : cases) {
    INFO(name);
    const auto m = poisson_model(c);
    const std::vector<le::penalty_term> lasso = {univariate_prior(ld::laplace1_distrib{}, 1, 1, 1, {-1}, {1.0 / c.lambda})};
    criterion cubic(m, lasso, {}, {}, {}, {0.0, 0.0}, tight()), none(m, lasso, {}, {}, {}, {0.0, 0.0}, tight());
    none.set_kink_correction(le::marginal_kink_correction::none);
    const double v = cubic.value(point({})), v_b = none.value(point({}));
    const double mode = std::max(std::abs(cubic.inner_point()[0] - c.b0), std::abs(cubic.inner_point()[1] - c.b1));
    MESSAGE(name, ": V_B ", v_b, " error ", relative(v_b, c.v_b), ", V_B + C3 ", v, " error ", relative(v, c.v_b + c.c3),
            ", mode error ", mode, "; exact V ", c.v_exact, ", V_B + C3 - V ", v - c.v_exact);
    CHECK(cubic.counts().kink_coordinates_near == static_cast<long>(c.near));
    CHECK(relative(v_b, c.v_b) <= 1e-14);
    CHECK(relative(v, c.v_b + c.c3) <= 1e-14);
    CHECK(mode <= 1e-14);
  }
}
