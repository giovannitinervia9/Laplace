// The criterion on the table of operations of a law, evaluated away from the optimum after a fit: equal to that of its list
// after the same path and to a new criterion evaluated only there, and minimized with one outer coordinate held, by code
// that does not name the law. Host code: the kernels are launched by the library's functions.
#include "law_table_common.hpp"

#include <laplace/optimizers/minimize.hpp>

namespace {
using namespace law_table_test;
using engine_test::engine_distribs;

constexpr double bound_path = 1e-12;

law_case away_case() {
  const auto s = engine_test::gauss_spec(300, 12, 11);
  law_case c;
  c.name = "away from the optimum";
  c.model = le::build_row_model(s, 2);
  le::attach_law(c.model, le::law_operations_on<engine_distribs>());
  c.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  c.hyperparameters = {{engine_test::log_link()}};
  c.outer = {3};
  c.x0 = padded({1.0, 0.5, -0.3, 0.8}, c.model);
  c.u0 = {std::log(0.4), 0.7};
  return c;
}

template <class L>
le::laplace_marginal_criterion<L> criterion_of(const law_case& c) {
  return {c.model, c.penalties, c.hyperparameters, c.outer, c.fixed, c.x0, tight()};
}

// value, gradient, Hessian and mode
template <class L>
std::vector<double> evaluation(le::laplace_marginal_criterion<L>& crit, const std::vector<double>& u) {
  const int A = static_cast<int>(u.size());
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  std::vector<double> o = {crit.value_gradient_curvature(vec(u), g, H)};
  o.insert(o.end(), g.data(), g.data() + A);
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < A; ++b) o.push_back(H(a, b));
  const auto x = crit.inner_point();
  o.insert(o.end(), x.begin(), x.end());
  return o;
}

template <class L>
std::vector<double> optimum(le::laplace_marginal_criterion<L>& crit, const law_case& c) {
  const auto r = le::fit_marginal(crit, lo::optimizer_point(vec(c.u0)), lo::newton_optimizer<>{});
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  return {r.optimizer.point(0), r.optimizer.point(1)};
}

// the criterion as a function of its second coordinate, the first held
struct first_held {
  using curvature_type = lo::dense_curvature_matrix;
  le::laplace_marginal_criterion<le::law_table>& criterion;
  double held;
  lo::optimizer_vector at(const lo::optimizer_point& v) const { return vec({held, v(0)}); }
  double value(const lo::optimizer_point& v) { return criterion.value(at(v)); }
  double value_gradient(const lo::optimizer_point& v, const lo::optimizer_vector& g) {
    lo::optimizer_vector all("g", 2);
    const double f = criterion.value_gradient(at(v), all);
    g(0) = all(1);
    return f;
  }
  double value_gradient_curvature(const lo::optimizer_point& v, const lo::optimizer_vector& g, curvature_type& H) {
    lo::optimizer_vector all("g", 2);
    curvature_type whole("H", 2, 2);
    const double f = criterion.value_gradient_curvature(at(v), all, whole);
    g(0) = all(1), H(0, 0) = whole(1, 1);
    return f;
  }
};
}  // namespace

TEST_CASE("engine law table: the criterion away from the optimum, after a fit") {
  const law_case c = away_case();
  auto list = criterion_of<engine_distribs>(c);
  auto table = criterion_of<le::law_table>(c);
  const auto best = optimum(list, c);
  const auto best_table = optimum(table, c);
  const bool one_thread = Kokkos::DefaultExecutionSpace().concurrency() == 1;
  if (one_thread) CHECK(best == best_table);
  const double lowest = evaluation(list, best)[0];
  (void)evaluation(table, best);  // the same points for both: an inner fit starts from the last mode
  for (const auto& step : std::vector<std::vector<double>>{{0.5, 0.0}, {0.0, -0.5}, {2.0, -2.0}, {-2.0, 2.0}, {0.0, 0.0}}) {
    const std::vector<double> u = {best[0] + step[0], best[1] + step[1]};
    const auto a = evaluation(list, u), b = evaluation(table, u);
    auto fresh = criterion_of<le::law_table>(c);
    const auto n = evaluation(fresh, u);
    double path = 0.0, both = 0.0;
    REQUIRE(a.size() == b.size());
    REQUIRE(a.size() == n.size());
    for (std::size_t j = 0; j < a.size(); ++j) {
      CHECK(std::isfinite(a[j]));
      path = std::max(path, std::abs(b[j] - n[j]) / std::max(1.0, std::abs(n[j])));
      both = std::max(both, std::abs(a[j] - b[j]) / std::max(1.0, std::abs(a[j])));
    }
    MESSAGE("step ", step[0], ", ", step[1], ": table against list ", both, ", after a fit against a new criterion ", path);
    if (one_thread) CHECK(a == b);
    else CHECK(both <= rounding);
    CHECK(path <= bound_path);
    if (step[0] != 0.0 || step[1] != 0.0) CHECK(a[0] > lowest);
  }
}

TEST_CASE("engine law table: the criterion minimized with one outer coordinate held") {
  const law_case c = away_case();
  auto table = criterion_of<le::law_table>(c);
  const auto best = optimum(table, c);
  const double lowest = table.value(vec(best));
  double before = lowest;
  for (const double step : {0.3, 0.6, 1.2}) {
    first_held f{table, best[0] + step};
    lo::newton_optimizer<> newton;
    newton.stop_rule.tolerance = 1e-12;
    const auto r = lo::minimize(newton, f, lo::optimizer_point(vec({best[1]})));
    REQUIRE(lo::optimizer_succeeded(r.status));
    // the minimum along the line, by a new criterion: no slope there, and higher on both sides
    auto fresh = criterion_of<le::law_table>(c);
    lo::optimizer_vector g("g", 2);
    const std::vector<double> u = {best[0] + step, r.point(0)};
    const double v = fresh.value_gradient(vec(u), g);
    MESSAGE("first coordinate ", u[0], ": criterion above the minimum by ", v - lowest, ", slope along the other ", g(1));
    CHECK(std::abs(g(1)) <= 1e-8);
    CHECK(std::abs(v - r.value) <= 1e-9 * std::abs(v));
    CHECK(fresh.value(vec({u[0], u[1] + 0.05})) > v);
    CHECK(fresh.value(vec({u[0], u[1] - 0.05})) > v);
    CHECK(v > before);
    before = v;
  }
}
