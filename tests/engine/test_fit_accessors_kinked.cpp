// What laplace_marginal_criterion gives at the last point evaluated when a penalty has kinks: the inverse on the
// directions that leave the indices at their kink where they are, against a dense inverse of the block that is left,
// the derivative of the mode against differences with the same indices at their kink, and a point where the curvature is
// indefinite through one index at its kink. Host code: the kernels are launched by the library's functions.

#include <laplace/distrib/enet.hpp>
#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/penalty/linear_map_penalty.hpp>

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <memory>
#include <stdexcept>

namespace {

namespace ld = laplace::distrib;
using namespace engine_test;
using namespace fit_accessor_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;
constexpr auto off_kinks = le::inner_curvature_directions::off_kinks;
constexpr auto all_free = le::inner_curvature_directions::all_free;

constexpr double bound_algebra = 1e-13;
constexpr double bound_jacobian = 1e-9;

std::vector<double> lasso_start() {
  std::vector<double> x(9, 0.0);
  x[0] = 1.0;
  return x;
}
le::penalty_term ridge(int coordinate, int source, double tau) {
  return univariate_prior(ld::gaussian1_distrib{}, coordinate, 1, 1, {source}, {tau});
}

}  // namespace

TEST_CASE("fit accessors: a lasso with coordinates at their kink, beside it and far from it") {
  const auto m = le::build_row_model(lasso_spec(300, 11), 2);
  const std::vector<le::penalty_term> pen = {
      univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0}), ridge(8, 0, 1.0)};
  const std::vector<double> u = {std::log(0.5), 1.0};
  auto make = [&](const std::vector<double>& start) {
    auto c = std::make_unique<criterion>(m, pen, std::vector<le::penalty_hyperparameter>{{log_link()}}, std::vector<int>{0},
                                         std::vector<int>{}, start, tight());
    c->set_kink_integral(le::marginal_kink_integral::orthant_sum);
    return c;
  };
  auto crit = make(lasso_start());
  REQUIRE(std::isfinite(crit->value(vec(u))));
  const auto xhat = crit->inner_point();
  const auto kinks = crit->coordinates_at_kinks();
  std::vector<char> keep(9, 1);
  keep[0] = 0;
  for (const auto& k : kinks) {
    REQUIRE(k.size() == 1);
    CHECK(xhat[k[0]] == 0.0);
    keep[k[0]] = 0;
  }
  int zeros = 0;
  for (int j = 1; j <= 4; ++j) zeros += xhat[j] == 0.0;
  CHECK(static_cast<int>(kinks.size()) == zeros);
  REQUIRE(zeros >= 1);
  REQUIRE(zeros < 4);
  const auto e = check_against_dense(*crit, keep, off_kinks);
  const double ej = mode_derivative_error(crit->mode_derivative_matrix(), u, 1e-4, [&] { return make(xhat); });
  report("lasso", e, ej);
  CHECK(e.solve <= bound_algebra);
  CHECK(e.entry <= bound_algebra);
  CHECK(e.freedom <= bound_algebra);
  CHECK(e.split <= bound_algebra);
  CHECK(e.products <= bound_algebra);
  CHECK(ej <= bound_jacobian);
  const auto J = crit->mode_derivative_matrix(), d = crit->degrees_of_freedom();
  for (const auto& k : kinks) {
    CHECK(d[k[0]] == 0.0);
    CHECK(J[k[0]] == 0.0);
    CHECK(J[k[0] + 9] == 0.0);
  }
  // with every free coordinate the inverse is that of the whole free block
  std::vector<char> free(9, 1);
  free[0] = 0;
  matrix sum = dense(crit->log_likelihood_information());
  const matrix S = dense(crit->penalty_curvature());
  for (std::size_t q = 0; q < sum.size(); ++q) sum[q] += S[q];
  const auto w = wave(9, 0.7), Pw = times(inverse_on(sum, free), w);
  const double whole = difference(crit->inverse_curvature_times(w), Pw) / largest(Pw);
  MESSAGE("lasso: solve on all the free coordinates ", whole, ", decrement ", crit->inner_decrement());
  CHECK(whole <= bound_algebra);
  CHECK(crit->inverse_curvature_entry(kinks[0][0], kinks[0][0]) > 0.0);
  CHECK(crit->inner_decrement() >= 0.0);
  CHECK(crit->inner_decrement() <= 1e-14);
}

// factorized_inner_curvature on a composite objective: an elastic net, whose smooth part enters S, against the criterion
// at the same hyperparameters, and the refusal of an index at its kink through a map of several columns.
TEST_CASE("fit accessors: the curvature of a fit with kinked penalties and no criterion") {
  const auto m = le::build_row_model(lasso_spec(300, 11), 2);
  using composite = le::row_model_composite_objective<engine_distribs>;
  const auto enet = univariate_prior(ld::enet_distrib{}, 1, 4, 1, {-1, -1}, {25.0, 0.7});
  criterion crit(m, {enet, ridge(8, 0, 1.0)}, {{log_link()}}, {0}, {}, lasso_start(), tight());
  crit.set_kink_integral(le::marginal_kink_integral::orthant_sum);
  REQUIRE(std::isfinite(crit.value(vec({std::log(0.5), 1.0}))));
  const auto xhat = crit.inner_point();
  REQUIRE(!crit.coordinates_at_kinks().empty());
  composite obj(m, {enet, ridge(8, -1, 0.5)}, {}, le::row_curvature::observed, {0});
  le::factorized_inner_curvature<engine_distribs> at(obj, vec(xhat), {0});
  const double f = obj.value(vec(xhat)) + obj.nonsmooth_value(vec(xhat));
  const auto w = wave(9, 0.7), x = crit.inverse_curvature_times(w, off_kinks);
  const double e = difference(at.inverse_curvature_times(w), x) / largest(x),
               ed = difference(at.degrees_of_freedom(), crit.degrees_of_freedom()), ev = std::abs(crit.inner_value() - f) / std::abs(f);
  MESSAGE("elastic net: solve against the criterion ", e, ", degrees of freedom ", ed, ", inner value ", ev);
  CHECK(e <= bound_algebra);
  CHECK(ed <= bound_algebra);
  CHECK(ev <= 1e-13);
  for (const auto& k : crit.coordinates_at_kinks()) CHECK(at.is_held(k[0]));
  CHECK(at.is_held(0));
  CHECK_FALSE(at.is_held(8));
  CHECK_THROWS_AS((le::factorized_inner_curvature<engine_distribs>(obj, vec(xhat))), std::invalid_argument);
}

TEST_CASE("fit accessors: a fused map holds differences of coordinates at their kink") {
  static const std::vector<double> location = {-0.8, 0.01, 0.0};
  const auto m = le::build_row_model(lasso_spec(300, 11), 2);
  using uam = ld::univariate_as_multivariate<ld::laplace1_distrib>;
  using lasso1 = laplace::penalty::distrib_penalty<ld::independent_product_distrib<uam>>;
  using fused = laplace::penalty::linear_map_penalty<lasso1, laplace::penalty::difference_map<1>>;
  const fused map(lasso1(ld::independent_product_distrib<uam>({{}, 3, 1, nullptr}), location.data()),
                  laplace::penalty::difference_map<1>(4));
  const std::vector<le::penalty_term> pen = {le::make_penalty_term(map, {{1, 2, 3, 4}}, {-1}, {1.0 / 25.0}), ridge(1, -1, 2.0),
                                             ridge(8, 0, 1.0)};
  const std::vector<double> u = {std::log(0.5), 1.0};
  auto make = [&](const std::vector<double>& start) {
    auto c = std::make_unique<criterion>(m, pen, std::vector<le::penalty_hyperparameter>{{log_link()}}, std::vector<int>{0},
                                         std::vector<int>{}, start, tight());
    c->set_kink_integral(le::marginal_kink_integral::orthant_sum);
    return c;
  };
  auto crit = make(lasso_start());
  REQUIRE(std::isfinite(crit->value(vec(u))));
  const auto xhat = crit->inner_point();
  const auto kinks = crit->coordinates_at_kinks();
  REQUIRE(!kinks.empty());
  const double ej = mode_derivative_error(crit->mode_derivative_matrix(), u, 1e-4, [&] { return make(xhat); });
  // the reference: x = B z with the differences at their kink taken out, P = B (B'(H + S)B)^-1 B'
  matrix sum = dense(crit->log_likelihood_information());
  const matrix S = dense(crit->penalty_curvature());
  for (std::size_t q = 0; q < sum.size(); ++q) sum[q] += S[q];
  std::vector<int> root(9);
  for (int j = 0; j < 9; ++j) root[j] = j;
  for (const auto& k : kinks) {
    REQUIRE(k.size() == 2);
    root[std::max(k[0], k[1])] = root[std::min(k[0], k[1])];
  }
  for (int j = 2; j <= 4; ++j) root[j] = root[root[j]];
  matrix reduced(81, 0.0);
  std::vector<char> keep(9, 0);
  for (int c = 0; c < 9; ++c) {
    keep[root[c]] = root[c] != 0;
    for (int r = 0; r < 9; ++r) reduced[root[r] + 9 * root[c]] += sum[r + 9 * c];
  }
  const matrix R = inverse_on(reduced, keep);
  matrix P(81);
  for (int c = 0; c < 9; ++c)
    for (int r = 0; r < 9; ++r) P[r + 9 * c] = R[root[r] + 9 * root[c]];
  const auto w = wave(9, 0.7), Pw = times(P, w);
  const double es = difference(crit->inverse_curvature_times(w, off_kinks), Pw) / largest(Pw);
  double ee = 0.0;
  for (int c = 0; c < 9; ++c)
    for (int r = 0; r < 9; ++r)
      ee = std::max(ee, std::abs(crit->inverse_curvature_entry(r, c, off_kinks) - P[r + 9 * c]) / largest(P));
  le::row_model_composite_objective<engine_distribs> obj(m, {pen[0], pen[1], ridge(8, -1, 0.5)}, {}, le::row_curvature::observed, {0});
  CHECK_THROWS_AS((le::factorized_inner_curvature<engine_distribs>(obj, vec(xhat), {0})), std::invalid_argument);
  MESSAGE("fused: ", kinks.size(), " differences at their kink, solve ", es, ", entry ", ee, ", J against differences ", ej);
  CHECK(es <= bound_algebra);
  CHECK(ee <= bound_algebra);
  CHECK(ej <= bound_jacobian);
}

// A Box-Cox response whose lasso coordinate b1 sits at its kink with an indefinite curvature (the model of
// test_box_cox_response.cpp, "the cubic correction with a lasso").
TEST_CASE("fit accessors: a curvature that is indefinite through one index at its kink") {
  using list = le::response_distrib_list<ld::gaussian1_distrib>;
  const int n = 120, G = 12;
  std::vector<double> x(n), y(n), one(n, 1.0);
  for (int i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    y[i] = std::exp(0.4 + 0.3 * x[i] + 0.25 * std::sin(3.0 * static_cast<double>(i) + 1.0));
  }
  le::row_model_spec s;
  s.n_predictors = 3;
  s.n_global = 4;
  s.y = y;
  s.data_column = {y};
  s.n_groups = G, s.group_width = 1;
  for (int i = 0; i < n; ++i) s.group.push_back(i % G);
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  auto box_cox = [](le::pointwise_node_kind kind) {
    le::pointwise_node nd;
    nd.kind = kind;
    nd.input[0] = 2;
    nd.data_column = 0;
    return nd;
  };
  s.nodes = {link_node(1), box_cox(le::pointwise_node_kind::box_cox_of_data), box_cox(le::pointwise_node_kind::box_cox_log_jacobian)};
  s.param_value = {0, 3};
  s.response_value = 4;
  s.contribution_value = 5;
  const auto m = le::build_row_model(s, 2);
  const int N = m.n_coordinates();
  std::vector<double> x0(N, 0.0);
  x0[0] = 0.6, x0[1] = 0.35, x0[2] = -0.9, x0[3] = 0.3;
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 0.2),
                                             univariate_prior(ld::laplace1_distrib{}, 1, 1, 1, {-1}, {1.0 / 250.0})};
  auto make = [&](const std::vector<double>& start) {
    return std::make_unique<le::laplace_marginal_criterion<list>>(m, pen, std::vector<le::penalty_hyperparameter>{{log_link()}},
                                                                  std::vector<int>{}, std::vector<int>{}, start, tight());
  };
  auto crit = make(x0);
  const std::vector<double> u = {std::log(0.2)};
  REQUIRE(std::isfinite(crit->value(vec(u))));
  REQUIRE(crit->counts().kink_indefinite_points == 1);
  const auto kinks = crit->coordinates_at_kinks();
  REQUIRE(kinks.size() == 1);
  REQUIRE(kinks[0] == std::vector<int>{1});
  CHECK_THROWS_AS((void)crit->inverse_curvature_times(wave(N, 0.7)), std::invalid_argument);
  CHECK_THROWS_AS((void)crit->inverse_curvature_entry(0, 0, all_free), std::invalid_argument);
  std::vector<char> keep(N, 1);
  keep[1] = 0;
  const auto e = check_against_dense(*crit, keep, off_kinks);
  const auto xhat = crit->inner_point();
  const double ej = mode_derivative_error(crit->mode_derivative_matrix(), u, 1e-3, [&] { return make(xhat); });
  report("indefinite", e, ej);
  CHECK(e.solve <= bound_algebra);
  CHECK(e.entry <= bound_algebra);
  CHECK(e.freedom <= bound_algebra);
  CHECK(e.split <= bound_algebra);
  CHECK(e.products <= bound_algebra);
  CHECK(ej <= bound_jacobian);
  CHECK(crit->inner_curvature_pivots().smallest > 0.0);
}
