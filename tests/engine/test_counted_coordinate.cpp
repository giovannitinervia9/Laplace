// A held coordinate that the determinant of the marginal criterion counts (count_held_coordinates()): against mpmath
// (tools/reference/engine_counted_coordinate.py), against differences, and the refusals.
// Host code: the kernels are launched by the library's functions.

#include "common_break_point_models.hpp"
#include "fit_accessor_checks.hpp"

#include <laplace/distrib/laplace1.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace common_bp_test;
using fit_accessor_test::difference;
using fit_accessor_test::tight;
using fit_accessor_test::vec;
namespace lo = laplace::optimizers;
using criterion = le::laplace_marginal_criterion<bp_distribs>;

constexpr double bound_value = 1e-11;
constexpr double bound_hessian = 1e-10;
constexpr double bound_differences = 1e-7;

std::vector<std::vector<double>> read_rows(const std::string& file) {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/" + file);
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  std::vector<std::vector<double>> rows;
  while (std::getline(in, line)) {
    std::istringstream cells(line);
    std::string cell;
    rows.emplace_back();
    while (std::getline(cells, cell, ',')) rows.back().push_back(std::stod(cell));
  }
  return rows;
}

// b0, b1 | log sigma (Gaussian) | the counted coordinates | n_left_out coordinates fixed at 0 and not counted | the
// effects of 4 groups. The coordinates fixed at 0 change nothing in the criterion; with 70 of them the pass of order four
// takes the route that skips the entries outside the matrix of the determinant.
struct fixture {
  le::row_model model;
  std::vector<le::penalty_term> penalties;
  std::vector<int> outer, counted, fixed;
  std::vector<double> start;
  std::unique_ptr<criterion> make() const {
    return std::make_unique<criterion>(model, penalties, std::vector<le::penalty_hyperparameter>{{engine_test::log_link()}},
                                       outer, fixed, start, tight());
  }
};

fixture make_fixture(bool gaussian, int n_counted, int n_left_out = 0) {
  const auto rows = read_rows("engine_counted_coordinate_data.csv");
  const std::size_t n = rows.size();
  std::vector<double> one(n, 1.0), t(n), c(n), c2(n), y(n);
  le::row_model_spec s;
  for (std::size_t j = 0; j < n; ++j) {
    t[j] = rows[j][0], c[j] = rows[j][1], y[j] = rows[j][gaussian ? 2 : 3];
    c2[j] = 0.3 * t[j] * t[j];
    s.group.push_back(static_cast<int>(j % 4));
  }
  fixture f;
  s.n_predictors = gaussian ? 2 : 1;
  s.distrib = gaussian ? kGauss : kPoisson;
  s.y = y;
  s.design = {le::design_column(0, one, 0), le::design_column(0, t, 1)};
  int next = 2;
  if (gaussian) {
    f.outer = {next};
    s.design.push_back(le::design_column(1, one, next++));
  }
  for (int k = 0; k < n_counted; ++k) {
    f.counted.push_back(next);
    s.design.push_back(le::design_column(0, k == 0 ? c : c2, next++));
  }
  f.fixed = f.counted;
  std::vector<double> x(n);
  for (int k = 0; k < n_left_out; ++k) {
    for (std::size_t j = 0; j < n; ++j) x[j] = std::sin(0.1 * (k + 1) * (j + 1));
    f.fixed.push_back(next);
    s.design.push_back(le::design_column(0, x, next++));
  }
  s.n_global = next;
  s.n_groups = 4, s.group_width = 1;
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {engine_test::link_node(gaussian ? 1 : 0)};
  s.param_value = gaussian ? std::vector<int>{0, 2} : std::vector<int>{1};
  f.model = le::build_row_model(s, gaussian ? 2 : 1);
  f.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  f.start.assign(static_cast<std::size_t>(next + 4), 0.0);
  return f;
}

struct evaluation {
  double v = 0.0;
  std::vector<double> g, h;
};

evaluation evaluate(criterion& c, const std::vector<double>& u) {
  const int A = static_cast<int>(u.size());
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  evaluation e;
  e.v = c.value_gradient_curvature(vec(u), g, H);
  for (int a = 0; a < A; ++a) {
    e.g.push_back(g(a));
    for (int b = 0; b < A; ++b) e.h.push_back(H(a, b));
  }
  return e;
}

double relative(double a, double ref) { return std::abs(a - ref) / std::max(1.0, std::abs(ref)); }

}  // namespace

void check_against_mpmath(int n_left_out) {
  for (const auto& r : read_rows("engine_counted_coordinate.csv")) {
    const bool gaussian = r[0] == 0.0;
    const std::vector<double> u = gaussian ? std::vector<double>{r[1], r[2]} : std::vector<double>{r[1]};
    const fixture f = make_fixture(gaussian, 1, n_left_out);
    for (auto route : {le::latent_inverse_route::selected, le::latent_inverse_route::dense}) {
      auto c = f.make();
      c->set_latent_inverse_route(route);
      const evaluation plain = evaluate(*c, u);
      CHECK(relative(plain.v, r[4]) <= bound_value);
      c->count_held_coordinates(f.counted);
      const evaluation e = evaluate(*c, u);
      const double eg = gaussian ? std::max(relative(e.g[0], r[5]), relative(e.g[1], r[6])) : relative(e.g[0], r[5]);
      const double eh = gaussian ? std::max({relative(e.h[0], r[7]), relative(e.h[1], r[8]), relative(e.h[3], r[9])})
                                 : relative(e.h[0], r[7]);
      MESSAGE("counted, model ", r[0], ": value ", relative(e.v, r[3]), ", gradient ", eg, ", Hessian ", eh);
      CHECK(relative(e.v, r[3]) <= bound_value);
      CHECK(eg <= bound_value);
      CHECK(eh <= bound_hessian);
      CHECK(c->counts().dense_trace_fallbacks == 0);
      // an empty list gives back the criterion of before, to the last bit
      c->count_held_coordinates({});
      const evaluation again = evaluate(*c, u);
      auto fresh = f.make();
      fresh->set_latent_inverse_route(route);
      const evaluation first = evaluate(*fresh, u);
      const auto fresh_again = evaluate(*fresh, u);
      CHECK(fresh_again.v == first.v);
      CHECK(first.v == plain.v);
      CHECK(first.g == plain.g);
      CHECK(first.h == plain.h);
      CHECK(relative(again.v, plain.v) <= 1e-14);
      CHECK(difference(again.g, plain.g) <= 1e-12);
      CHECK(difference(again.h, plain.h) <= 1e-12);
    }
  }
}

TEST_CASE("counted coordinate: against mpmath") { check_against_mpmath(0); }

TEST_CASE("counted coordinate: against mpmath, with 70 coordinates left out") { check_against_mpmath(70); }

TEST_CASE("counted coordinate: with the expected information") {
  // a Poisson law with a log link: observed and expected information are the same matrix
  const fixture f = make_fixture(false, 1);
  const std::vector<double> u = {-0.3};
  auto a = f.make();
  a->count_held_coordinates(f.counted);
  const evaluation ref = evaluate(*a, u);
  a->set_determinant_information(le::marginal_determinant_information::expected);
  const evaluation e1 = evaluate(*a, u);
  auto b = f.make();
  b->set_determinant_information(le::marginal_determinant_information::expected);
  const evaluation uncounted = evaluate(*b, u);
  b->count_held_coordinates(f.counted);
  const evaluation e2 = evaluate(*b, u);
  CHECK(std::abs(uncounted.v - ref.v) > 0.1);
  for (const evaluation* e : {&e1, &e2}) {
    MESSAGE("expected: ", relative(e->v, ref.v), " ", difference(e->g, ref.g), " ", difference(e->h, ref.h));
    CHECK(relative(e->v, ref.v) <= bound_value);
    CHECK(difference(e->g, ref.g) <= bound_value);
    CHECK(difference(e->h, ref.h) <= bound_hessian);
  }
}

TEST_CASE("counted coordinate: two of them against differences") {
  for (int k = 0; k < 4; ++k) {
    const bool gaussian = k % 2 == 0;
    const fixture f = make_fixture(gaussian, 2, k < 2 ? 0 : 70);
    auto c = f.make();
    c->count_held_coordinates(f.counted);
    const std::vector<double> u = gaussian ? std::vector<double>{-0.2, -0.1} : std::vector<double>{-0.2};
    const evaluation e = evaluate(*c, u);
    const std::size_t A = u.size();
    const double h = 1e-5;
    double eg = 0.0, eh = 0.0;
    for (std::size_t a = 0; a < A; ++a) {
      auto up = u, um = u;
      up[a] += h, um[a] -= h;
      const evaluation p = evaluate(*c, up), m = evaluate(*c, um);
      eg = std::max(eg, std::abs((p.v - m.v) / (2 * h) - e.g[a]));
      for (std::size_t b = 0; b < A; ++b) eh = std::max(eh, std::abs((p.g[b] - m.g[b]) / (2 * h) - e.h[a * A + b]));
    }
    MESSAGE("differences: gradient ", eg, ", Hessian ", eh);
    CHECK(eg <= bound_differences);
    CHECK(eh <= bound_differences);
  }
}

TEST_CASE("counted coordinate: refusals") {
  const fixture f = make_fixture(true, 1);  // log sigma is coordinate 2, the counted one 3
  const std::vector<double> u = {-0.2, -0.1};
  auto c = f.make();
  c->count_held_coordinates(f.counted);
  const double before = c->value(vec(u));
  auto refused = [&](std::vector<int> list, const char* text) {
    CHECK_THROWS_WITH_AS(c->count_held_coordinates(list), doctest::Contains(text), std::invalid_argument);
    CHECK(relative(c->value(vec(u)), before) <= 1e-14);
  };
  refused({-1}, "outside [0, N)");
  refused({100}, "outside [0, N)");
  refused({3, 3}, "given twice");
  refused({0}, "must be one of the fixed coordinates");
  refused({2}, "must be one of the fixed coordinates");
  // a lasso on the slope
  fixture k = f;
  k.penalties.push_back(engine_test::univariate_prior(laplace::distrib::laplace1_distrib{}, 1, 1, 1, {-1}, {1.0}));
  auto with_kinks = k.make();
  CHECK_THROWS_WITH_AS(with_kinks->count_held_coordinates(f.counted), doctest::Contains("a penalty with kinks"),
                       std::invalid_argument);
  with_kinks->count_held_coordinates({});
}
