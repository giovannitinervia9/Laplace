// factorized_inner_curvature on fits with a group penalty, whose kink is at a norm of zero: the degrees of freedom and the
// variances against closed forms, against references of 60 digits and against the lasso.
// Host code: the kernels are launched by the library's functions.

#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/poisson.hpp>

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <bit>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace {

namespace ld = laplace::distrib;
using namespace engine_test;
using namespace fit_accessor_test;
using laws = le::distrib_list<ld::gaussian1_distrib, ld::poisson_distrib>;
using composite = le::row_model_composite_objective<laws>;
using curvature = le::factorized_inner_curvature<laws>;
using identity = laplace::pdmat::scaled_identity_pdmat;
using group_law = ld::mvpowerexp1_distrib<identity>;
using columns = std::vector<std::vector<double>>;

constexpr double bound_closed_form = 1e-13;
constexpr double bound_count = 1e-11;          // a penalty of up to 3000 times the information
constexpr double bound_near_kink = 5e-7;       // norms of 1e-8 and 1e-12, where the penalty is limited
constexpr double bound_very_near_kink = 5e-6;  // 1e-40: the law forms the two terms of its derivative through logarithms
constexpr double bound_fit = 2e-7;             // the coefficients and the count at the minimum that the optimizer finds

// coordinates 0 .. p - 1 on the mean, p the constant of log sigma, which every test holds at 0
le::row_model gaussian_rows(const columns& x, const std::vector<double>& y) {
  le::row_model_spec s;
  const int p = static_cast<int>(x.size());
  s.n_predictors = 2, s.distrib = 0, s.n_global = p + 1, s.y = y;
  for (int j = 0; j < p; ++j) s.design.push_back(le::design_column(0, x[j], j));
  s.design.push_back(le::design_column(1, std::vector<double>(y.size(), 1.0), p));
  s.nodes = {link_node(1)};
  s.param_value = {0, 2};
  return le::build_row_model(s, 2);
}
le::row_model poisson_rows(const columns& x, const std::vector<double>& y) {
  le::row_model_spec s;
  s.n_predictors = 1, s.distrib = 1, s.n_global = static_cast<int>(x.size()), s.y = y;
  for (int j = 0; j < s.n_global; ++j) s.design.push_back(le::design_column(0, x[j], j));
  s.nodes = {link_node(0)};
  s.param_value = {1};
  return le::build_row_model(s, 1);
}

// (delta^shape) / 2 with delta = |b|^2 / sigma^2 on each replicate; at the shape 1/2, |b| / (2 sigma)
le::penalty_term group_penalty(const std::vector<std::vector<int>>& groups, double sigma, double shape = 0.5) {
  identity I;
  I.dim = static_cast<int>(groups[0].size());
  return le::make_penalty_term(laplace::penalty::distrib_penalty<group_law>{group_law(I)}, groups, {-1, -1},
                               {std::log(sigma), shape});
}
// its second derivative at b, D x D
matrix group_curvature(const std::vector<double>& b, double sigma, double shape) {
  const std::size_t d = b.size();
  double delta = 0.0;
  for (double v : b) delta += v * v / (sigma * sigma);
  const double first = shape * std::pow(delta, shape - 1.0) / (sigma * sigma),
               second = 2.0 * shape * (shape - 1.0) * std::pow(delta, shape - 2.0) / std::pow(sigma, 4.0);
  matrix m(d * d);
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t j = 0; j < d; ++j) m[i + d * j] = (i == j ? first : 0.0) + second * b[i] * b[j];
  return m;
}
matrix block(const matrix& m, int n, const std::vector<int>& at) {
  matrix o;
  for (int j : at)
    for (int i : at) o.push_back(m[i + static_cast<std::size_t>(n) * j]);
  return o;
}

double count(curvature& c) {
  const auto d = c.degrees_of_freedom();
  return std::accumulate(d.begin(), d.end(), 0.0);
}
lo::proximal_newton_optimizer<> tight_proximal() {
  lo::proximal_newton_optimizer<> o;
  o.stop_rule.tolerance = 1e-14;
  return o;
}

// columns of a Hadamard matrix of order 8 over sqrt(8), the constant left out: X'X = I
columns orthonormal(int p) {
  columns x(p, std::vector<double>(8));
  for (int j = 0; j < p; ++j)
    for (unsigned i = 0; i < 8; ++i)
      x[j][i] = (std::popcount(i & static_cast<unsigned>(j + 1)) % 2 == 0 ? 1.0 : -1.0) / std::sqrt(8.0);
  return x;
}

struct reference_data {
  columns x;  // the constant first
  std::vector<double> y[2];
  struct fit {
    int law;
    double tau, count;
    std::vector<double> b;
  };
  std::vector<fit> fits;
};
reference_data read_reference() {
  reference_data r;
  std::ifstream in(LAPLACE_REFERENCE_DIR "/model_group_degrees.csv");
  REQUIRE(in.good());
  std::string line;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::vector<std::string> f;
    for (std::string c; std::getline(ss, c, ',');) f.push_back(c);
    auto numbers = [&](std::size_t from) {
      std::vector<double> v;
      for (std::size_t k = from; k < f.size(); ++k) v.push_back(std::strtod(f[k].c_str(), nullptr));
      return v;
    };
    if (f[0] == "x") {
      const auto v = numbers(1);
      REQUIRE(v.size() == 14 * 6);
      r.x.assign(7, std::vector<double>(14, 1.0));
      for (int i = 0; i < 14; ++i)
        for (int j = 0; j < 6; ++j) r.x[j + 1][i] = v[6 * i + j];
    } else {
      const int law = f[1] == "gaussian" ? 0 : 1;
      if (f[0] == "y") r.y[law] = numbers(2);
      else {
        const auto v = numbers(2);
        r.fits.push_back({law, v[0], v[1], {v.begin() + 2, v.end()}});
      }
    }
  }
  return r;
}

}  // namespace

TEST_CASE("radial curvature: the count of an orthonormal group at any norm") {
  const auto m = gaussian_rows(orthonormal(4), {0.3, -1.0, 0.7, 0.2, -0.4, 1.1, 0.0, -0.6});
  double far = 0.0, near = 0.0, nearest = 0.0, entries = 0.0;
  for (double tau : {0.5, 3.0}) {
    composite obj(m, {group_penalty({{0, 1, 2, 3}}, 0.5 / tau)}, {}, le::row_curvature::observed, {4});
    for (double norm : {2.0, 1e-3, 1e-8, 1e-12, 1e-40}) {
      const std::vector<double> b = {0.2 * norm, 0.4 * norm, -0.4 * norm, 0.8 * norm};
      curvature c(obj, vec({b[0], b[1], b[2], b[3], 0.0}), {4});
      for (int j = 0; j < 4; ++j) CHECK_FALSE(c.is_held(j));
      const double e = std::abs(count(c) - (1.0 + 3.0 / (1.0 + tau / norm)));
      MESSAGE("tau ", tau, ", norm ", norm, ": count ", e);
      if (norm < 1e-3) {
        (norm < 1e-12 ? nearest : near) = std::max(norm < 1e-12 ? nearest : near, e);
        continue;
      }
      far = std::max(far, e);
      const matrix want = group_curvature(b, 0.5 / tau, 0.5);
      entries = std::max(entries, difference(block(dense(c.penalty_curvature()), 5, {0, 1, 2, 3}), want) / largest(want));
    }
    for (double norm : {0.0, 1e-200}) {  // the square of 1e-200 is 0
      curvature c(obj, vec({norm, 0.0, 0.0, 0.0, 0.0}), {4});
      for (int j = 0; j < 4; ++j) CHECK(c.is_held(j));
      CHECK(count(c) == 0.0);
      CHECK(largest(dense(c.penalty_curvature())) == 0.0);
    }
  }
  MESSAGE("largest errors: count ", far, ", near the kink ", near, " and ", nearest, ", second derivative ", entries);
  CHECK(far <= bound_count);
  CHECK(near <= bound_near_kink);
  CHECK(nearest <= bound_very_near_kink);
  CHECK(entries <= bound_closed_form);
}

TEST_CASE("radial curvature: orthonormal groups at the fit") {
  const std::vector<double> z = {0.9, -1.2, 0.4, 1.1, 0.1, -0.2, 0.05};
  const auto x = orthonormal(7);
  std::vector<double> y(8, 0.0);
  for (int j = 0; j < 7; ++j)
    for (int i = 0; i < 8; ++i) y[i] += x[j][i] * z[j];
  const double tau = 0.7, norm = std::sqrt(0.81 + 1.44 + 0.16 + 1.21);
  const auto m = gaussian_rows(x, y);
  composite obj(m, {group_penalty({{0, 1, 2, 3}}, 0.5 / tau), group_penalty({{4, 5, 6}}, 0.5 / tau)}, {},
                le::row_curvature::observed, {7});
  const auto r = le::fit_inner(obj, vec(std::vector<double>(8, 0.0)), tight_proximal());
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  curvature c(obj, r.optimizer.point, {7});
  double eb = 0.0;
  for (int j = 0; j < 7; ++j) {
    eb = std::max(eb, std::abs(r.optimizer.point(j) - (j < 4 ? (1.0 - tau / norm) * z[j] : 0.0)));
    CHECK(c.is_held(j) == (j >= 4));
  }
  const double e = std::abs(count(c) - (1.0 + 3.0 * (1.0 - tau / norm)));
  MESSAGE("coefficients ", eb, ", count ", e);
  CHECK(eb <= bound_fit);
  CHECK(e <= bound_fit);
}

TEST_CASE("radial curvature: fits against references of 60 digits") {
  const auto data = read_reference();
  REQUIRE(data.fits.size() == 9);
  const std::vector<std::vector<int>> groups = {{1, 2, 3}, {4, 5}, {6}};
  for (const auto& f : data.fits) {
    const auto m = f.law == 0 ? gaussian_rows(data.x, data.y[0]) : poisson_rows(data.x, data.y[1]);
    const std::vector<int> held = f.law == 0 ? std::vector<int>{7} : std::vector<int>{};
    std::vector<le::penalty_term> pen;
    for (const auto& g : groups) pen.push_back(group_penalty({g}, 0.5 / f.tau));
    composite obj(m, pen, {}, le::row_curvature::observed, held);
    std::vector<double> start(m.n_coordinates(), 0.0);
    if (f.law == 1) start[0] = std::log(std::accumulate(data.y[1].begin(), data.y[1].end(), 0.0) / 14.0);
    const auto r = le::fit_inner(obj, vec(start), tight_proximal());
    REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
    double eb = 0.0;
    for (int j = 0; j < 7; ++j) eb = std::max(eb, std::abs(r.optimizer.point(j) - f.b[j]));
    curvature c(obj, r.optimizer.point, held);
    for (const auto& g : groups)
      for (int j : g) CHECK(c.is_held(j) == (f.b[g[0]] == 0.0));
    // at the reference's own coefficients, where only the curvature is tested, and at the fit
    std::vector<double> b = f.b;
    b.resize(m.n_coordinates(), 0.0);
    curvature at(obj, vec(b), held);
    const double e = std::abs(count(c) - f.count), ea = std::abs(count(at) - f.count);
    MESSAGE((f.law == 0 ? std::string("Gaussian") : std::string("Poisson")), ", tau ", f.tau, ": coefficients ", eb, ", count ", e, ", at the reference point ", ea);
    CHECK(eb <= bound_fit);
    CHECK(e <= bound_fit);
    CHECK(ea <= bound_count);
  }
}

TEST_CASE("radial curvature: groups of one coefficient are the lasso") {
  const auto data = read_reference();
  const auto m = gaussian_rows(data.x, data.y[0]);
  const double tau = 1.5;
  composite lasso(m, {univariate_prior(ld::laplace1_distrib{}, 1, 6, 1, {-1}, {1.0 / tau})}, {}, le::row_curvature::observed, {7});
  composite group(m, {group_penalty({{1}, {2}, {3}, {4}, {5}, {6}}, 0.5 / tau)}, {}, le::row_curvature::observed, {7});
  const auto r = le::fit_inner(lasso, vec(std::vector<double>(8, 0.0)), tight_proximal());
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  curvature a(lasso, r.optimizer.point, {7}), b(group, r.optimizer.point, {7});
  int zeros = 0;
  for (int j = 0; j < 7; ++j) {
    CHECK(a.is_held(j) == b.is_held(j));
    zeros += a.is_held(j);
  }
  CHECK(zeros > 0);
  CHECK(zeros < 6);
  const auto da = a.degrees_of_freedom(), db = b.degrees_of_freedom();
  const auto pa = a.inverse_curvature_times(wave(8, 0.7)), pb = b.inverse_curvature_times(wave(8, 0.7));
  const double ed = difference(da, db) / largest(da), ep = difference(pa, pb) / largest(pa);
  MESSAGE(zeros, " zeros, degrees of freedom ", ed, ", solve ", ep);
  CHECK(ed <= bound_count);
  CHECK(ep <= bound_closed_form);
}

TEST_CASE("radial curvature: other shapes") {
  const auto m = gaussian_rows(orthonormal(7), {0.3, -1.0, 0.7, 0.2, -0.4, 1.1, 0.0, -0.6});
  const std::vector<std::vector<int>> groups = {{0, 1, 2}, {3, 4, 5}};
  const std::vector<double> x = {0.3, -0.5, 0.2, 0.0, 0.0, 0.0, 0.4, 0.0}, first = {0.3, -0.5, 0.2};
  const double sigma = 0.8;
  for (double shape : {0.7, 1.0, 1.5}) {
    composite obj(m, {group_penalty(groups, sigma, shape)}, {}, le::row_curvature::observed, {7});
    curvature c(obj, vec(x), {7});
    const matrix S = dense(c.penalty_curvature()), want = group_curvature(first, sigma, shape);
    const double e = difference(block(S, 8, groups[0]), want) / largest(want);
    MESSAGE("shape ", shape, ": second derivative ", e);
    CHECK(e <= bound_closed_form);
    for (int j = 0; j < 7; ++j) CHECK(c.is_held(j) == (shape < 1.0 && j >= 3 && j <= 5));
    if (shape != 1.0) CHECK(largest(block(S, 8, groups[1])) == 0.0);
    else {  // the Gaussian law, at zero too
      identity I;
      I.dim = 3;
      using normal = ld::mvgaussian1_distrib<identity>;
      const auto ridge = le::make_penalty_term(laplace::penalty::distrib_penalty<normal>{normal(I)}, groups, {-1}, {std::log(sigma)});
      le::row_model_objective<laws, lo::sparse_curvature_matrix> smooth(m, {ridge}, {}, le::row_curvature::observed, {7});
      curvature g(smooth, vec(x), {7});
      const matrix G = dense(g.penalty_curvature());
      const auto w = wave(8, 0.7), pg = g.inverse_curvature_times(w);
      const double es = difference(S, G) / largest(G), ep = difference(c.inverse_curvature_times(w), pg) / largest(pg);
      MESSAGE("shape 1 against the Gaussian law: second derivative ", es, ", solve ", ep);
      CHECK(es <= bound_closed_form);
      CHECK(ep <= bound_closed_form);
    }
  }
}

TEST_CASE("radial curvature: refusals") {
  const auto m = gaussian_rows(orthonormal(7), std::vector<double>(8, 0.5));
  const auto x = vec({0.3, -0.5, 0.2, 0.1, 0.1, 0.1, 0.4, 0.0});
  composite cusp(m, {group_penalty({{0, 1, 2}}, 1.0, 0.4)}, {}, le::row_curvature::observed, {7});
  CHECK_THROWS_AS(curvature(cusp, x, {7}), std::invalid_argument);

  using product = ld::independent_product_distrib<group_law>;
  identity I;
  I.dim = 3;
  const auto two = le::make_penalty_term(laplace::penalty::distrib_penalty<product>{product({group_law(I), 2, 1, nullptr})},
                                         {{0, 1, 2, 3, 4, 5}}, {-1, -1}, {0.0, 0.5});
  composite both(m, {two}, {}, le::row_curvature::observed, {7});
  CHECK_THROWS_AS(curvature(both, x, {7}), std::invalid_argument);

  const std::vector<double> b = {0.3, -0.5, 0.2};
  std::vector<double> out(6);
  const auto lasso = univariate_prior(ld::laplace1_distrib{}, 0, 1, 1, {-1}, {1.0});
  CHECK_THROWS_AS((void)lasso.penalty->clone()->curvature_off_radial_kink(b.data(), out.data()), std::invalid_argument);
  const auto group = group_penalty({{0, 1, 2}}, 1.0);
  auto e = group.penalty->clone();
  const double theta[2] = {0.0, 0.5};
  e->set_theta(theta);
  CHECK_THROWS_AS((void)e->derivative(2, 0, nullptr, b.data(), out.data()), std::invalid_argument);
  CHECK(e->curvature_off_radial_kink(b.data(), out.data()));
}
