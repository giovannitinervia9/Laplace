// What laplace_marginal_criterion gives at the last point evaluated (engine/marginal_criterion.hpp, inner_curvature.hpp),
// on models without kinks: the derivative of the mode against differences of the mode, the solves, the entries of the
// inverse and the degrees of freedom against a dense inverse, the information and the penalties' curvature against their
// sum as the inner objective assembles it, the evaluations that follow unchanged, and the refusals.
// Host code: the kernels are launched by the library's functions.

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <memory>
#include <stdexcept>

namespace {

namespace ld = laplace::distrib;
using namespace engine_test;
using namespace fit_accessor_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;

constexpr double bound_algebra = 1e-13;
constexpr double bound_jacobian = 1e-9;

void check_model(const std::string& what, const le::row_model_spec& s, const std::vector<le::penalty_term>& pen,
                 const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<int>& psi, std::vector<double> x0,
                 const std::vector<double>& u0,
                 le::marginal_determinant_information info = le::marginal_determinant_information::observed) {
  INFO(what);
  const auto m = le::build_row_model(s, 2, 7);
  const int n = m.n_coordinates();
  auto make = [&](const std::vector<double>& start) {
    auto c = std::make_unique<criterion>(m, pen, hyper, psi, std::vector<int>{}, start, tight());
    c->set_determinant_information(info);
    return c;
  };
  std::vector<char> keep(n, 1);
  for (int c : psi) keep[c] = 0;
  for (auto route : {le::latent_inverse_route::dense, le::latent_inverse_route::selected, le::latent_inverse_route::automatic}) {
    auto crit = make(x0);
    crit->set_latent_inverse_route(route);
    REQUIRE(std::isfinite(crit->value(vec(u0))));
    REQUIRE(crit->has_point());
    CHECK(crit->last_outer_point() == u0);
    const auto e = check_against_dense(*crit, keep, le::inner_curvature_directions::all_free);
    const auto J = crit->mode_derivative_matrix();
    const auto xhat = crit->inner_point();
    const double ej = mode_derivative_error(J, u0, 1e-3, [&] { return make(xhat); });
    report(what, e, ej);
    CHECK(e.solve <= bound_algebra);
    CHECK(e.entry <= bound_algebra);
    CHECK(e.freedom <= bound_algebra);
    CHECK(e.split <= bound_algebra);
    CHECK(e.products <= bound_algebra);
    CHECK(ej <= bound_jacobian);
    CHECK(crit->coordinates_at_kinks().empty());
    CHECK(crit->inner_decrement() >= 0.0);
    CHECK(crit->inner_decrement() <= 1e-15);

    // H + S is the matrix that the inner objective assembles at the mode
    le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> obj(
        m, pen, [&] {
          std::vector<double> theta;
          for (std::size_t a = 0; a < hyper.size(); ++a) theta.push_back(hyper[a].map.inverse(u0[a]));
          return theta;
        }());
    lo::optimizer_vector g("g", n);
    lo::sparse_curvature_matrix A;
    (void)obj.observed_value_gradient_curvature(vec(xhat), g, A);
    matrix sum = dense(crit->log_likelihood_information());
    const matrix S = dense(crit->penalty_curvature());
    for (std::size_t q = 0; q < sum.size(); ++q) sum[q] += S[q];
    double worst = 0.0;
    std::size_t nonzero = 0;
    for (double v : sum) nonzero += v != 0.0;
    std::size_t seen = 0;
    for (int c = 0; c < n; ++c)
      for (int q = A.col_ptr[c]; q < A.col_ptr[c + 1]; ++q) {
        const int r = A.row_idx[q];
        const double v = sum[r + static_cast<std::size_t>(n) * c];
        worst = std::max(worst, std::abs(A.values[q] - v));
        if (v != 0.0) seen += r == c ? 1 : 2;
      }
    MESSAGE(what, ": H + S against the assembled matrix ", worst / largest(sum));
    CHECK(worst <= 1e-14 * largest(sum));
    CHECK(seen == nonzero);
    // the pivots: their log determinant is that of the free block
    const auto p = crit->inner_curvature_pivots();
    CHECK(p.available);
    CHECK(p.smallest > 0.0);
    CHECK(p.largest >= p.smallest);
    const bool same = crit->determinant_pivots().log_abs_determinant == p.log_abs_determinant;
    CHECK(same == (info == le::marginal_determinant_information::observed));
  }
  // the evaluations after a call to every accessor are those of a criterion that was not asked
  auto asked = make(x0), silent = make(x0);
  const int A = asked->n_outer();
  auto step = [&](criterion& c, const std::vector<double>& u, bool ask) {
    std::vector<double> o;
    lo::optimizer_vector g("g", A);
    lo::dense_curvature_matrix H("H", A, A);
    auto read = [&] {
      if (!ask) return;
      (void)c.degrees_of_freedom(), (void)c.mode_derivative_matrix(), (void)c.inner_decrement();
      (void)c.inverse_curvature_times(wave(n, 0.3)), (void)c.inner_curvature_pivots(), (void)c.determinant_pivots();
    };
    o.push_back(c.value(vec(u)));
    read();
    o.push_back(c.value_gradient(vec(u), g));
    for (int a = 0; a < A; ++a) o.push_back(g(a));
    read();
    o.push_back(c.value_gradient_curvature(vec(u), g, H));
    for (int a = 0; a < A; ++a)
      for (int b = 0; b < A; ++b) o.push_back(H(a, b));
    read();
    return o;
  };
  auto u1 = u0;
  u1[0] += 0.1;
  // sums change order with several threads, and on the device from one launch to the next
  const double rounding = Kokkos::DefaultExecutionSpace().concurrency() == 1 ? 0.0 : 1e-10;
  for (const auto& u : {u0, u1}) {
    const auto a = step(*asked, u, true), b = step(*silent, u, false);
    MESSAGE(what, ": after the accessors against without ", difference(a, b));
    CHECK(difference(a, b) <= rounding * largest(b));
  }
  CHECK(asked->counts().inner_fits == silent->counts().inner_fits);
  CHECK(asked->counts().inner_kernels.calls[2] == silent->counts().inner_kernels.calls[2]);
}

}  // namespace

TEST_CASE("fit accessors: Gaussian with a group prior, a coefficient on the criterion, both determinants") {
  const auto s = gauss_spec(400, 10, 31);
  const std::vector<double> x0(s.n_global + s.n_groups, 0.0);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  check_model("observed", s, pen, {{log_link()}}, {2}, x0, {std::log(0.4), -0.2});
  check_model("expected", s, pen, {{log_link()}}, {2}, x0, {std::log(0.4), -0.2}, le::marginal_determinant_information::expected);
}

TEST_CASE("fit accessors: a Student t prior and two crossed groupings") {
  {
    const auto s = gauss_spec(400, 10, 34);
    const std::vector<double> x0(s.n_global + s.n_groups, 0.0);
    const auto pen = univariate_prior(ld::student_t1_distrib{}, s.n_global, s.n_groups, 1, {0, 1}, {1.0, 4.0});
    check_model("Student t prior", s, {pen}, {{log_link()}, {log_link()}}, {}, x0, {std::log(0.4), std::log(3.0)});
  }
  {
    const auto s = crossed_spec(600, 8, 6, 39);
    const int G = s.n_groups, H = s.crossed[0].n_groups, first = s.n_global + G * s.group_width;
    const auto a = univariate_prior(ld::gaussian1_distrib{}, s.n_global, G, s.group_width, {0}, {1.0});
    std::vector<le::penalty_term> pen = {a, univariate_prior(ld::gaussian1_distrib{}, first, H, 1, {1}, {1.0})};
    std::vector<le::penalty_hyperparameter> hyper = {{log_link()}, {log_link()}};
    std::vector<double> u = {std::log(0.4), std::log(0.3)};
    if (s.group_width == 2) {
      pen.push_back(univariate_prior(ld::gaussian1_distrib{}, s.n_global + 1, G, 2, {2}, {1.0}));
      hyper.push_back({log_link()}), u.push_back(std::log(0.35));
    }
    check_model("crossed", s, pen, hyper, {}, std::vector<double>(first + H, 0.0), u);
  }
}

TEST_CASE("fit accessors: a covariance over the effects of two predictors") {
  const auto s = gauss2_spec(500, 12, 37);
  using chol = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
  chol S;
  S.dim = 2, S.b = laplace::bijector::log_cholesky_bijector{2};
  using mvg = ld::mvgaussian1_distrib<chol>;
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < s.n_groups; ++g) reps.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
  const auto pen = le::make_penalty_term(laplace::penalty::distrib_penalty<mvg>{mvg(S)}, reps, {0, 1, 2});
  check_model("covariance", s, {pen}, {{}, {}, {}}, {2}, std::vector<double>(s.n_global + 2 * s.n_groups, 0.0),
              {-0.7, 0.1, -1.5, -0.2});
}

TEST_CASE("fit accessors: refusals") {
  const auto s = gauss_spec(200, 5, 31);
  const auto m = le::build_row_model(s, 2, 7);
  const int n = m.n_coordinates();
  criterion c(m, {group_gaussian_prior(s, 0, 0, 1.0)}, {{log_link()}}, {}, {}, std::vector<double>(n, 0.0), tight());
  CHECK_FALSE(c.has_point());
  CHECK(c.last_outer_hessian().outer_point.empty());
  CHECK_THROWS_AS((void)c.inner_curvature_pivots(), std::logic_error);
  CHECK_THROWS_AS((void)c.degrees_of_freedom(), std::logic_error);
  CHECK_THROWS_AS((void)c.mode_derivative_matrix(), std::logic_error);
  REQUIRE(std::isfinite(c.value(vec({-0.5}))));
  CHECK_THROWS_AS((void)c.inverse_curvature_times(std::vector<double>(n + 1, 0.0)), std::invalid_argument);
  CHECK_THROWS_AS((void)c.mode_derivative_times({1.0, 2.0}), std::invalid_argument);
  CHECK_THROWS_AS((void)c.inverse_curvature_entry(0, n), std::out_of_range);
  CHECK_THROWS_AS((void)c.inverse_curvature_entry(s.n_global, s.n_global + 1), std::out_of_range);  // two groups never meet
  const double off = c.inverse_curvature_times([&] {
    std::vector<double> e(n, 0.0);
    e[s.n_global + 1] = 1.0;
    return e;
  }())[s.n_global];
  CHECK(off != 0.0);  // that entry through a solve
  // a point where the criterion is not finite leaves nothing to read
  CHECK_FALSE(std::isfinite(c.value(vec({std::numeric_limits<double>::quiet_NaN()}))));
  CHECK_FALSE(c.has_point());
  CHECK_THROWS_AS((void)c.log_likelihood_information(), std::logic_error);
}
