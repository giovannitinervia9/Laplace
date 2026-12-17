// The inner fit of the engine (engine/inner_fit.hpp) on the models of
// engine_models.hpp: Newton through the library's optimizer with the dense
// and the sparse curvature, a Gaussian prior on the group effects with a
// fixed variance, held coordinates, the cache of the last assembly, and the
// stationarity of the fitted point checked on the gradient of the objective.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/inner_fit.hpp>
#include <laplace/sparse/sparse_ldlt.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

lo::optimizer_vector point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

// the group effects of a model start at n_global: a prior N(0, tau^2) on each
std::vector<le::penalty_term> group_prior(const le::row_model_spec& s, double tau) {
  return {group_gaussian_prior(s, 0, -1, tau)};
}

// Newton with a tight stop: the default decrement tolerance (1e-6, absolute) leaves gradients of 1e-3
// on these sizes, which is converged by its rule but too loose to compare two fits
lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-14;
  return nt;
}

template <class Obj>
double gradient_norm(Obj& obj, const lo::optimizer_point& x) {
  lo::optimizer_vector g("g", x.extent(0));
  obj.value_gradient(x, g);
  double m = 0.0;
  for (std::size_t j = 0; j < g.extent(0); ++j) m = std::max(m, std::abs(g(j)));
  return m;
}

}  // namespace

TEST_CASE("engine inner fit: Gaussian with a group prior, dense and sparse curvature agree") {
  const auto s = gauss_spec(2000, 40, 21);
  const auto m = le::build_row_model(s, 2);
  const int N = m.n_coordinates();
  std::vector<double> x0(N, 0.0);
  le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> dense(m, group_prior(s, 0.5));
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> sparse(m, group_prior(s, 0.5));
  const auto rd = le::fit_inner(dense, point(x0), tight());
  const auto rs = le::fit_inner(sparse, point(x0), tight());
  REQUIRE(lo::optimizer_succeeded(rd.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(rs.optimizer.status));
  for (int j = 0; j < N; ++j) CHECK(std::abs(rd.optimizer.point(j) - rs.optimizer.point(j)) <= 1e-7);
  CHECK(gradient_norm(dense, rd.optimizer.point) <= 1e-10);  // polished: at most 3.1e-12 (gcc, 1/8/16 thr.)
  MESSAGE("inner fit gradient norm (Gaussian with a group prior, dense): ", gradient_norm(dense, rd.optimizer.point),
          ", polishing=", rd.polishing_steps);
  CHECK(rd.optimizer.point(1) == doctest::Approx(0.5).epsilon(0.1));   // the slope of x
  CHECK(rd.optimizer.point(3) == doctest::Approx(0.8).epsilon(0.25));  // the slope of w in log sigma
  // every curvature call of the sparse fit ran one kernel of order two, or two with a fallback
  CHECK(rs.kernels.calls[2] == rs.optimizer.curvature_evaluations);
  CHECK(rs.kernels.calls[3] == rs.kernels.expected_fallbacks);

  // the cache: asking again at the fitted point runs no kernel
  sparse.reset_counts();
  lo::optimizer_vector g("g", N);
  lo::sparse_curvature_matrix H("H", N, N);
  sparse.value_gradient_curvature(rs.optimizer.point, g, H);
  sparse.value(rs.optimizer.point);
  CHECK(sparse.counts().calls[2] + sparse.counts().calls[3] == 0);
  CHECK(sparse.counts().reused == 2);
}

// A penalty whose replicate crosses the groups: a random walk over the group effects with a small
// ridge (the Gaussian prior with precision lambda (D'D + I/10), D the first differences), so the sparse
// pattern holds entries outside the arrowhead; dense and sparse curvatures agree, and the fit lands on
// the same point.
TEST_CASE("engine inner fit: a penalty across the groups, outside the arrowhead") {
  const auto s = gauss_spec(1500, 15, 24);
  const auto m = le::build_row_model(s, 2);
  const int N = m.n_coordinates(), G = s.n_groups;
  std::vector<double> S(G * G, 0.0);
  for (int g = 0; g + 1 < G; ++g) {
    S[g + G * g] += 1.0, S[(g + 1) + G * (g + 1)] += 1.0;
    S[g + G * (g + 1)] -= 1.0, S[(g + 1) + G * g] -= 1.0;
  }
  // a small ridge: without it a common shift of the effects is the intercept's, and no minimum is unique
  for (int g = 0; g < G; ++g) S[g + G * g] += 0.1;
  const std::vector<le::penalty_term> pen = {smooth_prior(s.n_global, G, S, -1, std::log(3.0))};
  le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> dense(m, pen);
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> sparse(m, pen);
  // the curvature at a point, entry by entry
  std::vector<double> x(N);
  for (int j = 0; j < N; ++j) x[j] = 0.1 * std::sin(1.0 + j);
  lo::optimizer_vector gd("gd", N), gs("gs", N);
  lo::dense_curvature_matrix Hd("Hd", N, N);
  lo::sparse_curvature_matrix Hs;
  const double fd = dense.observed_value_gradient_curvature(point(x), gd, Hd);
  const double fs = sparse.observed_value_gradient_curvature(point(x), gs, Hs);
  // two assemblies: on the GPU the order of the atomic sums moves the last bits, so the bounds are relative
  CHECK(std::abs(fd - fs) <= 1e-14 * std::abs(fd));
  double eg = 0.0, eh = 0.0, sg = 0.0, sh = 0.0;
  for (int j = 0; j < N; ++j) eg = std::max(eg, std::abs(gd(j) - gs(j))), sg = std::max(sg, std::abs(gd(j)));
  for (int c = 0; c < N; ++c)
    for (int r = c; r < N; ++r) {
      int q = -1;
      for (int k = Hs.col_ptr[c]; k < Hs.col_ptr[c + 1]; ++k)
        if (Hs.row_idx[k] == r) q = k;
      eh = std::max(eh, std::abs(Hd(r, c) - (q >= 0 ? Hs.values[q] : 0.0))), sh = std::max(sh, std::abs(Hd(r, c)));
    }
  CHECK(eg <= 1e-13 * sg);
  CHECK(eh <= 1e-13 * sh);
  const std::vector<double> x0(N, 0.0);
  const auto rd = le::fit_inner(dense, point(x0), tight());
  const auto rs = le::fit_inner(sparse, point(x0), tight());
  REQUIRE(lo::optimizer_succeeded(rd.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(rs.optimizer.status));
  for (int j = 0; j < N; ++j) CHECK(std::abs(rd.optimizer.point(j) - rs.optimizer.point(j)) <= 1e-7);
}

TEST_CASE("engine inner fit: held coordinates keep their value") {
  const auto s = gauss_spec(1000, 20, 22);
  const auto m = le::build_row_model(s, 2);
  std::vector<double> x0(m.n_coordinates(), 0.0);
  x0[2] = -0.25, x0[3] = 0.5;
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> obj(
      m, group_prior(s, 0.5), {}, le::row_curvature::observed_else_expected, {2, 3});
  const auto r = le::fit_inner(obj, point(x0), tight());
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  CHECK(r.optimizer.point(2) == -0.25);
  CHECK(r.optimizer.point(3) == 0.5);
  CHECK(gradient_norm(obj, r.optimizer.point) <= 1e-10);  // polished: at most 3.1e-12 (gcc, 1/8/16 thr.)
  MESSAGE("inner fit gradient norm (held coordinates): ", gradient_norm(obj, r.optimizer.point),
          ", polishing=", r.polishing_steps);
}

TEST_CASE("engine inner fit: gamma with a logistic curve and a group prior, sparse curvature") {
  const auto s = gamma_spec(3000, 30, 23);
  const auto m = le::build_row_model(s, 2);
  std::vector<double> x0(m.n_coordinates(), 0.0);
  x0[0] = 2.5, x0[1] = 4.0, x0[2] = 0.0, x0[3] = -1.0;
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> obj(m, group_prior(s, 0.3));
  const auto r = le::fit_inner(obj, point(x0), tight());
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  CHECK(gradient_norm(obj, r.optimizer.point) <= 1e-10);  // polished: at most 3.1e-12 (gcc, 1/8/16 thr.)
  MESSAGE("inner fit gradient norm (gamma with a logistic curve): ", gradient_norm(obj, r.optimizer.point),
          ", polishing=", r.polishing_steps);
  CHECK(r.optimizer.point(0) == doctest::Approx(3.0).epsilon(0.1));
  CHECK(r.optimizer.point(1) == doctest::Approx(5.0).epsilon(0.1));
  CHECK(std::exp(r.optimizer.point(2)) == doctest::Approx(1.5).epsilon(0.15));
  CHECK(r.optimizer.point(3) == doctest::Approx(-2.0).epsilon(0.1));
}

// The model of prototipi/kokkos_fit/lk.cpp (kokkos_fit_model in engine_models.hpp) on the first 2000
// rows of its data (20 groups). The reference is lk.cpp's inner Newton fit at the hyperparameters and
// the coefficients of sigma of its REML fit, these held, from its start (the mean of y, zeros).
TEST_CASE("engine inner fit: the Gaussian model of the kokkos_fit prototype, against its inner fit") {
  const auto pf = kokkos_fit_model(LAPLACE_REFERENCE_DIR "/../engine/kokkos_fit_2000.csv", -0.91756492601312334,
                                   -4.8811529834528038, -0.98602388660648632, 0.27445795123482364);
  REQUIRE(pf.spec.y.size() == 2000);
  const std::vector<double> ref = {
      1.0729694752594221,    0.51480724758191043,  -0.012087307878737557, 0.38105911958652383,  0.94854753854541107,
      1.1183729016736204,    0.61916808546726221,  -0.44928891864238563,  -1.0618468420269549,  -0.7936525008667431,
      -0.16851228918507982,  -0.98602388660648632, 0.27445795123482364,   -0.072305545896541201, -0.33750084871849761,
      0.45155109890756262,   -0.35501893883035096, 0.23511437028018189,   0.07574402174651787,  0.13083832695868422,
      0.089627103052441121,  -0.1565435842375752,  0.21461069926805948,   0.73996807930533237,  0.27989948288967131,
      0.017267779000870877,  -0.2461451274439444,  -1.2395960344720096,   0.0041662967691373839, -0.22910786401393357,
      0.084581719592005056,  -0.032412682735832241, 0.34526164857802366};
  const auto m = le::build_row_model(pf.spec, 2);
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> obj(
      m, pf.penalties, {}, le::row_curvature::observed_else_expected, pf.held);
  const auto r = le::fit_inner(obj, point(pf.x0), tight());
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  for (std::size_t j = 0; j < ref.size(); ++j) CHECK(std::abs(r.optimizer.point(j) - ref[j]) <= 1e-9);
}

// Model C of prototipi/node_dispatch/hy4_main.cpp (lk3_gamma_model in engine_models.hpp): 2000 rows,
// 20 groups, the response simulated by that driver. The reference is its inner Newton fit at the
// hyperparameter and the coefficient c0 of its REML fit, c0 held, from its start.
TEST_CASE("engine inner fit: the gamma model with a logistic curve of the lk3 prototype, against its inner fit") {
  const auto pf =
      lk3_gamma_model(LAPLACE_REFERENCE_DIR "/../engine/lk3_gamma_2000.csv", 3.6755854596987816, -2.947691401829033);
  REQUIRE(pf.spec.y.size() == 2000);
  const std::vector<double> ref = {
      205.66146954486436,  685.93202540802849,  347.66548474223237,  -2.947691401829033,  -58.807877891149673,
      -34.750703740434972, -11.442377661187981, 10.022696049638867,  100.76602212269947,  45.105349474972101,
      26.839902123318517,  -39.848897262965664, -21.395730126180343, 11.20247382368659,   20.283768992763559,
      -39.761651224268086, 57.499013329736059,  -42.550935671286268, -20.888863073175425, -25.716553264025567,
      -10.887191812090675, 15.043697945548853,  5.7888364757847892,  13.499021388615727};
  const auto m = le::build_row_model(pf.spec, 2);
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> obj(
      m, pf.penalties, {}, le::row_curvature::observed_else_expected, pf.held);
  const auto r = le::fit_inner(obj, point(pf.x0), tight());
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  // measured 2.6e-9: the reference is the prototype's inner fit, whose gradient is 2.5e-8 (sup norm); the
  // polished point's is 6.9e-15
  for (std::size_t j = 0; j < ref.size(); ++j)
    CHECK(std::abs(r.optimizer.point(j) - ref[j]) <= 1e-8 * (1.0 + std::abs(ref[j])));
}

TEST_CASE("engine inner fit: Student t, dense curvature, observed and expected information reach one point") {
  const auto s = student_spec(3000, 24);
  const auto m = le::build_row_model(s, 3);
  const std::vector<double> x0 = {0.0, 0.0, 0.0, 0.0, std::log(10.0)};
  le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> obs(m, {}, {}, le::row_curvature::observed);
  le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> exp(m, {}, {}, le::row_curvature::expected);
  const auto ro = le::fit_inner(obs, point(x0), tight());
  const auto re = le::fit_inner(exp, point(x0), tight());
  REQUIRE(lo::optimizer_succeeded(ro.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(re.optimizer.status));
  for (int j = 0; j < 5; ++j) CHECK(std::abs(ro.optimizer.point(j) - re.optimizer.point(j)) <= 1e-5);
  CHECK(gradient_norm(obs, ro.optimizer.point) <= 1e-10);  // polished: at most 3.1e-12 (gcc, 1/8/16 thr.)
  MESSAGE("inner fit gradient norm (Student t, observed): ", gradient_norm(obs, ro.optimizer.point),
          ", polishing=", ro.polishing_steps);
  CHECK(std::exp(ro.optimizer.point(4)) == doctest::Approx(5.0).epsilon(0.4));
}

namespace {

lo::proximal_newton_optimizer<> tight_proximal() {
  lo::proximal_newton_optimizer<> pn;
  pn.stop_rule.tolerance = 1e-14;
  return pn;
}

}  // namespace

// A lasso on the six coefficients of the location of a Gaussian whose scale is modelled: laplace1 of scale
// s on each (one replicate per coefficient, separable, so the subproblem runs coordinate descent). The
// optimality conditions at the fit: g_j + sign(b_j) / s = 0 where b_j != 0, |g_j| <= 1 / s where b_j = 0,
// g the gradient of the smooth part; g = 0 on the unpenalized coordinates.
TEST_CASE("engine inner fit: a lasso on the location, proximal Newton, against the optimality conditions") {
  const auto s = lasso_spec(2000, 41);
  const auto m = le::build_row_model(s, 2);
  const double scale = 1.0 / 60.0;
  const std::vector<le::penalty_term> pen = {univariate_prior(laplace::distrib::laplace1_distrib{}, 1, 6, 1, {-1}, {scale})};
  le::row_model_composite_objective<engine_distribs, lo::dense_curvature_matrix> obj(m, pen);
  CHECK(obj.nonsmooth_block_count() == 6);
  const std::vector<double> x0(9, 0.0);
  const auto r = le::fit_inner(obj, point(x0), tight_proximal());
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  CHECK(r.polishing_steps == 0);
  lo::optimizer_vector g("g", 9);
  obj.value_gradient(r.optimizer.point, g);
  int zeros = 0;
  for (int j = 0; j < 9; ++j) {
    const double b = r.optimizer.point(j);
    if (j < 1 || j > 6) CHECK(std::abs(g(j)) <= 1e-6);
    else if (b != 0.0) CHECK(std::abs(g(j) + (b > 0.0 ? 1.0 : -1.0) / scale) <= 1e-7 / scale);
    else {
      CHECK(std::abs(g(j)) <= (1.0 + 1e-7) / scale);
      ++zeros;
    }
  }
  MESSAGE("lasso: ", zeros, " coefficients at zero, b1 ", r.optimizer.point(1), ", b4 ", r.optimizer.point(4),
          ", eigenvalue-corrected iterations ", r.optimizer.eigen_modified_iterations);
  CHECK(zeros >= 1);  // at least one coefficient on its kink, where the subgradient condition applies
  CHECK(r.optimizer.point(1) != 0.0);
  CHECK(r.optimizer.point(4) != 0.0);
}

// A group lasso on the same six coefficients: mvpowerexp1 over sigma^2 I with shape 1/2, the penalty
// ||b|| / (2 sigma) plus its constant (not separable: one block, FISTA on the subproblem). At the fit,
// with b != 0, g + b / (2 sigma ||b||) = 0 on the group.
TEST_CASE("engine inner fit: a group lasso on the location, proximal Newton, against the optimality conditions") {
  const auto s = lasso_spec(2000, 42);
  const auto m = le::build_row_model(s, 2);
  using pe = laplace::distrib::mvpowerexp1_distrib<laplace::pdmat::scaled_identity_pdmat>;
  laplace::pdmat::scaled_identity_pdmat I;
  I.dim = 6;
  const double log_sigma = std::log(0.01);
  const auto pen = le::make_penalty_term(laplace::penalty::distrib_penalty<pe>{pe(I)}, {{1, 2, 3, 4, 5, 6}}, {-1, -1},
                                         {log_sigma, 0.5});
  le::row_model_composite_objective<engine_distribs, lo::dense_curvature_matrix> obj(m, {pen});
  CHECK(obj.nonsmooth_block_count() == 1);
  CHECK(!obj.nonsmooth_block_separable(0));
  const std::vector<double> x0(9, 0.0);
  const auto r = le::fit_inner(obj, point(x0), tight_proximal());
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  CHECK(r.polishing_steps == 0);
  lo::optimizer_vector g("g", 9);
  obj.value_gradient(r.optimizer.point, g);
  double nb = 0.0;
  for (int j = 1; j <= 6; ++j) nb += r.optimizer.point(j) * r.optimizer.point(j);
  nb = std::sqrt(nb);
  REQUIRE(nb > 0.0);
  const double c = 1.0 / (2.0 * std::exp(log_sigma) * nb);
  double e = 0.0;
  for (int j = 0; j < 9; ++j) e = std::max(e, std::abs(g(j) + (j >= 1 && j <= 6 ? c * r.optimizer.point(j) : 0.0)));
  MESSAGE("group lasso: ||b|| ", nb, ", stationarity ", e, " in ", r.optimizer.iterations, " iterations");
  CHECK(e <= 1e-6 / (2.0 * std::exp(log_sigma)));  // relative to the size of the subgradient, 1/(2 sigma)
}

namespace {

// the objective without factorized_curvature(): Newton factorizes every curvature itself, as before
// the factor was handed over
template <class O>
struct own_factor_objective {
  using curvature_type = typename O::curvature_type;
  O& o;
  double value(const lo::optimizer_point& x) { return o.value(x); }
  double value_gradient(const lo::optimizer_point& x, const lo::optimizer_vector& g) { return o.value_gradient(x, g); }
  double value_gradient_curvature(const lo::optimizer_point& x, const lo::optimizer_vector& g, curvature_type& H) {
    return o.value_gradient_curvature(x, g, H);
  }
};

// the objective as it is, counting the factors it hands over
template <class O>
struct counted_factor_objective {
  using curvature_type = typename O::curvature_type;
  O& o;
  int handed = 0;
  double value(const lo::optimizer_point& x) { return o.value(x); }
  double value_gradient(const lo::optimizer_point& x, const lo::optimizer_vector& g) { return o.value_gradient(x, g); }
  double value_gradient_curvature(const lo::optimizer_point& x, const lo::optimizer_vector& g, curvature_type& H) {
    return o.value_gradient_curvature(x, g, H);
  }
  auto* factorized_curvature() {
    auto* f = o.factorized_curvature();
    handed += f != nullptr;
    return f;
  }
};

// Newton on obj from x0, once taking the objective's factor and once factorizing itself: the same
// factor of the same matrix, so the same iterates; the factor is handed over at every curvature that
// passed the check (curvatures minus expected fallbacks)
template <class O>
void check_factor_handed_over(O& obj, const std::vector<double>& x0) {
  static_assert(lo::factorized_curvature_objective<O>);
  own_factor_objective<O> own{obj};
  counted_factor_objective<O> counted{obj};
  static_assert(!lo::factorized_curvature_objective<own_factor_objective<O>>);
  obj.reset_counts();
  const auto ro = lo::minimize(tight(), own, point(x0));
  const long fallbacks_own = obj.counts().expected_fallbacks;
  obj.reset_counts();
  const auto rh = lo::minimize(tight(), counted, point(x0));
  const long fallbacks = obj.counts().expected_fallbacks;
  REQUIRE(lo::optimizer_succeeded(rh.status));
  CHECK(rh.status == ro.status);
  CHECK(rh.iterations == ro.iterations);
  CHECK(rh.curvature_evaluations == ro.curvature_evaluations);
  CHECK(rh.value_evaluations == ro.value_evaluations);
  CHECK(fallbacks == fallbacks_own);
  // the same arithmetic up to the order of the kernels' sums (atomics on the device)
  CHECK(std::abs(rh.value - ro.value) <= 1e-12 * (1.0 + std::abs(ro.value)));
  double dx = 0.0;
  for (std::size_t j = 0; j < x0.size(); ++j)
    dx = std::max(dx, std::abs(rh.point(j) - ro.point(j)) / (1.0 + std::abs(ro.point(j))));
  CHECK(dx <= 1e-10);
  // the last curvature is factorized only to compute the decrement of the stop, also from the handed factor
  CHECK(counted.handed == rh.curvature_evaluations - fallbacks);
  CHECK(counted.handed > 0);
  MESSAGE(x0.size(), " coordinates: largest relative difference in the point ", dx, "; iterations ", rh.iterations,
          ", curvatures ", rh.curvature_evaluations, ", factors handed over ",
          counted.handed, ", expected fallbacks ", fallbacks);
}

}  // namespace

TEST_CASE("engine inner fit: Newton takes the factor of the checked curvature from the objective") {
  {
    const auto s = gamma_spec(3000, 30, 23);
    const auto m = le::build_row_model(s, 2);
    std::vector<double> x0(m.n_coordinates(), 0.0);
    x0[0] = 2.5, x0[1] = 4.0, x0[2] = 0.0, x0[3] = -1.0;
    le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> obj(m, group_prior(s, 0.3));
    check_factor_handed_over(obj, x0);
  }
  {
    const auto s = student_spec(3000, 24);
    const auto m = le::build_row_model(s, 3);
    le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> obj(
        m, {}, {}, le::row_curvature::observed_else_expected);
    check_factor_handed_over(obj, {0.0, 0.0, 0.0, 0.0, std::log(10.0)});
  }
  {
    // with observed (no check) nothing is handed over
    const auto s = student_spec(3000, 24);
    const auto m = le::build_row_model(s, 3);
    le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> obj(m, {}, {}, le::row_curvature::observed);
    lo::optimizer_vector g("g", 5);
    lo::dense_curvature_matrix H("H", 5, 5);
    (void)obj.value_gradient_curvature(point({0.0, 0.0, 0.0, 0.0, std::log(10.0)}), g, H);
    CHECK(obj.factorized_curvature() == nullptr);
  }
}

// ------------------------------------------------------------------ proximal Newton on a sparse curvature
// (plan 7.13 step 3): row_model_composite_objective with sparse_curvature_matrix against the dense one on
// the same model and start, the same point and zeros, the optimality conditions, and the three stages of
// the rule for an indefinite sparse H (floor, shift, expected information) read from the report.

namespace {

using sparse_composite = le::row_model_composite_objective<engine_distribs, lo::sparse_curvature_matrix>;
using dense_composite = le::row_model_composite_objective<engine_distribs, lo::dense_curvature_matrix>;
// the composite takes the sparse curvature unless the dense one is named
static_assert(std::is_same_v<le::row_model_composite_objective<engine_distribs>::curvature_type, lo::sparse_curvature_matrix>);

struct proximal_pair {
  lo::optimizer_report dense, sparse;
  double dx = 0.0;  // largest |x_sparse - x_dense| / (1 + |x_dense|)
  int zeros_dense = 0, zeros_sparse = 0, zeros_differ = 0;
};

proximal_pair fit_both(const le::row_model& m, const std::vector<le::penalty_term>& pen, const std::vector<double>& x0,
                       int first, int count, const lo::proximal_newton_optimizer<>& pn) {
  proximal_pair p;
  dense_composite od(m, pen);
  sparse_composite os(m, pen);
  p.dense = le::fit_inner(od, point(x0), pn).optimizer;
  p.sparse = le::fit_inner(os, point(x0), pn).optimizer;
  for (std::size_t j = 0; j < x0.size(); ++j)
    p.dx = std::max(p.dx, std::abs(p.sparse.point(j) - p.dense.point(j)) / (1.0 + std::abs(p.dense.point(j))));
  for (int j = first; j < first + count; ++j) {
    const bool zd = p.dense.point(j) == 0.0, zs = p.sparse.point(j) == 0.0;
    p.zeros_dense += zd, p.zeros_sparse += zs, p.zeros_differ += zd != zs;
  }
  return p;
}

// a lasso of scale s on [first, first + count): g_j + sign(b_j) / s = 0 where b_j != 0, |g_j| <= 1/s at 0,
// g = 0 elsewhere (g the gradient of the smooth part); the largest violation relative to 1/s
template <class O>
double lasso_kkt(O& obj, const lo::optimizer_point& x, int first, int count, double s) {
  const int n = static_cast<int>(x.extent(0));
  lo::optimizer_vector g("g", n);
  obj.value_gradient(x, g);
  double e = 0.0;
  for (int j = 0; j < n; ++j) {
    const bool pen = j >= first && j < first + count;
    if (!pen) e = std::max(e, std::abs(g(j)) * s);
    else if (x(j) != 0.0) e = std::max(e, std::abs(g(j) + (x(j) > 0.0 ? 1.0 : -1.0) / s) * s);
    else e = std::max(e, std::abs(g(j)) * s - 1.0);
  }
  return e;
}

lo::proximal_newton_optimizer<> tight_proximal_sparse() {
  lo::proximal_newton_optimizer<> pn;
  pn.stop_rule.tolerance = 1e-14;
  return pn;
}

}  // namespace

TEST_CASE("engine inner fit: proximal Newton on a sparse curvature against the dense one, lasso and group lasso") {
  {
    const auto s = lasso_spec(2000, 41);
    const auto m = le::build_row_model(s, 2);
    const double scale = 1.0 / 60.0;
    const std::vector<le::penalty_term> pen = {univariate_prior(ld::laplace1_distrib{}, 1, 6, 1, {-1}, {scale})};
    const auto p = fit_both(m, pen, std::vector<double>(9, 0.0), 1, 6, tight_proximal_sparse());
    REQUIRE(lo::optimizer_succeeded(p.sparse.status));
    sparse_composite os(m, pen);
    const double kkt = lasso_kkt(os, p.sparse.point, 1, 6, scale);
    MESSAGE("lasso: dx ", p.dx, ", zeros ", p.zeros_sparse, " (dense ", p.zeros_dense, "), iterations ", p.sparse.iterations,
            " (dense ", p.dense.iterations, "), KKT ", kkt);
    CHECK(p.dx <= 1e-7);
    CHECK(p.zeros_differ == 0);
    CHECK(p.zeros_sparse >= 1);
    CHECK(kkt <= 1e-6);
  }
  {
    const auto s = lasso_spec(2000, 42);
    const auto m = le::build_row_model(s, 2);
    using pe = ld::mvpowerexp1_distrib<laplace::pdmat::scaled_identity_pdmat>;
    laplace::pdmat::scaled_identity_pdmat I;
    I.dim = 6;
    const double log_sigma = std::log(0.01);
    const auto pen = le::make_penalty_term(laplace::penalty::distrib_penalty<pe>{pe(I)}, {{1, 2, 3, 4, 5, 6}}, {-1, -1},
                                           {log_sigma, 0.5});
    const auto p = fit_both(m, {pen}, std::vector<double>(9, 0.0), 1, 6, tight_proximal_sparse());
    REQUIRE(lo::optimizer_succeeded(p.sparse.status));
    sparse_composite os(m, {pen});
    lo::optimizer_vector g("g", 9);
    os.value_gradient(p.sparse.point, g);
    double nb = 0.0;
    for (int j = 1; j <= 6; ++j) nb += p.sparse.point(j) * p.sparse.point(j);
    nb = std::sqrt(nb);
    REQUIRE(nb > 0.0);
    const double c = 1.0 / (2.0 * std::exp(log_sigma) * nb);
    double e = 0.0;
    for (int j = 0; j < 9; ++j) e = std::max(e, std::abs(g(j) + (j >= 1 && j <= 6 ? c * p.sparse.point(j) : 0.0)));
    MESSAGE("group lasso: dx ", p.dx, ", iterations ", p.sparse.iterations, " (dense ", p.dense.iterations,
            "), stationarity ", e);
    CHECK(p.dx <= 1e-7);
    CHECK(e <= 1e-6 / (2.0 * std::exp(log_sigma)));
  }
}

// A lasso on the group effects of the Gaussian with its scale modelled (c0, c1 free), from c0 = -1.5: the
// first curvatures are indefinite (the location-scale cross terms), and at the solution the smooth part's
// H is singular (the intercept and the group effects are collinear in the likelihood, and the lasso has no
// curvature off its kink). The stages of the rule for a sparse H without a factor: the observed H and the
// scaled shift H + t D, whose first try t = 1e-6 does not suffice at the start (read from the objective
// there), so it takes more than one. Whether the nearly singular H near the solution takes the floor
// H + delta I depends on the last bits of the sums (0 floored iterations in 2 of 1000 CUDA runs, at a fit
// that succeeded), so its count is not checked here: the floor is asserted on fixed inputs in "the inner
// target missed at a converged point" and "floors a singular positive semidefinite H" below.
TEST_CASE("engine inner fit: sparse proximal Newton, an indefinite start and a singular H at the solution") {
  const int G = 100;
  const auto s = gauss_spec(20 * G, G, 43);
  const auto m = le::build_row_model(s, 2);
  const int N = m.n_coordinates();
  const double scale = 0.05;
  const std::vector<le::penalty_term> pen = {univariate_prior(ld::laplace1_distrib{}, s.n_global, G, 1, {-1}, {scale})};
  std::vector<double> x0(N, 0.0);
  x0[2] = -1.5;
  const auto pn = tight_proximal_sparse();
  {
    // at the start: neither H, nor H + delta I, nor H + 1e-6 D has a factor
    sparse_composite o(m, pen);
    lo::optimizer_vector g("g", N);
    lo::sparse_curvature_matrix H;
    (void)o.value_gradient_curvature(point(x0), g, H);
    double gamma = 0.0;
    for (int j = 0; j < N; ++j) gamma = std::max(gamma, std::abs(H.values[H.col_ptr[j]]));
    const double delta = pn.sparse_floor * gamma;
    laplace::sparse::sparse_ldlt f;
    const auto pd = laplace::sparse::sparse_ldlt_outcome::positive_definite;
    CHECK(f.factorize(N, H.col_ptr.data(), H.row_idx.data(), H.values.data()) != pd);
    CHECK(f.factorize(N, H.col_ptr.data(), H.row_idx.data(), H.values.data(), delta) != pd);
    std::vector<double> v = H.values;
    for (int j = 0; j < N; ++j) {
      const double d = H.values[H.col_ptr[j]];
      v[H.col_ptr[j]] = d + pn.sparse_shift_start * std::max(std::abs(d), delta);
    }
    CHECK(f.factorize(N, H.col_ptr.data(), H.row_idx.data(), v.data()) != pd);
  }
  const auto p = fit_both(m, pen, x0, s.n_global, G, pn);
  REQUIRE(lo::optimizer_succeeded(p.sparse.status));
  REQUIRE(lo::optimizer_succeeded(p.dense.status));
  sparse_composite os(m, pen);
  const double kkt = lasso_kkt(os, p.sparse.point, s.n_global, G, scale);
  MESSAGE("dx ", p.dx, ", zeros ", p.zeros_sparse, " of ", G, " (dense ", p.zeros_dense, "), iterations ", p.sparse.iterations,
          " (dense ", p.dense.iterations, ", eigen-corrected ", p.dense.eigen_modified_iterations, "), floored ",
          p.sparse.floored_iterations, ", shifted ", p.sparse.shifted_iterations, ", status ",
          static_cast<int>(p.sparse.status), ", KKT ", kkt);
  CHECK(p.dense.eigen_modified_iterations >= 1);  // the start is indefinite
  CHECK(p.sparse.shifted_iterations >= 1);
  CHECK(p.sparse.curvature_evaluations - p.sparse.shifted_iterations - p.sparse.floored_iterations >= 1);  // observed
  CHECK(p.dx <= 1e-6);
  CHECK(p.zeros_differ == 0);
  CHECK(kkt <= 1e-6);
  CHECK(p.sparse.iterations <= 2 * p.dense.iterations + 2);
}

// The group lasso on blocks of five group effects of the same model: FISTA on the subproblem, the scaled
// shift on an indefinite start, the sparse optimizer against the dense one.
TEST_CASE("engine inner fit: sparse proximal Newton, a group lasso on the group effects from an indefinite start") {
  const int G = 100;
  const auto s = gauss_spec(20 * G, G, 43);
  const auto m = le::build_row_model(s, 2);
  const int N = m.n_coordinates();
  using pe = ld::mvpowerexp1_distrib<laplace::pdmat::scaled_identity_pdmat>;
  laplace::pdmat::scaled_identity_pdmat I;
  I.dim = 5;
  std::vector<std::vector<int>> reps;
  for (int b = 0; b + 5 <= G; b += 5) reps.push_back({4 + b, 5 + b, 6 + b, 7 + b, 8 + b});
  const double log_sigma = std::log(0.1);
  const auto pen = le::make_penalty_term(laplace::penalty::distrib_penalty<pe>{pe(I)}, reps, {-1, -1}, {log_sigma, 0.5});
  std::vector<double> x0(N, 0.0);
  x0[2] = -1.5;
  const auto p = fit_both(m, {pen}, x0, s.n_global, G, tight_proximal_sparse());
  MESSAGE("group lasso sparse report: status ", static_cast<int>(p.sparse.status), ", iterations ", p.sparse.iterations,
          ", floored ", p.sparse.floored_iterations, ", shifted ", p.sparse.shifted_iterations, ", dense status ",
          static_cast<int>(p.dense.status), ", dense iterations ", p.dense.iterations);
  REQUIRE(lo::optimizer_succeeded(p.sparse.status));
  REQUIRE(lo::optimizer_succeeded(p.dense.status));  // with the dense floor: in every repeat (gcc 1, 8, 12, 16 threads, CUDA)
  // stationarity: g_g + b_g / (2 sigma |b_g|) = 0 on a group with b_g != 0, |g_g| <= 1 / (2 sigma) at 0, g = 0
  // on the unpenalized coordinates; the largest violation relative to 1 / (2 sigma)
  sparse_composite os(m, {pen});
  lo::optimizer_vector g("g", N);
  os.value_gradient(p.sparse.point, g);
  const double unit = 1.0 / (2.0 * std::exp(log_sigma));
  double e = 0.0;
  for (int j = 0; j < 4; ++j) e = std::max(e, std::abs(g(j)) / unit);
  for (const auto& r : reps) {
    double nb = 0.0, ng = 0.0;
    for (int c : r) nb += p.sparse.point(c) * p.sparse.point(c), ng += g(c) * g(c);
    nb = std::sqrt(nb), ng = std::sqrt(ng);
    if (nb > 0.0) {
      double v2 = 0.0;
      for (int c : r) v2 += std::pow(g(c) + unit * p.sparse.point(c) / nb, 2);
      e = std::max(e, std::sqrt(v2) / unit);
    } else {
      e = std::max(e, ng / unit - 1.0);
    }
  }
  MESSAGE("group lasso: dx ", p.dx, ", iterations ", p.sparse.iterations, " (dense ", p.dense.iterations, "), floored ",
          p.sparse.floored_iterations, ", shifted ", p.sparse.shifted_iterations, ", status ",
          static_cast<int>(p.sparse.status), ", stationarity ", e);
  CHECK(p.sparse.shifted_iterations >= 1);
  CHECK(p.dx <= 1e-6);
  CHECK(p.zeros_differ == 0);
  CHECK(e <= 1e-5);  // measured up to 9.6e-7 (the floor and shift counts move with the order of the sums)
}

namespace {

// A quadratic f(x) = x'Ax/2 - b'x with A = [[2, 0.5, 0], [0.5, 2, 0], [0, 0, 2]], no penalty. Its curvature is
// stored in one pattern, or (move) in two patterns of the same size alternating from one evaluation to the
// next: (2, 1) as an explicit zero, then (2, 0) instead. An index of the columns kept from the first pattern
// would read the second one's values at the wrong positions (the diagonal of column 1 as 0).
struct moving_pattern_quadratic {
  using curvature_type = lo::sparse_curvature_matrix;
  bool move = true;
  int calls = 0;
  double value(const lo::optimizer_point& x) {
    return 0.5 * (2.0 * x(0) * x(0) + x(0) * x(1) + 2.0 * x(1) * x(1) + 2.0 * x(2) * x(2)) - x(0) - x(1) - x(2);
  }
  double value_gradient(const lo::optimizer_point& x, const lo::optimizer_vector& g) {
    g(0) = 2.0 * x(0) + 0.5 * x(1) - 1.0, g(1) = 0.5 * x(0) + 2.0 * x(1) - 1.0, g(2) = 2.0 * x(2) - 1.0;
    return value(x);
  }
  double value_gradient_curvature(const lo::optimizer_point& x, const lo::optimizer_vector& g, curvature_type& H) {
    H.n = 3;
    if (!move || calls++ % 2 == 0) {
      H.col_ptr = {0, 2, 4, 5}, H.row_idx = {0, 1, 1, 2, 2}, H.values = {2.0, 0.5, 2.0, 0.0, 2.0};
    } else {
      H.col_ptr = {0, 3, 4, 5}, H.row_idx = {0, 1, 2, 1, 2}, H.values = {2.0, 0.5, 0.0, 2.0, 2.0};
    }
    return value_gradient(x, g);
  }
  double nonsmooth_value(const lo::optimizer_point&) { return 0.0; }
  void nonsmooth_prox(const lo::optimizer_point& v, double, const lo::optimizer_vector& z) {
    for (std::size_t j = 0; j < v.extent(0); ++j) z(j) = v(j);
  }
  int nonsmooth_block_count() const { return 0; }
  double weak_convexity_constant(int) { return 0.0; }
};

}  // namespace

// The column index of a sparse H is rebuilt whenever the pattern changes, even at the same number of entries:
// the same matrix stored in two alternating patterns gives the iterates of the same matrix in one pattern.
// One FISTA step per subproblem, so every iteration's product enters the point.
TEST_CASE("engine inner fit: sparse proximal Newton follows a curvature pattern that changes at the same size") {
  auto pn = tight_proximal_sparse();
  pn.max_inner_sweeps = 1;
  moving_pattern_quadratic moving, fixed;
  fixed.move = false;
  const auto rm = lo::minimize(pn, moving, point({3.0, -2.0, 1.0}));
  const auto rf = lo::minimize(pn, fixed, point({3.0, -2.0, 1.0}));
  REQUIRE(lo::optimizer_succeeded(rm.status));
  REQUIRE(lo::optimizer_succeeded(rf.status));
  MESSAGE("moving pattern: iterations ", rm.iterations, ", fixed pattern: ", rf.iterations);
  CHECK(rm.curvature_evaluations >= 2);  // the second pattern was read
  CHECK(rm.iterations == rf.iterations);
  for (int j = 0; j < 3; ++j) CHECK(rm.point(j) == rf.point(j));
  CHECK(std::abs(rm.point(0) - 0.4) <= 1e-7);  // the minimizer, A x = 1: (0.4, 0.4, 0.5)
  CHECK(std::abs(rm.point(2) - 0.5) <= 1e-7);
}

namespace {

// s(x) = K + a (x - c)^2 / 2 on one coordinate, with K = 1e6 so that eps |f| is about 2.2e-10, and a value
// raised by 1e-7 at every point but the start: the gradient and the curvature are those of the quadratic,
// and no step from the start passes Armijo's test, as when the remaining decrease is below the rounding of
// f. The start sits where the model's decrement a (x0 - c)^2 / 2 is `ratio` eps |f(x0)|.
template <class Curvature>
struct stall_quadratic {
  using curvature_type = Curvature;
  double K = 1e6, a = 1.0, c = 0.5, x0 = 0.0;
  // a < 0: the curvature is -|a| (the decrement after the eigenvalue correction or the scaled shift is NaN)
  stall_quadratic(double ratio, double curvature = 1.0) : a(curvature) {
    const double target = ratio * std::numeric_limits<double>::epsilon() * K;
    x0 = c + std::sqrt(2.0 * target / std::abs(a));
  }
  double value(const lo::optimizer_point& x) {
    return K + 0.5 * std::abs(a) * (x(0) - c) * (x(0) - c) + (x(0) == x0 ? 0.0 : 1e-7);
  }
  double value_gradient(const lo::optimizer_point& x, const lo::optimizer_vector& g) {
    g(0) = std::abs(a) * (x(0) - c);
    return value(x);
  }
  double value_gradient_curvature(const lo::optimizer_point& x, const lo::optimizer_vector& g, curvature_type& H) {
    if constexpr (std::is_same_v<Curvature, lo::sparse_curvature_matrix>) {
      H.n = 1, H.col_ptr = {0, 1}, H.row_idx = {0}, H.values = {a};
    } else {
      H(0, 0) = a;
    }
    return value_gradient(x, g);
  }
  double nonsmooth_value(const lo::optimizer_point&) { return 0.0; }
  void nonsmooth_prox(const lo::optimizer_point& v, double, const lo::optimizer_vector& z) { z(0) = v(0); }
  int nonsmooth_block_count() const { return 0; }
  double weak_convexity_constant(int) { return 0.0; }
};

template <class Curvature>
void check_stall_at_resolution(const char* storage) {
  using Q = stall_quadratic<Curvature>;
  auto pn = tight_proximal_sparse();
  {
    Q q(2.0);
    const auto r = lo::minimize(pn, q, point({q.x0}));
    MESSAGE(std::string(storage), ", decrement 2 eps |f|: status ", static_cast<int>(r.status), ", iterations ", r.iterations,
            ", decrement ", r.decrement);
    CHECK(r.status == lo::optimizer_status::converged_at_resolution);
    CHECK(r.point(0) == q.x0);
  }
  {
    Q q(2.0);
    auto p1 = pn;
    p1.stall_resolution_multiple = 1.0;
    const auto r = lo::minimize(p1, q, point({q.x0}));
    CHECK_FALSE(lo::optimizer_succeeded(r.status));
  }
  {  // not converged: a stall at 10 eps |f| stays a failure
    Q q(10.0);
    const auto r = lo::minimize(pn, q, point({q.x0}));
    MESSAGE(std::string(storage), ", decrement 10 eps |f|: status ", static_cast<int>(r.status));
    CHECK_FALSE(lo::optimizer_succeeded(r.status));
  }
  {  // a negative curvature: corrected or shifted, the decrement is NaN, and the stall stays a failure
    Q q(2.0, -1.0);
    const auto r = lo::minimize(pn, q, point({q.x0}));
    MESSAGE(std::string(storage), ", negative curvature: status ", static_cast<int>(r.status), ", decrement ", r.decrement,
            ", eigen-corrected ", r.eigen_modified_iterations, ", shifted ", r.shifted_iterations);
    CHECK(std::isnan(r.decrement));
    CHECK_FALSE(lo::optimizer_succeeded(r.status));
  }
}

}  // namespace

// A line search that cannot move x ends as converged_at_resolution when the model's decrement at x is finite
// and at most max(tolerance, stall_resolution_multiple eps |f|) (4 by default), and as a failure otherwise:
// at 2 eps |f| the run converges with the default and stalls with the multiple at 1; at 10 eps |f|, or with
// a NaN decrement (a negative curvature, eigenvalue-corrected or shifted), it stays a failure. Both storages.
TEST_CASE("engine inner fit: proximal Newton at a point converged to the resolution of f") {
  check_stall_at_resolution<lo::sparse_curvature_matrix>("sparse");
  check_stall_at_resolution<lo::dense_curvature_matrix>("dense");
}

namespace {

// The state of the sparse group lasso fit of the test above at the start of its iteration 9, taken on one
// host thread and on eight (tests/data/engine/stall_group_lasso_k9_{1,8}thread.txt: s(x), x, g and the
// observed H, in hexadecimal): the two H differ in the last bits of a few entries, and the one of one thread
// has a Cholesky factor while the other has not. The smooth part is the quadratic model
// s + g'd + d'Hd/2 (d = y - x) around that state, the kinked part the group lasso of the model above.
struct stored_state {
  int n = 0;
  double s = 0.0;
  std::vector<double> x, g, v;
  std::vector<int> p, r;
};

stored_state read_stored_state(const std::string& path) {
  stored_state st;
  std::ifstream in(path);
  REQUIRE(in.good());
  std::string key, val;
  while (in >> key >> val) {
    if (key == "n") st.n = std::stoi(val);
    else if (key == "s") st.s = std::strtod(val.c_str(), nullptr);
    else if (key == "x") st.x.push_back(std::strtod(val.c_str(), nullptr));
    else if (key == "g") st.g.push_back(std::strtod(val.c_str(), nullptr));
    else if (key == "p") st.p.push_back(std::stoi(val));
    else if (key == "r") st.r.push_back(std::stoi(val));
    else if (key == "v") st.v.push_back(std::strtod(val.c_str(), nullptr));
  }
  REQUIRE(static_cast<int>(st.x.size()) == st.n);
  REQUIRE(static_cast<int>(st.p.size()) == st.n + 1);
  REQUIRE(st.r.size() == st.v.size());
  return st;
}

struct stored_state_composite {
  using curvature_type = lo::sparse_curvature_matrix;
  const stored_state* st;
  sparse_composite* kinked;  // the group lasso: only its nonsmooth part is read
  double quadratic(const lo::optimizer_point& y, std::vector<double>* grad) const {
    const int n = st->n;
    std::vector<double> d(n), hd(n, 0.0);
    for (int i = 0; i < n; ++i) d[i] = y(i) - st->x[i];
    for (int c = 0; c < n; ++c)
      for (int q = st->p[c]; q < st->p[c + 1]; ++q) {
        const int row = st->r[q];
        hd[row] += st->v[q] * d[c];
        if (row != c) hd[c] += st->v[q] * d[row];
      }
    double lin = 0.0, quad = 0.0;
    for (int i = 0; i < n; ++i) lin += st->g[i] * d[i], quad += d[i] * hd[i];
    if (grad)
      for (int i = 0; i < n; ++i) (*grad)[i] = st->g[i] + hd[i];
    return st->s + lin + 0.5 * quad;
  }
  double value(const lo::optimizer_point& y) { return quadratic(y, nullptr); }
  double value_gradient(const lo::optimizer_point& y, const lo::optimizer_vector& g) {
    std::vector<double> gr(st->n);
    const double f = quadratic(y, &gr);
    for (int i = 0; i < st->n; ++i) g(i) = gr[i];
    return f;
  }
  double value_gradient_curvature(const lo::optimizer_point& y, const lo::optimizer_vector& g, curvature_type& H) {
    H.n = st->n, H.col_ptr = st->p, H.row_idx = st->r, H.values = st->v;
    return value_gradient(y, g);
  }
  double nonsmooth_value(const lo::optimizer_point& y) { return kinked->nonsmooth_value(y); }
  void nonsmooth_prox(const lo::optimizer_point& v, double t, const lo::optimizer_vector& z) { kinked->nonsmooth_prox(v, t, z); }
  int nonsmooth_block_count() const { return kinked->nonsmooth_block_count(); }
  std::pair<int, int> nonsmooth_block_range(int b) const { return kinked->nonsmooth_block_range(b); }
  bool nonsmooth_block_separable(int b) const { return kinked->nonsmooth_block_separable(b); }
  double nonsmooth_coordinate_prox(int b, int j, double v, double t) { return kinked->nonsmooth_coordinate_prox(b, j, v, t); }
  double weak_convexity_constant(int b) { return kinked->weak_convexity_constant(b); }
};

}  // namespace

// The inner target missed at a converged point (FISTA on the group lasso): from the state of one thread,
// whose H factors, the inner measure read through that factor stays at a rounding floor of about 4e-13
// above its target 0.01 d'Hd/2 (the decrement is about 2.5e-19), the stop rule reads the inner measure
// and gives no verdict, and the inner point is no better than x: without the rule for a stall at a
// converged point (tolerance and stall_resolution_multiple at 0) the run stalls; with it the run ends
// converged_at_resolution at the same point. From the state of eight threads, whose H has no factor, the
// floor H + delta I is taken and the run converges either way.
TEST_CASE("engine inner fit: proximal Newton, the inner target missed at a converged point") {
  const int G = 100;
  const auto s = gauss_spec(20 * G, G, 43);
  const auto m = le::build_row_model(s, 2);
  using pe = ld::mvpowerexp1_distrib<laplace::pdmat::scaled_identity_pdmat>;
  laplace::pdmat::scaled_identity_pdmat I;
  I.dim = 5;
  std::vector<std::vector<int>> reps;
  for (int b = 0; b + 5 <= G; b += 5) reps.push_back({4 + b, 5 + b, 6 + b, 7 + b, 8 + b});
  const auto pen = le::make_penalty_term(laplace::penalty::distrib_penalty<pe>{pe(I)}, reps, {-1, -1}, {std::log(0.1), 0.5});
  sparse_composite kinked(m, {pen});
  for (int threads : {1, 8}) {
    const auto st = read_stored_state(std::string(LAPLACE_REFERENCE_DIR "/../engine/stall_group_lasso_k9_") +
                                      std::to_string(threads) + "thread.txt");
    stored_state_composite o{&st, &kinked};
    laplace::sparse::sparse_ldlt f;
    const bool factors = f.factorize(st.n, st.p.data(), st.r.data(), st.v.data()) ==
                         laplace::sparse::sparse_ldlt_outcome::positive_definite;
    auto with = tight_proximal_sparse();
    auto without = with;
    without.stop_rule.tolerance = 0.0, without.stall_resolution_multiple = 0.0;
    const auto rw = lo::minimize(with, o, point(st.x));
    const auto ro = lo::minimize(without, o, point(st.x));
    MESSAGE(threads, " thread(s): H factors ", factors, "; with the rule status ", static_cast<int>(rw.status), ", decrement ",
            rw.decrement, ", floored ", rw.floored_iterations, "; without it status ", static_cast<int>(ro.status));
    REQUIRE(lo::optimizer_succeeded(rw.status));
    double dx = 0.0;
    for (int j = 0; j < st.n; ++j) dx = std::max(dx, std::abs(rw.point(j) - st.x[j]));
    CHECK(dx <= 1e-9);
    if (threads == 1) {
      CHECK(factors);
      CHECK(rw.status == lo::optimizer_status::converged_at_resolution);
      CHECK(ro.status == lo::optimizer_status::stalled);
    } else {
      CHECK_FALSE(factors);
      CHECK(rw.floored_iterations >= 1);
    }
  }
}

namespace {

template <class Curvature>
void check_newton_stall_at_resolution(const char* storage) {
  using Q = stall_quadratic<Curvature>;
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-14;
  {
    Q q(2.0);
    const auto r = lo::minimize(nt, q, point({q.x0}));
    MESSAGE(std::string(storage), " Newton, decrement 2 eps |f|: status ", static_cast<int>(r.status), ", decrement ",
            r.decrement);
    CHECK(r.status == lo::optimizer_status::converged_at_resolution);
    CHECK(r.point(0) == q.x0);
  }
  {
    Q q(2.0);
    auto n1 = nt;
    n1.stall_resolution_multiple = 1.0;
    CHECK_FALSE(lo::optimizer_succeeded(lo::minimize(n1, q, point({q.x0})).status));
  }
  {  // not converged
    Q q(10.0);
    const auto r = lo::minimize(nt, q, point({q.x0}));
    MESSAGE(std::string(storage), " Newton, decrement 10 eps |f|: status ", static_cast<int>(r.status));
    CHECK_FALSE(lo::optimizer_succeeded(r.status));
  }
  {  // a negative curvature: no Newton step, the decrement is NaN
    Q q(2.0, -1.0);
    const auto r = lo::minimize(nt, q, point({q.x0}));
    MESSAGE(std::string(storage), " Newton, negative curvature: status ", static_cast<int>(r.status), ", decrement ",
            r.decrement);
    CHECK(std::isnan(r.decrement));
    CHECK_FALSE(lo::optimizer_succeeded(r.status));
  }
}

}  // namespace

// The same rule in newton_optimizer: a failed line search ends as converged_at_resolution when the Newton
// decrement is finite and at most max(tolerance, stall_resolution_multiple eps |f|), and as a failure
// otherwise (10 eps |f|; a negative curvature, with no Newton step and a NaN decrement). Both storages.
TEST_CASE("engine inner fit: Newton at a point converged to the resolution of f") {
  check_newton_stall_at_resolution<lo::sparse_curvature_matrix>("sparse");
  check_newton_stall_at_resolution<lo::dense_curvature_matrix>("dense");
}

namespace {

// f = (x0 + x1 - 1)^2 / 2: H = [[1, 1], [1, 1]], singular and positive semidefinite, with no Cholesky
// factor and no negative eigenvalue for the correction to lift; its minimizers are the line x0 + x1 = 1.
template <class Curvature>
struct singular_quadratic {
  using curvature_type = Curvature;
  double value(const lo::optimizer_point& x) { return 0.5 * (x(0) + x(1) - 1.0) * (x(0) + x(1) - 1.0); }
  double value_gradient(const lo::optimizer_point& x, const lo::optimizer_vector& g) {
    g(0) = g(1) = x(0) + x(1) - 1.0;
    return value(x);
  }
  double value_gradient_curvature(const lo::optimizer_point& x, const lo::optimizer_vector& g, curvature_type& H) {
    if constexpr (std::is_same_v<Curvature, lo::sparse_curvature_matrix>) {
      H.n = 2, H.col_ptr = {0, 2, 3}, H.row_idx = {0, 1, 1}, H.values = {1.0, 1.0, 1.0};
    } else {
      H(0, 0) = H(0, 1) = H(1, 0) = H(1, 1) = 1.0;
    }
    return value_gradient(x, g);
  }
  double nonsmooth_value(const lo::optimizer_point&) { return 0.0; }
  void nonsmooth_prox(const lo::optimizer_point& v, double, const lo::optimizer_vector& z) { z(0) = v(0), z(1) = v(1); }
  int nonsmooth_block_count() const { return 0; }
  double weak_convexity_constant(int) { return 0.0; }
};

template <class Curvature>
void check_singular_floor(const char* storage) {
  singular_quadratic<Curvature> q;
  auto pn = tight_proximal_sparse();
  const auto r = lo::minimize(pn, q, point({2.0, 3.0}));
  MESSAGE(std::string(storage), " singular H: status ", static_cast<int>(r.status), ", iterations ", r.iterations,
          ", floored ", r.floored_iterations, ", eigen-corrected ", r.eigen_modified_iterations, ", decrement ", r.decrement,
          ", from the prox mapping ", r.decrement_from_prox_mapping);
  REQUIRE(lo::optimizer_succeeded(r.status));
  CHECK(r.floored_iterations >= 1);
  CHECK(r.eigen_modified_iterations == 0);
  CHECK_FALSE(r.decrement_from_prox_mapping);
  CHECK(std::abs(r.point(0) + r.point(1) - 1.0) <= 1e-7);
}

}  // namespace

// A singular positive semidefinite H takes the floor H + delta I on both storages (on the dense one the
// eigenvalue correction leaves it, having no negative eigenvalue), and the decrement is read through its factor.
TEST_CASE("engine inner fit: proximal Newton floors a singular positive semidefinite H on both storages") {
  check_singular_floor<lo::sparse_curvature_matrix>("sparse");
  check_singular_floor<lo::dense_curvature_matrix>("dense");
}

// Each stage of the rule for a sparse H without a factor, on fixed inputs (the stored states above), with
// exact counts after one iteration (max_iterations 0: the stage is taken, then the budget ends the run):
// the one-thread state of the group lasso at iteration 9 takes the observed H; the eight-thread state takes
// the floor; the lasso's state at its start (tests/data/engine/shift_lasso_k0.txt), where neither H, nor
// H + delta I, nor H + 1e-6 D has a factor, takes the scaled shift after more than one try.
TEST_CASE("engine inner fit: proximal Newton, each stage of the curvature rule on fixed inputs") {
  const int G = 100;
  const auto s = gauss_spec(20 * G, G, 43);
  const auto m = le::build_row_model(s, 2);
  using pe = ld::mvpowerexp1_distrib<laplace::pdmat::scaled_identity_pdmat>;
  laplace::pdmat::scaled_identity_pdmat I;
  I.dim = 5;
  std::vector<std::vector<int>> reps;
  for (int b = 0; b + 5 <= G; b += 5) reps.push_back({4 + b, 5 + b, 6 + b, 7 + b, 8 + b});
  const auto group = le::make_penalty_term(laplace::penalty::distrib_penalty<pe>{pe(I)}, reps, {-1, -1}, {std::log(0.1), 0.5});
  const auto lasso = univariate_prior(ld::laplace1_distrib{}, s.n_global, G, 1, {-1}, {0.05});
  sparse_composite kinked_group(m, {group}), kinked_lasso(m, {lasso});
  auto one = tight_proximal_sparse();
  one.max_iterations = 0;
  struct expected_stage {
    const char* file;
    sparse_composite* kinked;
    int floored, shifted;
  };
  const expected_stage cases[] = {{"stall_group_lasso_k9_1thread.txt", &kinked_group, 0, 0},
                                  {"stall_group_lasso_k9_8thread.txt", &kinked_group, 1, 0},
                                  {"shift_lasso_k0.txt", &kinked_lasso, 0, 1}};
  for (const auto& c : cases) {
    const auto st = read_stored_state(std::string(LAPLACE_REFERENCE_DIR "/../engine/") + c.file);
    stored_state_composite o{&st, c.kinked};
    const auto r = lo::minimize(one, o, point(st.x));
    MESSAGE(std::string(c.file), ": status ", static_cast<int>(r.status), ", floored ", r.floored_iterations, ", shifted ",
            r.shifted_iterations, ", curvature evaluations ", r.curvature_evaluations);
    CHECK(r.floored_iterations == c.floored);
    CHECK(r.shifted_iterations == c.shifted);
  }
  {  // the shift's first try does not suffice on the lasso's start: H, H + delta I and H + 1e-6 D have no factor
    const auto st = read_stored_state(std::string(LAPLACE_REFERENCE_DIR "/../engine/shift_lasso_k0.txt"));
    double gamma = 0.0;
    for (int j = 0; j < st.n; ++j) gamma = std::max(gamma, std::abs(st.v[st.p[j]]));
    const double delta = one.sparse_floor * gamma;
    laplace::sparse::sparse_ldlt f;
    const auto pd = laplace::sparse::sparse_ldlt_outcome::positive_definite;
    CHECK(f.factorize(st.n, st.p.data(), st.r.data(), st.v.data()) != pd);
    CHECK(f.factorize(st.n, st.p.data(), st.r.data(), st.v.data(), delta) != pd);
    std::vector<double> v = st.v;
    for (int j = 0; j < st.n; ++j) v[st.p[j]] = st.v[st.p[j]] + one.sparse_shift_start * std::max(std::abs(st.v[st.p[j]]), delta);
    CHECK(f.factorize(st.n, st.p.data(), st.r.data(), v.data()) != pd);
  }
}

namespace {

std::vector<double> start_of(const le::row_model& m) { return le::row_model_start_value<engine_distribs>(m); }

// the Gaussian of gauss_spec without groups, with the location's intercept b0 and log sigma's intercept c0 as
// arguments; coordinates b0, b1, c0, c1
le::row_model_spec gauss_far_spec(int n, std::uint64_t seed, double b0, double c0) {
  rng r(seed);
  le::row_model_spec m;
  m.n_predictors = 2, m.distrib = GAUSS, m.n_global = 4;
  std::vector<double> x(n), w(n), one(n, 1.0);
  m.y.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm(), w[i] = r.unif() - 0.5;
    m.y[i] = b0 + 0.5 * std::exp(c0 + 0.3) * x[i] + std::exp(c0 + 0.8 * w[i]) * r.norm();
  }
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3)};
  m.nodes = {link_node(1)};
  m.param_value = {0, 2};
  return m;
}

std::string refusal(const le::row_model& m) {
  try {
    (void)start_of(m);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

}  // namespace

// On data that lie on a curve whose asymptote is 1.05 times their largest value, the logistic curve's start
// recovers the curve; a link node, a response without a positive value and a band without a line are refused.
TEST_CASE("engine start: the logistic curve's start from its data") {
  const double A = 7.0, xm = 5.0, sc = 1.5, tmax = xm - sc * std::log(0.05);  // A / (1 + e^((xm - tmax)/s)) = A / 1.05
  std::vector<double> t, y;
  for (int i = 0; i <= 200; ++i) t.push_back(tmax * i / 200.0), y.push_back(A / (1.0 + std::exp((xm - t.back()) / sc)));
  le::pointwise_node curve;
  curve.kind = le::pointwise_node_kind::logistic_curve;
  double in[3];
  curve.start_from_data(y, t, in);
  CHECK(std::abs(in[0] - A) <= 1e-13 * A);
  CHECK(std::abs(in[1] - xm) <= 1e-11 * xm);
  CHECK(std::abs(in[2] - sc) <= 1e-11 * sc);
  CHECK_THROWS_AS(link_node(0).start_from_data(y, t, in), std::invalid_argument);
  CHECK_THROWS_AS(curve.start_from_data(std::vector<double>(t.size(), -1.0), t, in), std::invalid_argument);
  CHECK_THROWS_AS(curve.start_from_data(y, std::vector<double>(t.size(), 3.0), in), std::invalid_argument);
}

// The Gaussian with a group prior: the start is (mean, 0, log sd, 0, zeros) from gaussian1's own start, and the
// fit from it reaches the point of the fit from zeros.
TEST_CASE("engine start: a Gaussian with a group prior started without x0") {
  const auto s = gauss_spec(2000, 40, 21);
  const auto m = le::build_row_model(s, 2);
  const int N = m.n_coordinates();
  const auto th = ld::distrib_param_values(ld::distrib_start_value(ld::gaussian1_distrib{}, s.y, std::vector<double>{}));
  const auto x = start_of(m);
  CHECK(std::abs(x[0] - th[0]) <= 1e-13 * (1.0 + std::abs(th[0])));
  CHECK(std::abs(x[2] - std::log(th[1])) <= 1e-13 * (1.0 + std::abs(std::log(th[1]))));
  for (int j : {1, 3}) CHECK(x[j] == 0.0);
  for (int j = 4; j < N; ++j) CHECK(x[j] == 0.0);
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> o(m, group_prior(s, 0.5));
  const auto r0 = le::fit_inner(o, point(std::vector<double>(N, 0.0)), tight());
  const auto r1 = le::fit_inner(o, tight());
  REQUIRE(lo::optimizer_succeeded(r0.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(r1.optimizer.status));
  for (int j = 0; j < N; ++j) CHECK(std::abs(r1.optimizer.point(j) - r0.optimizer.point(j)) <= 1e-7);
}

// A Gaussian far from zero (location 100, log sigma -4): the fit from zeros does not end within 200 iterations,
// the fit from the start converges.
TEST_CASE("engine start: a Gaussian far from zero converges from its start") {
  const auto s = gauss_far_spec(2000, 11, 100.0, -4.0);
  const auto m = le::build_row_model(s, 2);
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> o(m, {});
  auto nt = tight();
  nt.max_iterations = 200;
  const auto r0 = le::fit_inner(o, point(std::vector<double>(4, 0.0)), nt);
  const auto r1 = le::fit_inner(o, nt);
  const auto rt = le::fit_inner(o, point({100.0, 0.5 * std::exp(-3.7), -4.0, 0.8}), nt);
  MESSAGE("far Gaussian: from zeros status ", static_cast<int>(r0.optimizer.status), " after ", r0.optimizer.iterations,
          " iterations; from the start ", r1.optimizer.iterations, "; from the truth ", rt.optimizer.iterations);
  CHECK(!lo::optimizer_succeeded(r0.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(r1.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(rt.optimizer.status));
  for (int j = 0; j < 4; ++j)
    CHECK(std::abs(r1.optimizer.point(j) - rt.optimizer.point(j)) <= 1e-9 * (1.0 + std::abs(rt.optimizer.point(j))));
}

// The gamma model of the lk3 prototype (a logistic curve on the mean): the curve's inputs start from the
// node's own start, log sigma from gamma1's; the fit from it reaches the fit from the caller's start (150,
// 600, 300, c0), every coordinate free.
TEST_CASE("engine start: the lk3 gamma model with a logistic curve started without x0") {
  const auto pf =
      lk3_gamma_model(LAPLACE_REFERENCE_DIR "/../engine/lk3_gamma_2000.csv", 3.6755854596987816, -2.947691401829033);
  const auto m = le::build_row_model(pf.spec, 2);
  const auto x = start_of(m);
  double in[3];
  pf.spec.nodes[0].start_from_data(pf.spec.y, pf.spec.data_column[0], in);
  for (int j = 0; j < 3; ++j) CHECK(std::abs(x[j] - in[j]) <= 1e-12 * std::abs(in[j]));
  const auto th = ld::distrib_param_values(ld::distrib_start_value(ld::gamma1_distrib{}, pf.spec.y, std::vector<double>{}));
  CHECK(std::abs(x[3] - std::log(th[1])) <= 1e-12 * (1.0 + std::abs(std::log(th[1]))));
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> o(m, pf.penalties);
  const auto rc = le::fit_inner(o, point(pf.x0), tight());
  const auto r1 = le::fit_inner(o, tight());
  MESSAGE("lk3: start (", x[0], ", ", x[1], ", ", x[2], ", ", x[3], "); from it ", r1.optimizer.iterations,
          " iterations, from the caller's ", rc.optimizer.iterations);
  REQUIRE(lo::optimizer_succeeded(rc.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(r1.optimizer.status));
  for (int j = 0; j < m.n_coordinates(); ++j)
    CHECK(std::abs(r1.optimizer.point(j) - rc.optimizer.point(j)) <= 1e-7 * (1.0 + std::abs(rc.optimizer.point(j))));
}

// A logistic curve whose scale is a link node of a predictor: the start goes through the link onto the
// predictor's intercept. The refusals: the curve feeding a parameter other than the location, and a link over
// the curve's output.
TEST_CASE("engine start: a curve through a link node, and the models without a start") {
  auto s = gamma_spec(1500, 15, 31);
  const auto m = le::build_row_model(s, 2);
  const auto x = start_of(m);
  double in[3];
  s.nodes[1].start_from_data(s.y, s.data_column[0], in);
  CHECK(std::abs(x[0] - in[0]) <= 1e-12 * std::abs(in[0]));
  CHECK(std::abs(x[1] - in[1]) <= 1e-12 * std::abs(in[1]));
  CHECK(std::abs(x[2] - std::log(in[2])) <= 1e-12 * (1.0 + std::abs(std::log(in[2]))));
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> o(m, group_prior(s, 0.3));
  const auto r1 = le::fit_inner(o, tight());
  MESSAGE("gamma curve through a link: ", r1.optimizer.iterations, " iterations, status ", static_cast<int>(r1.optimizer.status));
  CHECK(lo::optimizer_succeeded(r1.optimizer.status));

  auto s2 = s;
  s2.param_value = {6, 5};  // the curve on parameter 1
  const auto e2 = refusal(le::build_row_model(s2, 2));
  MESSAGE(e2);
  CHECK(e2.find("parameter 1") != std::string::npos);
  CHECK(e2.find("give x0") != std::string::npos);
  auto s3 = s;
  s3.nodes.push_back(link_node(5));  // value 7: a link over the curve's output
  s3.param_value = {7, 6};
  const auto e3 = refusal(le::build_row_model(s3, 2));
  MESSAGE(e3);
  CHECK(e3.find("no inverse") != std::string::npos);
}
