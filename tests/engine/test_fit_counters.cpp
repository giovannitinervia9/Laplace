// The counters that laplace_marginal_criterion sums over its inner fits (engine/marginal_criterion.hpp): each against the
// report of the same inner fit run apart, and the events of the criterion's own that they single out.
// Host code: the kernels are launched by the library's functions.

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <memory>

namespace {

namespace ld = laplace::distrib;
using namespace engine_test;
using namespace fit_accessor_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;

void check_counters(const std::string& what, const le::marginal_criterion_counts& c, const le::inner_fit_report& r) {
  const auto& o = r.optimizer;
  MESSAGE(what, ": status ", static_cast<int>(o.status), " in ", o.iterations, " iterations, shifted ", c.inner_shifted_iterations,
          ", floored ", c.inner_floored_iterations, ", certified on the floor ", c.inner_floor_certified_iterations,
          ", restricted ", c.inner_held_restricted_iterations, ", damped ", c.inner_damped_coordinates, ", at resolution ",
          c.inner_converged_at_resolution, ", decrement from the proximal mapping ", c.inner_decrement_from_prox_mapping,
          ", expected not finite ", c.inner_kernels.expected_not_finite);
  REQUIRE(c.inner_fits == 1);
  CHECK(c.inner_iterations == o.iterations);
  CHECK(c.inner_shifted_iterations == o.shifted_iterations);
  CHECK(c.inner_floored_iterations == o.floored_iterations);
  CHECK(c.inner_floor_certified_iterations == o.floor_certified_iterations);
  CHECK(c.inner_held_restricted_iterations == o.held_restricted_iterations);
  CHECK(c.inner_damped_coordinates == o.damped_coordinates);
  CHECK(c.inner_converged_at_resolution == (o.status == lo::optimizer_status::converged_at_resolution));
  CHECK(c.inner_decrement_from_prox_mapping == o.decrement_from_prox_mapping);
  CHECK(c.inner_kernels.expected_not_finite == r.kernels.expected_not_finite);
}

}  // namespace

TEST_CASE("fit counters: an expected information that is not finite") {
  using ztnb = ld::truncated_distrib<ld::negbin2_distrib>;
  using list = le::distrib_list<ztnb>;
  rng r(401);
  const int n = 600, G = 12;
  le::row_model_spec s;
  s.n_predictors = 2, s.n_global = 4, s.n_groups = G, s.group_width = 1;
  std::vector<double> x(n), w(n), one(n, 1.0), u(G);
  for (auto& v : u) v = 0.4 * r.norm();
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm(), w[i] = r.unif() - 0.5;
    s.group.push_back(static_cast<int>(r.next() % G));
    const double mu = std::exp(5.0 + 0.5 * x[i] + u[s.group[i]]), theta = std::exp(0.7 + 0.5 * w[i]);
    const double lambda = r.gamma(theta + 1.0) * mu / theta;
    s.y.push_back(std::max(1.0, std::floor(lambda + std::sqrt(lambda) * r.norm() + 0.5)));
  }
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2), le::design_column(1, w, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {link_node(0), link_node(1)};
  s.param_value = {2, 3};
  s.distrib_instance = le::make_row_distrib_instance(ld::truncated(ld::negbin2_distrib{1.0, 1.0}, 0.5, ld::distrib_infinity));
  const auto m = le::build_row_model(s, 2, 7);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<double> x0(m.n_coordinates(), 0.0);
  le::laplace_marginal_criterion<list> crit(m, pen, {{log_link()}}, {}, {}, x0, tight());
  (void)crit.value(vec({std::log(0.8)}));
  le::row_model_objective<list, lo::sparse_curvature_matrix> obj(m, pen, {std::exp(std::log(0.8))},
                                                                le::row_curvature::observed_else_expected);
  check_counters("zero-truncated negbin2 from zeros", crit.counts(), le::fit_inner(obj, vec(x0), tight()));
  CHECK(crit.counts().inner_kernels.expected_not_finite >= 1);
}

TEST_CASE("fit counters: an inner fit that ends at the resolution of its objective") {
  const auto s = gauss_spec(400, 10, 31);
  const auto m = le::build_row_model(s, 2, 7);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<double> x0(m.n_coordinates(), 0.0);
  auto newton = tight();
  newton.stop_rule.tolerance = 0.0;
  criterion crit(m, pen, {{log_link()}}, {}, {}, x0, newton);
  REQUIRE(std::isfinite(crit.value(vec({0.0}))));
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> obj(m, pen, {1.0}, le::row_curvature::observed_else_expected);
  check_counters("tolerance zero", crit.counts(), le::fit_inner(obj, vec(x0), newton));
  CHECK(crit.counts().inner_converged_at_resolution == 1);
}

// The lasso on the group effects of test_inner_fit.cpp, "an indefinite start and a singular H at the solution": the
// criterion fits it with the expected information where the observed one has no factor, and floors the curvature. How many
// steps it floors, and whether a polishing step crosses a kink, change with the number of threads: the latter is printed.
TEST_CASE("fit counters: the stages of the proximal Newton") {
  const int G = 100;
  const auto s = gauss_spec(20 * G, G, 43);
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {univariate_prior(ld::laplace1_distrib{}, s.n_global, G, 1, {-1}, {0.05})};
  std::vector<double> x0(m.n_coordinates(), 0.0);
  x0[2] = -1.5;
  criterion crit(m, pen, {}, {3}, {}, x0, tight());
  (void)crit.value(vec({0.0}));
  const auto c = crit.counts();
  MESSAGE("lasso on the group effects: inner fits ", c.inner_fits, ", failures ", c.inner_failures, ", shifted ", c.inner_shifted_iterations,
          ", floored ", c.inner_floored_iterations, ", restricted ", c.inner_held_restricted_iterations, ", damped ",
          c.inner_damped_coordinates, ", decrement from the proximal mapping ", c.inner_decrement_from_prox_mapping,
          ", polishing steps across a kink ", c.polishing_steps_across_kink);
  CHECK(c.inner_floored_iterations >= 1);
}

namespace {

// a penalty that says it does not couple its coordinates: the engine then reserves no entry for their pairs
class uncoupled final : public le::penalty_evaluator {
 public:
  explicit uncoupled(std::unique_ptr<le::penalty_evaluator> e) : e_(std::move(e)) {}
  int dim() const override { return e_->dim(); }
  int theta_size() const override { return e_->theta_size(); }
  laplace::penalty::penalty_normalization normalization() const override { return e_->normalization(); }
  laplace::penalty::penalty_kink_geometry kinks() const override { return e_->kinks(); }
  int beta_regularity() const override { return e_->beta_regularity(); }
  int theta_regularity() const override { return e_->theta_regularity(); }
  bool has_prox() const override { return e_->has_prox(); }
  laplace::penalty::penalty_structure structure() const override { return e_->structure(); }
  bool couples_coordinates() const override { return false; }
  double weak_convexity() const override { return e_->weak_convexity(); }
  laplace::penalty::penalty_kink_slope_kind kink_slope_kind() const override { return e_->kink_slope_kind(); }
  laplace::penalty::penalty_kink_slope kink_slope(int j) const override { return e_->kink_slope(j); }
  int kink_map_rows() const override { return e_->kink_map_rows(); }
  void kink_map_apply(const double* b, double* s) const override { e_->kink_map_apply(b, s); }
  void kink_map_apply_transpose(const double* g, double* o) const override { e_->kink_map_apply_transpose(g, o); }
  bool kink_remainder_derivative(int J, int K, const int* i, const double* b, double* o) override {
    return e_->kink_remainder_derivative(J, K, i, b, o);
  }
  int n_blocks() const override { return e_->n_blocks(); }
  int block_start(int g) const override { return e_->block_start(g); }
  void set_theta(const double* t) override { e_->set_theta(t); }
  void set_replicate(int r) override { e_->set_replicate(r); }
  double value(const double* b) override { return e_->value(b); }
  bool derivative(int J, int K, const int* i, const double* b, double* o) override { return e_->derivative(J, K, i, b, o); }
  void prox(const double* v, double t, double* o) override { e_->prox(v, t, o); }
  std::unique_ptr<le::penalty_evaluator> clone() const override { return std::make_unique<uncoupled>(e_->clone()); }

 private:
  std::unique_ptr<le::penalty_evaluator> e_;
};

}  // namespace

// The effects of groups 0 and 1, which share no unit, under N(0, Sigma) at correlation exactly 0: H + S has no entry for
// the pair, and its derivative in the correlation has one. Both effects are also tied to those of groups 2 to 7, which the
// ordering eliminates first, so that the factor has the pair and the gradient finds its entry of the inverse.
TEST_CASE("fit counters: a derivative of the curvature outside the pattern takes the dense traces") {
  const auto s = gauss_spec(400, 10, 31);
  const auto m = le::build_row_model(s, 2, 7);
  using chol = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
  chol S;
  S.dim = 2, S.b = laplace::bijector::log_cholesky_bijector{2};
  using mvg = ld::mvgaussian1_distrib<chol>;
  const auto coupled = le::make_penalty_term(laplace::penalty::distrib_penalty<mvg>{mvg(S)}, {{s.n_global, s.n_global + 1}}, {0, 1, 2});
  auto split = coupled;
  split.penalty = std::make_shared<uncoupled>(coupled.penalty->clone());
  const auto rest = univariate_prior(ld::gaussian1_distrib{}, s.n_global + 2, s.n_groups - 2, 1, {-1}, {0.5});
  std::vector<std::vector<int>> pairs;
  for (int g = 2; g < 8; ++g)
    for (int a = 0; a < 2; ++a) pairs.push_back({s.n_global + a, s.n_global + g});
  const auto ties = le::make_penalty_term(laplace::penalty::distrib_penalty<mvg>{mvg(S)}, pairs, {-1, -1, -1}, {0.0, 0.3, 0.0});
  const std::vector<double> x0(m.n_coordinates(), 0.0), u = {-0.7, 0.0, -0.6};
  lo::optimizer_vector g[2] = {lo::optimizer_vector("g0", 3), lo::optimizer_vector("g1", 3)};
  lo::dense_curvature_matrix H[2] = {lo::dense_curvature_matrix("H0", 3, 3), lo::dense_curvature_matrix("H1", 3, 3)};
  double v[2];
  long fallbacks[2];
  int k = 0;
  for (const auto& term : {coupled, split}) {
    criterion crit(m, {term, rest, ties}, {{}, {}, {}}, {}, {}, x0, tight());
    crit.set_latent_inverse_route(le::latent_inverse_route::selected);
    v[k] = crit.value_gradient_curvature(vec(u), g[k], H[k]);
    fallbacks[k] = crit.counts().dense_trace_fallbacks;
    CHECK(crit.counts().dense_trace_evaluations == fallbacks[k]);
    ++k;
  }
  double err = std::abs(v[0] - v[1]) / std::abs(v[0]);
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) err = std::max(err, std::abs(H[0](a, b) - H[1](a, b)) / (1.0 + std::abs(H[0](a, b))));
  MESSAGE("dense traces: fallbacks ", fallbacks[0], " and ", fallbacks[1], ", difference of the two Hessians ", err);
  CHECK(fallbacks[0] == 0);
  CHECK(fallbacks[1] == 1);
  CHECK(err <= 1e-11);
  // on the dense route the traces are dense by choice, not by fallback
  criterion crit(m, {coupled, rest, ties}, {{}, {}, {}}, {}, {}, x0, tight());
  crit.set_latent_inverse_route(le::latent_inverse_route::dense);
  (void)crit.value_gradient_curvature(vec(u), g[0], H[0]);
  CHECK(crit.counts().dense_trace_evaluations == 1);
  CHECK(crit.counts().dense_trace_fallbacks == 0);
}
