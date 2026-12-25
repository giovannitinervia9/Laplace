// A latent class per group with no coordinate of the group (row_model_spec::group_width = 0). Compared with: the same
// model with one coordinate per group that no unit reads, at 0; the mixture of each unit, when every group has one unit
// (row_reduction_kind::sum, no grouping); and, for the criterion, a value computed apart from the definition. Models p2
// and g2 of latent_class_common.hpp without their random intercepts.

#include "latent_class_common.hpp"
#include "recursion_outer4_common.hpp"

#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include <cmath>
#include <stdexcept>

namespace {

using namespace latent_class_test;
namespace lo = laplace::optimizers;

// the model without the random intercepts; width 1 leaves a coordinate per group that no unit reads
le::row_model_spec no_effects_spec(const std::string& name, const latent_data& d, int width) {
  le::row_model_spec s = latent_spec(name, d);
  s.design.pop_back(), s.design.pop_back();  // the two design_group_effect blocks
  s.group_width = width;
  return s;
}

std::vector<double> resized(std::vector<double> v, int n) {
  v.resize(static_cast<std::size_t>(n), 0.0);
  return v;
}

// the block of the first n of N coordinates
std::vector<double> leading_block(const std::vector<double>& H, int N, int n) {
  std::vector<double> h;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) h.push_back(H[static_cast<std::size_t>(i) * N + j]);
  return h;
}

// Orders 3 and 4 along two directions of the first n coordinates: tau, T[v_a], T[v_a, v_b] and q_ab, on those only.
// The information starts with their packed triangle in every model here.
template <class D>
std::vector<double> outer_on_globals(const le::row_model& m, const std::vector<double>& x, int n) {
  const int N = m.n_coordinates();
  std::vector<double> w1, w2, v1, v2;
  outer4_test::make_w_vectors(n, w1, w2);
  outer4_test::make_v_vectors(n, v1, v2);
  const auto W = outer4_test::dense_outer_w(resized(w1, N), resized(w2, N));
  const auto o3 = outer4_test::run_outer_tau<latent_list<D>>(m, x, W);
  const auto o4 = outer4_test::run_outer_order4<latent_list<D>>(m, x, W, {resized(v1, N), resized(v2, N)});
  const le::outer_pass_layout lo{N, 2, m.view.information_size};
  std::vector<double> r(o3.begin(), o3.begin() + n);
  const auto take = [&](int first, int count) { r.insert(r.end(), o4.begin() + first, o4.begin() + first + count); };
  take(lo.tau(), n);
  for (int a = 0; a < 2; ++a) take(lo.third_direction(a), n * (n + 1) / 2);
  for (int ab = 0; ab < lo.n_pairs(); ++ab) take(lo.third_pair(ab), n), take(lo.fourth_pair(ab), 1);
  return r;
}

// every pass of model a (all its coordinates) against those of model b on its first coordinates
template <class D>
void check_same_passes(const std::string& label, const le::row_model& a, const le::row_model& b,
                       const std::vector<double>& x, bool complete_data) {
  const int n = a.n_coordinates(), N = b.n_coordinates();
  REQUIRE(static_cast<int>(x.size()) == n);
  const std::vector<double> xb = resized(x, N);
  std::vector<le::row_quantity> information = {le::row_quantity::observed_information};
  if (complete_data) information.push_back(le::row_quantity::complete_data_information);
  const double Fa = run<D>(a, x, le::row_quantity::value).value, Fb = run<D>(b, xb, le::row_quantity::value).value;
  REQUIRE(std::isfinite(Fa));
  CHECK(std::abs(Fa - Fb) <= 1e-14 * std::max(1.0, std::abs(Fb)));
  for (const auto q : information) {
    const auto ra = run<D>(a, x, q), rb = run<D>(b, xb, q);
    const double eF = std::abs(ra.value - rb.value) / std::max(1.0, std::abs(rb.value));
    const double eg = worst_relative(ra.gradient, resized(rb.gradient, n));
    const double eH = worst_relative(dense_information(a, ra), leading_block(dense_information(b, rb), N, n));
    MESSAGE(label << ", quantity " << static_cast<int>(q) << ": F " << eF << ", g " << eg << ", H " << eH);
    CHECK(eF <= 1e-14);
    CHECK(eg <= 1e-14);
    CHECK(eH <= 5e-14);
  }
  const double e4 = worst_relative(outer_on_globals<D>(a, x, n), outer_on_globals<D>(b, xb, n));
  MESSAGE(label << ": orders 3 and 4 " << e4);
  CHECK(e4 <= 1e-13);
}

template <class D>
void check_unread_coordinate(const std::string& name) {
  const latent_data d = read_data(name);
  const auto s0 = no_effects_spec(name, d, 0), s1 = no_effects_spec(name, d, 1);
  const auto m0 = le::build_row_model(s0, D::n_params), m1 = le::build_row_model(s1, D::n_params);
  REQUIRE(m0.n_coordinates() == s0.n_global);
  REQUIRE(m0.view.information_size == s0.n_global * (s0.n_global + 1) / 2);
  REQUIRE(m1.n_coordinates() == s1.n_global + s1.n_groups);
  check_same_passes<D>(name + ", width 0 and 1", m0, m1, resized(read_inner(name).x, s0.n_global), true);
}

template <class D>
void check_unit_mixture(const std::string& name) {
  latent_data d = read_data(name);
  for (std::size_t i = 0; i < d.group.size(); ++i) d.group[i] = static_cast<int>(i);
  const auto ls = no_effects_spec(name, d, 0);
  auto us = ls;
  us.reduction.kind = le::row_reduction_kind::sum, us.latent_classes = 0;
  us.group.clear(), us.n_groups = 0;
  check_same_passes<D>(name + ", one unit per group", le::build_row_model(ls, D::n_params),
                       le::build_row_model(us, D::n_params), resized(read_inner(name).x, ls.n_global), false);
}

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

// N(0, tau^2) on the two slopes, coordinates 1 and 3 of p2
le::penalty_term slope_prior(int source, double tau) {
  return engine_test::univariate_prior(ld::gaussian1_distrib{}, 1, 2, 2, {source}, {tau});
}

// near the mode at tau = 0.4, (1.0012, 0.4790, 3.3629, 0.1790, log 5): five groups of the six are of class 0
const std::vector<double> p2_start = {1.0, 0.5, 3.4, 0.2, 1.6};

struct criterion_result {
  double V, dV, d2V;
  std::vector<double> x;
};

// the criterion of p2 at tau = 0.4; the coordinates that no unit reads are held at 0
criterion_result slope_criterion(const le::row_model& m, le::latent_inverse_route route) {
  const int N = m.n_coordinates(), n = static_cast<int>(p2_start.size());
  std::vector<int> held;
  for (int c = n; c < N; ++c) held.push_back(c);
  le::laplace_marginal_criterion<latent_list<p2_mixture>> crit(m, {slope_prior(0, 1.0)}, {{engine_test::log_link()}}, {},
                                                               held, resized(p2_start, N), tight());
  crit.set_latent_inverse_route(route);
  lo::optimizer_vector g("g", 1);
  lo::dense_curvature_matrix H("H", 1, 1);
  criterion_result r;
  r.V = crit.value_gradient_curvature(vec({std::log(0.4)}), g, H);
  r.dV = g(0), r.d2V = H(0, 0), r.x = resized(crit.inner_point(), n);
  return r;
}

void check_same_criterion(const std::string& label, const criterion_result& a, const criterion_result& b) {
  const double ev = std::abs(a.V - b.V) / std::max(1.0, std::abs(b.V)),
               eg = std::abs(a.dV - b.dV) / std::max(1.0, std::abs(b.dV)),
               eh = std::abs(a.d2V - b.d2V) / std::max(1.0, std::abs(b.d2V)), ex = worst_relative(a.x, b.x);
  MESSAGE(label << ": V " << ev << ", V' " << eg << ", V'' " << eh << ", mode " << ex);
  CHECK(ev <= 1e-14);
  CHECK(eg <= 1e-13);
  CHECK(eh <= 1e-12);
  CHECK(ex <= 1e-13);
}

}  // namespace

TEST_CASE("latent class without effects: the passes equal those with an unread coordinate (Poisson K = 2)") {
  check_unread_coordinate<p2_mixture>("p2");
}

TEST_CASE("latent class without effects: the passes equal those with an unread coordinate (Gaussian K = 2)") {
  check_unread_coordinate<g2_mixture>("g2");
}

TEST_CASE("latent class without effects: one unit per group equals the per-unit mixture (Poisson K = 2)") {
  check_unit_mixture<p2_mixture>("p2");
}

TEST_CASE("latent class without effects: one unit per group equals the per-unit mixture (Gaussian K = 2)") {
  check_unit_mixture<g2_mixture>("g2");
}

TEST_CASE("latent class without effects: groups without units contribute nothing") {
  const latent_data d = read_data("p2");
  auto s = no_effects_spec("p2", d, 0);
  const auto m = le::build_row_model(s, p2_mixture::n_params);
  for (int& g : s.group) g += g >= 2 ? 1 : 0;  // group 2 and the last one are empty
  s.n_groups += 2;
  const auto e = le::build_row_model(s, p2_mixture::n_params);
  REQUIRE(e.n_coordinates() == m.n_coordinates());
  check_same_passes<p2_mixture>("p2, two empty groups", e, m, resized(read_inner("p2").x, s.n_global), true);
}

TEST_CASE("latent class without effects: the inner fit and the criterion on every inverse route") {
  const latent_data d = read_data("p2");
  const auto m0 = le::build_row_model(no_effects_spec("p2", d, 0), p2_mixture::n_params);
  const auto m1 = le::build_row_model(no_effects_spec("p2", d, 1), p2_mixture::n_params);
  const auto dense = slope_criterion(m0, le::latent_inverse_route::dense);
  REQUIRE(std::isfinite(dense.V));
  REQUIRE(std::isfinite(dense.dV));
  REQUIRE(std::isfinite(dense.d2V));
  // V from the definition in double precision, the Hessian by central differences of the objective (step 1e-4)
  CHECK(std::abs(dense.V - 113.956305) <= 1e-4);
  CHECK(std::abs(dense.x[4] - std::log(5.0)) <= 1e-6);
  for (auto route : {le::latent_inverse_route::dense, le::latent_inverse_route::selected,
                     le::latent_inverse_route::automatic}) {
    const std::string label = "route " + std::to_string(static_cast<int>(route));
    const auto a = slope_criterion(m0, route);
    check_same_criterion(label + " against dense", a, dense);
    check_same_criterion(label + ", width 0 and 1", a, slope_criterion(m1, route));
  }
  // the inner fit alone, at the same tau, reaches the criterion's mode
  le::row_model_objective<latent_list<p2_mixture>, lo::sparse_curvature_matrix> o(m0, {slope_prior(-1, 0.4)});
  const auto r = le::fit_inner(o, vec(p2_start), tight());
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  std::vector<double> x;
  for (int j = 0; j < m0.n_coordinates(); ++j) x.push_back(r.optimizer.point(j));
  const double ex = worst_relative(x, dense.x);
  MESSAGE("inner fit alone: mode " << ex);
  CHECK(ex <= 1e-12);
}

TEST_CASE("latent class without effects: refusals") {
  auto s = no_effects_spec("p2", read_data("p2"), 0);
  const int P = p2_mixture::n_params;
  SUBCASE("a grouping of width 0 without a latent class") {
    s.reduction.kind = le::row_reduction_kind::sum, s.latent_classes = 0;
    CHECK_THROWS_WITH_AS(le::build_row_model(s, P), doctest::Contains("group_width >= 1"), std::invalid_argument);
  }
  SUBCASE("a grouping of width 0 with a recursion") {
    s.reduction.kind = le::row_reduction_kind::recursion, s.latent_classes = 0;
    CHECK_THROWS_WITH_AS(le::build_row_model(s, P), doctest::Contains("group_width >= 1"), std::invalid_argument);
  }
  SUBCASE("a negative width") {
    s.group_width = -1;
    CHECK_THROWS_WITH_AS(le::build_row_model(s, P), doctest::Contains("group_width >= 0"), std::invalid_argument);
  }
  SUBCASE("a design that reads a coordinate past the global ones") {
    s.design.push_back(le::design_column(0, std::vector<double>(s.y.size(), 1.0), s.n_global));
    CHECK_THROWS_WITH_AS(le::build_row_model(s, P), doctest::Contains("neither global nor"), std::invalid_argument);
  }
}
