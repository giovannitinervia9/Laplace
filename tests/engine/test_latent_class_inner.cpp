// A latent class per group (row_reduction_kind::log_sum_exp): the inner value, gradient and observed information
// against mpmath from the definition (tools/reference/engine_latent_class_reference.py), the same numbers with the
// units in another order, and the refusals.

#include "latent_class_common.hpp"

#include <limits>
#include <numeric>
#include <stdexcept>

namespace {

using namespace latent_class_test;

template <class D>
void check_inner(const std::string& name, double bound_F, double bound_g, double bound_H) {
  const le::row_model m = le::build_row_model(latent_reference_spec(name), D::n_params);
  const inner_reference r = read_inner(name);
  REQUIRE(static_cast<int>(r.x.size()) == m.n_coordinates());
  const auto v = run<D>(m, r.x, le::row_quantity::value);
  const auto g = run<D>(m, r.x, le::row_quantity::gradient);
  const auto h = run<D>(m, r.x, le::row_quantity::observed_information);
  const auto H = dense_information(m, h);
  bool finite = std::isfinite(v.value) && std::isfinite(h.value);
  for (double t : g.gradient) finite = finite && std::isfinite(t);
  for (double t : H) finite = finite && std::isfinite(t);
  CHECK(finite);
  const double eF = std::abs(v.value - r.F) / std::max(1.0, std::abs(r.F));
  const double eg = worst_relative(g.gradient, r.g), eH = worst_relative(H, r.H);
  const double eg2 = worst_relative(h.gradient, r.g), eF2 = std::abs(h.value - r.F) / std::max(1.0, std::abs(r.F));
  MESSAGE(name << ": F " << eF << ", g " << eg << ", H " << eH);
  CHECK(eF <= bound_F);
  CHECK(eF2 <= bound_F);
  CHECK(eg <= bound_g);
  CHECK(eg2 <= bound_g);
  CHECK(eH <= bound_H);
}

}  // namespace

TEST_CASE("latent class: inner passes against mpmath (Poisson K = 2, one group nearly certain)") {
  // gcc: F 0, g 1.7e-15, H 1.1e-14 (group 5 nearly certain, |Delta| = 141)
  check_inner<p2_mixture>("p2", 1e-15, 5e-15, 5e-14);
}

TEST_CASE("latent class: inner passes against mpmath (Poisson K = 3)") {
  // gcc: F 0, g 1.1e-15, H 2.3e-15
  check_inner<p3_mixture>("p3", 1e-15, 5e-15, 1e-14);
}

TEST_CASE("latent class: inner passes against mpmath (Gaussian K = 2, shared sigma)") {
  // gcc: F 1.7e-16, g 3.3e-15, H 1.8e-14
  check_inner<g2_mixture>("g2", 1e-15, 1e-14, 6e-14);
}

TEST_CASE("latent class: the units' order does not change the passes") {
  const latent_data d = read_data("p3");
  const int n = static_cast<int>(d.y.size());
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::reverse(perm.begin(), perm.end());
  latent_data e;
  for (int i : perm) e.group.push_back(d.group[i]), e.x.push_back(d.x[i]), e.y.push_back(d.y[i]);
  const le::row_model a = le::build_row_model(latent_spec("p3", d), p3_mixture::n_params);
  const le::row_model b = le::build_row_model(latent_spec("p3", e), p3_mixture::n_params);
  const inner_reference r = read_inner("p3");
  const auto ha = run<p3_mixture>(a, r.x, le::row_quantity::observed_information);
  const auto hb = run<p3_mixture>(b, r.x, le::row_quantity::observed_information);
  CHECK(std::abs(ha.value - hb.value) <= 1e-13 * std::abs(ha.value));
  CHECK(worst_relative(hb.gradient, ha.gradient) <= 1e-13);
  CHECK(worst_relative(dense_information(b, hb), dense_information(a, ha)) <= 1e-13);
}

TEST_CASE("latent class: refusals") {
  const latent_data d = read_data("p2");
  const std::vector<double> x(11, 0.1);
  SUBCASE("latent_classes outside 2 to 6") {
    auto s = latent_spec("p2", d);
    s.latent_classes = 1;
    CHECK_THROWS_AS(le::build_row_model(s, p2_mixture::n_params), std::invalid_argument);
  }
  SUBCASE("a crossed grouping") {
    auto s = latent_spec("p2", d);
    le::row_grouping c;
    c.group.assign(d.y.size(), 0), c.n_groups = 1, c.width = 1;
    s.crossed.push_back(c);
    CHECK_THROWS_AS(le::build_row_model(s, p2_mixture::n_params), std::invalid_argument);
  }
  SUBCASE("a weight whose design varies within a group") {
    auto s = latent_spec("p2", d);
    s.design.push_back(le::design_column(2, d.x, 0));
    CHECK_THROWS_AS(le::build_row_model(s, p2_mixture::n_params), std::invalid_argument);
  }
  SUBCASE("a weight fed by a node") {
    auto s = latent_spec("p2", d);
    s.param_value = {3, 4, 3};
    CHECK_THROWS_AS(le::build_row_model(s, p2_mixture::n_params), std::invalid_argument);
  }
  SUBCASE("a mixture with another number of components than latent_classes") {
    auto s = latent_spec("p2", d);
    s.latent_classes = 3;  // P = 3 is not 3 components and 2 weights
    CHECK_THROWS_AS(le::build_row_model(s, p2_mixture::n_params), std::invalid_argument);
  }
  SUBCASE("the expected information") {
    const le::row_model m = le::build_row_model(latent_spec("p2", d), p2_mixture::n_params);
    CHECK_THROWS_AS(run<p2_mixture>(m, x, le::row_quantity::expected_information), std::invalid_argument);
  }
}
