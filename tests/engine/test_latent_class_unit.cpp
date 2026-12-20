// A latent class per group with one unit per group is the finite mixture of each unit (piece 8a): the latent passes
// against the row kernels of the same mixture summed over the units, an independent route.

#include "latent_class_common.hpp"
#include "recursion_outer4_common.hpp"

namespace {

using namespace latent_class_test;

template <class D>
void check_one_unit_groups(const std::string& name) {
  latent_data d = read_data(name);
  for (std::size_t i = 0; i < d.group.size(); ++i) d.group[i] = static_cast<int>(i);
  const le::row_model_spec ls = latent_spec(name, d);
  le::row_model_spec ps = ls;
  ps.reduction.kind = le::row_reduction_kind::sum, ps.latent_classes = 0;
  const le::row_model lm = le::build_row_model(ls, D::n_params), pm = le::build_row_model(ps, D::n_params);
  std::vector<double> x = read_inner(name).x;
  x.resize(lm.n_coordinates());
  for (std::size_t k = ls.n_global; k < x.size(); ++k) x[k] = 0.1 * std::sin(static_cast<double>(k));
  const auto la = run<D>(lm, x, le::row_quantity::observed_information);
  const auto pa = run<D>(pm, x, le::row_quantity::observed_information);
  const double eF = std::abs(la.value - pa.value) / std::max(1.0, std::abs(pa.value));
  const double eg = worst_relative(la.gradient, pa.gradient);
  const double eH = worst_relative(dense_information(lm, la), dense_information(pm, pa));
  MESSAGE(name << " one unit per group: F " << eF << ", g " << eg << ", H " << eH);
  // gcc, p3 and g2: F 1.7e-16, g 2.3e-15, H 1.2e-15, order 3 1.7e-15, order 4 8.8e-15
  CHECK(eF <= 1e-15);
  CHECK(eg <= 1e-14);
  CHECK(eH <= 1e-14);
  // the outer passes of orders 3 and 4
  const int N = lm.n_coordinates();
  std::vector<double> w1, w2, v1, v2;
  outer4_test::make_w_vectors(N, w1, w2);
  outer4_test::make_v_vectors(N, v1, v2);
  const std::vector<double> W = outer4_test::dense_outer_w(w1, w2);
  const auto l3 = outer4_test::run_outer_tau<latent_list<D>>(lm, x, W);
  const auto p3 = outer4_test::run_outer_tau<latent_list<D>>(pm, x, W);
  const auto l4 = outer4_test::run_outer_order4<latent_list<D>>(lm, x, W, {v1, v2});
  const auto p4 = outer4_test::run_outer_order4<latent_list<D>>(pm, x, W, {v1, v2});
  const double e3 = worst_relative(l3, p3), e4 = worst_relative(l4, p4);
  MESSAGE(name << " one unit per group: order 3 " << e3 << ", order 4 " << e4);
  CHECK(e3 <= 1e-14);
  CHECK(e4 <= 3e-14);
}

}  // namespace

TEST_CASE("latent class: one unit per group equals the per-unit mixture (Poisson K = 3)") {
  check_one_unit_groups<p3_mixture>("p3");
}

TEST_CASE("latent class: one unit per group equals the per-unit mixture (Gaussian K = 2)") {
  check_one_unit_groups<g2_mixture>("g2");
}
