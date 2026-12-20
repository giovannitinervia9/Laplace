// The outer passes of orders 3 and 4 of a latent class per group against central differences of the order-2 objects
// (outer4_test::check_order4_differences: T[v] against differences of the observed information, q_ab against
// differences of tr(W T[v_a]), T[v_a, v_b] against the dense product, the order-4 tau equal to the order-3 pass),
// and tau against differences of tr(W H).
#include "latent_class_common.hpp"
#include "recursion_outer4_common.hpp"

namespace {

using namespace latent_class_test;

template <class D>
void check_outer(const std::string& name) {
  const le::row_model m = le::build_row_model(latent_reference_spec(name), D::n_params);
  const std::vector<double> x = read_inner(name).x;
  outer4_test::check_order4_differences<latent_list<D>>("latent " + name, "-", m, x);
  // tau_c = d/dx_c tr(W H(x))
  const int N = m.n_coordinates();
  std::vector<double> w1, w2;
  outer4_test::make_w_vectors(N, w1, w2);
  const std::vector<double> W = outer4_test::dense_outer_w(w1, w2);
  const std::vector<double> tau = outer4_test::run_outer_tau<latent_list<D>>(m, x, W);
  constexpr double h = 1e-5;
  double worst = 0.0, scale = 0.0;
  for (int c = 0; c < N; ++c) {
    std::vector<double> xp = x, xm = x;
    xp[c] += h, xm[c] -= h;
    const auto Hp = run<D>(m, xp, le::row_quantity::observed_information);
    const auto Hm = run<D>(m, xm, le::row_quantity::observed_information);
    const double d = (outer4_test::trace_w_layout(m, W, Hp.information.data()) -
                      outer4_test::trace_w_layout(m, W, Hm.information.data())) / (2.0 * h);
    worst = std::max(worst, std::abs(tau[c] - d)), scale = std::max(scale, std::abs(d));
  }
  MESSAGE("latent " << name << ": tau against differences " << worst << " (scale " << scale << ")");
  // gcc, relative to the scale: p2 4.7e-9, p3 4.5e-11, g2 1.6e-9 (central differences, h = 1e-5)
  CHECK(worst <= 2e-8 * std::max(1.0, scale));
}

}  // namespace

TEST_CASE("latent class: outer passes against differences (Poisson K = 2, one group nearly certain)") {
  check_outer<p2_mixture>("p2");
}

TEST_CASE("latent class: outer passes against differences (Poisson K = 3)") { check_outer<p3_mixture>("p3"); }

TEST_CASE("latent class: outer passes against differences (Gaussian K = 2)") { check_outer<g2_mixture>("g2"); }
