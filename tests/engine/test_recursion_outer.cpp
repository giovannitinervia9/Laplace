// Tests for the order-3 outer pass tau = grad_x tr(W H(x)) of recursive row models:
// mpmath reference (t, gamma, poisson), central finite differences of tr(W H(x)),
// equivalence to the non-recursive pass when the filter is switched off, and refusals.
// Host code: the kernels are launched by the library's functions.
// The bodies of the first two cases are in test_recursion_outer_<distrib>.cpp, one distrib per unit. The other cases
// run the Student t score model (distrib index 0) only, through recursive_distribs and a plain list of that distrib.

#include "recursion_outer_common.hpp"

using namespace outer_test;

namespace {

using plain_student_distribs = le::distrib_list<held_student>;

}  // namespace

TEST_CASE("engine: recursion outer tau against mpmath") {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_outer.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  outer_tau_references ref_tau;
  outer_tau_references ref_w;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    const double v = detail::parse_hex(c[4]) + detail::parse_hex(c[5]);
    if (c[2] == "tau") ref_tau[{c[0], c[1], std::stoi(c[3])}] = v;
    else ref_w[{c[0], c[2], std::stoi(c[3])}] = v;
  }
  mpmath_t(ref_tau, ref_w);
  mpmath_gamma(ref_tau, ref_w);
  mpmath_poisson(ref_tau, ref_w);
}

TEST_CASE("engine: recursion outer tau against differences") {
  differences_t();
  differences_gamma();
  differences_poisson();
}

TEST_CASE("engine: recursion outer tau with the filter switched off") {
  std::vector<double> truth;
  const le::row_model_spec s_rec = score_simulated_spec("t", 6, 40, 1.0, 31, &truth);
  le::row_model_spec s_sum = s_rec;
  s_sum.reduction.kind = le::row_reduction_kind::sum;

  const le::row_model m_rec = le::build_row_model(s_rec, score_n_params("t"), 16);
  const le::row_model m_sum = le::build_row_model(s_sum, score_n_params("t"), 16);
  const int N = m_rec.n_coordinates();
  REQUIRE(N == m_sum.n_coordinates());

  std::vector<double> x = perturbed_point(truth);
  x[4] = 0.0;
  x[5] = 0.0;

  std::vector<double> w1, w2;
  make_w_vectors(N, w1, w2);
  w1[4] = 0.0;
  w1[5] = 0.0;
  w2[4] = 0.0;
  w2[5] = 0.0;
  const std::vector<double> W_dense = dense_outer_w(w1, w2);

  const std::vector<double> tau_rec = run_outer_tau<recursive_distribs>(m_rec, x, W_dense);
  const std::vector<double> tau_sum = run_outer_tau<plain_student_distribs>(m_sum, x, W_dense);
  REQUIRE(static_cast<int>(tau_rec.size()) == N);
  REQUIRE(static_cast<int>(tau_sum.size()) == N);

  for (int c = 0; c < 4; ++c) {
    const double t = tau_sum[static_cast<std::size_t>(c)];
    CHECK(std::fabs(tau_rec[static_cast<std::size_t>(c)] - t) <= 1e-13 * std::max(1.0, std::fabs(t)));
  }
}

TEST_CASE("engine: recursion outer refusals") {
  {
    const le::row_model m = le::build_row_model(score_reference_spec("t", 1.0), 2, 16);
    const int N = m.n_coordinates();
    Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
    Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
    Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v("v", N, 1);
    std::vector<double> out;
    CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs, 5>(m, 5, xd, hi, v, 1, out)), std::invalid_argument);
    CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs>(m, 3, xd, hi, v, 0, out,
                                                                  le::marginal_determinant_information::expected)),
                    std::invalid_argument);
    CHECK_THROWS_AS((le::assemble_outer_row_model<plain_student_distribs>(m, 3, xd, hi, v, 0, out)),
                    std::invalid_argument);
  }
  {
    const le::row_model m = le::build_row_model(gas_crossed_reference_spec(), 2, 16);
    const int N = m.n_coordinates();
    Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
    Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
    Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v("v", N, 1);
    std::vector<double> out;
    // the crossed route runs since cycle 3c (test_recursion_outer_crossed.cpp); order 5 is still refused there
    CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs, 5>(m, 5, xd, hi, v, 1, out)),
                    std::invalid_argument);
  }
  {
    le::row_model_spec s = score_reference_spec("t", 1.0);
    s.scratch_memory_limit = 1000;
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();
    Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
    Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
    Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v("v", N, 1);
    std::vector<double> out;
    CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs>(m, 3, xd, hi, v, 0, out)), std::invalid_argument);
  }
}
