// Tests for the order-4 outer pass (tau, T[v_a], T[v_a, v_b], q_ab) of recursive row models:
// mpmath reference (t, gamma, poisson), central finite differences (including a random intercept
// per series), equality of tau to the order-3 pass, and refusals.
// Host code: the kernels are launched by the library's functions.

// The bodies of the first two cases are in test_recursion_outer4_<distrib>.cpp, one distrib per unit.

#include "recursion_outer4_common.hpp"

using namespace outer4_test;

TEST_CASE("engine: recursion outer order 4 against mpmath") {
  outer4_references refs;
  auto& ref_vec = refs.ref_vec;
  auto& ref_T = refs.ref_T;
  auto& ref_TT = refs.ref_TT;
  auto& ref_q = refs.ref_q;
  auto& ref_tau = refs.ref_tau;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_outer4.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = detail::split_csv(line);
      const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
      const int i = std::stoi(c[3]);
      const int j = std::stoi(c[4]);
      if (c[2] == "T") ref_T[{c[0], c[1], i, j}] = v;
      else if (c[2] == "TT") ref_TT[{c[0], c[1], i, j}] = v;
      else if (c[2] == "q") ref_q[{c[0], c[1], i}] = v;
      else ref_vec[{c[0], c[2], i}] = v;
    }
  }

  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_outer.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = detail::split_csv(line);
      if (c[2] != "tau") continue;
      const double v = detail::parse_hex(c[4]) + detail::parse_hex(c[5]);
      ref_tau[{c[0], c[1], std::stoi(c[3])}] = v;
    }
  }

  mpmath_t(refs);
  mpmath_gamma(refs);
  mpmath_poisson(refs);
}

TEST_CASE("engine: recursion outer order 4 against differences") {
  differences_t();
  differences_gamma();
  differences_poisson();
  differences_t_group();
}

TEST_CASE("engine: recursion outer order 4 refusals") {
  const le::row_model m = le::build_row_model(score_reference_spec("t", 1.0), 2, 16);
  const int N = m.n_coordinates();
  Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
  Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
  std::vector<double> out;

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v5("v5", N, 3);
  CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs, 5>(m, 5, xd, hi, v5, 1, out)), std::invalid_argument);

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> vc("vc", N, 4);
  Kokkos::View<double*, le::row_model_view::mem> kappa("kappa", 1);
  CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs>(
                      m, 4, xd, hi, vc, 2, out, le::marginal_determinant_information::observed, 1, kappa)),
                  std::invalid_argument);
}
