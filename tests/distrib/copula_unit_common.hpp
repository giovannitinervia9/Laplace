// Shared reference-check helper for the elliptical copula unit kernel tests.
#pragma once

#include "mv_unit_common.hpp"

#include <laplace/distrib/elliptical_copula.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace copula_unit_test {

template <class Copula>
void check_copula_cases(const Copula& law, const char* name, const char* form, const double (&bound)[6],
                        const char* file = "distrib_elliptical_copula.csv") {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/" + file;
  const auto cases = mv_unit_test::read_cases(path, name, form);
  REQUIRE(!cases.empty());

  const int d = law.dim();
  const int A = cases[0].A;
  const laplace::distrib::mv_unit_kernel<Copula> kern(law);
  const int P = kern.param_size();
  const int nAB = A * (A + 1) / 2;

  mv_unit_test::Outputs out;
  bool guard_ok = false;
  mv_unit_test::evaluate_cases(kern, cases, d, A, out, guard_ok);
  CHECK_MESSAGE(guard_ok, std::string(name) << " workspace guard overwritten");

  double worst[6] = {};
  const int np = P * (P + 1) / 2;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const mv_unit_test::Case& c = cases[i];
    const auto d2_ref = mv_unit_test::unpack_sym(c.d2, P);
    std::vector<double> C_ref(std::size_t(A) * P * P, 0.0);
    for (int a = 0; a < A; ++a) {
      std::vector<double> slice(c.C.begin() + a * np, c.C.begin() + (a + 1) * np);
      const auto full = mv_unit_test::unpack_sym(slice, P);
      std::copy(full.begin(), full.end(), C_ref.begin() + std::size_t(a) * P * P);
    }
    worst[0] = std::fmax(worst[0], mv_unit_test::normwise_ulp(&out.value[i], &c.value, 1));
    worst[1] = std::fmax(worst[1], mv_unit_test::normwise_ulp(out.d1[i].data(), c.d1.data(), P));
    worst[2] = std::fmax(worst[2], mv_unit_test::normwise_ulp(out.d2[i].data(), d2_ref.data(), P * P));
    worst[3] = std::fmax(worst[3], mv_unit_test::normwise_ulp(out.c3[i].data(), c.c3.data(), P));
    if (A > 0) {
      worst[4] = std::fmax(worst[4], mv_unit_test::normwise_ulp(out.C[i].data(), C_ref.data(), A * P * P));
      worst[5] = std::fmax(worst[5], mv_unit_test::normwise_ulp(out.n[i].data(), c.n.data(), nAB));
    }
  }

  MESSAGE(std::string(name) << " (" << std::string(form) << ") worst ulp: value=" << worst[0] << " d1=" << worst[1]
                            << " d2=" << worst[2] << " c3=" << worst[3] << " C=" << worst[4] << " n=" << worst[5]);

  const char* oname[6] = {"value", "d1", "d2", "c3", "C", "n"};
  for (int k = 0; k < 6; ++k) {
    CHECK_MESSAGE(worst[k] <= bound[k],
                  std::string(name) << " " << std::string(oname[k]) << ": " << worst[k] << " ulp");
  }
}

}  // namespace copula_unit_test
