// Shared reference-check helper for the elliptical copula unit kernel tests.
#pragma once

#include "mv_unit_common.hpp"

#include <laplace/distrib/elliptical_copula.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace copula_unit_test {

template <class Copula>
void check_copula_cases(const Copula& law, const char* name, const char* form, const double (&bound)[6],
                        const char* file = "distrib_elliptical_copula.csv", bool may_miss = false) {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/" + file;
  const auto cases = mv_unit_test::read_cases(path, name, form);
  REQUIRE(!cases.empty());

  const int d = law.dim();
  const int A = cases[0].A;
  const laplace::distrib::mv_unit_kernel<Copula> kern(law, may_miss);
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

// The largest difference between the outputs of two kernels at the same units, in units of 2^-52 of the largest entry.
template <class KernelA, class KernelB>
double largest_difference(const KernelA& a, const KernelB& b, const std::vector<mv_unit_test::Case>& cases) {
  mv_unit_test::Outputs x, y;
  bool ga = false, gb = false;
  mv_unit_test::evaluate_cases(a, cases, cases[0].d, cases[0].A, x, ga);
  mv_unit_test::evaluate_cases(b, cases, cases[0].d, cases[0].A, y, gb);
  CHECK(ga);
  CHECK(gb);
  double w = 0.0;
  const auto add = [&](const std::vector<double>& p, const std::vector<double>& q) {
    w = std::fmax(w, mv_unit_test::normwise_ulp(p.data(), q.data(), int(q.size())));
  };
  add(x.value, y.value);
  for (std::size_t i = 0; i < cases.size(); ++i) {
    add(x.d1[i], y.d1[i]);
    add(x.d2[i], y.d2[i]);
    add(x.c3[i], y.c3[i]);
    add(x.C[i], y.C[i]);
    add(x.n[i], y.n[i]);
  }
  return w;
}

// Units with every component missing: the value and every derivative are exactly 0. Without `may_miss` a NaN gives
// the value -inf.
template <class Copula>
void check_nothing_observed(const Copula& law, std::vector<mv_unit_test::Case> cases) {
  for (auto& c : cases)
    for (double& v : c.y) v = std::numeric_limits<double>::quiet_NaN();
  mv_unit_test::Outputs out;
  bool guard = false;
  mv_unit_test::evaluate_cases(laplace::distrib::mv_unit_kernel<Copula>(law, true), cases, cases[0].d, cases[0].A, out,
                               guard);
  CHECK(guard);
  bool zero = true;
  const auto add = [&](const std::vector<double>& v) {
    for (double t : v) zero = zero && t == 0.0;
  };
  add(out.value);
  for (std::size_t i = 0; i < cases.size(); ++i) add(out.d1[i]), add(out.d2[i]), add(out.c3[i]), add(out.C[i]), add(out.n[i]);
  CHECK(zero);
  mv_unit_test::evaluate_cases(laplace::distrib::mv_unit_kernel<Copula>(law), cases, cases[0].d, cases[0].A, out, guard);
  for (double v : out.value) CHECK(v == -std::numeric_limits<double>::infinity());
}

}  // namespace copula_unit_test
