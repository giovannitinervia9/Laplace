// Unit-level derivatives of ordinal_distrib (mv_unit_kernel) against mpmath
// references (mv_unit_ordinal.csv) and outside-domain checks.
#include "mv_unit_common.hpp"

#include <laplace/distrib/detail/ordinal_unit.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace ordinal_unit_test {

namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
using bmap = lb::scalar_bijector_map;
using comp_t = ld::ordinal_comparison;

constexpr const char* comp_names[3] = {"cumulative", "adjacent", "sequential"};
constexpr comp_t comp_vals[3] = {comp_t::cumulative, comp_t::adjacent, comp_t::sequential};
constexpr const char* link_names[5] = {"logit", "probit", "cauchit", "cloglog", "loglog"};
constexpr bmap link_vals[5] = {bmap::logit, bmap::probit, bmap::cauchit, bmap::cloglog, bmap::loglog};

// Bounds in units of 2^-52 by comparison (0..2) and output (value, d1, d2, c3, C, n).
constexpr double bound_ordinal[3][6] = {
    {3.0, 9.0, 8.0, 14.0, 10.0, 12.0},
    {3.0, 28.0, 10.0, 65.0, 28.0, 20.0},
    {3.0, 5.0, 5.0, 21.0, 37.0, 16.0},
};

}  // namespace ordinal_unit_test

TEST_CASE("mv_unit ordinal: against mpmath") {
  using namespace ordinal_unit_test;
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/mv_unit_ordinal.csv";
  const char* oname[6] = {"value", "d1", "d2", "c3", "C", "n"};

  for (int ci = 0; ci < 3; ++ci) {
    double worst[6] = {};
    int total_cases = 0;

    for (int li = 0; li < 5; ++li) {
      for (int rv = 0; rv < 2; ++rv) {
        const bool rev = rv != 0;
        const std::string form =
            std::string(comp_names[ci]) + ":" + std::string(link_names[li]) + ":" + (rev ? "1" : "0");
        const auto all = mv_unit_test::read_cases(path, "ordinal", form);
        REQUIRE(!all.empty());
        total_cases += int(all.size());

        std::map<std::tuple<int, int>, std::vector<mv_unit_test::Case>> by_da;
        for (const auto& c : all) by_da[{c.d, c.A}].push_back(c);

        for (const auto& [key, cs] : by_da) {
          const int d = std::get<0>(key);
          const int A = std::get<1>(key);
          const ld::ordinal_distrib law(d, comp_vals[ci], link_vals[li], rev, 0.0);
          const ld::mv_unit_kernel<ld::ordinal_distrib> kern(law);
          const int P = kern.param_size();
          const int nAB = A * (A + 1) / 2;

          mv_unit_test::Outputs out;
          bool guard_ok = false;
          mv_unit_test::evaluate_cases(kern, cs, d, A, out, guard_ok);
          CHECK_MESSAGE(guard_ok, form << " d=" << d << " workspace guard overwritten");

          for (std::size_t i = 0; i < cs.size(); ++i) {
            const auto& c = cs[i];
            const auto d2_ref = mv_unit_test::unpack_sym(c.d2, P);
            std::vector<double> C_ref(std::size_t(A) * P * P, 0.0);
            const int np = P * (P + 1) / 2;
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
        }
      }
    }
    REQUIRE(total_cases > 0);
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
      std::printf("%-12s | %10.3g %10.3g %10.3g %10.3g %10.3g %10.3g\n", comp_names[ci], worst[0], worst[1], worst[2],
                  worst[3], worst[4], worst[5]);
    }
    for (int k = 0; k < 6; ++k) {
      CHECK_MESSAGE(worst[k] <= bound_ordinal[ci][k],
                    std::string(comp_names[ci]) << " " << std::string(oname[k]) << ": " << worst[k] << " ulp");
    }
  }
}

TEST_CASE("mv_unit ordinal: outside domain") {
  using namespace ordinal_unit_test;
  constexpr int K = 4;
  constexpr int P = K - 1;
  constexpr int A = 2;
  const ld::ordinal_distrib law(K, comp_t::cumulative, bmap::logit, false, 0.0);
  const ld::mv_unit_kernel<ld::ordinal_distrib> kern(law);

  const double qnan = std::numeric_limits<double>::quiet_NaN();
  std::vector<mv_unit_test::Case> cases(2);
  for (int i = 0; i < 2; ++i) {
    cases[i].d = K;
    cases[i].A = A;
    cases[i].y = {0.0, 0.0, 1.0, 0.0};
    cases[i].M = {1.0, 0.2, -0.1, 0.2, 0.8, 0.3, -0.1, 0.3, 1.2};
    cases[i].xi = {0.5, -0.3, 0.7, -0.4, 0.6, 0.2};
  }
  cases[0].par = {0.8, 0.2, 1.5};
  cases[1].par = {0.1, qnan, 1.5};

  mv_unit_test::Outputs out;
  bool guard_ok = false;
  mv_unit_test::evaluate_cases(kern, cases, K, A, out, guard_ok);
  CHECK(guard_ok);

  for (int i = 0; i < 2; ++i) {
    CHECK(out.value[i] == -ld::distrib_infinity);
    for (int k = 0; k < P; ++k) CHECK(out.d1[i][k] == 0.0);
    for (int k = 0; k < P * P; ++k) CHECK(out.d2[i][k] == 0.0);
    for (int k = 0; k < P; ++k) CHECK(out.c3[i][k] == 0.0);
    for (int k = 0; k < A * P * P; ++k) CHECK(out.C[i][k] == 0.0);
    for (int k = 0; k < A * (A + 1) / 2; ++k) CHECK(out.n[i][k] == 0.0);
  }
}
