// A law over a free correlation, whose unit kernel keeps the derivatives of the log-Cholesky vector
// by rows of the factor from pdmat::log_cholesky_rows_from components on, against the same law over
// a structure of another type, whose kernel keeps the whole table.
#pragma once

#include "mv_unit_common.hpp"

#include <laplace/pdmat/unstructured.hpp>

namespace lambda_rows_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

using corr = lp::unstructured_corr_pdmat;
struct corr_whole_table : corr {
  using corr::corr;
};
static_assert(lp::log_cholesky_rows_from<corr> == 4);
static_assert(lp::log_cholesky_rows_from<corr_whole_table> == INT_MAX);

// M, two directions and the parameters drawn by draw_unit(rng, y, par).
template <class Draw>
std::vector<mv_unit_test::Case> make_cases(int d, int n_units, std::mt19937_64& rng, Draw draw_unit) {
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<mv_unit_test::Case> cases(static_cast<std::size_t>(n_units));
  for (auto& c : cases) {
    c.d = d;
    c.A = 2;
    draw_unit(rng, c.y, c.par);
    const int P = int(c.par.size());
    c.M.assign(std::size_t(P) * P, 0.0);
    for (int p = 0; p < P; ++p)
      for (int q = p; q < P; ++q) c.M[std::size_t(p) * P + q] = c.M[std::size_t(q) * P + p] = nd(rng);
    for (int k = 0; k < c.A * P; ++k) c.xi.push_back(nd(rng));
  }
  return cases;
}

// Largest difference of the six outputs, in units of 2^-52 of the largest entry of each.
template <class ByRows, class WholeTable>
void check_same(const char* label, const ByRows& rows, const WholeTable& table,
                const std::vector<mv_unit_test::Case>& cases, const double (&bound)[6]) {
  const ld::mv_unit_kernel<ByRows> kr(rows);
  const ld::mv_unit_kernel<WholeTable> kt(table);
  const int d = cases[0].d, A = cases[0].A, P = kr.param_size();
  REQUIRE(P == int(cases[0].par.size()));
  CHECK(kr.scratch_size(4, A) < kt.scratch_size(4, A));
  mv_unit_test::Outputs a, b;
  bool guard_a = false, guard_b = false;
  mv_unit_test::evaluate_cases(kr, cases, d, A, a, guard_a);
  mv_unit_test::evaluate_cases(kt, cases, d, A, b, guard_b);
  CHECK(guard_a);
  CHECK(guard_b);
  double worst[6] = {};
  const auto see = [&](int k, const double* x, const double* y, int n) {
    worst[k] = std::fmax(worst[k], mv_unit_test::normwise_ulp(x, y, n));
  };
  for (std::size_t i = 0; i < cases.size(); ++i) {
    REQUIRE(std::isfinite(b.value[i]));
    see(0, &a.value[i], &b.value[i], 1);
    see(1, a.d1[i].data(), b.d1[i].data(), P);
    see(2, a.d2[i].data(), b.d2[i].data(), P * P);
    see(3, a.c3[i].data(), b.c3[i].data(), P);
    see(4, a.C[i].data(), b.C[i].data(), A * P * P);
    see(5, a.n[i].data(), b.n[i].data(), A * (A + 1) / 2);
  }
  MESSAGE(std::string(label) << " d=" << d << ": value " << worst[0] << ", d1 " << worst[1] << ", d2 " << worst[2]
                             << ", c3 " << worst[3] << ", C " << worst[4] << ", n " << worst[5]);
  for (int k = 0; k < 6; ++k) CHECK(worst[k] <= bound[k]);
}

}  // namespace lambda_rows_test
