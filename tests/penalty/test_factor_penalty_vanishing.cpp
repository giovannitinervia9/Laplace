// distrib_penalty over mvgaussian1_distrib and mvgaussian2_distrib with
// factor_analytic_pdmat at vanishing unique variances, checked against the
// mpmath reference values of the multivariate unit kernels.
#include <doctest/doctest.h>

#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <Kokkos_Core.hpp>

#include "../distrib/mv_unit_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace penalty_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace lpen = laplace::penalty;

// Evaluate the block (J, K) of the penalty at (theta, beta) into out,
// recomputing theta_state before each block.
LAPLACE_PENALTY_NO_EXEC_CHECK
template <class P, int J, int K>
KOKKOS_INLINE_FUNCTION bool block(const P& pen, const double* theta, const double* beta, const int* idx, double* out,
                                  double* w) {
  const auto st = pen.theta_state(theta, w);
  double* ws = w + pen.state_size();
  if constexpr (J == 0 && K == 0) {
    out[0] = pen.value(st, beta, ws);
    return true;
  } else {
    return pen.template value_dbeta_dk<J, K>(st, beta, idx, out, ws);
  }
}

template <class Law>
void run_factor_penalty_vanishing(const char* form, const double (&bound)[6]) {
  using Pen = lpen::distrib_penalty<Law>;

  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/structured_unit_vanishing.csv";
  const std::vector<mv_unit_test::Case> cases = mv_unit_test::read_cases(path, "gaussian", form);
  REQUIRE(!cases.empty());

  double worst[6] = {};

  for (const mv_unit_test::Case& c : cases) {
    const int d = c.d;
    const int q = 2 * d;
    const int P = 3 * d;
    REQUIRE(d >= 1);
    REQUIRE(d <= 4);
    REQUIRE(int(c.y.size()) == d);
    REQUIRE(int(c.par.size()) == P);
    REQUIRE(int(c.d1.size()) == P);

    const Law law{lp::factor_analytic_pdmat(d, 1)};
    const Pen host_pen(law);
    REQUIRE(law.theta_size() == q);

    const int n20 = d * (d + 1) / 2;
    const int n11 = q * d;
    const int n02 = q * (q + 1) / 2;
    const int off_val = 0;
    const int off_10 = 1;
    const int off_01 = off_10 + d;
    const int off_20 = off_01 + q;
    const int off_11 = off_20 + n20;
    const int off_02 = off_11 + n11;
    const int total = off_02 + n02;

    Kokkos::View<double*> beta_v("beta", d);
    Kokkos::View<double*> mu0_v("mu0", d);
    Kokkos::View<double*> theta_v("theta", q);
    Kokkos::View<double*> out_v("out", total);
    Kokkos::View<double*> work("work", host_pen.state_size() + host_pen.scratch_size());

    auto h_beta = Kokkos::create_mirror_view(beta_v);
    auto h_mu0 = Kokkos::create_mirror_view(mu0_v);
    auto h_theta = Kokkos::create_mirror_view(theta_v);
    for (int j = 0; j < d; ++j) {
      h_beta(j) = c.y[j];
      h_mu0(j) = c.par[j];
    }
    for (int k = 0; k < q; ++k) h_theta(k) = c.par[d + k];
    Kokkos::deep_copy(beta_v, h_beta);
    Kokkos::deep_copy(mu0_v, h_mu0);
    Kokkos::deep_copy(theta_v, h_theta);

    Kokkos::parallel_for(
        "factor_penalty_vanishing", 1, KOKKOS_LAMBDA(int) {
          const Pen pen(law, mu0_v.data());
          const double* beta = beta_v.data();
          const double* theta = theta_v.data();
          double* w = work.data();
          const int dummy_idx[2] = {0, 0};

          block<Pen, 0, 0>(pen, theta, beta, dummy_idx, &out_v(off_val), w);

          if (!block<Pen, 1, 0>(pen, theta, beta, dummy_idx, &out_v(off_10), w)) {
            for (int j = 0; j < d; ++j) out_v(off_10 + j) = 0.0;
          }

          for (int k = 0; k < q; ++k) {
            const int idx[1] = {k};
            if (!block<Pen, 0, 1>(pen, theta, beta, idx, &out_v(off_01 + k), w)) {
              out_v(off_01 + k) = 0.0;
            }
          }

          if (!block<Pen, 2, 0>(pen, theta, beta, dummy_idx, &out_v(off_20), w)) {
            for (int i = 0; i < n20; ++i) out_v(off_20 + i) = 0.0;
          }

          for (int k = 0; k < q; ++k) {
            const int idx[1] = {k};
            if (!block<Pen, 1, 1>(pen, theta, beta, idx, &out_v(off_11 + k * d), w)) {
              for (int j = 0; j < d; ++j) out_v(off_11 + k * d + j) = 0.0;
            }
          }

          int p = 0;
          for (int k = 0; k < q; ++k) {
            for (int l = k; l < q; ++l, ++p) {
              const int idx[2] = {k, l};
              if (!block<Pen, 0, 2>(pen, theta, beta, idx, &out_v(off_02 + p), w)) {
                out_v(off_02 + p) = 0.0;
              }
            }
          }
        });
    Kokkos::fence();

    auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_v);
    const std::vector<double> d2_full = mv_unit_test::unpack_sym(c.d2, P);

    const double ref_val = -c.value;
    std::vector<double> ref_10(d);
    for (int j = 0; j < d; ++j) ref_10[j] = c.d1[j];

    std::vector<double> ref_01(q);
    for (int k = 0; k < q; ++k) ref_01[k] = -c.d1[d + k];

    std::vector<double> ref_20(n20);
    for (int i = 0; i < d; ++i) {
      for (int j = 0; j <= i; ++j) {
        ref_20[i * (i + 1) / 2 + j] = -d2_full[std::size_t(i) * P + j];
      }
    }

    std::vector<double> ref_11(n11);
    for (int k = 0; k < q; ++k) {
      for (int j = 0; j < d; ++j) {
        ref_11[k * d + j] = d2_full[std::size_t(j) * P + d + k];
      }
    }

    std::vector<double> ref_02(n02);
    int p = 0;
    for (int k = 0; k < q; ++k) {
      for (int l = k; l < q; ++l, ++p) {
        ref_02[p] = -d2_full[std::size_t(d + k) * P + d + l];
      }
    }

    worst[0] = std::fmax(worst[0], mv_unit_test::normwise_ulp(&h_out(off_val), &ref_val, 1));
    worst[1] = std::fmax(worst[1], mv_unit_test::normwise_ulp(&h_out(off_10), ref_10.data(), d));
    worst[2] = std::fmax(worst[2], mv_unit_test::normwise_ulp(&h_out(off_01), ref_01.data(), q));
    worst[3] = std::fmax(worst[3], mv_unit_test::normwise_ulp(&h_out(off_20), ref_20.data(), n20));
    worst[4] = std::fmax(worst[4], mv_unit_test::normwise_ulp(&h_out(off_11), ref_11.data(), n11));
    worst[5] = std::fmax(worst[5], mv_unit_test::normwise_ulp(&h_out(off_02), ref_02.data(), n02));
  }

  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    std::printf("factor penalty %-24s %10.3g %10.3g %10.3g %10.3g %10.3g %10.3g\n", form, worst[0], worst[1], worst[2],
                worst[3], worst[4], worst[5]);
  }

  const std::string form_name(form);
  for (int k = 0; k < 6; ++k) {
    const double err = worst[k];
    CAPTURE(form_name);
    CAPTURE(k);
    CHECK(err <= bound[k]);
  }
}

}  // namespace penalty_test

TEST_CASE("distrib_penalty over a factor structure: vanishing unique variances, covariance") {
  using namespace penalty_test;
  using law_t = ld::mvgaussian1_distrib<lp::factor_analytic_pdmat>;
  constexpr double bound[6] = {3, 5, 6, 4, 5, 8};
  run_factor_penalty_vanishing<law_t>("cov_factor_analytic_one", bound);
  run_factor_penalty_vanishing<law_t>("cov_factor_analytic_two", bound);
}

TEST_CASE("distrib_penalty over a factor structure: vanishing unique variances, precision") {
  using namespace penalty_test;
  using law_t = ld::mvgaussian2_distrib<lp::factor_analytic_pdmat>;
  constexpr double bound[6] = {3, 5, 6, 4, 5, 8};
  run_factor_penalty_vanishing<law_t>("prec_factor_analytic_one", bound);
  run_factor_penalty_vanishing<law_t>("prec_factor_analytic_two", bound);
}
