// Unit kernels of the Gaussian and Student t copulas by covariance over a free correlation: the
// derivatives of the log-Cholesky vector by rows against the whole table and against mpmath.
#include "copula_unit_common.hpp"
#include "lambda_rows_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>

namespace {

namespace lr = lambda_rows_test;
namespace ld = laplace::distrib;

// Three times the largest difference or error on gcc, in units of 2^-52 of the largest entry of the
// output: value, d1, d2, c3, C, n.
constexpr double bound[6] = {6, 16, 10, 23, 9, 52};
constexpr double bound_mpmath[6] = {7, 19, 9, 8, 14, 7};

template <class E>
using copula = ld::elliptical_copula_distrib<E, ld::gaussian1_distrib, ld::gamma1_distrib>;

template <template <class> class E>
void check(const char* label, bool has_nu, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  for (int d : {4, 6, 8, 9}) {
    std::vector<int> codes(d);
    for (int k = 0; k < d; ++k) codes[k] = k % 2;
    const auto cases = lr::make_cases(d, 2, rng, [&](std::mt19937_64& g, auto& y, auto& par) {
      std::normal_distribution<double> nd(0.0, 1.0);
      for (int k = 0; k < d; ++k) {
        y.push_back(k % 2 == 0 ? nd(g) : std::exp(0.5 * nd(g)));
        par.push_back(k % 2 == 0 ? 0.3 * nd(g) : std::exp(0.2 * nd(g)));
        par.push_back(std::exp(0.2 * nd(g)) * (k % 2 == 0 ? 1.0 : 0.5));
      }
      for (int k = 0; k < d * (d - 1) / 2; ++k) par.push_back(0.3 * nd(g));
      if (has_nu) par.push_back(5.5);
    });
    lr::check_same(label, copula<E<lr::corr>>(lr::corr(d), codes.data(), d, ld::gaussian1_distrib{}, ld::gamma1_distrib{}),
                   copula<E<lr::corr_whole_table>>(lr::corr_whole_table(d), codes.data(), d, ld::gaussian1_distrib{},
                                                   ld::gamma1_distrib{}),
                   cases, bound);
  }
}

}  // namespace

TEST_CASE("lambda by rows: Gaussian copula") { check<ld::mvgaussian1_distrib>("Gaussian copula", false, 2026122545ULL); }

TEST_CASE("lambda by rows: Student t copula") { check<ld::mvstudent_t1_distrib>("Student t copula", true, 2026122546ULL); }

TEST_CASE("lambda by rows: Gaussian copula of eight components against mpmath") {
  copula_unit_test::check_copula_cases(copula<ld::mvgaussian1_distrib<lr::corr>>(lr::corr(8), {0, 1, 0, 1, 0, 1, 0, 1}),
                                       "eight_components_corr", "cov", bound_mpmath);
}
