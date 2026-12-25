// Unit kernels of the multivariate Gaussian and Student t over D R D, R a free correlation: the
// derivatives of the log-Cholesky vector by rows against the whole table.
#include "lambda_rows_common.hpp"

#include <laplace/pdmat/unit_diagonal_scaled.hpp>

namespace {

namespace lr = lambda_rows_test;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

// Three times the largest difference on gcc, in units of 2^-52 of the largest entry of the output:
// value, d1, d2, c3, C, n.
constexpr double bound[6] = {7, 14, 22, 28, 25, 54};

template <template <class> class Law>
void check(const char* label, bool has_shape, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  for (int d : {4, 6, 8, 9}) {
    const auto cases = lr::make_cases(d, 2, rng, [&](std::mt19937_64& g, auto& y, auto& par) {
      std::normal_distribution<double> nd(0.0, 1.0);
      for (int k = 0; k < d; ++k) y.push_back(nd(g));
      for (int k = 0; k < d; ++k) par.push_back(nd(g));
      for (int k = 0; k < d + d * (d - 1) / 2; ++k) par.push_back(0.3 * nd(g));
      if (has_shape) par.push_back(5.5);
    });
    lr::check_same(label, Law<lp::unit_diagonal_scaled_pdmat<lr::corr>>{lp::unit_diagonal_scaled_pdmat<lr::corr>(lr::corr(d))},
                   Law<lp::unit_diagonal_scaled_pdmat<lr::corr_whole_table>>{
                       lp::unit_diagonal_scaled_pdmat<lr::corr_whole_table>(lr::corr_whole_table(d))},
                   cases, bound);
  }
}

}  // namespace

TEST_CASE("lambda by rows: mvgaussian1 over D R D") { check<ld::mvgaussian1_distrib>("mvgaussian1", false, 2026122541ULL); }

TEST_CASE("lambda by rows: mvgaussian2 over D R D") { check<ld::mvgaussian2_distrib>("mvgaussian2", false, 2026122542ULL); }

TEST_CASE("lambda by rows: mvstudent_t1 over D R D") { check<ld::mvstudent_t1_distrib>("mvstudent_t1", true, 2026122543ULL); }

TEST_CASE("lambda by rows: mvstudent_t2 over D R D") { check<ld::mvstudent_t2_distrib>("mvstudent_t2", true, 2026122544ULL); }
