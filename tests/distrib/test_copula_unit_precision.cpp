// Reference check for the precision-form Gaussian copula unit kernel.
#include "copula_unit_instances.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the output:
// value, d1, d2, c3, C, n.
constexpr double bound_prec[6] = {4, 8, 12, 20, 26, 23};

}  // namespace

TEST_CASE("copula unit precision: gamma_student_gauss_uinv") {
  using S = lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>;
  using Copula = ld::elliptical_copula_distrib<ld::mvgaussian2_distrib<S>, ld::gamma1_distrib, ld::student_t1_distrib,
                                               ld::gaussian1_distrib>;
  const Copula law(S(lp::ar1_pdmat(3)), {0, 1, 2});
  copula_unit_test::check_copula_cases(law, "gamma_student_gauss_uinv", "prec", bound_prec);
}
