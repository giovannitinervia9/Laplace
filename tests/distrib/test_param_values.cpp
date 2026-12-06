// distrib_param_values, the inverse of distrib_at_unit in theta: for plain laws (their leading doubles,
// with and without data fields) and for every wrapper that declares at_unit (fixed, a nest of two fixed,
// truncated, transformed, atom_mixture with one and two atoms, and wrappers over wrappers), reading the
// parameters of distrib_at_unit(instance, theta, fields) returns theta exactly; univariate_as_multivariate
// over a plain law reads the plain law's. The laws whose leading doubles are not their parameters (fixed
// over a multivariate parent, independent_product, multinomial, the multivariate laws over a matrix
// structure) are refused at compile time. Host code.
#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/fixed.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/student_t2.hpp>
#include <laplace/distrib/transformed.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/pdmat/diagonal.hpp>

namespace ld = laplace::distrib;

namespace {

// A law that builds its units itself and does not read its parameters back. distrib_param_values
// refuses it at compile time: uncommenting the line in the test case below stops the build with "a law
// that declares at_unit() must declare param_values(), its inverse in theta".
struct unit_only_law {
  double mu;
  double offset;
  static constexpr int n_params = 1;
  unit_only_law at_unit(const double* theta, const double*) const { return {theta[0], offset}; }
};
static_assert(ld::declares_at_unit<unit_only_law> && !ld::declares_param_values<unit_only_law>);

// every wrapper that declares at_unit declares param_values
using trunc_nb2 = ld::truncated_distrib<ld::negbin2_distrib>;
using trans_ga = ld::transformed_distrib<ld::gaussian2_distrib>;
using adj_po = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted>;
using adj2_ga = ld::atom_mixture_distrib<ld::gaussian2_distrib, ld::atom_mode::adjusted, ld::atom_mode::adjusted>;
static_assert(ld::declares_at_unit<trunc_nb2> && ld::declares_param_values<trunc_nb2>);
static_assert(ld::declares_at_unit<trans_ga> && ld::declares_param_values<trans_ga>);
static_assert(ld::declares_at_unit<adj_po> && ld::declares_param_values<adj_po>);
static_assert(ld::declares_at_unit<adj2_ga> && ld::declares_param_values<adj2_ga>);
static_assert(!ld::declares_at_unit<ld::poisson_distrib> && !ld::declares_param_values<ld::poisson_distrib>);

// a law without either member is read from its leading doubles only when it is exactly its parameters and
// data fields; these laws are not, and distrib_param_values refuses them ("a law that holds anything else
// must declare param_values()")
using mvg = ld::mvgaussian2_distrib<laplace::pdmat::diagonal_pdmat>;
using fixed_mvg = ld::fixed_distrib<mvg, ld::coord_of<mvg>("mu")>;
using product = ld::independent_product_distrib<ld::univariate_as_multivariate<ld::poisson_distrib>,
                                                ld::univariate_as_multivariate<ld::negbin2_distrib>>;
static_assert(!ld::declares_param_values<fixed_mvg> && !ld::detail_param_values::leading_doubles_are_params<fixed_mvg>);
static_assert(!ld::declares_param_values<product> && !ld::detail_param_values::leading_doubles_are_params<product>);
static_assert(!ld::detail_param_values::leading_doubles_are_params<ld::multinomial_distrib>);
static_assert(!ld::detail_param_values::leading_doubles_are_params<mvg>);
static_assert(ld::detail_param_values::leading_doubles_are_params<ld::betabinom_distrib> &&
              ld::detail_param_values::leading_doubles_are_params<ld::univariate_as_multivariate<ld::gaussian2_distrib>>);

// theta_j = 0.37 + 0.11 j + 1e-3 / (j + 3), values with full mantissas; the law is built from the
// instance by distrib_at_unit and read back
template <class D>
void round_trip(const D& instance, const double* fields, const char* name) {
  double th[D::n_params];
  for (int j = 0; j < D::n_params; ++j) th[j] = 0.37 + 0.11 * j + 1e-3 / (j + 3);
  const auto p = ld::distrib_param_values(ld::distrib_at_unit(instance, th, fields));
  CAPTURE(name);
  for (int j = 0; j < D::n_params; ++j) {
    CAPTURE(j);
    CHECK(p[j] == th[j]);
  }
}

}  // namespace

TEST_CASE("distrib_param_values: the inverse of distrib_at_unit in theta, plain laws and every wrapper") {
  // ld::distrib_param_values(unit_only_law{0.0, 1.0});  // refused at compile time (see unit_only_law)
  // ld::distrib_param_values(ld::multinomial_distrib{});  // refused at compile time (an int before its size)
  const double size20[1] = {20.0};
  const ld::poisson_distrib po{2.0};
  const ld::gaussian2_distrib ga{0.5, 1.0};
  const ld::negbin2_distrib nb{0.5, 2.0};
  const ld::student_t2_distrib st{0.0, 1.0, 5.0};
  const ld::binomial_distrib bi{0.3, 20.0};
  const ld::betabinom_distrib bb{0.3, 0.2, 20.0};

  // plain laws: their leading doubles, the data fields after them untouched
  round_trip(po, nullptr, "poisson");
  round_trip(ga, nullptr, "gaussian2");
  round_trip(st, nullptr, "student_t2");
  round_trip(bi, size20, "binomial (data field size)");
  round_trip(bb, size20, "betabinom (data field size)");
  {
    const double th[1] = {0.25};
    CHECK(ld::distrib_at_unit(bi, th, size20).size == 20.0);
  }
  {  // a plain law seen as a multivariate one is still its parameters (it has a constructor, not the
     // aggregate of distrib_at_unit, so it is read directly)
    const auto p = ld::distrib_param_values(ld::univariate_as_multivariate<ld::gaussian2_distrib>(ga));
    CHECK(p[0] == 0.5);
    CHECK(p[1] == 1.0);
  }

  // the wrappers
  const auto f1 = ld::fixed<ld::coord_of<ld::student_t2_distrib>("nu")>(st, 5.0);
  const auto f2 = ld::fixed<ld::coord_of<decltype(f1)>("sigma")>(f1, 2.0);
  static_assert(decltype(f1)::n_params == 2 && decltype(f2)::n_params == 1);
  round_trip(f1, nullptr, "fixed student_t2, nu held");
  round_trip(f2, nullptr, "fixed over fixed: student_t2, nu then sigma held");
  {  // the held values survive the round trip
    const double th[1] = {0.75};
    const auto u = ld::distrib_at_unit(f2, th, nullptr);
    CHECK(u.parent.parent.mu == 0.75);
    CHECK(u.parent.parent.sigma == 2.0);
    CHECK(u.parent.parent.nu == 5.0);
  }
  round_trip(ld::fixed<ld::coord_of<ld::betabinom_distrib>("sigma")>(bb, 0.2), size20,
             "fixed betabinom, sigma held (data field size)");
  round_trip(trunc_nb2{.parent = nb, .lower = 2.0, .upper = ld::distrib_infinity}, nullptr, "truncated negbin2");
  round_trip(ld::truncated_distrib<ld::binomial_distrib>{.parent = bi, .lower = 1.0, .upper = 20.0}, size20,
             "truncated binomial (data field size)");
  round_trip(ld::transformed(ga, laplace::bijector::scalar_bijector::affine(1.0, 2.0)), nullptr, "transformed gaussian2");
  round_trip(adj_po{.parent = po, .atom_alr = {0.0}, .point = {0.0}}, nullptr, "adjusted poisson");
  round_trip(adj2_ga{.parent = ga, .atom_alr = {0.0, -1.0}, .point = {0.0, 1.0}}, nullptr, "gaussian2 with two adjusted atoms");
  round_trip(ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::inflated>{.parent = nb, .atom_alr = {0.0}, .point = {0.0}},
             nullptr, "inflated negbin2");

  // wrappers over wrappers
  round_trip(ld::truncated_distrib<adj_po>{.parent = adj_po{.parent = po, .atom_alr = {0.0}, .point = {0.0}}, .lower = 0.0,
                                           .upper = 30.0},
             nullptr, "truncated over adjusted poisson");
  round_trip(ld::fixed<ld::coord_of<trunc_nb2>("theta")>(trunc_nb2{.parent = nb, .lower = 2.0, .upper = ld::distrib_infinity}, 2.0),
             nullptr, "fixed over truncated negbin2");
  round_trip(ld::transformed(ld::truncated_distrib<ld::gaussian2_distrib>{.parent = ga, .lower = 0.0, .upper = 4.0},
                             laplace::bijector::scalar_bijector::affine(1.0, 2.0)),
             nullptr, "transformed over truncated gaussian2");
}
