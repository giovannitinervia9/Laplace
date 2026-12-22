// A censored Poisson with a group intercept through the Laplace criterion.
// The models, the references and the bounds are in censored_fit.hpp.
#include "censored_fit.hpp"

using namespace censored_fit_test;

namespace {
using censored_distribs = le::distrib_list<cens_poisson>;
}

TEST_CASE("engine censored fit: poisson, group prior, the Laplace criterion against differences") { criterion_case<censored_distribs>(POISSON); }

TEST_CASE("engine censored fit: poisson, expected determinant information refused") { expected_determinant_refused_case<censored_distribs>(POISSON); }
