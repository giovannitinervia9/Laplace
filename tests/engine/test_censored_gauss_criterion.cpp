// A censored Gaussian with one truncation window per unit and a group intercept through the Laplace criterion.
// The models, the references and the bounds are in censored_fit.hpp.
#include "censored_fit.hpp"

using namespace censored_fit_test;

namespace {
using censored_distribs = le::distrib_list<cens_gauss>;
}

TEST_CASE("engine censored fit: gaussian1 with windows, group prior, the Laplace criterion against differences") { criterion_case<censored_distribs>(GAUSS); }

TEST_CASE("engine censored fit: gaussian1 with windows, expected determinant information refused") { expected_determinant_refused_case<censored_distribs>(GAUSS); }
