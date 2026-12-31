// The derivatives of the log mass of the count laws, orders 1 to 6, at a mean of 0, at means near the smallest doubles and
// at a probability of 0 or 1, against tests/data/reference/distrib_count_end_derivatives.csv. The bounds are about twice the
// errors measured on gcc; the largest are at order 6, where terms of the size of 1e3 cancel.
#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/geometric.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/pig.hpp>
#include <laplace/distrib/poisson.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

namespace ld = laplace::distrib;

namespace {

template <class D>
double component(const D& d, int order, int at, double y) {
  switch (order) {
    case 1: return d.template logpmf_dk<1>(y)[at];
    case 2: return d.template logpmf_dk<2>(y)[at];
    case 3: return d.template logpmf_dk<3>(y)[at];
    case 4: return d.template logpmf_dk<4>(y)[at];
    case 5: return d.template logpmf_dk<5>(y)[at];
    default: return d.template logpmf_dk<6>(y)[at];
  }
}

template <class D>
ld::atom_mixture_distrib<D, ld::atom_mode::inflated> inflated(const D& parent, double alr) {
  ld::atom_mixture_distrib<D, ld::atom_mode::inflated> a{};
  a.parent = parent;
  a.atom_alr[0] = alr;
  a.point[0] = 0.0;
  return a;
}

double derivative(int law, int order, int at, double y, const double* p, double n) {
  switch (law) {
    case 0: return component(ld::poisson_distrib{p[0]}, order, at, y);
    case 1: return component(ld::geometric_distrib{p[0]}, order, at, y);
    case 2: return component(ld::negbin1_distrib{p[0], p[1]}, order, at, y);
    case 3: return component(ld::negbin2_distrib{p[0], p[1]}, order, at, y);
    case 4: return component(ld::pig_distrib{p[0], p[1]}, order, at, y);
    case 5: return component(ld::binomial_distrib{p[0], n}, order, at, y);
    case 6: return component(ld::betabinom_distrib{p[0], p[1], n}, order, at, y);
    case 7: return component(inflated(ld::poisson_distrib{p[0]}, p[1]), order, at, y);
    default: return component(inflated(ld::negbin2_distrib{p[0], p[1]}, p[2]), order, at, y);
  }
}

}  // namespace

TEST_CASE("distrib count laws: derivatives at a mean of 0 and near it") {
  const char* names[9] = {"poisson", "geometric", "negbin1", "negbin2", "pig", "binomial", "betabinom",
                          "inflated poisson", "inflated negbin2"};
  const double bound[9] = {4e-16, 4e-16, 1.4e-15, 2.1e-12, 1e-15, 4e-16, 2.6e-12, 1.4e-15, 2.2e-14};
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_count_end_derivatives.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  REQUIRE(std::fgets(line, sizeof line, f));
  std::map<int, double> worst;
  while (std::fgets(line, sizeof line, f)) {
    int law, y, order, at, size;
    char v[64], a[64], b[64], c[64];
    REQUIRE(std::sscanf(line, "%d,%d,%d,%d,%63[^,],%63[^,],%63[^,],%63[^,],%d", &law, &y, &order, &at, v, a, b, c, &size) == 9);
    const double p[3] = {std::strtod(a, nullptr), std::strtod(b, nullptr), std::strtod(c, nullptr)};
    const double exact = std::strtod(v, nullptr), value = derivative(law, order, at, y, p, size);
    INFO(std::string(names[law]), " y ", y, " order ", order, " component ", at, " mean ", p[0], " value ", value, " exact ", exact);
    CHECK(std::isfinite(value));
    const double error = std::fabs(value - exact) / std::fmax(1.0, std::fabs(exact));
    if (std::isfinite(value)) worst[law] = std::max(worst[law], error);
    CHECK(error <= bound[law]);
  }
  std::fclose(f);
  for (const auto& [law, e] : worst) MESSAGE(std::string(names[law]), " largest error ", e);
}
