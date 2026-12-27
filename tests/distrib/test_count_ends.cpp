// The values of the count laws at the ends of their domain, computed inside Kokkos kernels on the default execution
// space: the exact limits at a mean of 0 (one that has underflowed) and at a probability of 0 or 1, and the log mass
// at means near the smallest doubles against tests/data/reference/distrib_count_ends.csv. Set
// LAPLACE_PRINT_ERRORS=1 to print the largest error of each law. The bounds are twice the errors measured on gcc.
#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/geometric.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/ordinal.hpp>
#include <laplace/distrib/pig.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace count_ends {

namespace ld = laplace::distrib;
using view2 = Kokkos::View<double**, Kokkos::LayoutRight>;

// log p, log F or log(1 - F) of a law at y
template <class D>
LAPLACE_HD double value_of(const D& d, int what, double y) {
  return what == 0 ? d.logpmf(y) : (what == 1 ? ld::distrib_log_cdf(d, y) : ld::distrib_log_ccdf(d, y));
}

template <class D, ld::atom_mode M>
LAPLACE_HD ld::atom_mixture_distrib<D, M> with_point_at_zero(const D& d) {
  ld::atom_mixture_distrib<D, M> a{};
  a.parent = d;
  a.atom_alr[0] = 0.3;
  a.point[0] = 0.0;
  return a;
}

enum law_id { poisson, geometric, negbin2, negbin1, pig, bernoulli, binomial, betabinom, adjusted_poisson,
              adjusted_negbin1, inflated_poisson, inflated_betabinom };

LAPLACE_HD double end_value(int law, int what, double y, double a, double b) {
  switch (law) {
    case poisson: return value_of(ld::poisson_distrib{a}, what, y);
    case geometric: return value_of(ld::geometric_distrib{a}, what, y);
    case negbin2: return value_of(ld::negbin2_distrib{a, b}, what, y);
    case negbin1: return value_of(ld::negbin1_distrib{a, b}, what, y);
    case pig: return value_of(ld::pig_distrib{a, b}, what, y);
    case bernoulli: return value_of(ld::bernoulli_distrib{a}, what, y);
    case binomial: return value_of(ld::binomial_distrib{a, b}, what, y);
    case betabinom: return value_of(ld::betabinom_distrib{a, 0.3, b}, what, y);
    case adjusted_poisson:
      return with_point_at_zero<ld::poisson_distrib, ld::atom_mode::adjusted>({a}).logpmf(y);
    case adjusted_negbin1:
      return with_point_at_zero<ld::negbin1_distrib, ld::atom_mode::adjusted>({a, b}).logpmf(y);
    case inflated_poisson:
      return with_point_at_zero<ld::poisson_distrib, ld::atom_mode::inflated>({a}).logpmf(y);
    default: return with_point_at_zero<ld::betabinom_distrib, ld::atom_mode::inflated>({a, 0.3, b}).logpmf(y);
  }
}

LAPLACE_HD ld::ordinal_distrib ordinal_logit(int categories) {
  return {categories, ld::ordinal_comparison::cumulative, laplace::bijector::scalar_bijector_map::logit};
}

struct end_point {
  int law, what;
  double y, a, b, expected;
};

// Named functions with external linkage launch the kernels (not a lambda in a TEST_CASE).
void end_kernel(view2 par, Kokkos::View<double*> out) {
  Kokkos::parallel_for("count_ends", par.extent(0), KOKKOS_LAMBDA(const int r) {
    out(r) = end_value(static_cast<int>(par(r, 0)), static_cast<int>(par(r, 1)), par(r, 2), par(r, 3), par(r, 4));
  });
}

void reference_kernel(view2 par, Kokkos::View<double*> out) {
  Kokkos::parallel_for("count_ends_reference", par.extent(0), KOKKOS_LAMBDA(const int r) {
    const double y[3] = {par(r, 1), par(r, 2), par(r, 3)}, x[2] = {par(r, 4), par(r, 5)};
    const double a = x[0], b = x[1];
    switch (static_cast<int>(par(r, 0))) {
      case 0: out(r) = ld::poisson_distrib{a}.logpmf(y[0]); break;
      case 1: out(r) = ld::binomial_distrib{a, b}.logpmf(y[0]); break;
      case 2: out(r) = ld::negbin1_distrib{a, b}.logpmf(y[0]); break;
      case 3: out(r) = ld::multinomial_distrib(3, 0.0).logpmf({}, y, x); break;
      default:
        out(r) = ordinal_logit(3).logpmf({}, y, x);
    }
  });
}

std::vector<double> run(const std::vector<std::vector<double>>& rows, void (*kernel)(view2, Kokkos::View<double*>)) {
  const int n = int(rows.size());
  view2 par("par", n, 6);
  Kokkos::View<double*> out("out", n);
  auto hp = Kokkos::create_mirror_view(par);
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < int(rows[r].size()); ++c) hp(r, c) = rows[r][c];
  Kokkos::deep_copy(par, hp);
  kernel(par, out);
  Kokkos::fence();
  auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<double> v(n);
  for (int r = 0; r < n; ++r) v[r] = ho(r);
  return v;
}

}  // namespace count_ends

TEST_CASE("distrib count laws: exact limits at a mean of 0 and at a probability of 0 or 1") {
  using namespace count_ends;
  const double inf = ld::distrib_infinity;
  std::vector<end_point> p;
  // all the mass on one count: log p, log F and log(1 - F) at y, for a law whose mass is at c
  const auto point_mass = [&](int law, double a, double b, double c, std::initializer_list<double> ys) {
    for (double y : ys) {
      p.push_back({law, 0, y, a, b, y == c ? 0.0 : -inf});
      p.push_back({law, 1, y, a, b, y >= c ? 0.0 : -inf});
      p.push_back({law, 2, y, a, b, y >= c ? -inf : 0.0});
    }
  };
  point_mass(poisson, 0.0, 0.0, 0.0, {0.0, 1.0, 5.0, 1000.0});
  point_mass(geometric, 0.0, 0.0, 0.0, {0.0, 1.0, 5.0, 1000.0});
  for (double q : {1e-3, 0.7, 50.0}) {
    point_mass(negbin2, 0.0, q, 0.0, {0.0, 1.0, 5.0, 1000.0});
    point_mass(negbin1, 0.0, q, 0.0, {0.0, 1.0, 5.0, 1000.0});
    point_mass(pig, 0.0, q, 0.0, {0.0, 1.0, 5.0, 1000.0});
  }
  point_mass(negbin1, 0x1p-1074, 50.0, 0.0, {0.0, 1.0, 5.0});  // a positive mean whose ratio to theta underflows
  for (int e : {0, 1}) {
    point_mass(bernoulli, e, 0.0, e, {0.0, 1.0});
    point_mass(binomial, e, 0.0, 0.0, {0.0});  // no trials
    point_mass(betabinom, e, 0.0, 0.0, {0.0});
    for (double n : {1.0, 5.0, 200.0}) {
      point_mass(binomial, e, n, e * n, {0.0, Kokkos::floor(n / 2), n});
      point_mass(betabinom, e, n, e * n, {0.0, Kokkos::floor(n / 2), n});
    }
  }
  // an inflated point at 0 leaves the counts above it without mass, as the parent does
  for (double y : {1.0, 2.0, 7.0}) {
    p.push_back({inflated_poisson, 0, y, 0.0, 0.0, -inf});
    p.push_back({inflated_betabinom, 0, y == 7.0 ? 5.0 : y, 0.0, 5.0, -inf});
  }
  std::vector<std::vector<double>> rows;
  for (const auto& e : p) rows.push_back({double(e.law), double(e.what), e.y, e.a, e.b});
  const auto v = run(rows, end_kernel);
  for (std::size_t r = 0; r < p.size(); ++r) {
    INFO("law " << p[r].law << " what " << p[r].what << " y " << p[r].y << " a " << p[r].a << " b " << p[r].b
                << " value " << v[r] << " limit " << p[r].expected);
    CHECK(v[r] == p[r].expected);
  }
}

TEST_CASE("distrib count laws: with a point adjusted at 0, the guard at a mean of 0 is an infinite objective") {
  // a guard for a line search, not the limit of the law: at y = 1 the limit is finite (the next case is close to it)
  using namespace count_ends;
  std::vector<std::vector<double>> rows;
  for (double y : {1.0, 2.0, 7.0}) {
    rows.push_back({double(adjusted_poisson), 0.0, y, 0.0, 0.0});
    rows.push_back({double(adjusted_negbin1), 0.0, y, 0.0, 0.7});
  }
  for (double v : run(rows, end_kernel)) CHECK(v == -ld::distrib_infinity);
}

TEST_CASE("distrib count laws: a point adjusted at 0 leaves the rest of the mass to the next count at a tiny mean") {
  using namespace count_ends;
  const std::vector<std::vector<double>> rows = {{double(adjusted_poisson), 0.0, 1.0, 1e-310, 0.0},
                                                 {double(adjusted_negbin1), 0.0, 1.0, 1e-300, 1e-3}};
  const auto v = run(rows, end_kernel);
  CHECK(std::fabs(v[0] + std::log1p(std::exp(0.3))) <= 1e-12);
  // p(1) / (1 - p(0)) = r c / (r log(1 + theta)) with r the shape and c = theta / (1 + theta)
  CHECK(std::fabs(v[1] + std::log1p(std::exp(0.3)) - std::log(1e-3 / 1.001 / std::log1p(1e-3))) <= 1e-12);
}

TEST_CASE("distrib count laws: log mass near the smallest means against reference") {
  using namespace count_ends;
  const char* name[5] = {"poisson", "binomial", "negbin1", "multinomial", "ordinal"};
  const double bound[5] = {1.8, 2.7, 11, 1.6, 1.3};
  std::FILE* f = std::fopen(LAPLACE_REFERENCE_DIR "/distrib_count_ends.csv", "r");
  REQUIRE(f != nullptr);
  char line[512];
  std::fgets(line, sizeof line, f);
  std::vector<std::vector<double>> rows;
  std::vector<double> hi, lo;
  while (std::fgets(line, sizeof line, f)) {
    int law, y0, y1, y2;
    char h[64], l[64], a[64], b[64];
    REQUIRE(std::sscanf(line, "%d,%d,%d,%d,%63[^,],%63[^,],%63[^,],%63s", &law, &y0, &y1, &y2, h, l, a, b) == 8);
    rows.push_back({double(law), double(y0), double(y1), double(y2), std::strtod(a, nullptr), std::strtod(b, nullptr)});
    hi.push_back(std::strtod(h, nullptr));
    lo.push_back(std::strtod(l, nullptr));
  }
  std::fclose(f);
  REQUIRE(rows.size() == 207);
  const auto v = run(rows, reference_kernel);
  double worst[5] = {0, 0, 0, 0, 0};
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const int law = int(rows[r][0]);
    const double scale = 0x1p-52 * std::fmax(std::fabs(hi[r]), 1.0);
    const double err = std::isfinite(v[r]) ? std::fabs((v[r] - hi[r]) - lo[r]) / scale : INFINITY;
    worst[law] = std::fmax(worst[law], err);
    INFO(name[law] << " y " << rows[r][1] << " " << rows[r][2] << " " << rows[r][3] << " a " << rows[r][4] << " b "
                   << rows[r][5] << " value " << v[r] << " reference " << hi[r] << " error " << err);
    CHECK(err <= bound[law]);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS"))
    for (int k = 0; k < 5; ++k) std::printf("count ends %-12s worst %.3g eps\n", name[k], worst[k]);
}
