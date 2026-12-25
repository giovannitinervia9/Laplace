// Shared by test_moments_*.cpp: the rows of one law in distrib_moments.csv
// (tools/reference/distrib_moments.py: mean and variance from the density or the mass, 240 bits), the member
// mean_and_variance() evaluated at them inside a Kokkos kernel, and the worst errors against them.
#pragma once

#include <doctest/doctest.h>

#include <laplace/distrib/core.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace moments_test {

namespace ld = laplace::distrib;

struct reference_row {
  double p[8];  // the parameters, then the data fields of the unit
  double mean_hi, mean_lo, variance_hi, variance_lo;
};

inline std::vector<reference_row> read_rows(const std::string& law) {
  std::ifstream in(LAPLACE_REFERENCE_DIR "/distrib_moments.csv");
  REQUIRE(in.good());
  std::vector<reference_row> rows;
  std::string line;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string f;
    std::getline(ss, f, ',');
    if (f != law) continue;
    double v[12];
    for (double& x : v) {
      REQUIRE(std::getline(ss, f, ','));
      x = f.empty() ? 0.0 : std::strtod(f.c_str(), nullptr);
    }
    reference_row r;
    for (int j = 0; j < 8; ++j) r.p[j] = v[j];
    r.mean_hi = v[8], r.mean_lo = v[9], r.variance_hi = v[10], r.variance_lo = v[11];
    rows.push_back(r);
  }
  return rows;
}

using parameter_view = Kokkos::View<double* [8], Kokkos::LayoutRight>;
using moment_view = Kokkos::View<double* [2], Kokkos::LayoutRight>;

// the member at every row; `law` supplies what is neither a parameter nor a data field (the points of the atoms)
template <class D>
void evaluate(const D& law, const parameter_view& p, const moment_view& out) {
  Kokkos::parallel_for(
      "moments", Kokkos::RangePolicy<>(0, static_cast<int>(p.extent(0))), KOKKOS_LAMBDA(const int i) {
        const ld::distrib_mean_variance m = ld::distrib_at_unit(law, &p(i, 0), &p(i, D::n_params)).mean_and_variance();
        out(i, 0) = m.mean;
        out(i, 1) = m.variance;
      });
}

// Worst errors in units of eps = 2^-52: of the mean relative to max(|mean|, standard deviation) (to |mean| when the
// variance is infinite), of the variance relative to itself. An infinite variance must be +infinity exactly.
template <class D>
void check_law(const std::string& name, double mean_bound, double variance_bound, const D& law = D{}) {
  static_assert(ld::declares_mean_and_variance<D>);
  const auto rows = read_rows(name);
  REQUIRE(!rows.empty());
  const int n = static_cast<int>(rows.size());
  parameter_view p("p", n);
  moment_view out("out", n);
  auto hp = Kokkos::create_mirror_view(p);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < 8; ++j) hp(i, j) = rows[i].p[j];
  Kokkos::deep_copy(p, hp);
  evaluate(law, p, out);
  const auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  constexpr double eps = std::numeric_limits<double>::epsilon();
  double worst_mean = 0.0, worst_variance = 0.0;
  for (int i = 0; i < n; ++i) {
    const reference_row& r = rows[i];
    INFO(name << ", row " << i << ": p = " << r.p[0] << ", " << r.p[1] << ", " << r.p[2] << ", " << r.p[3]);
    const bool infinite = std::isinf(r.variance_hi);
    const double sd = infinite ? 0.0 : std::sqrt(r.variance_hi);
    const double em = std::fabs((ho(i, 0) - r.mean_hi) - r.mean_lo) / (eps * std::fmax(std::fabs(r.mean_hi), sd));
    CHECK(em <= mean_bound);
    worst_mean = std::fmax(worst_mean, em);
    if (infinite) {
      CHECK(ho(i, 1) == r.variance_hi);
      continue;
    }
    const double ev = std::fabs((ho(i, 1) - r.variance_hi) - r.variance_lo) / (eps * r.variance_hi);
    CHECK(ev <= variance_bound);
    worst_variance = std::fmax(worst_variance, ev);
  }
  std::printf("moments %-16s %3d rows, worst error in eps: mean %.3g, variance %.3g\n", name.c_str(), n, worst_mean,
              worst_variance);
}

}  // namespace moments_test
