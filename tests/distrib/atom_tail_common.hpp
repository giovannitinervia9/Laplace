// Common helpers for testing the mass a discrete parent keeps off adjusted points against mpmath
// references in tests/data/reference/distrib_atom_tail.csv. Errors are measured in units of 2^-52
// of the largest derivative of the same order at the point, each multiplied by the powers of the
// parameters that match its indices.
//
// The bounds are not relative errors of each number. A derivative that is small beside the others
// of its order comes out of a sum of larger terms that cancel, and it can have a much larger
// relative error, or no correct digit: at mean 1e-6 and alpha 1e4 the Poisson-inverse Gaussian's
// third derivative, twice in the mean and once in alpha, has relative error 3.5e-10, and the
// fourth, three times in the mean, 1.2e-3.
#pragma once

#include <doctest/doctest.h>

#include <laplace/distrib/atom_mixture.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace atom_tail_test {

namespace ld = laplace::distrib;

struct reference_row {
  double a, b, size;
  int order, component;
  double hi, lo;
};

inline std::vector<reference_row> read_rows(const std::string& law, const std::string& which) {
  std::ifstream in(LAPLACE_REFERENCE_DIR "/distrib_atom_tail.csv");
  REQUIRE(in.good());
  std::vector<reference_row> rows;
  std::string line;
  REQUIRE(std::getline(in, line));  // skip the header
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string f;
    REQUIRE(std::getline(ss, f, ','));
    if (f != law) continue;
    REQUIRE(std::getline(ss, f, ','));
    if (f != which) continue;
    reference_row r;
    REQUIRE(std::getline(ss, f, ','));
    r.a = std::strtod(f.c_str(), nullptr);
    REQUIRE(std::getline(ss, f, ','));
    r.b = std::strtod(f.c_str(), nullptr);
    REQUIRE(std::getline(ss, f, ','));
    r.size = std::strtod(f.c_str(), nullptr);
    REQUIRE(std::getline(ss, f, ','));
    r.order = std::atoi(f.c_str());
    REQUIRE(std::getline(ss, f, ','));
    r.component = std::atoi(f.c_str());
    REQUIRE(std::getline(ss, f, ','));
    r.hi = std::strtod(f.c_str(), nullptr);
    REQUIRE(std::getline(ss, f, ','));
    r.lo = std::strtod(f.c_str(), nullptr);
    rows.push_back(r);
  }
  return rows;
}

template <int K, class D>
LAPLACE_HD double value_of(const D& d, int component) {
  if constexpr (K == 0) {
    return d.log_renorm();
  } else {
    const auto f = d.template y_free_terms<K>();
    return f.rt.v[f.rt.offset(K) + component];
  }
}

template <class D>
void evaluate(const Kokkos::View<D*>& laws, const Kokkos::View<int* [2], Kokkos::LayoutRight>& in,
              const Kokkos::View<double*>& out) {
  Kokkos::parallel_for(
      "atom_tail", Kokkos::RangePolicy<>(0, static_cast<int>(in.extent(0))), KOKKOS_LAMBDA(const int i) {
        const D d = laws(i);
        const int order = in(i, 0);
        const int component = in(i, 1);
        double v = 0.0;
        switch (order) {
          case 0: v = value_of<0>(d, component); break;
          case 1: v = value_of<1>(d, component); break;
          case 2: v = value_of<2>(d, component); break;
          case 3: v = value_of<3>(d, component); break;
          case 4: v = value_of<4>(d, component); break;
          case 5: v = value_of<5>(d, component); break;
          case 6: v = value_of<6>(d, component); break;
          default: break;
        }
        out(i) = v;
      });
}

inline double ipow(double x, int p) {
  double r = 1.0;
  for (int i = 0; i < p; ++i) r *= x;
  return r;
}

template <class Make>
void check(const std::string& law, const std::string& which, const Make& make, const double (&mean_bound)[7],
           const double (&other_bound)[7]) {
  REQUIRE((which == "one" || which == "two"));
  const auto rows = read_rows(law, which);
  REQUIRE(!rows.empty());
  const int n = static_cast<int>(rows.size());

  using D = decltype(make(rows[0].a, rows[0].b, rows[0].size));
  Kokkos::View<D*> laws("laws", n);
  auto hlaws = Kokkos::create_mirror_view(laws);
  Kokkos::View<int* [2], Kokkos::LayoutRight> in("in", n);
  auto hin = Kokkos::create_mirror_view(in);
  for (int i = 0; i < n; ++i) {
    hlaws(i) = make(rows[i].a, rows[i].b, rows[i].size);
    hin(i, 0) = rows[i].order;
    hin(i, 1) = rows[i].component;
  }
  Kokkos::deep_copy(laws, hlaws);
  Kokkos::deep_copy(in, hin);
  Kokkos::View<double*> out("out", n);

  struct point_key {
    double a, b, size;
  };
  std::vector<point_key> points;
  std::vector<std::size_t> row_point(n);
  for (int i = 0; i < n; ++i) {
    const reference_row& r = rows[i];
    std::size_t pi = 0;
    while (pi < points.size() && !(points[pi].a == r.a && points[pi].b == r.b && points[pi].size == r.size)) ++pi;
    if (pi == points.size()) points.push_back({r.a, r.b, r.size});
    row_point[i] = pi;
  }

  struct order_array {
    double v[7] = {};
  };
  std::vector<order_array> scale_s(points.size());
  for (int i = 0; i < n; ++i) {
    const reference_row& r = rows[i];
    const double term = std::fabs(r.hi) * ipow(r.a, r.order - r.component) * ipow(r.b, r.component);
    double& s = scale_s[row_point[i]].v[r.order];
    if (term > s) s = term;
  }

  auto update_worst = [](double& w, double val) {
    if (std::isnan(w)) return;
    if (std::isnan(val) || std::isinf(val) || val > w) w = val;
  };

  constexpr double eps = std::numeric_limits<double>::epsilon();
  evaluate(laws, in, out);
  const auto ho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  std::vector<order_array> worst(points.size());

  for (int i = 0; i < n; ++i) {
    const reference_row& r = rows[i];
    const std::size_t pi = row_point[i];
    const double val = ho(i);
    const double err = std::fabs((val - r.hi) - r.lo);
    const double step = ipow(r.a, r.order - r.component) * ipow(r.b, r.component);
    const double s = scale_s[pi].v[r.order];
    const double scaled = (err == 0.0 && s == 0.0) ? 0.0 : (err * step) / (eps * s);
    const double bound = (r.component == 0) ? mean_bound[r.order] : other_bound[r.order];
    INFO(law << ", " << which << ", a = " << r.a << ", b = " << r.b << ", size = " << r.size
             << ", order = " << r.order << ", component = " << r.component);
    CHECK(scaled <= bound);
    update_worst(worst[pi].v[r.order], scaled);
  }

  for (std::size_t pi = 0; pi < points.size(); ++pi) {
    const point_key& pt = points[pi];
    const auto& w = worst[pi].v;
    std::printf("atom tail %s %s a %g b %g n %g: %.3g %.3g %.3g %.3g %.3g %.3g %.3g\n", law.c_str(),
                which.c_str(), pt.a, pt.b, pt.size, w[0], w[1], w[2], w[3], w[4], w[5], w[6]);
    std::fflush(stdout);
  }
}

}  // namespace atom_tail_test
