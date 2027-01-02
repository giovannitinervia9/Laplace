// Scale invariance and near-singularity detection of sparse_ldlt::min_pivot_ratio() on both
// the simplicial and supernodal routes, plus exact unit ratio on 1 x 1 and diagonal matrices.

#include <doctest/doctest.h>

#include <laplace/sparse/sparse_ldlt.hpp>

#include <cmath>
#include <string>
#include <vector>

namespace {

namespace ls = laplace::sparse;

struct dense_csc {
  int n = 0;
  std::vector<int> cp, ri;
  std::vector<double> vx;
};

// Lower CSC (diagonal first in each column) of A = X'X + d I, X(i, j) = sin(1 + 3 i + 1.7 j^2 + i j).
dense_csc gram_csc(int rows, int cols, double d, const std::vector<double>& scale = {}) {
  std::vector<double> X(static_cast<std::size_t>(rows) * cols);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j)
      X[static_cast<std::size_t>(i) * cols + j] = std::sin(1.0 + 3.0 * i + 1.7 * j * j + i * j);

  dense_csc out;
  out.n = cols;
  out.cp.assign(cols + 1, 0);
  for (int c = 0; c < cols; ++c) {
    for (int r = c; r < cols; ++r) {
      double s = (r == c ? d : 0.0);
      for (int i = 0; i < rows; ++i)
        s += X[static_cast<std::size_t>(i) * cols + r] * X[static_cast<std::size_t>(i) * cols + c];
      if (!scale.empty()) s *= scale[r] * scale[c];
      out.ri.push_back(r);
      out.vx.push_back(s);
    }
    out.cp[c + 1] = static_cast<int>(out.ri.size());
  }
  return out;
}

double gram_trace(int rows, int cols) {
  double tr = 0.0;
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j) {
      const double x = std::sin(1.0 + 3.0 * i + 1.7 * j * j + i * j);
      tr += x * x;
    }
  return tr;
}

std::vector<double> diagonal_scaling(int n) {
  std::vector<double> D(n);
  for (int j = 0; j < n; ++j) D[j] = std::pow(10.0, double((j % 3) * 3 - 3));
  return D;
}

std::string route_name(ls::sparse_ldlt_route r) {
  return r == ls::sparse_ldlt_route::simplicial ? "simplicial" : "supernodal";
}

}  // namespace

TEST_CASE("sparse_ldlt min_pivot_ratio: full-rank Gram matrix and diagonal scaling") {
  constexpr int rows = 12, cols = 8;
  const dense_csc a = gram_csc(rows, cols, 0.0);
  const dense_csc dad = gram_csc(rows, cols, 0.0, diagonal_scaling(cols));

  for (const auto route : {ls::sparse_ldlt_route::simplicial, ls::sparse_ldlt_route::supernodal}) {
    ls::sparse_ldlt f;
    f.set_route(route);
    REQUIRE(f.factorize(a.n, a.cp.data(), a.ri.data(), a.vx.data()) == ls::sparse_ldlt_outcome::positive_definite);
    const double r1 = f.min_pivot_ratio();
    CHECK(r1 > 0.0);
    CHECK(r1 <= 1.0);

    REQUIRE(f.factorize(dad.n, dad.cp.data(), dad.ri.data(), dad.vx.data()) == ls::sparse_ldlt_outcome::positive_definite);
    const double r2 = f.min_pivot_ratio();
    const double rel = std::fabs(r2 - r1) / std::fmax(r1, r2);
    MESSAGE(route_name(route), ": ratio ", r1, ", scaled ratio ", r2, ", relative diff ", rel);
    CHECK(rel <= 1e-10);
  }
}

TEST_CASE("sparse_ldlt min_pivot_ratio: rank-deficient Gram matrix with tiny shift") {
  constexpr int rows = 5, cols = 8;
  const double d = 1e-12 * gram_trace(rows, cols);
  const dense_csc a = gram_csc(rows, cols, d);
  const dense_csc dad = gram_csc(rows, cols, d, diagonal_scaling(cols));

  for (const auto route : {ls::sparse_ldlt_route::simplicial, ls::sparse_ldlt_route::supernodal}) {
    ls::sparse_ldlt f;
    f.set_route(route);
    const auto out1 = f.factorize(a.n, a.cp.data(), a.ri.data(), a.vx.data());
    if (out1 == ls::sparse_ldlt_outcome::positive_definite) {
      const double r1 = f.min_pivot_ratio();
      MESSAGE(route_name(route), ": unscaled positive_definite, ratio ", r1);
      CHECK(r1 < 1e-10);
    } else {
      MESSAGE(route_name(route), ": unscaled outcome ", static_cast<int>(out1));
    }

    const auto out2 = f.factorize(dad.n, dad.cp.data(), dad.ri.data(), dad.vx.data());
    if (out2 == ls::sparse_ldlt_outcome::positive_definite) {
      const double r2 = f.min_pivot_ratio();
      MESSAGE(route_name(route), ": scaled positive_definite, ratio ", r2);
      CHECK(r2 < 1e-10);
    } else {
      MESSAGE(route_name(route), ": scaled outcome ", static_cast<int>(out2));
    }
  }
}

TEST_CASE("sparse_ldlt min_pivot_ratio: 1 x 1 matrix") {
  const int cp[2] = {0, 1};
  const int ri[1] = {0};
  const double vx[1] = {2.5};

  for (const auto route : {ls::sparse_ldlt_route::simplicial, ls::sparse_ldlt_route::supernodal}) {
    ls::sparse_ldlt f;
    f.set_route(route);
    REQUIRE(f.factorize(1, cp, ri, vx) == ls::sparse_ldlt_outcome::positive_definite);
    const double r = f.min_pivot_ratio();
    MESSAGE(route_name(route), ": 1 x 1 ratio ", r);
    CHECK(std::fabs(r - 1.0) <= 1e-15);
  }
}

TEST_CASE("sparse_ldlt min_pivot_ratio: diagonal matrix") {
  constexpr int n = 8;
  std::vector<int> cp(n + 1), ri(n);
  const std::vector<double> vx = {0.5, 2.0, 10.0, 0.1, 3.0, 7.0, 1e-3, 1e3};
  for (int j = 0; j < n; ++j) cp[j] = j, ri[j] = j;
  cp[n] = n;

  for (const auto route : {ls::sparse_ldlt_route::simplicial, ls::sparse_ldlt_route::supernodal}) {
    ls::sparse_ldlt f;
    f.set_route(route);
    REQUIRE(f.factorize(n, cp.data(), ri.data(), vx.data()) == ls::sparse_ldlt_outcome::positive_definite);
    const double r = f.min_pivot_ratio();
    MESSAGE(route_name(route), ": diagonal ratio ", r);
    CHECK(r == 1.0);
  }
}
