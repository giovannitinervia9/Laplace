// Shared aliases, host linear algebra, data readers, and model helpers for the
// engine vector-response fit and marginal criterion tests.
#pragma once

#include <doctest/doctest.h>

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/dirichlet.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include "engine_models.hpp"
#include "vector_instances.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace vector_fit_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace lb = laplace::bijector;
namespace lpen = laplace::penalty;

using log_chol = lp::unstructured_pdmat<lb::log_cholesky_bijector>;
using mvg1_t = ld::mvgaussian1_distrib<log_chol>;
using mvg2_t = ld::mvgaussian2_distrib<log_chol>;
using mvt1_t = ld::mvstudent_t1_distrib<log_chol>;
using mvt2_t = ld::mvstudent_t2_distrib<log_chol>;
using mult_t = ld::multinomial_distrib;
using dir_t = ld::dirichlet_distrib;

inline lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

inline lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

inline le::pointwise_node make_link_node(int input, lb::scalar_bijector_map map) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = lb::scalar_bijector{map};
  return nd;
}

// Lower-triangular Cholesky factor L of a symmetric positive definite d x d matrix A (row-major).
inline std::vector<double> cholesky(const std::vector<double>& A, int d) {
  std::vector<double> L(static_cast<std::size_t>(d) * d, 0.0);
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[static_cast<std::size_t>(i) * d + j];
      for (int k = 0; k < j; ++k) s -= L[static_cast<std::size_t>(i) * d + k] * L[static_cast<std::size_t>(j) * d + k];
      if (i == j) {
        if (!(s > 0.0)) throw std::invalid_argument("cholesky: matrix is not positive definite");
        L[static_cast<std::size_t>(i) * d + i] = std::sqrt(s);
      } else {
        L[static_cast<std::size_t>(i) * d + j] = s / L[static_cast<std::size_t>(j) * d + j];
      }
    }
  }
  return L;
}

// Inverse of a symmetric positive definite d x d matrix A (row-major) via its Cholesky factor.
inline std::vector<double> spd_inverse(const std::vector<double>& A, int d) {
  const std::vector<double> L = cholesky(A, d);
  std::vector<double> inv(static_cast<std::size_t>(d) * d, 0.0);
  std::vector<double> y(static_cast<std::size_t>(d), 0.0);
  std::vector<double> x(static_cast<std::size_t>(d), 0.0);
  for (int col = 0; col < d; ++col) {
    for (int i = 0; i < d; ++i) {
      double s = (i == col) ? 1.0 : 0.0;
      for (int k = 0; k < i; ++k) s -= L[static_cast<std::size_t>(i) * d + k] * y[static_cast<std::size_t>(k)];
      y[static_cast<std::size_t>(i)] = s / L[static_cast<std::size_t>(i) * d + i];
    }
    for (int i = d - 1; i >= 0; --i) {
      double s = y[static_cast<std::size_t>(i)];
      for (int k = i + 1; k < d; ++k) s -= L[static_cast<std::size_t>(k) * d + i] * x[static_cast<std::size_t>(k)];
      x[static_cast<std::size_t>(i)] = s / L[static_cast<std::size_t>(i) * d + i];
    }
    for (int i = 0; i < d; ++i) inv[static_cast<std::size_t>(i) * d + col] = x[static_cast<std::size_t>(i)];
  }
  return inv;
}

// Log determinant of A = L L' from its lower-triangular Cholesky factor L (row-major d x d).
inline double log_det_from_chol(const std::vector<double>& L, int d) {
  double s = 0.0;
  for (int i = 0; i < d; ++i) s += std::log(L[static_cast<std::size_t>(i) * d + i]);
  return 2.0 * s;
}

// Packed log-Cholesky coordinates of A = L L' by rows of the lower triangle:
// L_00, L_10, L_11, L_20, ..., with diagonal entries stored as log(L_jj).
inline std::vector<double> log_chol_coordinates(const std::vector<double>& A, int d) {
  const std::vector<double> L = cholesky(A, d);
  std::vector<double> u;
  u.reserve(static_cast<std::size_t>(d) * (d + 1) / 2);
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < i; ++j) u.push_back(L[static_cast<std::size_t>(i) * d + j]);
    u.push_back(std::log(L[static_cast<std::size_t>(i) * d + i]));
  }
  return u;
}

// Reads the 150 x 4 row-major Iris data from LAPLACE_REFERENCE_DIR "/iris.csv".
inline std::vector<double> read_iris() {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/iris.csv";
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (f == nullptr) throw std::runtime_error("cannot read " + path);
  std::vector<double> out;
  out.reserve(150 * 4);
  char line[1024];
  while (std::fgets(line, sizeof line, f) != nullptr) {
    char* p = line;
    char* end = nullptr;
    double row[4];
    bool ok = true;
    for (int j = 0; j < 4; ++j) {
      row[j] = std::strtod(p, &end);
      if (end == p) {
        ok = false;
        break;
      }
      p = end;
      if (*p == ',') ++p;
    }
    if (!ok) continue;
    for (int j = 0; j < 4; ++j) out.push_back(row[j]);
  }
  std::fclose(f);
  if (out.size() != 150u * 4u)
    throw std::runtime_error("read_iris: expected 600 values in " + path + ", got " + std::to_string(out.size()));
  return out;
}

// Fits m from its data-driven start with sparse Newton and returns the optimum and its objective value.
template <class List>
std::vector<double> fit_from_data(const le::row_model& m, double& objective) {
  le::row_model_objective<List, lo::sparse_curvature_matrix> o(m, {});
  const auto r = le::fit_inner(o, tight()).optimizer;
  REQUIRE(lo::optimizer_succeeded(r.status));
  objective = r.value;
  const int N = m.n_coordinates();
  std::vector<double> x(static_cast<std::size_t>(N));
  for (int j = 0; j < N; ++j) x[static_cast<std::size_t>(j)] = r.point(j);
  return x;
}

// Predictor r reads an intercept at coordinate `first` and, for g = 1..G-1, the indicator of group g at `first + g`.
inline void add_factor_design(le::row_model_spec& s, int r, const std::vector<int>& group, int G, int first) {
  const std::size_t n = group.size();
  s.design.push_back(le::design_column(r, std::vector<double>(n, 1.0), first));
  for (int g = 1; g < G; ++g) {
    std::vector<double> ind(n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
      if (group[i] == g) ind[i] = 1.0;
    s.design.push_back(le::design_column(r, ind, first + g));
  }
}

}  // namespace vector_fit_test
