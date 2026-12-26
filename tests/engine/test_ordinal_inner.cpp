// Inner fits of ordinal_distrib: against R reference estimates across
// comparisons and links, one maximum from varied starts, refusal of starts
// outside the domain, non-convergence at a boundary maximum, and equivalence of
// adjacent logit with multinomial_distrib.
#include "ordinal_fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ordinal_fit_test;

constexpr double bound_estimate = 1e-14;
constexpr double bound_value = 1e-14;

struct oracle_row {
  int comparison = 0;
  int link = 0;
  int separate = 0;
  double loglik = 0.0;
  double a[3] = {};
  double b[3] = {};
};

std::vector<oracle_row> read_oracle() {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/engine_ordinal_oracle.csv";
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (f == nullptr) throw std::runtime_error("cannot read " + path);
  char line[1024];
  if (std::fgets(line, sizeof line, f) == nullptr) {
    std::fclose(f);
    throw std::runtime_error("empty file " + path);
  }
  std::vector<oracle_row> rows;
  while (std::fgets(line, sizeof line, f) != nullptr) {
    char* p = line;
    char* end = nullptr;
    double vals[10];
    bool ok = true;
    for (int j = 0; j < 10; ++j) {
      vals[j] = std::strtod(p, &end);
      if (end == p) {
        ok = false;
        break;
      }
      p = end;
      if (*p == ',') ++p;
    }
    if (!ok) continue;
    oracle_row r;
    r.comparison = static_cast<int>(vals[0]);
    r.link = static_cast<int>(vals[1]);
    r.separate = static_cast<int>(vals[2]);
    r.loglik = vals[3];
    for (int k = 0; k < 3; ++k) {
      r.a[k] = vals[4 + k];
      r.b[k] = vals[7 + k];
    }
    rows.push_back(r);
  }
  std::fclose(f);
  return rows;
}

ld::ordinal_comparison to_comparison(int c) {
  switch (c) {
    case 0: return ld::ordinal_comparison::cumulative;
    case 1: return ld::ordinal_comparison::adjacent;
    case 2: return ld::ordinal_comparison::sequential;
    default: throw std::invalid_argument("unknown ordinal comparison");
  }
}

lb::scalar_bijector_map to_link(int l) {
  switch (l) {
    case 0: return lb::scalar_bijector_map::logit;
    case 1: return lb::scalar_bijector_map::probit;
    case 2: return lb::scalar_bijector_map::cauchit;
    case 3: return lb::scalar_bijector_map::cloglog;
    case 4: return lb::scalar_bijector_map::loglog;
    default: throw std::invalid_argument("unknown ordinal link");
  }
}

le::row_model_spec oracle_spec(ld::ordinal_comparison comp, lb::scalar_bijector_map lk, bool separate) {
  const std::vector<double> x = {-1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4};
  const std::vector<double> one(8, 1.0);
  const std::vector<double> y = {
      12.0, 9.0, 5.0, 2.0,  10.0, 10.0, 6.0, 3.0,  9.0, 9.0, 8.0, 5.0,  7.0, 10.0, 9.0, 6.0,
      5.0,  8.0, 11.0, 9.0, 4.0,  8.0,  10.0, 12.0, 3.0, 5.0, 11.0, 14.0, 1.0, 4.0,  9.0, 17.0,
  };
  le::row_model_spec s;
  s.n_predictors = 3;
  s.distrib = 0;
  s.response_dimension = 4;
  s.y = y;
  s.n_global = separate ? 6 : 4;
  for (int k = 0; k < 3; ++k) {
    s.design.push_back(le::design_column(k, one, k));
    s.design.push_back(le::design_column(k, x, separate ? 3 + k : 3));
  }
  s.param_value = {0, 1, 2};
  s.distrib_instance = le::make_row_distrib_instance(ord_t(4, comp, lk, false, 0.0));
  return s;
}

double oracle_combinatorial_constant(const std::vector<double>& y) {
  double c = 0.0;
  for (std::size_t i = 0; i < 8; ++i) {
    double n_i = 0.0;
    double sum_lg = 0.0;
    for (std::size_t j = 0; j < 4; ++j) {
      const double yij = y[4 * i + j];
      n_i += yij;
      sum_lg += std::lgamma(yij + 1.0);
    }
    c += std::lgamma(n_i + 1.0) - sum_lg;
  }
  return c;
}

using ord_mult_distribs = le::distrib_list<ord_t, mult_t>;

}  // namespace

TEST_CASE("engine ordinal: fits against R") {
  const std::vector<oracle_row> rows = read_oracle();
  REQUIRE(rows.size() == 22u);

  const auto base = oracle_spec(ld::ordinal_comparison::cumulative, lb::scalar_bijector_map::logit, true);
  const double comb = oracle_combinatorial_constant(base.y);

  double max_est_err = 0.0;
  double max_val_err = 0.0;
  for (const auto& row : rows) {
    const bool sep = row.separate != 0;
    const le::row_model_spec s = oracle_spec(to_comparison(row.comparison), to_link(row.link), sep);
    const le::row_model m = le::build_row_model(s, 3, 8);
    double obj = 0.0;
    const std::vector<double> est = fit_from_data<ord_distribs>(m, obj);

    double row_est_err = 0.0;
    for (int k = 0; k < 3; ++k) {
      row_est_err = std::max(row_est_err, std::abs(est[static_cast<std::size_t>(k)] - row.a[k]) /
                                              (1.0 + std::abs(row.a[k])));
    }
    if (sep) {
      for (int k = 0; k < 3; ++k) {
        row_est_err = std::max(row_est_err, std::abs(est[static_cast<std::size_t>(3 + k)] - row.b[k]) /
                                                (1.0 + std::abs(row.b[k])));
      }
    } else {
      row_est_err = std::max(row_est_err, std::abs(est[3] - row.b[0]) / (1.0 + std::abs(row.b[0])));
    }
    const double ll_fit = -obj - comb;
    const double row_val_err = std::abs(ll_fit - row.loglik) / (1.0 + std::abs(row.loglik));

    max_est_err = std::max(max_est_err, row_est_err);
    max_val_err = std::max(max_val_err, row_val_err);
    CHECK(row_est_err <= bound_estimate);
    CHECK(row_val_err <= bound_value);
  }
  MESSAGE("ordinal oracle (22 fits): max estimate rel err ", max_est_err, ", max loglik rel err ", max_val_err);
}

TEST_CASE("engine ordinal: every start inside the domain ends at the same maximum") {
  const le::row_model_spec s =
      oracle_spec(ld::ordinal_comparison::cumulative, lb::scalar_bijector_map::logit, true);
  const le::row_model m = le::build_row_model(s, 3, 8);
  le::row_model_objective<ord_distribs, lo::sparse_curvature_matrix> o(m, {});

  const std::vector<std::vector<double>> starts = {
      {-0.05, 0.0, 0.05, 0.0, 0.0, 0.0},
      {-3.0, 0.0, 3.0, 1.4, 0.0, -1.4},
      {-6.0, -5.9, 6.0, 0.0, 0.0, 0.0},
      {-1.0, 1.0, 8.0, -0.6, 0.6, 3.0},
      {4.0, 5.0, 6.0, 0.0, 0.0, 0.0},
  };

  std::vector<double> ref_point;
  for (std::size_t idx = 0; idx < starts.size(); ++idx) {
    const auto r = le::fit_inner(o, vec(starts[idx]), tight()).optimizer;
    REQUIRE(lo::optimizer_succeeded(r.status));
    CHECK(std::isfinite(r.value));
    for (int j = 0; j < 6; ++j) CHECK(std::isfinite(r.point(j)));
    if (idx == 0) {
      ref_point.resize(6);
      for (int j = 0; j < 6; ++j) ref_point[static_cast<std::size_t>(j)] = r.point(j);
    } else {
      for (int j = 0; j < 6; ++j) CHECK(std::abs(r.point(j) - ref_point[static_cast<std::size_t>(j)]) <= 1e-7);
    }
  }
}

TEST_CASE("engine ordinal: a start outside the domain is refused") {
  const le::row_model_spec s =
      oracle_spec(ld::ordinal_comparison::cumulative, lb::scalar_bijector_map::logit, true);
  const le::row_model m = le::build_row_model(s, 3, 8);
  le::row_model_objective<ord_distribs, lo::sparse_curvature_matrix> o(m, {});

  const std::vector<double> start(6, 0.0);
  const auto r = le::fit_inner(o, vec(start), tight()).optimizer;
  CHECK_FALSE(lo::optimizer_succeeded(r.status));
  CHECK(r.status == lo::optimizer_status::start_not_admissible);
}

TEST_CASE("engine ordinal: a maximum on the border of the domain is not reported as converged") {
  const std::vector<double> x = {-1.0, 0.0, 1.0};
  const std::vector<double> one(3, 1.0);
  const std::vector<double> y = {2.0, 16.0, 2.0, 6.0, 2.0, 6.0, 5.0, 0.0, 5.0};

  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = 0;
  s.response_dimension = 3;
  s.y = y;
  s.n_global = 4;
  s.design = {
      le::design_column(0, one, 0),
      le::design_column(1, one, 1),
      le::design_column(0, x, 2),
      le::design_column(1, x, 3),
  };
  s.param_value = {0, 1};
  s.distrib_instance = le::make_row_distrib_instance(
      ord_t(3, ld::ordinal_comparison::cumulative, lb::scalar_bijector_map::logit, false, 0.0));

  const le::row_model m = le::build_row_model(s, 2, 8);
  le::row_model_objective<ord_distribs, lo::sparse_curvature_matrix> o(m, {});
  const auto r = le::fit_inner(o, vec({-1.0, 1.0, 0.0, 0.0}), tight()).optimizer;

  CHECK_FALSE(lo::optimizer_succeeded(r.status));
  CHECK(std::isfinite(r.value));
  for (int j = 0; j < 4; ++j) CHECK(std::isfinite(r.point(j)));

  const double eta1 = r.point(0) + r.point(2);
  const double eta2 = r.point(1) + r.point(3);
  const double gap = eta2 - eta1;
  MESSAGE("border maximum: status ", static_cast<int>(r.status), ", gap at x=1 ", gap);
  CHECK(std::abs(gap) < 1e-3);
}

TEST_CASE("engine ordinal: adjacent logit against the multinomial") {
  constexpr int K = 3;
  constexpr int n = 60;
  constexpr int trials = 15;
  engine_test::rng rng(2026122601ULL);
  const ord_t law(K, ld::ordinal_comparison::adjacent, lb::scalar_bijector_map::logit, false, 0.0);

  std::vector<double> one(n, 1.0), x(n), y(static_cast<std::size_t>(n) * K, 0.0);
  for (int i = 0; i < n; ++i) {
    x[static_cast<std::size_t>(i)] = 2.0 * rng.unif() - 1.0;
    const double eta0 = -0.4 + 0.5 * x[static_cast<std::size_t>(i)];
    const double eta1 = 0.3 - 0.6 * x[static_cast<std::size_t>(i)];
    const std::vector<double> c = draw_counts({eta0, eta1}, K, law, trials, rng);
    for (int j = 0; j < K; ++j) y[static_cast<std::size_t>(i) * K + j] = c[static_cast<std::size_t>(j)];
  }

  le::row_model_spec so;
  so.n_predictors = 2;
  so.distrib = 0;
  so.response_dimension = K;
  so.y = y;
  so.n_global = 4;
  so.design = {
      le::design_column(0, one, 0),
      le::design_column(0, x, 1),
      le::design_column(1, one, 2),
      le::design_column(1, x, 3),
  };
  so.param_value = {0, 1};
  so.distrib_instance = le::make_row_distrib_instance(law);
  const le::row_model mo = le::build_row_model(so, 2, 8);

  le::row_model_spec sm;
  sm.n_predictors = 2;
  sm.distrib = 1;
  sm.response_dimension = K;
  sm.y = y;
  sm.n_global = 4;
  sm.design = {
      le::design_column(0, one, 0),
      le::design_column(0, x, 1),
      le::design_column(0, one, 2),
      le::design_column(0, x, 3),
      le::design_column(1, one, 2),
      le::design_column(1, x, 3),
  };
  sm.param_value = {0, 1};
  sm.distrib_instance = le::make_row_distrib_instance(mult_t(K, 0.0));
  const le::row_model mm = le::build_row_model(sm, 2, 8);

  double obj_o = 0.0, obj_m = 0.0;
  const std::vector<double> est_o = fit_from_data<ord_mult_distribs>(mo, obj_o);
  const std::vector<double> est_m = fit_from_data<ord_mult_distribs>(mm, obj_m);

  double est_err = 0.0;
  for (std::size_t j = 0; j < 4; ++j) {
    est_err = std::max(est_err, std::abs(est_o[j] - est_m[j]) / (1.0 + std::abs(est_m[j])));
  }
  const double val_err = std::abs(obj_o - obj_m) / (1.0 + std::abs(obj_m));
  MESSAGE("adjacent logit vs multinomial: max estimate rel diff ", est_err, ", objective rel diff ", val_err);
  CHECK(est_err <= 1e-14);
  CHECK(val_err <= 1e-14);
}
