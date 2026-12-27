// Reference accuracy, grouping placement, refusals, and candidate-place rules for break_point_scan.hpp.
#include "engine_models.hpp"

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/break_point_scan.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace ld = laplace::distrib;
namespace le = laplace::engine;

using scan_distribs = le::distrib_list<ld::gaussian1_distrib, ld::poisson_distrib>;
constexpr int kGauss = 0;
constexpr int kPoisson = 1;

constexpr double bound_reference = 1e-11;

struct ref_data {
  std::vector<double> z, x, w, y_gauss, y_count;
  std::vector<int> g, h;
};

ref_data load_data() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_break_point_scan_data.csv");
  REQUIRE(in.good());
  ref_data d;
  std::string line, field;
  std::getline(in, line);
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream s(line);
    const auto next = [&]() { return std::getline(s, field, ',') ? field : std::string("nan"); };
    const auto num = [&]() { return std::strtod(next().c_str(), nullptr); };
    d.z.push_back(num());
    d.x.push_back(num());
    d.g.push_back(std::stoi(next()));
    d.h.push_back(std::stoi(next()));
    d.w.push_back(num());
    d.y_gauss.push_back(num());
    d.y_count.push_back(num());
  }
  return d;
}

struct ref_case {
  std::vector<double> score;
  std::map<std::pair<int, int>, double> cov;
  std::vector<double> place_fall;
  std::map<std::pair<int, int>, double> pair_fall;
  bool has_bound = false;
  double bound = 0.0;
};

std::vector<ref_case> load_reference() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_break_point_scan.csv");
  REQUIRE(in.good());
  std::vector<ref_case> out(9);
  std::string line, field;
  std::getline(in, line);
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream s(line);
    const auto next = [&]() { return std::getline(s, field, ',') ? field : std::string("nan"); };
    const int cid = std::stoi(next());
    const int qty = std::stoi(next());
    const int i = std::stoi(next());
    const int j = std::stoi(next());
    const double val = std::strtod(next().c_str(), nullptr);
    REQUIRE(cid >= 0);
    REQUIRE(cid < 9);
    auto& rc = out[static_cast<std::size_t>(cid)];
    if (qty == 0) {
      if (static_cast<int>(rc.score.size()) <= i) rc.score.resize(static_cast<std::size_t>(i + 1), 0.0);
      rc.score[static_cast<std::size_t>(i)] = val;
    } else if (qty == 1) {
      rc.cov[{i, j}] = val;
    } else if (qty == 2) {
      if (static_cast<int>(rc.place_fall.size()) <= i) rc.place_fall.resize(static_cast<std::size_t>(i + 1), 0.0);
      rc.place_fall[static_cast<std::size_t>(i)] = val;
    } else if (qty == 3) {
      rc.pair_fall[{i, j}] = val;
    } else if (qty == 4) {
      rc.has_bound = true;
      rc.bound = val;
    }
  }
  return out;
}

struct case_desc {
  int id;
  bool gaussian;
  bool expected;
  le::break_point_kind kind;
  bool has_u;
  bool has_v;
  bool weighted;
  std::vector<int> held;
  int predictor;
  bool two_col_design;
};

std::vector<case_desc> all_cases() {
  return {
      {0, true, true, le::break_point_kind::slope, true, false, false, {}, 0, false},
      {1, true, true, le::break_point_kind::jump, true, false, false, {}, 0, false},
      {2, true, true, le::break_point_kind::slope_and_jump, true, false, false, {}, 0, false},
      {3, true, false, le::break_point_kind::slope, true, false, false, {}, 0, false},
      {4, true, true, le::break_point_kind::slope, true, false, false, {}, 1, false},
      {5, true, true, le::break_point_kind::slope, true, false, false, {}, 0, true},
      {6, false, false, le::break_point_kind::jump, true, true, true, {}, 0, false},
      {7, false, true, le::break_point_kind::slope, true, false, true, {2}, 0, false},
      {8, false, true, le::break_point_kind::slope, false, false, false, {}, 0, false},
  };
}

struct built_case {
  le::predictor_row_derivatives rows;
  le::symmetric_entries penalty;
  std::vector<double> grad;
  le::break_point_candidates cand;
  le::row_model with_rows;
};

built_case build_case(const ref_data& d, const case_desc& cd) {
  const int n = static_cast<int>(d.z.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec spec;
  spec.n_predictors = cd.gaussian ? 2 : 1;
  spec.distrib = cd.gaussian ? kGauss : kPoisson;
  spec.y = cd.gaussian ? d.y_gauss : d.y_count;
  if (cd.weighted) spec.weight = d.w;
  spec.n_global = cd.gaussian ? 4 : 3;
  spec.design = {le::design_column(0, one, 0), le::design_column(0, d.z, 1), le::design_column(0, d.x, 2)};
  if (cd.gaussian) {
    spec.design.push_back(le::design_column(1, one, 3));
    spec.nodes = {engine_test::link_node(1)};
    spec.param_value = {0, 2};
  } else {
    spec.nodes = {engine_test::link_node(0)};
    spec.param_value = {1};
  }

  std::vector<double> pt;
  if (cd.gaussian)
    pt = cd.expected ? std::vector<double>{0.5, 0.25, 0.375, 0.25} : std::vector<double>{0.5625, 0.34375, 0.46875, -0.75};
  else
    pt = {0.75, 0.125, -0.25};

  const int u_first = static_cast<int>(pt.size());
  if (cd.has_u) {
    spec.group = d.g;
    spec.n_groups = 4;
    spec.group_width = 1;
    spec.design.push_back(le::design_group_effect(spec, 0, one, 0));
    if (cd.gaussian && !cd.expected)
      pt.insert(pt.end(), {0.0, 0.03125, -0.125, 0.0625});
    else if (cd.gaussian)
      pt.insert(pt.end(), {0.5, -0.25, 0.125, -0.375});
    else
      pt.insert(pt.end(), {0.25, -0.125, 0.0625, -0.25});
  }

  const int v_first = static_cast<int>(pt.size());
  if (cd.has_v) {
    le::row_grouping vg;
    vg.group = d.h;
    vg.n_groups = 3;
    vg.width = 1;
    vg.block = -1;
    spec.crossed.push_back(std::move(vg));
    spec.design.push_back(le::design_crossed_effect(spec, 1, 0, one, 0));
    pt.insert(pt.end(), {0.25, -0.125, 0.0625});
  }

  const int N = static_cast<int>(pt.size());
  const le::row_model_spec aug = le::with_row_effects(spec, cd.predictor);
  le::row_model with_rows = le::build_row_model(aug, cd.gaussian ? 2 : 1);
  const le::row_quantity qty = cd.expected ? le::row_quantity::expected_information : le::row_quantity::observed_information;
  le::predictor_row_derivatives rows = le::row_derivatives_of_predictor<scan_distribs>(with_rows, pt, qty);

  constexpr double tau = 0.75;
  constexpr double kappa = 0.5;
  const double inv_tau2 = 1.0 / (tau * tau);
  const double inv_kappa2 = 1.0 / (kappa * kappa);

  le::symmetric_entries penalty;
  penalty.n = N;
  std::vector<double> grad = rows.gradient;
  if (cd.has_u) {
    for (int k = 0; k < 4; ++k) {
      const int c = u_first + k;
      penalty.row.push_back(c);
      penalty.column.push_back(c);
      penalty.value.push_back(inv_tau2);
      grad[static_cast<std::size_t>(c)] += inv_tau2 * pt[static_cast<std::size_t>(c)];
    }
  }
  if (cd.has_v) {
    for (int k = 0; k < 3; ++k) {
      const int c = v_first + k;
      penalty.row.push_back(c);
      penalty.column.push_back(c);
      penalty.value.push_back(inv_kappa2);
      grad[static_cast<std::size_t>(c)] += inv_kappa2 * pt[static_cast<std::size_t>(c)];
    }
  }

  le::break_point_candidates cand;
  cand.kind = cd.kind;
  cand.z = d.z;
  cand.place = {1.5, 3.0, 4.125, 5.0, 6.75};
  if (cd.two_col_design) {
    cand.design_width = 2;
    cand.design.resize(static_cast<std::size_t>(n) * 2);
    for (int i = 0; i < n; ++i) {
      cand.design[static_cast<std::size_t>(i) * 2] = 1.0;
      cand.design[static_cast<std::size_t>(i) * 2 + 1] = d.x[static_cast<std::size_t>(i)];
    }
  }
  return {std::move(rows), std::move(penalty), std::move(grad), std::move(cand), std::move(with_rows)};
}

// Local dense Gaussian elimination with partial pivoting for computing the exact quadratic fall of a pair (c1, c2).
double dense_pair_fall(const le::break_point_scan& scan, int c1, int c2) {
  const int p = scan.block;
  const int C = static_cast<int>(scan.place.size());
  const int M = C * p;
  const int d = 2 * p;
  std::vector<double> A(static_cast<std::size_t>(d) * d);
  std::vector<double> b(static_cast<std::size_t>(d));
  const int base[2] = {c1 * p, c2 * p};
  for (int a = 0; a < 2; ++a) {
    for (int r = 0; r < p; ++r) {
      b[static_cast<std::size_t>(a * p + r)] = scan.score[static_cast<std::size_t>(base[a] + r)];
      for (int q = 0; q < 2; ++q)
        for (int k = 0; k < p; ++k)
          A[static_cast<std::size_t>(a * p + r) * d + (q * p + k)] =
              scan.covariance[static_cast<std::size_t>(base[a] + r) * M + (base[q] + k)];
    }
  }
  std::vector<double> rhs = b;
  for (int col = 0; col < d; ++col) {
    int piv = col;
    for (int r = col + 1; r < d; ++r)
      if (std::abs(A[static_cast<std::size_t>(r) * d + col]) > std::abs(A[static_cast<std::size_t>(piv) * d + col]))
        piv = r;
    if (piv != col) {
      for (int k = col; k < d; ++k)
        std::swap(A[static_cast<std::size_t>(col) * d + k], A[static_cast<std::size_t>(piv) * d + k]);
      std::swap(rhs[static_cast<std::size_t>(col)], rhs[static_cast<std::size_t>(piv)]);
    }
    const double diag = A[static_cast<std::size_t>(col) * d + col];
    for (int r = col + 1; r < d; ++r) {
      const double f = A[static_cast<std::size_t>(r) * d + col] / diag;
      for (int k = col + 1; k < d; ++k)
        A[static_cast<std::size_t>(r) * d + k] -= f * A[static_cast<std::size_t>(col) * d + k];
      rhs[static_cast<std::size_t>(r)] -= f * rhs[static_cast<std::size_t>(col)];
    }
  }
  std::vector<double> sol(static_cast<std::size_t>(d), 0.0);
  for (int r = d - 1; r >= 0; --r) {
    double s = rhs[static_cast<std::size_t>(r)];
    for (int k = r + 1; k < d; ++k) s -= A[static_cast<std::size_t>(r) * d + k] * sol[static_cast<std::size_t>(k)];
    sol[static_cast<std::size_t>(r)] = s / A[static_cast<std::size_t>(r) * d + r];
  }
  double dot = 0.0;
  for (int k = 0; k < d; ++k) dot += b[static_cast<std::size_t>(k)] * sol[static_cast<std::size_t>(k)];
  return 0.5 * dot;
}

}  // namespace

TEST_CASE("break-point scan: score, covariance and falls against the reference") {
  const ref_data d = load_data();
  const std::vector<ref_case> refs = load_reference();
  double max_err_u = 0.0, max_err_j = 0.0, max_err_fall = 0.0, max_err_pair = 0.0, max_err_best_pair = 0.0,
         max_err_bound = 0.0;

  for (const case_desc& cd : all_cases()) {
    CAPTURE(cd.id);
    const ref_case& rc = refs[static_cast<std::size_t>(cd.id)];
    const built_case bc = build_case(d, cd);
    const le::break_point_scan scan = le::scan_break_points(bc.rows, bc.penalty, cd.held, bc.cand, bc.grad);

    const int C = static_cast<int>(bc.cand.place.size());
    const int p = scan.block;
    const int M = C * p;
    REQUIRE(static_cast<int>(scan.score.size()) == M);
    REQUIRE(static_cast<int>(rc.score.size()) == M);
    REQUIRE(scan.left_out == 0);

    double scale_u = 0.0;
    for (double v : rc.score) scale_u = std::max(scale_u, std::abs(v));
    for (int i = 0; i < M; ++i) {
      const double err = std::abs(scan.score[static_cast<std::size_t>(i)] - rc.score[static_cast<std::size_t>(i)]) / scale_u;
      max_err_u = std::max(max_err_u, err);
      CHECK(err <= bound_reference);
    }

    double scale_j = 0.0;
    for (const auto& kv : rc.cov) scale_j = std::max(scale_j, std::abs(kv.second));
    for (int i = 0; i < M; ++i) {
      for (int j = 0; j <= i; ++j) {
        const double ref_v = rc.cov.at({i, j});
        const double got_ij = scan.covariance[static_cast<std::size_t>(i) * M + j];
        const double got_ji = scan.covariance[static_cast<std::size_t>(j) * M + i];
        CHECK(got_ij == got_ji);
        const double err = std::abs(got_ij - ref_v) / scale_j;
        max_err_j = std::max(max_err_j, err);
        CHECK(err <= bound_reference);
      }
    }

    double scale_fall = 0.0;
    for (double v : rc.place_fall) scale_fall = std::max(scale_fall, std::abs(v));
    for (int c = 0; c < C; ++c) {
      CHECK(scan.usable[static_cast<std::size_t>(c)] == 1);
      const double err =
          std::abs(0.5 * scan.statistic[static_cast<std::size_t>(c)] - rc.place_fall[static_cast<std::size_t>(c)]) / scale_fall;
      max_err_fall = std::max(max_err_fall, err);
      CHECK(err <= bound_reference);
    }

    double scale_pair = 0.0;
    for (const auto& kv : rc.pair_fall) scale_pair = std::max(scale_pair, std::abs(kv.second));
    for (int c1 = 0; c1 < C; ++c1) {
      for (int c2 = c1 + 1; c2 < C; ++c2) {
        const double f = dense_pair_fall(scan, c1, c2);
        const double err = std::abs(f - rc.pair_fall.at({c1, c2})) / scale_pair;
        max_err_pair = std::max(max_err_pair, err);
        CHECK(err <= bound_reference);
      }
    }

    const auto best_pairs = le::best_break_point_pairs(scan, d.z, 10, 1);
    CHECK(!best_pairs.empty());
    for (const auto& pr : best_pairs) {
      REQUIRE(pr.place.size() == 2);
      const double err = std::abs(pr.fall - rc.pair_fall.at({pr.place[0], pr.place[1]})) / scale_pair;
      max_err_best_pair = std::max(max_err_best_pair, err);
      CHECK(err <= bound_reference);
    }

    if (rc.has_bound) {
      const double bnd = le::largest_score_curve_bound(scan);
      const double err = std::abs(bnd - rc.bound) / std::abs(rc.bound);
      max_err_bound = std::max(max_err_bound, err);
      CHECK(err <= bound_reference);
    }
  }

  MESSAGE("max relative errors: U " << max_err_u << ", J " << max_err_j << ", place fall " << max_err_fall
                                    << ", all pairs " << max_err_pair << ", best pairs " << max_err_best_pair
                                    << ", curve bound " << max_err_bound);
}

TEST_CASE("break-point scan: the same rows on an additional grouping or on the first one") {
  const ref_data d = load_data();
  const auto cases = all_cases();
  const built_case c8 = build_case(d, cases[8]);
  CHECK(c8.rows.rows == 24);
  CHECK(c8.rows.coordinates == 3);
  CHECK(c8.with_rows.n_coordinates() == 3 + 24);

  const built_case c6 = build_case(d, cases[6]);
  CHECK(c6.rows.rows == 24);
  CHECK(c6.rows.coordinates == 3 + 4 + 3);
  CHECK(c6.with_rows.n_coordinates() == 3 + 4 + 3 + 24);
}

TEST_CASE("break-point scan: refusals") {
  const int n = 8;
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  const std::vector<double> z = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
  const std::vector<double> y = {1.1, 2.0, 2.8, 4.2, 5.1, 5.9, 7.0, 8.2};

  le::row_model_spec spec;
  spec.n_predictors = 2;
  spec.distrib = kGauss;
  spec.y = y;
  spec.n_global = 2;
  spec.design = {le::design_column(0, one, 0), le::design_column(1, one, 1)};
  spec.nodes = {engine_test::link_node(1)};
  spec.param_value = {0, 2};

  // 2.1 with_row_effects refusals
  CHECK_THROWS_AS(le::with_row_effects(spec, -1), std::invalid_argument);
  CHECK_THROWS_AS(le::with_row_effects(spec, 2), std::invalid_argument);
  {
    le::row_model_spec rec = spec;
    rec.reduction.kind = le::row_reduction_kind::recursion;
    CHECK_THROWS_AS(le::with_row_effects(rec, 0), std::invalid_argument);
    rec.reduction.kind = le::row_reduction_kind::log_sum_exp;
    CHECK_THROWS_AS(le::with_row_effects(rec, 0), std::invalid_argument);
  }
  {
    le::row_model_spec full = spec;
    full.group.assign(static_cast<std::size_t>(n), 0);
    full.n_groups = 1;
    full.group_width = 1;
    for (int k = 1; k < le::row_grouping_capacity; ++k) {
      le::row_grouping g;
      g.group.assign(static_cast<std::size_t>(n), 0);
      g.n_groups = 1;
      g.width = 1;
      g.block = -1;
      full.crossed.push_back(std::move(g));
    }
    CHECK_THROWS_AS(le::with_row_effects(full, 0), std::invalid_argument);
  }

  // 2.1 row_derivatives_of_predictor refusals
  const le::row_model with_rows = le::build_row_model(le::with_row_effects(spec, 0), 2);
  const std::vector<double> pt = {4.5, 0.0};
  CHECK_THROWS_AS(le::row_derivatives_of_predictor<scan_distribs>(with_rows, {4.5}, le::row_quantity::expected_information),
                  std::invalid_argument);
  CHECK_THROWS_AS(
      le::row_derivatives_of_predictor<scan_distribs>(with_rows, {4.5, 0.0, 1.0}, le::row_quantity::expected_information),
      std::invalid_argument);
  CHECK_THROWS_AS(le::row_derivatives_of_predictor<scan_distribs>(with_rows, pt, le::row_quantity::value),
                  std::invalid_argument);
  CHECK_THROWS_AS(le::row_derivatives_of_predictor<scan_distribs>(with_rows, pt, le::row_quantity::gradient),
                  std::invalid_argument);

  const le::predictor_row_derivatives rows =
      le::row_derivatives_of_predictor<scan_distribs>(with_rows, pt, le::row_quantity::expected_information);

  // 2.2 places_between_values and evenly_spaced_places refusals
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  const double inf_v = std::numeric_limits<double>::infinity();
  CHECK_THROWS_AS(le::places_between_values({}, le::break_point_kind::slope), std::invalid_argument);
  CHECK_THROWS_AS(le::places_between_values({1.0, nan_v, 3.0}, le::break_point_kind::slope), std::invalid_argument);
  CHECK_THROWS_AS(le::places_between_values({1.0, inf_v, 3.0}, le::break_point_kind::slope), std::invalid_argument);
  {
    le::break_point_place_options o;
    o.least_values = 0;
    CHECK_THROWS_AS(le::places_between_values(z, le::break_point_kind::slope, {}, o), std::invalid_argument);
    o = {};
    o.places_per_interval = 0;
    CHECK_THROWS_AS(le::places_between_values(z, le::break_point_kind::slope, {}, o), std::invalid_argument);
    o = {};
    o.limit = 1;
    CHECK_THROWS_AS(le::places_between_values(z, le::break_point_kind::slope, {}, o), std::invalid_argument);
  }
  CHECK_THROWS_AS(le::evenly_spaced_places({}, 5, 0.05), std::invalid_argument);
  CHECK_THROWS_AS(le::evenly_spaced_places({1.0, nan_v, 3.0}, 5, 0.05), std::invalid_argument);
  CHECK_THROWS_AS(le::evenly_spaced_places(z, 1, 0.05), std::invalid_argument);
  CHECK_THROWS_AS(le::evenly_spaced_places(z, 5, -0.01), std::invalid_argument);
  CHECK_THROWS_AS(le::evenly_spaced_places(z, 5, 0.5), std::invalid_argument);
  CHECK_THROWS_AS(le::evenly_spaced_places({2.0, 2.0, 2.0, 2.0}, 5, 0.05), std::invalid_argument);

  // 2.3 scan_break_points refusals
  le::symmetric_entries zero_pen;
  zero_pen.n = 2;
  le::break_point_candidates cand;
  cand.kind = le::break_point_kind::slope;
  cand.z = z;
  cand.place = {3.0, 5.0};

  {
    auto bad = cand;
    bad.z.pop_back();
    CHECK_THROWS_AS(le::scan_break_points(rows, zero_pen, {}, bad), std::invalid_argument);
  }
  {
    auto bad = cand;
    bad.design_width = 0;
    CHECK_THROWS_AS(le::scan_break_points(rows, zero_pen, {}, bad), std::invalid_argument);
  }
  {
    auto bad = cand;
    bad.design_width = 2;
    bad.design = {1.0, 2.0, 3.0};
    CHECK_THROWS_AS(le::scan_break_points(rows, zero_pen, {}, bad), std::invalid_argument);
  }
  {
    auto bad = cand;
    bad.place.clear();
    CHECK_THROWS_AS(le::scan_break_points(rows, zero_pen, {}, bad), std::invalid_argument);
  }
  {
    auto bad = cand;
    bad.place = {3.0, 3.0};
    CHECK_THROWS_AS(le::scan_break_points(rows, zero_pen, {}, bad), std::invalid_argument);
    bad.place = {5.0, 3.0};
    CHECK_THROWS_AS(le::scan_break_points(rows, zero_pen, {}, bad), std::invalid_argument);
    bad.place = {3.0, inf_v};
    CHECK_THROWS_AS(le::scan_break_points(rows, zero_pen, {}, bad), std::invalid_argument);
  }
  {
    le::symmetric_entries bad_pen;
    bad_pen.n = 3;
    CHECK_THROWS_AS(le::scan_break_points(rows, bad_pen, {}, cand), std::invalid_argument);
  }
  CHECK_THROWS_AS(le::scan_break_points(rows, zero_pen, {-1}, cand), std::invalid_argument);
  CHECK_THROWS_AS(le::scan_break_points(rows, zero_pen, {2}, cand), std::invalid_argument);
  CHECK_THROWS_AS(le::scan_break_points(rows, zero_pen, {}, cand, {0.0}), std::invalid_argument);
  {
    le::symmetric_entries neg_pen;
    neg_pen.n = 2;
    neg_pen.row = {0};
    neg_pen.column = {0};
    neg_pen.value = {-1e6};
    CHECK_THROWS_AS(le::scan_break_points(rows, neg_pen, {}, cand), std::invalid_argument);
  }

  // 2.4 & 2.5 refusals
  const le::break_point_scan scan_slope = le::scan_break_points(rows, zero_pen, {}, cand);
  CHECK_THROWS_AS(le::best_break_point_places(scan_slope, 0), std::invalid_argument);
  CHECK_THROWS_AS(le::best_break_point_pairs(scan_slope, z, 0, 1), std::invalid_argument);
  CHECK_THROWS_AS(le::best_break_point_pairs(scan_slope, z, 3, 0), std::invalid_argument);
  CHECK_THROWS_AS(le::best_break_point_pairs(scan_slope, {}, 3, 1), std::invalid_argument);

  {
    auto jump_cand = cand;
    jump_cand.kind = le::break_point_kind::jump;
    const auto scan_jump = le::scan_break_points(rows, zero_pen, {}, jump_cand);
    CHECK_THROWS_AS(le::largest_score_curve_bound(scan_jump), std::invalid_argument);
  }
  {
    auto sj_cand = cand;
    sj_cand.kind = le::break_point_kind::slope_and_jump;
    const auto scan_sj = le::scan_break_points(rows, zero_pen, {}, sj_cand);
    CHECK_THROWS_AS(le::largest_score_curve_bound(scan_sj), std::invalid_argument);
  }
  CHECK_THROWS_AS(le::largest_score_normal_draws(scan_slope, 0, 1), std::invalid_argument);
}

TEST_CASE("break-point scan: the places") {
  const std::vector<double> z = {1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};

  {
    const auto p = le::places_between_values(z, le::break_point_kind::jump);
    CHECK(p.possible == 3);
    REQUIRE(p.place.size() == 3);
    CHECK(p.place[0] == doctest::Approx(3.5).epsilon(1e-14));
    CHECK(p.place[1] == doctest::Approx(4.5).epsilon(1e-14));
    CHECK(p.place[2] == doctest::Approx(5.5).epsilon(1e-14));
  }
  {
    const auto p = le::places_between_values(z, le::break_point_kind::slope);
    CHECK(p.possible == 9);
    REQUIRE(p.place.size() == 9);
    for (int k = 0; k < 9; ++k) {
      const double expected = 3.0 + static_cast<double>(k) / 3.0;
      CHECK(p.place[static_cast<std::size_t>(k)] == doctest::Approx(expected).epsilon(1e-14));
    }
  }
  {
    le::break_point_place_options o;
    o.least_values = 2;
    const auto p = le::places_between_values(z, le::break_point_kind::jump, {4.5}, o);
    CHECK(p.possible == 2);
    REQUIRE(p.place.size() == 2);
    CHECK(p.place[0] == doctest::Approx(2.5).epsilon(1e-14));
    CHECK(p.place[1] == doctest::Approx(6.5).epsilon(1e-14));
  }
  {
    le::break_point_place_options o;
    o.limit = 2;
    const auto p = le::places_between_values(z, le::break_point_kind::slope, {}, o);
    CHECK(p.possible == 9);
    REQUIRE(p.place.size() == 2);
    CHECK(p.place[0] == doctest::Approx(3.0).epsilon(1e-14));
    CHECK(p.place[1] == doctest::Approx(5.0 + 2.0 / 3.0).epsilon(1e-14));
  }
  {
    std::vector<double> seq(20);
    for (int i = 0; i < 20; ++i) seq[static_cast<std::size_t>(i)] = static_cast<double>(i);
    const auto p = le::evenly_spaced_places(seq, 5, 0.05);
    REQUIRE(p.size() == 5);
    const double expected[5] = {1.0, 5.25, 9.5, 13.75, 18.0};
    for (int i = 0; i < 5; ++i) CHECK(p[static_cast<std::size_t>(i)] == doctest::Approx(expected[i]).epsilon(1e-14));
  }
}
