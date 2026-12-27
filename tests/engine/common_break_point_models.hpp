#pragma once

// Shared data loaders and model builders for the common break-point tests.

#include "engine_models.hpp"

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/common_break_points.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace common_bp_test {

namespace ld = laplace::distrib;
namespace le = laplace::engine;

using bp_distribs = le::distrib_list<ld::gaussian1_distrib, ld::poisson_distrib>;
inline constexpr int kGauss = 0;
inline constexpr int kPoisson = 1;

struct ref_data {
  std::vector<double> z, y0, y1, y2, y3, y4, c0, c1, y5;
  std::vector<int> g;
};

inline ref_data load_data() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_common_break_points_data.csv");
  if (!in.good()) throw std::runtime_error("cannot open engine_common_break_points_data.csv");
  ref_data d;
  std::string line, field;
  std::getline(in, line);
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream s(line);
    const auto next = [&]() { return std::getline(s, field, ',') ? field : std::string("nan"); };
    const auto num = [&]() { return std::strtod(next().c_str(), nullptr); };
    d.z.push_back(num());
    d.g.push_back(std::stoi(next()));
    d.y0.push_back(num());
    d.y1.push_back(num());
    d.y2.push_back(num());
    d.y3.push_back(num());
    d.y4.push_back(num());
    d.c0.push_back(num());
    d.c1.push_back(num());
    d.y5.push_back(num());
  }
  return d;
}

struct ref_case {
  std::vector<double> place;
  std::vector<double> share;
  std::vector<int> on_value;
  double objective = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> effect;
  double log_sd = std::numeric_limits<double>::quiet_NaN();
  double log_tau = std::numeric_limits<double>::quiet_NaN();
  double criterion = std::numeric_limits<double>::quiet_NaN();
};

inline std::vector<ref_case> load_reference() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_common_break_points.csv");
  if (!in.good()) throw std::runtime_error("cannot open engine_common_break_points.csv");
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
    (void)std::stoi(next());
    const double val = std::strtod(next().c_str(), nullptr);
    auto& rc = out.at(static_cast<std::size_t>(cid));
    auto put = [](std::vector<double>& v, int idx, double x) {
      if (static_cast<int>(v.size()) <= idx) v.resize(static_cast<std::size_t>(idx + 1), 0.0);
      v[static_cast<std::size_t>(idx)] = x;
    };
    if (qty == 0) {
      put(rc.place, i, val);
    } else if (qty == 1) {
      put(rc.share, i, val);
    } else if (qty == 2) {
      if (static_cast<int>(rc.on_value.size()) <= i) rc.on_value.resize(static_cast<std::size_t>(i + 1), 0);
      rc.on_value[static_cast<std::size_t>(i)] = static_cast<int>(std::llround(val));
    } else if (qty == 3) {
      rc.objective = val;
    } else if (qty == 4) {
      put(rc.effect, i, val);
    } else if (qty == 5) {
      rc.log_sd = val;
    } else if (qty == 6) {
      rc.log_tau = val;
    } else if (qty == 7) {
      rc.criterion = val;
    }
  }
  return out;
}

struct case_desc {
  int id;
  bool gaussian;
  le::break_point_kind kind;
  int K;
  bool has_groups;
};

inline std::vector<case_desc> all_cases() {
  return {
      {0, true, le::break_point_kind::slope, 1, false},
      {1, true, le::break_point_kind::slope, 2, false},
      {2, false, le::break_point_kind::slope, 1, false},
      {3, true, le::break_point_kind::jump, 1, false},
      {4, true, le::break_point_kind::jump, 2, false},
      {5, false, le::break_point_kind::jump, 1, false},
      {6, true, le::break_point_kind::slope_and_jump, 1, false},
      {7, true, le::break_point_kind::slope, 1, true},
      {8, true, le::break_point_kind::slope, 1, false},
  };
}

inline const std::vector<double>& case_y(const ref_data& d, int id) {
  switch (id) {
    case 0: return d.y0;
    case 1: return d.y1;
    case 2: return d.c0;
    case 3: return d.y2;
    case 4: return d.y3;
    case 5: return d.c1;
    case 6: return d.y2;
    case 7: return d.y4;
    case 8: return d.y5;
    default: throw std::invalid_argument("unknown reference case");
  }
}

struct built_problem {
  le::common_break_point_problem problem;
  std::vector<int> effect_coords;
  std::vector<int> working_coords;
  int log_sd_coord = -1;
};

// Coordinates: b0, b1, then for every place its delta or gamma (both for slope_and_jump) and, for a slope, g;
// (`counted`: also the working coordinate of a change with a jump, after its coefficients) then log_sd (Gaussian); then u_0..u_{G-1} when there are groups.
inline built_problem make_problem(const std::vector<double>& z, const std::vector<double>& y, bool gaussian,
                                  le::break_point_kind kind, int K, const std::vector<int>& group = {},
                                  int n_groups = 0, bool marginal = false, bool counted = false) {
  const int n = static_cast<int>(z.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);

  built_problem bp;
  le::row_model_spec& spec = bp.problem.spec;
  spec.n_predictors = gaussian ? 2 : 1;
  spec.distrib = gaussian ? kGauss : kPoisson;
  spec.y = y;

  int next_coord = 0;
  const int b0 = next_coord++;
  const int b1 = next_coord++;
  spec.design.push_back(le::design_column(0, one, b0));
  spec.design.push_back(le::design_column(0, z, b1));

  le::common_break_point_term term;
  term.kind = kind;
  term.z = z;
  term.change.resize(static_cast<std::size_t>(K));

  for (int k = 0; k < K; ++k) {
    auto& ch = term.change[static_cast<std::size_t>(k)];
    if (kind == le::break_point_kind::slope) {
      const int dc = next_coord++;
      const int gc = next_coord++;
      bp.effect_coords.push_back(dc);
      bp.working_coords.push_back(gc);
      ch.slope_entries = {static_cast<int>(spec.design.size())};
      spec.design.push_back(le::design_column(0, one, dc));
      ch.working_entry = static_cast<int>(spec.design.size());
      spec.design.push_back(le::design_column(0, one, gc));
    } else if (kind == le::break_point_kind::jump) {
      const int jc = next_coord++;
      bp.effect_coords.push_back(jc);
      ch.jump_entries = {static_cast<int>(spec.design.size())};
      spec.design.push_back(le::design_column(0, one, jc));
      if (counted) {
        const int gc = next_coord++;
        bp.working_coords.push_back(gc);
        ch.working_entry = static_cast<int>(spec.design.size());
        spec.design.push_back(le::design_column(0, one, gc));
      }
    } else {
      const int dc = next_coord++;
      const int jc = next_coord++;
      bp.effect_coords.push_back(dc);
      bp.effect_coords.push_back(jc);
      ch.slope_entries = {static_cast<int>(spec.design.size())};
      spec.design.push_back(le::design_column(0, one, dc));
      ch.jump_entries = {static_cast<int>(spec.design.size())};
      spec.design.push_back(le::design_column(0, one, jc));
      if (counted) {
        const int gc = next_coord++;
        bp.working_coords.push_back(gc);
        ch.working_entry = static_cast<int>(spec.design.size());
        spec.design.push_back(le::design_column(0, one, gc));
      }
    }
  }

  if (gaussian) {
    bp.log_sd_coord = next_coord++;
    spec.design.push_back(le::design_column(1, one, bp.log_sd_coord));
    spec.nodes = {engine_test::link_node(1)};
    spec.param_value = {0, 2};
  } else {
    spec.nodes = {engine_test::link_node(0)};
    spec.param_value = {1};
  }

  spec.n_global = next_coord;
  if (n_groups > 0) {
    spec.group = group;
    spec.n_groups = n_groups;
    spec.group_width = 1;
    spec.design.push_back(le::design_group_effect(spec, 0, one, 0));
  }

  const int N = spec.n_global + (n_groups > 0 ? n_groups : 0);
  bp.problem.start.assign(static_cast<std::size_t>(N), 0.0);
  double mean_y = 0.0;
  for (double v : y) mean_y += v;
  mean_y /= static_cast<double>(n);
  bp.problem.start[0] = gaussian ? mean_y : std::log(std::max(mean_y, 0.1));
  if (gaussian) bp.problem.start[static_cast<std::size_t>(bp.log_sd_coord)] = std::log(0.5);

  bp.problem.terms.push_back(std::move(term));
  bp.problem.build = [n_param = gaussian ? 2 : 1](const le::row_model_spec& s) {
    return le::build_row_model(s, n_param);
  };
  bp.problem.marginal = marginal;
  if (marginal && n_groups > 0) {
    bp.problem.penalties.push_back(engine_test::group_gaussian_prior(spec, 0, 0, 1.0));
    bp.problem.hyperparameters.push_back(le::penalty_hyperparameter{engine_test::log_link()});
    bp.problem.hyperparameter_start = {std::log(0.5)};
    if (gaussian) bp.problem.on_criterion.push_back(bp.log_sd_coord);
  }

  return bp;
}

inline built_problem make_reference_problem(const ref_data& d, const case_desc& cd) {
  return make_problem(d.z, case_y(d, cd.id), cd.gaussian, cd.kind, cd.K, cd.has_groups ? d.g : std::vector<int>{},
                      cd.has_groups ? 4 : 0, cd.has_groups);
}

inline double z_range(const std::vector<double>& z) {
  const auto [lo, hi] = std::minmax_element(z.begin(), z.end());
  return *hi - *lo;
}

}  // namespace common_bp_test
