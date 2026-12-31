// Shared reference reader, model and penalty builders, and criterion check for the
// adaptive Gauss-Hermite quadrature engine tests.
// Host code: the row kernels of poisson, bernoulli and gaussian1 are declared extern in engine_instances.hpp.
#pragma once

#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/effect_scores.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/quadrature_criterion.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>
#include <laplace/penalty/student_score_coupling.hpp>

#include "../../src/model/block_laws/effect_density_penalty.hpp"
#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace quadrature_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
namespace lpen = laplace::penalty;
namespace lpd = laplace::pdmat;

// Measured on gcc over the ten cases: 1.8e-16, 7.8e-16 and 3.7e-15, the cauchit one apart.
inline constexpr double bound_value = 1e-14;
inline constexpr double bound_derivatives = 1e-13;  // relative, of the gradient and the Hessian

using corr_pdmat = lpd::unstructured_corr_pdmat;
using gauss_coupling = ld::mvgaussian1_distrib<corr_pdmat>;
using student_coupling = lpen::student_score_coupling<ld::mvstudent_t1_distrib<corr_pdmat>>;

template <class M>
using coded_penalty = lpen::coded_normal_score_penalty<M, ld::gaussian1_distrib, ld::student_t1_distrib>;
template <class P>
using score_density_penalty = laplace::model::detail_block::effect_density_penalty<P>;

enum class margin_law : int { gaussian = 0, student = 1 };
enum class coupling_kind : int { separate, gaussian, student };

inline lb::scalar_bijector log_link() { return lb::scalar_bijector{lb::scalar_bijector_map::log}; }
inline lb::scalar_bijector identity_link() { return lb::scalar_bijector{lb::scalar_bijector_map::identity}; }
inline lb::scalar_bijector cloglog_link() { return lb::scalar_bijector{lb::scalar_bijector_map::cloglog}; }

inline lb::scalar_bijector cauchit_link() { return lb::scalar_bijector{lb::scalar_bijector_map::cauchit}; }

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

inline std::vector<std::vector<double>> default_x() {
  return {{-0.5, 0.3, 1.0}, {-0.5, 0.3, 1.0}, {-0.5, 0.3, 1.0}};
}

inline std::vector<std::vector<double>> counts_data() {
  return {{2.0, 0.0, 3.0}, {0.0, 1.0, 1.0}, {4.0, 2.0, 7.0}};
}

inline std::vector<std::vector<double>> binary_data() {
  return {{1.0, 0.0, 1.0}, {0.0, 0.0, 1.0}, {1.0, 1.0, 0.0}};
}

inline std::vector<std::vector<double>> real_data() {
  return {{0.5, -1.0, 2.0}, {-0.75, 0.25, 1.5}, {1.0, 1.25, -0.25}};
}

inline std::vector<std::vector<double>> same_data() {
  return {{1.0, 1.0, 1.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}};
}

inline std::vector<std::vector<double>> away_data() {
  return {{0.5, -1.0, 2.0}, {2.5, 3.0, 2.75}, {1.0, 1.25, -0.25}};
}

struct reference_case {
  double value = 0.0;
  bool has_integral = false;
  double integral = 0.0;
  std::vector<double> gradient;
  std::vector<std::vector<double>> hessian;
};

inline std::map<std::string, reference_case> read_reference_csv() {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/engine_quadrature_criterion.csv";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), (std::string("could not open ") + path));
  std::map<std::string, reference_case> table;
  std::string line;
  REQUIRE(static_cast<bool>(std::getline(in, line)));  // header
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string name, qty, si, sj, shi, slo;
    REQUIRE(static_cast<bool>(std::getline(ss, name, ',')));
    REQUIRE(static_cast<bool>(std::getline(ss, qty, ',')));
    REQUIRE(static_cast<bool>(std::getline(ss, si, ',')));
    REQUIRE(static_cast<bool>(std::getline(ss, sj, ',')));
    REQUIRE(static_cast<bool>(std::getline(ss, shi, ',')));
    REQUIRE(static_cast<bool>(std::getline(ss, slo, ',')));
    const int i = std::stoi(si);
    const int j = std::stoi(sj);
    const double hi = std::strtod(shi.c_str(), nullptr);
    auto& r = table[name];
    if (qty == "value") {
      r.value = hi;
    } else if (qty == "integral") {
      r.integral = hi;
      r.has_integral = true;
    } else if (qty == "gradient") {
      const std::size_t need = static_cast<std::size_t>(i + 1);
      if (r.gradient.size() < need) r.gradient.resize(need, 0.0);
      r.gradient[static_cast<std::size_t>(i)] = hi;
    } else if (qty == "hessian") {
      const std::size_t need = static_cast<std::size_t>(std::max(i, j) + 1);
      if (r.hessian.size() < need) {
        r.hessian.resize(need);
        for (auto& row : r.hessian) row.resize(need, 0.0);
      }
      r.hessian[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = hi;
      r.hessian[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = hi;
    }
  }
  return table;
}

inline le::row_model_spec one_predictor_spec(int distrib, lb::scalar_bijector link, int q,
                                             const std::vector<std::vector<double>>& y_groups,
                                             const std::vector<std::vector<double>>& x_groups,
                                             const std::vector<double>& weights = {}) {
  REQUIRE(y_groups.size() == x_groups.size());
  const int G = static_cast<int>(y_groups.size());
  le::row_model_spec m;
  m.n_predictors = 1;
  m.distrib = distrib;
  m.n_global = 2;
  m.n_groups = G;
  m.group_width = q;

  std::vector<double> x;
  for (int g = 0; g < G; ++g) {
    REQUIRE(y_groups[static_cast<std::size_t>(g)].size() == x_groups[static_cast<std::size_t>(g)].size());
    for (std::size_t r = 0; r < y_groups[static_cast<std::size_t>(g)].size(); ++r) {
      m.group.push_back(g);
      m.y.push_back(y_groups[static_cast<std::size_t>(g)][r]);
      x.push_back(x_groups[static_cast<std::size_t>(g)][r]);
    }
  }
  const std::vector<double> one(m.y.size(), 1.0);
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_group_effect(m, 0, one, 0)};
  if (q == 2) m.design.push_back(le::design_group_effect(m, 0, x, 1));
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = 0;
  nd.link = link;
  m.nodes = {nd};
  m.param_value = {1};
  if (!weights.empty()) m.weight = weights;
  return m;
}

inline le::row_model_spec poisson_spec(int q, const std::vector<std::vector<double>>& y_groups,
                                       const std::vector<std::vector<double>>& x_groups,
                                       const std::vector<double>& weights = {}) {
  return one_predictor_spec(0, log_link(), q, y_groups, x_groups, weights);
}

inline le::row_model_spec cloglog_spec(const std::vector<std::vector<double>>& y_groups,
                                       const std::vector<std::vector<double>>& x_groups,
                                       const std::vector<double>& weights = {}) {
  return one_predictor_spec(0, cloglog_link(), 1, y_groups, x_groups, weights);
}

inline le::row_model_spec location_scale_spec(const std::vector<std::vector<double>>& y_groups,
                                              const std::vector<double>& weights = {}) {
  const int G = static_cast<int>(y_groups.size());
  le::row_model_spec m;
  m.n_predictors = 2;
  m.distrib = 1;
  m.n_global = 2;
  m.n_groups = G;
  m.group_width = 2;

  for (int g = 0; g < G; ++g) {
    for (double yi : y_groups[static_cast<std::size_t>(g)]) {
      m.group.push_back(g);
      m.y.push_back(yi);
    }
  }
  const std::vector<double> one(m.y.size(), 1.0);
  m.design = {le::design_column(0, one, 0), le::design_group_effect(m, 0, one, 0), le::design_column(1, one, 1),
              le::design_group_effect(m, 1, one, 1)};
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = 1;
  nd.link = log_link();
  m.nodes = {nd};
  m.param_value = {0, 2};
  if (!weights.empty()) m.weight = weights;
  return m;
}

inline std::vector<std::vector<int>> group_replicates(const le::row_model_spec& s) {
  std::vector<std::vector<int>> reps;
  reps.reserve(static_cast<std::size_t>(s.n_groups));
  for (int g = 0; g < s.n_groups; ++g) {
    const int base = s.n_global + g * s.group_width;
    std::vector<int> rep(static_cast<std::size_t>(s.group_width));
    for (int j = 0; j < s.group_width; ++j) rep[static_cast<std::size_t>(j)] = base + j;
    reps.push_back(std::move(rep));
  }
  return reps;
}

struct penalty_setup {
  std::vector<le::penalty_term> penalties;
  std::vector<le::penalty_hyperparameter> hyper;
  le::quadrature_effects effects;
};

inline penalty_setup build_penalty(const le::row_model_spec& spec, const std::vector<margin_law>& laws,
                                   coupling_kind coupling, bool on_scores = true) {
  const int q = static_cast<int>(laws.size());
  penalty_setup out;
  std::vector<int> codes;
  std::vector<int> theta_source;
  std::vector<double> theta_value;
  int next_outer = 0;

  for (int i = 0; i < q; ++i) {
    codes.push_back(static_cast<int>(laws[static_cast<std::size_t>(i)]));
    out.effects.theta_begin.push_back(static_cast<int>(theta_source.size()));
    if (laws[static_cast<std::size_t>(i)] == margin_law::gaussian) {
      out.effects.law.push_back(std::make_shared<le::effect_score_of<ld::gaussian1_distrib>>());
      theta_source.push_back(-1);
      theta_value.push_back(0.0);
      theta_source.push_back(next_outer++);
      theta_value.push_back(0.0);
      out.hyper.push_back({log_link()});
    } else {
      out.effects.law.push_back(std::make_shared<le::effect_score_of<ld::student_t1_distrib>>());
      theta_source.push_back(-1);
      theta_value.push_back(0.0);
      theta_source.push_back(next_outer++);
      theta_value.push_back(0.0);
      out.hyper.push_back({log_link()});
      theta_source.push_back(next_outer++);
      theta_value.push_back(0.0);
      out.hyper.push_back({log_link()});
    }
  }

  out.effects.correlation = -1;
  if (q == 2) {
    if (coupling == coupling_kind::separate) {
      theta_source.push_back(-1);
      theta_value.push_back(0.0);
    } else {
      out.effects.correlation = static_cast<int>(theta_source.size());
      theta_source.push_back(next_outer++);
      theta_value.push_back(0.0);
      out.hyper.push_back({identity_link()});
      if (coupling == coupling_kind::student) {
        theta_source.push_back(next_outer++);
        theta_value.push_back(0.0);
        out.hyper.push_back({log_link()});
      }
    }
  }

  if (coupling == coupling_kind::student) {
    const coded_penalty<student_coupling> base(
        student_coupling(ld::mvstudent_t1_distrib<corr_pdmat>(corr_pdmat(q))), codes.data(), q,
        ld::gaussian1_distrib{}, ld::student_t1_distrib{});
    out.penalties = {le::make_penalty_term(score_density_penalty<coded_penalty<student_coupling>>(base, on_scores),
                                           group_replicates(spec), std::move(theta_source), std::move(theta_value))};
  } else {
    const coded_penalty<gauss_coupling> base(gauss_coupling(corr_pdmat(q)), codes.data(), q, ld::gaussian1_distrib{},
                                             ld::student_t1_distrib{});
    out.penalties = {le::make_penalty_term(score_density_penalty<coded_penalty<gauss_coupling>>(base, on_scores),
                                           group_replicates(spec), std::move(theta_source), std::move(theta_value))};
  }
  return out;
}

template <class List>
void run_case(const char* name, const le::row_model_spec& spec, const std::vector<margin_law>& laws,
              coupling_kind coupling, int points, const std::vector<double>& u,
              le::marginal_determinant_information info = le::marginal_determinant_information::observed,
              double bound_of_derivatives = bound_derivatives) {
  const auto table = read_reference_csv();
  const auto& ref = table.at(name);

  const auto model = le::build_row_model(spec, static_cast<int>(spec.param_value.size()), 7);
  auto setup = build_penalty(spec, laws, coupling, true);
  std::vector<double> x0(static_cast<std::size_t>(model.n_coordinates()), 0.0);
  le::quadrature_criterion<List> crit(model, std::move(setup.penalties), std::move(setup.hyper),
                                      {0, 1}, {}, std::move(x0), tight());
  crit.integrate_by_points(std::move(setup.effects), points, info);

  const int A = crit.n_outer();
  REQUIRE(A == static_cast<int>(u.size()));
  REQUIRE(A == static_cast<int>(ref.gradient.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  const double V = crit.value_gradient_curvature(vec(u), g, H);
  REQUIRE(std::isfinite(V));

  const double err_V = std::abs(V - ref.value) / std::abs(ref.value);
  double g_err = 0.0, g_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    g_err = std::max(g_err, std::abs(g(a) - ref.gradient[static_cast<std::size_t>(a)]));
    g_scale = std::max(g_scale, std::abs(ref.gradient[static_cast<std::size_t>(a)]));
  }
  const double err_g = g_err / g_scale;

  double H_err = 0.0, H_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    for (int b = a; b < A; ++b) {
      CHECK(H(a, b) == H(b, a));
      const double h_ref = ref.hessian[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
      H_err = std::max(H_err, std::abs(H(a, b) - h_ref));
      H_err = std::max(H_err, std::abs(H(b, a) - h_ref));
      H_scale = std::max(H_scale, std::abs(h_ref));
    }
  }
  const double err_H = H_err / H_scale;

  MESSAGE(std::string(name), ": rel_V=", err_V, ", rel_g=", err_g, ", rel_H=", err_H);
  CHECK(err_V <= bound_value);
  CHECK(err_g <= bound_of_derivatives);
  CHECK(err_H <= bound_of_derivatives);
}

}  // namespace quadrature_test
