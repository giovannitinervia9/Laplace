// Exact marginal likelihood tests for penalty_design.hpp against the mpmath reference
// in engine_penalty_design.csv, for both multivariate Gaussian and Gaussian normal-score priors,
// at both reference points and on both dense and selected inverse routes.
#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/penalty_design.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include "engine_instances.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
namespace lpd = laplace::pdmat;
namespace lpen = laplace::penalty;

using gauss_list = le::distrib_list<ld::gaussian1_distrib>;
using ScaledAR1 = lpd::unit_diagonal_scaled_pdmat<lpd::ar1_pdmat>;
using PenMV = lpen::distrib_penalty<ld::mvgaussian1_distrib<ScaledAR1>>;
using PenNS =
    lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gaussian1_distrib, ld::gaussian1_distrib>;

constexpr double bound_V = 1e-14;
constexpr double bound_g = 1e-14;
constexpr double bound_H = 1e-13;

lb::scalar_bijector log_link() { return lb::scalar_bijector{lb::scalar_bijector_map::log}; }
lb::scalar_bijector identity_link() { return lb::scalar_bijector{lb::scalar_bijector_map::identity}; }

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

std::map<std::string, std::vector<double>> read_reference_csv() {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/engine_penalty_design.csv";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), ("could not open " + path));
  std::map<std::string, std::vector<double>> table;
  std::string line;
  REQUIRE(static_cast<bool>(std::getline(in, line)));  // header
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string pt, field, item;
    REQUIRE(static_cast<bool>(std::getline(ss, pt, ',')));
    REQUIRE(static_cast<bool>(std::getline(ss, field, ',')));
    std::vector<double> vals;
    while (std::getline(ss, item, ',')) vals.push_back(std::strtod(item.c_str(), nullptr));
    table[pt + "," + field] = std::move(vals);
  }
  return table;
}

le::row_model_spec gaussian_model_spec(const std::vector<double>& y) {
  constexpr int G = 6;
  constexpr int R = 4;
  constexpr int n = G * R;
  REQUIRE(static_cast<int>(y.size()) == n);
  const double xs[R] = {-1.0, -0.2, 0.4, 1.0};

  // Coordinates: 0 = b0 (outer), 1 = log_sd (fixed at 0), then (e1_g, e2_g) for g = 0..5.
  le::row_model_spec m;
  m.n_predictors = 2;
  m.distrib = 0;
  m.n_global = 2;
  m.n_groups = G;
  m.group_width = 2;
  m.group.resize(n);
  m.y = y;

  std::vector<double> one(n, 1.0), x(n);
  for (int g = 0; g < G; ++g) {
    for (int r = 0; r < R; ++r) {
      const int i = g * R + r;
      m.group[static_cast<std::size_t>(i)] = g;
      x[static_cast<std::size_t>(i)] = xs[r];
    }
  }
  m.design = {
      le::design_column(0, one, 0),
      le::design_group_effect(m, 0, one, 0),
      le::design_group_effect(m, 0, x, 1),
      le::design_column(1, one, 1),
  };
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = 1;
  nd.link = log_link();
  m.nodes = {nd};
  m.param_value = {0, 2};
  return m;
}

std::vector<std::vector<int>> group_replicates(const le::row_model_spec& s) {
  std::vector<std::vector<int>> reps;
  reps.reserve(static_cast<std::size_t>(s.n_groups));
  for (int g = 0; g < s.n_groups; ++g) {
    const int base = s.n_global + g * s.group_width;
    reps.push_back({base, base + 1});
  }
  return reps;
}

void check_prior_exact(const std::string& prior_name, const std::map<std::string, std::vector<double>>& table,
                       const le::row_model& model, const std::vector<le::penalty_term>& pens) {
  REQUIRE(pens.size() == 5);
  const std::vector<le::penalty_hyperparameter> hyper(5);
  const std::vector<double> x0(static_cast<std::size_t>(model.n_coordinates()), 0.0);
  const char* points[2] = {"centre", "far"};
  const le::latent_inverse_route routes[2] = {le::latent_inverse_route::dense, le::latent_inverse_route::selected};

  for (const char* pt : points) {
    const std::string prefix = std::string(pt) + ",";
    const auto& u = table.at(prefix + "u");
    const double V_ref = table.at(prefix + "V").at(0);
    const auto& g_ref = table.at(prefix + "g");
    const auto& H_ref = table.at(prefix + "H");

    for (const auto route : routes) {
      le::laplace_marginal_criterion<gauss_list> crit(model, pens, hyper, {0}, {1}, x0, tight());
      crit.set_latent_inverse_route(route);
      const int A = crit.n_outer();
      REQUIRE(A == static_cast<int>(u.size()));
      lo::optimizer_vector g("g", A);
      lo::dense_curvature_matrix H("H", A, A);
      const double V = crit.value_gradient_curvature(vec(u), g, H);
      REQUIRE(std::isfinite(V));

      const double err_V = std::abs(V - V_ref) / std::abs(V_ref);
      double g_err = 0.0, g_scale = 0.0;
      for (int a = 0; a < A; ++a) {
        g_err = std::max(g_err, std::abs(g(a) - g_ref[static_cast<std::size_t>(a)]));
        g_scale = std::max(g_scale, std::abs(g_ref[static_cast<std::size_t>(a)]));
      }
      const double err_g = g_err / g_scale;

      double H_err = 0.0, H_scale = 0.0;
      int q = 0;
      for (int a = 0; a < A; ++a) {
        for (int b = a; b < A; ++b, ++q) {
          const double href = H_ref[static_cast<std::size_t>(q)];
          H_err = std::max(H_err, std::abs(H(a, b) - href));
          H_err = std::max(H_err, std::abs(H(b, a) - href));
          H_scale = std::max(H_scale, std::abs(href));
        }
      }
      const double err_H = H_err / H_scale;

      const std::string rname = route == le::latent_inverse_route::dense ? "dense" : "selected";
      MESSAGE(prior_name, " ", std::string(pt), " (", rname, "): rel_V=", err_V, ", rel_g=", err_g, ", rel_H=", err_H);
      CHECK(err_V <= bound_V);
      CHECK(err_g <= bound_g);
      CHECK(err_H <= bound_H);
    }
  }
}

}  // namespace

TEST_CASE("penalty design exact Gaussian marginal likelihood") {
  const auto table = read_reference_csv();
  const auto& y = table.at("centre,y");
  const auto& w = table.at("centre,w");
  REQUIRE(w.size() == 6);

  const auto spec = gaussian_model_spec(y);
  const auto model = le::build_row_model(spec, 2, 7);
  const auto reps = group_replicates(spec);

  std::vector<double> rows_w;
  rows_w.reserve(w.size() * 2);
  for (double wg : w) {
    rows_w.push_back(1.0);
    rows_w.push_back(wg);
  }
  const std::vector<double> ones(w.size(), 1.0);

  // Prior 1: distrib_penalty over mvgaussian1_distrib<unit_diagonal_scaled_pdmat<ar1_pdmat>>
  const PenMV pen_mv(ld::mvgaussian1_distrib<ScaledAR1>(ScaledAR1(lpd::ar1_pdmat(2))));
  const std::vector<le::hyperparameter_design> design_mv = {
      {identity_link(), {0, 1}, rows_w, 0.0},
      {identity_link(), {2}, ones, 0.0},
      {identity_link(), {3, 4}, rows_w, 0.0},
  };
  const auto pens_mv = le::make_design_penalty_terms(pen_mv, reps, design_mv);
  check_prior_exact("mvgaussian", table, model, pens_mv);

  // Prior 2: normal_score_penalty with two gaussian1 margins (locations fixed at 0)
  const PenNS pen_ns(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gaussian1_distrib{},
                     ld::gaussian1_distrib{});
  const std::vector<le::hyperparameter_design> design_ns = {
      {identity_link(), {}, {}, 0.0},
      {log_link(), {0, 1}, rows_w, 0.0},
      {identity_link(), {}, {}, 0.0},
      {log_link(), {2}, ones, 0.0},
      {identity_link(), {3, 4}, rows_w, 0.0},
  };
  const auto pens_ns = le::make_design_penalty_terms(pen_ns, reps, design_ns);
  check_prior_exact("normal_score", table, model, pens_ns);
}
