// Shared simulated models for the nonlinear starting-value tests.
#pragma once

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/nonlinear_models.hpp>
#include <laplace/engine/nonlinear_start.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/formula/evaluate.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace nonlinear_start_test {

namespace le = laplace::engine;
namespace lb = laplace::bijector;
namespace lf = laplace::formula;

using nl_distribs = le::distrib_list<laplace::distrib::gaussian1_distrib, laplace::distrib::gamma1_distrib,
                                     laplace::distrib::poisson_distrib>;
enum : int { NL_GAUSS = 0, NL_GAMMA = 1, NL_POISSON = 2 };

enum class nl_response_law {
  gaussian_exact,
  gaussian_noise,
  poisson,
  gamma1,
  gaussian_sigma
};

struct nl_rng {
  std::mt19937_64 g;
  explicit nl_rng(std::uint64_t seed) : g(seed) {}

  double unif() { return std::ldexp(static_cast<double>(g() >> 11), -53); }

  double unif_pos() {
    double u = unif();
    while (!(u > 0.0)) u = unif();
    return u;
  }

  double normal() {
    const double u1 = unif_pos();
    const double u2 = unif();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586476925286766559 * u2);
  }

  double poisson_small(double lam) {
    const double u = unif();
    double p = std::exp(-lam);
    double s = p;
    int k = 0;
    while (u > s && k < 100000) {
      ++k;
      p *= lam / static_cast<double>(k);
      s += p;
    }
    return static_cast<double>(k);
  }

  double poisson(double lam) {
    double total = 0.0;
    double rem = lam;
    while (rem > 500.0) {
      total += poisson_small(500.0);
      rem -= 500.0;
    }
    if (rem > 0.0) total += poisson_small(rem);
    return total;
  }

  double gamma_int(int k) {
    double s = 0.0;
    for (int j = 0; j < k; ++j) s -= std::log(unif_pos());
    return s;
  }
};

inline std::vector<double> true_natural_params(le::nonlinear_model_kind kind, double scale = 1.0) {
  std::vector<double> p;
  switch (kind) {
    case le::nonlinear_model_kind::logistic3: p = {1.0 * scale, 5.0, 0.8}; break;
    case le::nonlinear_model_kind::logistic4: p = {0.2 * scale, 1.0 * scale, 5.0, 0.8}; break;
    case le::nonlinear_model_kind::richards5: p = {0.2 * scale, 1.0 * scale, 5.0, 0.8, 0.6}; break;
    case le::nonlinear_model_kind::gompertz: p = {1.0 * scale, 4.0, 1.0}; break;
    case le::nonlinear_model_kind::weibull_growth: p = {0.2 * scale, 1.0 * scale, 4.0, 2.0}; break;
    case le::nonlinear_model_kind::michaelis_menten: p = {1.0 * scale, 2.0}; break;
    case le::nonlinear_model_kind::hill: p = {0.2 * scale, 1.0 * scale, 3.0, 2.5}; break;
    case le::nonlinear_model_kind::asymptotic_exponential: p = {0.3 * scale, 1.0 * scale, 0.5}; break;
    case le::nonlinear_model_kind::von_bertalanffy: p = {1.0 * scale, 0.4, -0.5}; break;
    case le::nonlinear_model_kind::biexponential: p = {1.0 * scale, 2.0, 0.6 * scale, 0.15}; break;
    case le::nonlinear_model_kind::compartment1: p = {1.5, 0.5 / scale, 2.5 / scale}; break;
    case le::nonlinear_model_kind::gamma_pulse: p = {1.0 * scale, 3.0, 2.0}; break;
  }
  return p;
}

inline std::vector<double> make_time_grid(int n) {
  std::vector<double> t(static_cast<std::size_t>(n), 0.0);
  const int m = n - 4;
  for (int k = 0; k < m; ++k) {
    t[static_cast<std::size_t>(4 + k)] = 0.1 + (10.0 - 0.1) * static_cast<double>(k) / static_cast<double>(m - 1);
  }
  return t;
}

inline std::vector<double> eval_formula_host(const le::formula_node_spec& F, const le::row_model_spec& s,
                                             const std::vector<double>& u, int n) {
  const auto& prog = F.program[0];
  int val_slot = -1;
  for (const auto& o : prog.outputs) {
    if (o.order == 0) {
      val_slot = o.slot;
      break;
    }
  }
  std::vector<double> slots(static_cast<std::size_t>(prog.n_slots), 0.0);
  for (std::size_t i = 0; i < prog.constants.size(); ++i) slots[i] = prog.constants[i];
  const int data_off = static_cast<int>(prog.constants.size());
  const int param_off = data_off + prog.n_data;
  for (int j = 0; j < prog.n_params; ++j) slots[static_cast<std::size_t>(param_off + j)] = u[static_cast<std::size_t>(j)];
  std::vector<double> out(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    for (int q = 0; q < prog.n_data; ++q) {
      slots[static_cast<std::size_t>(data_off + q)] =
          s.data_column[static_cast<std::size_t>(F.data_column[static_cast<std::size_t>(q)])][static_cast<std::size_t>(i)];
    }
    lf::evaluate_formula_instructions(prog.instructions.data(), static_cast<int>(prog.instructions.size()), slots.data());
    out[static_cast<std::size_t>(i)] = val_slot >= 0 ? slots[static_cast<std::size_t>(val_slot)] : 0.0;
  }
  return out;
}

struct nl_case {
  le::row_model_spec spec;
  std::vector<double> x_true;
  std::vector<le::penalty_term> penalties;
  int curve = -1;
  int n_params = 2;
};

inline nl_case make_case(le::nonlinear_model_kind kind, nl_response_law law, std::uint64_t seed = 20261223ull) {
  const auto& entry = le::nonlinear_model(kind);
  const int J = static_cast<int>(entry.parameters.size());
  const int n = (law == nl_response_law::gaussian_sigma) ? 300 : 60;
  const double scale = (law == nl_response_law::poisson) ? 3.0 : (law == nl_response_law::gaussian_sigma ? 1.5 : 1.0);
  const std::vector<double> nat = true_natural_params(kind, scale);
  const auto links = le::nonlinear_model_default_links(kind);

  nl_case out;
  le::row_model_spec& s = out.spec;
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  const std::vector<double> t = make_time_grid(n);

  const bool has_extra_param = (law != nl_response_law::poisson);
  const int R = J + (has_extra_param ? 1 : 0);
  s.n_predictors = R;
  s.n_global = R;
  for (int r = 0; r < R; ++r) s.design.push_back(le::design_column(r, one, r));

  std::vector<int> values(static_cast<std::size_t>(J));
  for (int j = 0; j < J; ++j) values[static_cast<std::size_t>(j)] = j;

  std::vector<int> cols;
  if (kind == le::nonlinear_model_kind::compartment1) {
    s.data_column.push_back(std::vector<double>(static_cast<std::size_t>(n), 4.0));
    s.data_column.push_back(t);
    cols = {0, 1};
  } else {
    s.data_column.push_back(t);
    cols = {0};
  }

  out.curve = le::add_nonlinear_model(s, kind, values, cols);

  std::vector<double> u_true(static_cast<std::size_t>(J));
  for (int j = 0; j < J; ++j) u_true[static_cast<std::size_t>(j)] = links[static_cast<std::size_t>(j)].forward(nat[static_cast<std::size_t>(j)]);
  const auto& F = s.formulas[static_cast<std::size_t>(s.nodes[static_cast<std::size_t>(out.curve - R)].formula)];
  const std::vector<double> fval = eval_formula_host(F, s, u_true, n);
  const double f_lo = *std::min_element(fval.begin(), fval.end());
  const double f_hi = *std::max_element(fval.begin(), fval.end());
  const double range = (f_hi > f_lo) ? (f_hi - f_lo) : 1.0;

  nl_rng rng(seed + 1009ull * static_cast<std::uint64_t>(kind));
  s.y.resize(static_cast<std::size_t>(n));
  out.x_true = u_true;

  auto push_log_link = [&](int input_val) {
    le::pointwise_node nd;
    nd.kind = le::pointwise_node_kind::link;
    nd.input[0] = input_val;
    nd.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
    s.nodes.push_back(nd);
    return R + static_cast<int>(s.nodes.size()) - 1;
  };

  if (law == nl_response_law::gaussian_exact) {
    s.distrib = NL_GAUSS;
    out.n_params = 2;
    const double sigma = 1e-3 * range;
    for (int i = 0; i < n; ++i) s.y[static_cast<std::size_t>(i)] = fval[static_cast<std::size_t>(i)] + sigma * std::cos(7.0 * i);
    const int sig_val = push_log_link(J);
    s.param_value = {out.curve, sig_val};
    out.x_true.push_back(std::log(sigma));
  } else if (law == nl_response_law::gaussian_noise) {
    s.distrib = NL_GAUSS;
    out.n_params = 2;
    const double sigma = 0.05 * range;
    for (int i = 0; i < n; ++i) s.y[static_cast<std::size_t>(i)] = fval[static_cast<std::size_t>(i)] + sigma * rng.normal();
    const int sig_val = push_log_link(J);
    s.param_value = {out.curve, sig_val};
    out.x_true.push_back(std::log(sigma));
  } else if (law == nl_response_law::poisson) {
    s.distrib = NL_POISSON;
    out.n_params = 1;
    for (int i = 0; i < n; ++i) s.y[static_cast<std::size_t>(i)] = rng.poisson(std::exp(fval[static_cast<std::size_t>(i)]));
    const int mu_val = push_log_link(out.curve);
    s.param_value = {mu_val};
  } else if (law == nl_response_law::gamma1) {
    s.distrib = NL_GAMMA;
    out.n_params = 2;
    const double phi = 1.0 / 11.0;
    for (int i = 0; i < n; ++i) {
      const double mu = std::exp(fval[static_cast<std::size_t>(i)]);
      s.y[static_cast<std::size_t>(i)] = rng.gamma_int(11) * mu * phi;
    }
    const int mu_val = push_log_link(out.curve);
    const int phi_val = push_log_link(J);
    s.param_value = {mu_val, phi_val};
    out.x_true.push_back(std::log(phi));
  } else {
    // gaussian_sigma: constant mean, log sigma = 1.5 * curve
    s.distrib = NL_GAUSS;
    out.n_params = 2;
    const double mu = 1.0;
    for (int i = 0; i < n; ++i) {
      const double sig = std::exp(fval[static_cast<std::size_t>(i)]);
      s.y[static_cast<std::size_t>(i)] = mu + sig * rng.normal();
    }
    const int sig_val = push_log_link(out.curve);
    s.param_value = {J, sig_val};
    out.x_true.push_back(mu);
  }
  return out;
}

}  // namespace nonlinear_start_test
