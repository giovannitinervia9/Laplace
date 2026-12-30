#pragma once

// Models of break_point_subjects with Gaussian effects, shared by its tests.

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/break_point_subjects.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

namespace lb = laplace::bijector;
namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace lpd = laplace::pdmat;
namespace lpen = laplace::penalty;

namespace break_point_subjects_test {

// break_point_subjects runs on the host only: on a device build the cases are skipped, but for the refusal.
constexpr bool on_device = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, le::row_model_view::mem>::accessible;

using host_vector = std::vector<double>;
using distribs = le::distrib_list<ld::gaussian1_distrib, ld::poisson_distrib>;
using independent = ld::mvgaussian1_distrib<lpd::diagonal_pdmat>;
using coupling = ld::mvgaussian1_distrib<lpd::ar1_pdmat>;
using g1 = ld::gaussian1_distrib;
using ga = ld::gamma1_distrib;

inline le::pointwise_node log_link(int input) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  return nd;
}

struct fixture {
  le::row_model_spec spec;
  std::vector<le::break_point_term> terms;
  std::vector<le::penalty_term> laws;
  std::vector<le::penalty_hyperparameter> hyper;
  host_vector z, w;  // explanatory variable of each unit; explanatory variable of each subject
  host_vector u;     // outer vector
};

// G subjects of 9 to 11 units, given in an order that mixes the subjects.
inline fixture make_units(int G, int group_width, int n_global, int n_predictors) {
  fixture f;
  std::mt19937_64 gen(11);
  const auto uniform = [&]() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53; };
  for (int g = 0; g < G; ++g) f.w.push_back(uniform() - 0.5);
  for (int j = 0; j < 11; ++j)
    for (int g = 0; g < G; ++g) {
      if (j >= 9 + g % 3) continue;
      f.spec.group.push_back(g);
      f.z.push_back(10.0 * (j + uniform()) / 11.0);
    }
  f.spec.n_predictors = n_predictors;
  f.spec.n_global = n_global;
  f.spec.n_groups = G;
  f.spec.group_width = group_width;
  for (const double z : f.z) f.spec.y.push_back(1.0 + 0.1 * z + laplace::math::Phi_inv(uniform()));
  return f;
}

inline std::vector<std::vector<int>> replicates(const le::row_model_spec& s, const std::vector<int>& column) {
  std::vector<std::vector<int>> r;
  for (int g = 0; g < s.n_groups; ++g) {
    r.emplace_back();
    for (const int c : column) r.back().push_back(s.n_global + g * s.group_width + c);
  }
  return r;
}

inline double phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

// Gaussian rows with a level and a slope of the subject and K break-points, whose first position depends on w.
// The laws are two penalties whose columns alternate in the block.
// With `fixed_change` the changes are the same for every subject.
// With `last_empty` the units of subject 5 are given to subject 4, so that subject 5 has no rows.
inline fixture gaussian_model(le::break_point_kind kind, int K, bool fixed_change = false, bool last_empty = false) {
  fixture f = make_units(6, 2 + 2 * K, 4 + 2 * K, 1);
  if (last_empty) std::replace(f.spec.group.begin(), f.spec.group.end(), 5, 4);
  le::row_model_spec& s = f.spec;
  const host_vector one(s.group.size(), 1.0);
  s.design = {le::design_column(0, one, 0), le::design_column(0, f.z, 1), le::design_group_effect(s, 0, one, 0),
              le::design_group_effect(s, 0, f.z, 1)};
  s.nodes = {log_link(0)};
  s.n_predictors = 2;
  s.nodes = {log_link(1)};
  s.design.push_back(le::design_column(1, one, 2));
  s.param_value = {0, 2};
  le::break_point_term t;
  t.kind = kind;
  t.n_break_points = K;
  t.z = f.z;
  std::vector<int> even{0}, odd{1};
  for (int k = 0; k < K; ++k) {
    t.group_effect.insert(t.group_effect.end(), {2 + 2 * k, 3 + 2 * k});
    t.constants.push_back({2 * k, 4 + 2 * k, {}});
    t.constants.push_back({2 * k + 1, 5 + 2 * k, {}});
    even.push_back(2 + 2 * k);
    odd.push_back(3 + 2 * k);
  }
  t.constants.push_back({1, 3, f.w});
  if (fixed_change) {
    even = {0};
    for (int k = 0; k < K; ++k) t.group_effect[static_cast<std::size_t>(2 * k)] = -1;
    // A column of the block that no effect reads is refused, so the block holds what is left.
    s.group_width = 2 + K;
    odd = {1};
    for (int k = 0; k < K; ++k) odd.push_back(t.group_effect[static_cast<std::size_t>(2 * k + 1)] = 2 + k);
    s.design[2] = le::design_group_effect(s, 0, one, 0);
    s.design[3] = le::design_group_effect(s, 0, f.z, 1);
  }
  f.terms = {t};
  std::vector<int> a, b;
  for (int k = 0; k <= K; ++k) a.push_back(k), b.push_back(K + 1 + k);
  const lpd::diagonal_pdmat S(K + 1);
  const lpd::diagonal_pdmat first(static_cast<int>(even.size()));
  if (fixed_change) {
    a = {0};
    for (int& q : b) q -= K;
  }
  f.laws = {le::make_penalty_term(lpen::distrib_penalty<independent>{independent(first)}, replicates(s, even), a),
            le::make_penalty_term(lpen::distrib_penalty<independent>{independent(S)}, replicates(s, odd), b)};
  f.hyper.resize(static_cast<std::size_t>(fixed_change ? K + 2 : 2 * K + 2));
  f.u = {std::log(0.7)};
  for (int k = 0; k < K && !fixed_change; ++k) f.u.push_back(std::log(0.5));
  f.u.push_back(std::log(0.2));
  for (int k = 0; k < K; ++k) f.u.push_back(std::log(0.6));
  f.u.insert(f.u.end(), {1.0, 0.1, 0.2, 1.5});
  for (int k = 0; k < K; ++k) f.u.insert(f.u.end(), {k == 0 ? 0.8 : -0.8, 3.2 + 3.4 * k});
  return f;
}

// One covariance matrix for the four effects of a subject, whose columns the law reads in another order.
inline fixture one_covariance(le::break_point_kind kind) {
  fixture f = gaussian_model(kind, 1);
  using structure = lpd::unstructured_pdmat<lb::log_cholesky_bijector>;
  structure S;
  S.dim = 4;
  S.b = lb::log_cholesky_bijector{4};
  std::vector<int> source;
  for (int k = 0; k < 10; ++k) source.push_back(k);
  using law = ld::mvgaussian1_distrib<structure>;
  f.laws = {le::make_penalty_term(lpen::distrib_penalty<law>{law(S)}, replicates(f.spec, {3, 0, 2, 1}), source)};
  f.hyper.assign(10, {});
  const host_vector c(f.u.begin() + 4, f.u.end());
  f.u = {-0.5, 0.2, -0.4, 0.15, -0.1, -0.7, 0.05, 0.03, -0.02, -1.6};
  f.u.insert(f.u.end(), c.begin(), c.end());
  return f;
}

// Two terms: a change of slope in the mean with gamma effects coupled to the level of the subject, and a jump in
// the logarithm of the standard deviation whose size is the same for every subject.
inline fixture two_terms() {
  fixture f = make_units(5, 4, 5, 2);
  le::row_model_spec& s = f.spec;
  const host_vector one(s.group.size(), 1.0);
  s.design = {le::design_column(0, one, 0), le::design_column(0, f.z, 1), le::design_column(1, one, 2),
              le::design_group_effect(s, 0, one, 2)};
  s.nodes = {log_link(1)};
  s.param_value = {0, 2};
  s.weight.assign(one.size(), 1.0);
  for (std::size_t i = 0; i < one.size(); ++i) s.weight[i] = 0.5 + 0.1 * static_cast<double>(i % 7);
  le::break_point_term slope, jump;
  slope.z = jump.z = f.z;
  slope.group_effect = {0, 3};
  jump.kind = le::break_point_kind::jump;
  jump.predictor = 1;
  jump.group_effect = {-1, 1};
  jump.constants = {{0, 3, f.w}, {0, 3, {}}, {1, 4, {}}};
  f.terms = {slope, jump};
  const lpen::normal_score_penalty<coupling, g1, ga, ga> law(coupling(lpd::ar1_pdmat(3)), g1{0, 1}, ga{1, 1}, ga{1, 1});
  const lpen::distrib_penalty<independent> position{independent(lpd::diagonal_pdmat(1))};
  f.laws = {le::make_penalty_term(law, replicates(s, {2, 0, 3}), {-1, 0, 1, 2, 3, 4, 5}, {0, 0, 0, 0, 0, 0, 0}),
            le::make_penalty_term(position, replicates(s, {1}), {6})};
  const le::penalty_hyperparameter free{}, positive{lb::scalar_bijector{lb::scalar_bijector_map::log}};
  f.hyper = {positive, positive, positive, positive, positive, free, free};
  f.u = {std::log(0.6), std::log(0.6), std::log(0.3), std::log(4.0), std::log(0.05), 0.4, std::log(0.8),
         1.0, 0.1, -0.1, 0.5, 5.5};
  return f;
}

inline lo::optimizer_vector to_view(const host_vector& v) {
  lo::optimizer_vector o("u", v.size());
  std::copy(v.begin(), v.end(), o.data());
  return o;
}

}  // namespace break_point_subjects_test
