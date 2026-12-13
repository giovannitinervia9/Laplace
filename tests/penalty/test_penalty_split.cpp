// Grouped tensor walk for_each_penalty_split (include/laplace/engine/penalty_term.hpp):
//  - equality with the full permutation walk for_each_penalty_entry across every
//    composition of orders 3 to 5 on multivariate Student blocks of sizes 1 to 4;
//  - single-group walk: one call per distinct nonzero entry with exact permutation
//    multiplicity weight;
//  - refusal with std::invalid_argument when the group sizes do not sum to the order.
#include <doctest/doctest.h>

#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include "mvstudent_penalty_traits.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace penalty_split_test {

namespace ld = laplace::distrib;
namespace lpen = laplace::penalty;
namespace le = laplace::engine;

using mvt_distrib = ld::mvstudent_t1_distrib<laplace::pdmat::scaled_identity_pdmat>;
using mvt_pen = lpen::distrib_penalty<mvt_distrib>;

// the worst over gcc at 1 to 16 threads and CUDA (1.73e-15), times 1.5
constexpr double bound_split = 2.6e-15;

int factorial(int n) {
  int r = 1;
  for (int i = 2; i <= n; ++i) r *= i;
  return r;
}

std::vector<std::vector<int>> compositions(int J) {
  std::vector<std::vector<int>> out;
  const int count = 1 << (J - 1);
  out.reserve(count);
  for (int mask = 0; mask < count; ++mask) {
    std::vector<int> comp{1};
    for (int bit = 0; bit < J - 1; ++bit) {
      if ((mask >> bit) & 1) comp.push_back(1);
      else comp.back() += 1;
    }
    out.push_back(std::move(comp));
  }
  return out;
}

std::string format_composition(const std::vector<int>& comp) {
  std::string s = "{";
  for (std::size_t i = 0; i < comp.size(); ++i) {
    if (i > 0) s += ", ";
    s += std::to_string(comp[i]);
  }
  s += "}";
  return s;
}

std::vector<std::vector<double>> make_dirs(int G, int d) {
  std::vector<std::vector<double>> dirs(G, std::vector<double>(d));
  for (int g = 0; g < G; ++g)
    for (int i = 0; i < d; ++i) dirs[g][i] = std::cos(1.0 + 0.7 * g + 1.3 * i);
  return dirs;
}

std::vector<double> make_beta(int d) {
  std::vector<double> beta(d);
  for (int j = 0; j < d; ++j) beta[j] = 0.3 + 0.25 * j - 0.4 * (j % 2);
  return beta;
}

double full_sum(const le::penalty_evaluator& e, int J, const double* t, const std::vector<int>& groups,
                const std::vector<std::vector<double>>& dirs, double& abs_sum, long& calls) {
  int group_of[le::penalty_max_beta_order] = {};
  for (int g = 0, r = 0; g < static_cast<int>(groups.size()); ++g)
    for (int k = 0; k < groups[g]; ++k) group_of[r++] = g;
  double sum = 0.0;
  abs_sum = 0.0;
  calls = 0;
  le::for_each_penalty_entry(e, J, t, [&](const int* c, double value) {
    double term = value;
    for (int r = 0; r < J; ++r) term *= dirs[group_of[r]][c[r]];
    sum += term;
    abs_sum += std::abs(term);
    ++calls;
  });
  return sum;
}

template <int G>
double split_sum(const le::penalty_evaluator& e, int J, const double* t, const int (&groups)[G],
                 const std::vector<std::vector<double>>& dirs, long& calls) {
  int group_of[le::penalty_max_beta_order] = {};
  for (int g = 0, r = 0; g < G; ++g)
    for (int k = 0; k < groups[g]; ++k) group_of[r++] = g;
  double sum = 0.0;
  calls = 0;
  le::for_each_penalty_split(e, J, t, groups, [&](const int* c, double w) {
    double term = w;
    for (int r = 0; r < J; ++r) term *= dirs[group_of[r]][c[r]];
    sum += term;
    ++calls;
  });
  return sum;
}

double dispatch_split_sum(const le::penalty_evaluator& e, int J, const double* t, const std::vector<int>& comp,
                          const std::vector<std::vector<double>>& dirs, long& calls) {
  switch (comp.size()) {
    case 1: {
      const int g[1] = {comp[0]};
      return split_sum(e, J, t, g, dirs, calls);
    }
    case 2: {
      const int g[2] = {comp[0], comp[1]};
      return split_sum(e, J, t, g, dirs, calls);
    }
    case 3: {
      const int g[3] = {comp[0], comp[1], comp[2]};
      return split_sum(e, J, t, g, dirs, calls);
    }
    case 4: {
      const int g[4] = {comp[0], comp[1], comp[2], comp[3]};
      return split_sum(e, J, t, g, dirs, calls);
    }
    case 5: {
      const int g[5] = {comp[0], comp[1], comp[2], comp[3], comp[4]};
      return split_sum(e, J, t, g, dirs, calls);
    }
    default:
      throw std::invalid_argument("dispatch_split_sum: unexpected composition length");
  }
}

TEST_CASE("penalty split: equal to the full permutation walk for every grouping, orders 3 to 5, blocks 1 to 4") {
  const std::vector<double> theta = {std::log(0.7), 4.0};
  double worst = -1.0;
  int worst_d = 0, worst_J = 0;
  std::vector<int> worst_comp;

  for (int d = 1; d <= 4; ++d) {
    const mvt_pen pen{mvt_distrib(laplace::pdmat::scaled_identity_pdmat(d))};
    le::penalty_evaluator_of<mvt_pen> e(pen);
    e.set_theta(theta.data());
    const std::vector<double> beta = make_beta(d);

    for (int J = 3; J <= 5; ++J) {
      std::vector<double> t(e.tensor_size(J), 0.0);
      REQUIRE(e.derivative(J, 0, nullptr, beta.data(), t.data()));
      const auto comps = compositions(J);
      REQUIRE(static_cast<int>(comps.size()) == (1 << (J - 1)));

      for (const auto& comp : comps) {
        const auto dirs = make_dirs(static_cast<int>(comp.size()), d);
        double abs_sum = 0.0;
        long full_calls = 0, split_calls = 0;
        const double full = full_sum(e, J, t.data(), comp, dirs, abs_sum, full_calls);
        const double split = dispatch_split_sum(e, J, t.data(), comp, dirs, split_calls);
        const double err = std::abs(split - full) / std::max(1e-300, abs_sum);
        if (err > worst) {
          worst = err;
          worst_d = d;
          worst_J = J;
          worst_comp = comp;
        }
      }
    }
  }

  MESSAGE("worst relative error ", worst, " at d = ", worst_d, ", J = ", worst_J, ", composition ",
          format_composition(worst_comp));
  CHECK(worst <= bound_split);
}

TEST_CASE("penalty split: one call per distinct entry with the whole group") {
  const std::vector<double> theta = {std::log(0.7), 4.0};

  for (int d = 1; d <= 4; ++d) {
    const mvt_pen pen{mvt_distrib(laplace::pdmat::scaled_identity_pdmat(d))};
    le::penalty_evaluator_of<mvt_pen> e(pen);
    e.set_theta(theta.data());
    const std::vector<double> beta = make_beta(d);

    for (int J = 3; J <= 5; ++J) {
      std::vector<double> t(e.tensor_size(J), 0.0);
      REQUIRE(e.derivative(J, 0, nullptr, beta.data(), t.data()));

      long nonzero = 0;
      for (double v : t) nonzero += (v != 0.0);
      CHECK(nonzero == e.tensor_size(J));

      const int groups[1] = {J};
      int q = 0;
      long calls = 0;
      le::for_each_penalty_split(e, J, t.data(), groups, [&](const int* c, double w) {
        while (q < static_cast<int>(t.size()) && t[q] == 0.0) ++q;
        REQUIRE(q < static_cast<int>(t.size()));
        const double val = t[q++];
        int mult_fact = 1;
        for (int i = 0; i < J;) {
          int j = i + 1;
          while (j < J && c[j] == c[i]) ++j;
          mult_fact *= factorial(j - i);
          i = j;
        }
        const int n_perm = factorial(J) / mult_fact;
        CHECK(w == val * n_perm);
        ++calls;
      });
      CHECK(calls == nonzero);

      if (d == 3 && J == 5) {
        long entry_calls = 0;
        le::for_each_penalty_entry(e, J, t.data(), [&](const int*, double) { ++entry_calls; });
        MESSAGE("d = 3, J = 5: for_each_penalty_entry calls ", entry_calls, ", for_each_penalty_split({5}) calls ",
                calls);
        CHECK(entry_calls == 243);
        CHECK(calls == 21);
      }
    }
  }
}

TEST_CASE("penalty split: groups that do not sum to the order throw") {
  const mvt_pen pen{mvt_distrib(laplace::pdmat::scaled_identity_pdmat(2))};
  le::penalty_evaluator_of<mvt_pen> e(pen);
  const std::vector<double> theta = {std::log(0.7), 4.0};
  e.set_theta(theta.data());
  const std::vector<double> beta = make_beta(2);
  std::vector<double> t(e.tensor_size(3), 0.0);
  REQUIRE(e.derivative(3, 0, nullptr, beta.data(), t.data()));

  const int bad1[2] = {2, 2};
  const int bad2[1] = {1};
  CHECK_THROWS_AS(le::for_each_penalty_split(e, 3, t.data(), bad1, [](const int*, double) {}), std::invalid_argument);
  CHECK_THROWS_AS(le::for_each_penalty_split(e, 3, t.data(), bad2, [](const int*, double) {}), std::invalid_argument);
}

}  // namespace penalty_split_test
