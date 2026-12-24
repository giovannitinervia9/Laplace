// The scores that normal_score_penalty keeps for each replicate (penalty_evaluator::set_replicate): how many
// distribution functions the passes over the replicates evaluate, and the values against one evaluator per replicate.
#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;

// gaussian1 that counts the evaluations of its distribution function (host only)
long n_cdf = 0;
struct counting_gaussian : ld::gaussian1_distrib {
  LAPLACE_HD double log_cdf(double y) const {
    KOKKOS_IF_ON_HOST((++n_cdf;))
    return ld::gaussian1_distrib::log_cdf(y);
  }
};

using coupling = ld::mvgaussian1_distrib<laplace::pdmat::ar1_pdmat>;
using score_penalty = laplace::penalty::normal_score_penalty<coupling, counting_gaussian, ld::gamma1_distrib>;

constexpr int n_replicates = 5;
const std::vector<double> theta0 = {0.1, 0.8, 1.2, 0.4, 0.3}, theta1 = {-0.2, 1.1, 0.9, 0.6, -0.4};

score_penalty make_penalty() {
  return score_penalty(coupling(laplace::pdmat::ar1_pdmat(2)), counting_gaussian{}, ld::gamma1_distrib{});
}

le::penalty_set make_set() {
  std::vector<std::vector<int>> replicates;
  for (int g = 0; g < n_replicates; ++g) replicates.push_back({2 * g, 2 * g + 1});
  return le::penalty_set({le::make_penalty_term(make_penalty(), replicates, {0, 1, 2, 3, 4}, theta0)}, theta0,
                         2 * n_replicates);
}

std::vector<double> coordinates() {
  std::vector<double> x;
  for (int g = 0; g < n_replicates; ++g) x.push_back(-0.7 + 0.4 * g), x.push_back(0.5 + 0.3 * g);
  return x;
}

// Value, gradient and Hessian, as the inner fit asks for them; the number of distribution functions evaluated.
long passes(const le::penalty_set& set, const std::vector<double>& x) {
  const long before = n_cdf;
  auto at = [&](int j) { return x[j]; };
  (void)set.value(at);
  set.add_gradient(at, [](int, double) {});
  set.for_each_hessian_entry(at, [](int, int, double) {});
  return n_cdf - before;
}

// Every derivative the criterion asks for, in the order of the inner fit and then of the criterion.
std::vector<double> evaluate(le::penalty_evaluator& e, const double* b) {
  std::vector<double> out = {e.value(b)};
  auto append = [&](bool written, const std::vector<double>& buf) {
    if (written) out.insert(out.end(), buf.begin(), buf.end());
  };
  for (int J = 1; J <= 4; ++J) {
    std::vector<double> buf(e.tensor_size(J));
    append(e.derivative(J, 0, nullptr, b, buf.data()), buf);
  }
  out.push_back(e.criterion_term(b));
  for (int J = 0; J <= 3; ++J) {
    std::vector<double> buf(e.tensor_size(J));
    for (int j = 0; j < e.theta_size(); ++j) {
      append(e.derivative(J, 1, &j, b, buf.data()), buf);
      for (int k = j; J <= 2 && k < e.theta_size(); ++k) {
        const int jk[2] = {j, k};
        append(e.derivative(J, 2, jk, b, buf.data()), buf);
      }
    }
  }
  return out;
}

// All replicates twice through one evaluator, `index` giving the replicate it is told, against a new evaluator each.
template <class Index>
void check_values(const le::penalty_set& set, const std::vector<double>& theta, Index index) {
  const auto x = coordinates();
  auto& e = set.evaluator(0);
  for (int round = 0; round < 2; ++round)
    for (int g = 0; g < n_replicates; ++g) {
      e.set_replicate(index(g));
      le::penalty_evaluator_of<score_penalty> fresh(make_penalty());
      fresh.set_theta(theta.data());
      const auto got = evaluate(e, &x[2 * g]), want = evaluate(fresh, &x[2 * g]);
      CHECK(got.size() > 100);
      CHECK(got == want);
    }
}

}  // namespace

TEST_CASE("normal score cache: a pass at the same coordinates computes no score again") {
  auto set = make_set();
  auto x = coordinates();
  const long first = passes(set, x);
  CHECK(first >= n_replicates);
  CHECK(passes(set, x) == 0);
  x[4] += 0.1;  // replicate 2 only
  const long moved = passes(set, x);
  CHECK(moved > 0);
  CHECK(moved < first);
  CHECK(moved * n_replicates <= 2 * first);
  set.set_hyperparameters(theta1);
  CHECK(passes(set, x) >= n_replicates);
  CHECK(passes(set, x) == 0);
  const le::penalty_set copy(set);
  CHECK(passes(copy, x) >= n_replicates);
  CHECK(passes(copy, x) == 0);
}

TEST_CASE("normal score cache: the values are those of one evaluator per replicate") {
  auto set = make_set();
  auto right = [](int g) { return g; };
  check_values(set, theta0, right);
  check_values(set, theta0, [](int) { return 3; });                        // a wrong index
  check_values(set, theta0, [](int g) { return g == 2 ? 100000000 : g; });  // beyond the memory of the caches
  set.set_hyperparameters(theta1);
  check_values(set, theta1, right);
  const le::penalty_set copy(set);
  check_values(copy, theta1, right);
}
