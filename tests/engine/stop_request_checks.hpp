// A marginal fit stopped at chosen calls of its callbacks, against the same fit left to end (engine/marginal_criterion.hpp).
#pragma once

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace stop_request_test {

using namespace engine_test;
using namespace fit_accessor_test;

// Counts the calls of a trace, and asks to stop at call `at` (0: never).
struct call_counter {
  long calls = 0;
  long at = 0;
  std::function<lo::optimizer_request(const lo::optimizer_trace_point&)> trace() {
    return [this](const lo::optimizer_trace_point&) {
      return ++calls == at ? lo::optimizer_request::stop : lo::optimizer_request::proceed;
    };
  }
};

struct outer_path {
  std::vector<std::vector<double>> point;
  std::vector<double> value;
};

// index of the point of the path nearest to u, and its distance
inline int nearest(const outer_path& path, const lo::optimizer_vector& u, double& distance) {
  int best = -1;
  distance = std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < path.point.size(); ++k) {
    double d = 0.0;
    for (std::size_t a = 0; a < path.point[k].size(); ++a) d = std::max(d, std::abs(path.point[k][a] - u(a)));
    if (d < distance) distance = d, best = static_cast<int>(k);
  }
  return best;
}

struct stop_bounds {
  double same_point = 1e-8;  // a stopped run against the point of the free run it stopped at
  double optimum = 1e-6;     // a run resumed from there against the free run's optimum
};

// `make(newton)` builds the criterion with these options of its inner fits. The trace of the inner fits stops the run at
// its first call, at two calls inside the run and at the last one.
template <class Make>
void check_inner_stops(const std::string& what, Make make, const std::vector<double>& u0, const lo::newton_optimizer<>& outer,
                       const stop_bounds& bound = {}) {
  outer_path path;
  call_counter count;
  auto inner = tight();
  inner.trace = count.trace();
  auto crit = make(inner);
  auto traced = outer;
  traced.trace = [&](const lo::optimizer_trace_point& p) {
    path.point.emplace_back(p.point.data(), p.point.data() + p.point.extent(0));
    path.value.push_back(p.value);
  };
  {
    auto first = make(tight());
    path.point.push_back(u0);
    path.value.push_back(first.value(vec(u0)));
  }
  const auto free_run = laplace::engine::fit_marginal(crit, vec(u0), traced);
  REQUIRE(lo::optimizer_succeeded(free_run.optimizer.status));
  CHECK(free_run.counts.inner_stops == 0);
  const long total = count.calls;
  MESSAGE(what, ": ", free_run.optimizer.iterations, " outer iterations, ", total, " calls of the inner trace");
  REQUIRE(total >= 4);
  for (const long at : {1L, total / 3, (2 * total) / 3, total}) {
    call_counter stop{0, at};
    auto options = tight();
    options.trace = stop.trace();
    auto c = make(options);
    const auto r = laplace::engine::fit_marginal(c, vec(u0), outer);
    CHECK(r.optimizer.status == lo::optimizer_status::stopped_by_request);
    CHECK(r.counts.inner_stops == 1);
    CHECK(r.counts.inner_failures <= free_run.counts.inner_failures);
    CHECK(stop.calls == at);  // no inner fit after the request
    CHECK_FALSE(c.stop_requested());
    if (std::isfinite(r.optimizer.value)) {
      double distance = 0.0;
      const int k = nearest(path, r.optimizer.point, distance);
      CHECK(distance <= bound.same_point);
      CHECK(std::abs(r.optimizer.value - path.value[k]) <= bound.same_point * (1.0 + std::abs(path.value[k])));
    } else {  // stopped before the first value: the start comes back
      for (std::size_t a = 0; a < u0.size(); ++a) CHECK(r.optimizer.point(a) == u0[a]);
      CHECK_FALSE(r.outer_hessian_available);
    }
    // the criterion goes on from there, and its trace asks nothing more
    const auto again = laplace::engine::fit_marginal(c, r.optimizer.point, outer);
    CHECK(lo::optimizer_succeeded(again.optimizer.status));
    double gap = 0.0;
    for (std::size_t a = 0; a < u0.size(); ++a)
      gap = std::max(gap, std::abs(again.optimizer.point(a) - free_run.optimizer.point(a)));
    MESSAGE(what, ", stopped at call ", at, ": value ", r.optimizer.value, ", resumed run against the free one ", gap);
    CHECK(gap <= bound.optimum);
  }
}

}  // namespace stop_request_test
