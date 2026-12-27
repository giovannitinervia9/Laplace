// What the unit law operations refuse, each with a message that names it.
#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/fixed.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/transformed.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/distrib/vonmises.hpp>
#include <laplace/engine/unit_law_operations.hpp>

#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;

constexpr double inf = std::numeric_limits<double>::infinity();

void check_refused(const std::string& words, const std::function<void()>& call) {
  std::string what;
  try {
    call();
  } catch (const std::invalid_argument& e) {
    what = e.what();
  }
  INFO("words = ", words, ", what = ", what);
  CHECK(what.find(words) != std::string::npos);
}

}  // namespace

TEST_CASE("engine unit law: refusals of a law of one number") {
  const auto& ops = le::unit_law_operations_on<ld::gaussian1_distrib>();
  const le::row_distrib_instance none;
  const le::unit_law_rows two{2, {0.0, 1.0, 1.0, 2.0}, {}, {}};
  check_refused("parameters has 4 numbers, not 6", [&] {
    auto u = two;
    u.n_units = 3;
    ops.unit_means_and_variances(none, u);
  });
  check_refused("response has 1 numbers, not 2", [&] { ops.unit_log_probabilities(none, two, {0.0}); });
  check_refused("probability has 3 numbers, not 2", [&] { ops.unit_quantiles(none, two, {0.1, 0.2, 0.3}); });
  check_refused("data has 2 numbers, not 0", [&] {
    auto u = two;
    u.data = {1.0, 1.0};
    ops.unit_draws(none, u, 1, 0);
  });
  check_refused("the window of unit 1 is empty", [&] {
    auto u = two;
    u.window = {-inf, 0.0, 2.0, 2.0};
    ops.unit_draws(none, u, 1, 0);
  });
  check_refused("above 2^32", [&] { ops.unit_draws(none, two, 1, (std::uint64_t{1} << 32) - 1); });
  CHECK(ops.unit_draws(none, two, 1, (std::uint64_t{1} << 32) - 2).size() == 2);
  check_refused("not of the law", [&] {
    ops.unit_draws(le::make_row_distrib_instance(ld::binomial_distrib{0.5, 3.0}), two, 1, 0);
  });
  CHECK(ops.unit_draws(none, le::unit_law_rows{}, 1, 0).empty());

  // a probability outside [0, 1] and a window without probability are of one unit: NaN
  const auto q = ops.unit_quantiles(none, two, {1.5, 0.5});
  CHECK(q[0] != q[0]);
  CHECK(q[1] == 1.0);
  auto far = two;
  far.window = {1e200, 2e200, -inf, inf};
  const auto y = ops.unit_draws(none, far, 1, 0);
  CHECK(y[0] != y[0]);
  CHECK(y[1] == y[1]);
}

TEST_CASE("engine unit law: refusals by the kind of the law") {
  using bounded = ld::truncated_distrib<ld::gaussian1_distrib>;
  const auto& cut = le::unit_law_operations_on<bounded>();
  const le::unit_law_rows one{1, {0.0, 1.0}, {}, {}};
  auto windowed = one;
  windowed.window = {0.0, 1.0};
  CHECK_FALSE(cut.abilities().window);
  check_refused("give its instance", [&] { cut.unit_means_and_variances({}, one); });
  const auto law = le::make_row_distrib_instance(ld::truncated(ld::gaussian1_distrib{0.0, 1.0}, 0.0, inf));
  check_refused("constant bounds", [&] { cut.unit_draws(law, windowed, 1, 0); });
  // sqrt(2 / pi) and 1 - 2 / pi
  const auto m = cut.unit_means_and_variances(law, one);
  CHECK(m[0] == doctest::Approx(0.7978845608028654).epsilon(1e-12));
  CHECK(m[1] == doctest::Approx(0.3633802276324186).epsilon(1e-12));

  const auto& angle = le::unit_law_operations_on<ld::vonmises_distrib>();
  CHECK_FALSE(angle.abilities().means_and_variances);
  check_refused("angle", [&] { angle.unit_means_and_variances({}, one); });
  check_refused("angle", [&] { angle.unit_draws({}, windowed, 1, 0); });
  CHECK(angle.unit_draws({}, one, 1, 0).size() == 1);

  const auto& mapped = le::unit_law_operations_on<ld::transformed_distrib<ld::gaussian1_distrib>>();
  CHECK_FALSE(mapped.abilities().means_and_variances);
  CHECK(mapped.abilities().quantiles);
  check_refused("transformed", [&] { mapped.unit_means_and_variances({}, one); });
  // the logarithm of a Gaussian: its negative values are lost
  const ld::distrib_mean_variance lost = ld::distrib_mean_and_variance(
      ld::transformed(ld::gaussian1_distrib{0.5, 1.3}, laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::log}));
  CHECK(lost.mean != lost.mean);
  CHECK(lost.variance != lost.variance);

  const auto& counts = le::unit_law_operations_on<ld::multinomial_distrib>();
  CHECK_FALSE(counts.abilities().quantiles);
  const auto shares = le::make_row_distrib_instance(ld::multinomial_distrib(3, 7.0));
  check_refused("no distribution function", [&] { counts.unit_log_probabilities(shares, one, {0.0}); });
  check_refused("no quantiles", [&] { counts.unit_quantiles(shares, one, {0.5}); });
  check_refused("no window", [&] { counts.unit_draws(shares, windowed, 1, 0); });
  check_refused("give its instance", [&] { counts.unit_draws({}, one, 1, 0); });
  const auto by_unit = le::make_row_distrib_instance(ld::multinomial_distrib(3, 0.0));
  check_refused("data has 0 numbers, not 1", [&] { counts.unit_draws(by_unit, one, 1, 0); });
  for (const double n : {-1.0, 2.5, inf}) {
    auto u = one;
    u.data = {n};
    check_refused("trials of unit 0", [&] { counts.unit_draws(by_unit, u, 1, 0); });
    check_refused("trials of unit 0", [&] { counts.unit_means_and_variances(by_unit, u); });
  }
}

// The wrapped laws are asked, since a wrapper that holds the direction does not list it among its parameters.
static_assert(ld::detail_generic::wraps_an_angle<ld::fixed_distrib<ld::vonmises_distrib, 0>>());
static_assert(!ld::detail_generic::wraps_an_angle<ld::fixed_distrib<ld::gaussian1_distrib, 0>>());
