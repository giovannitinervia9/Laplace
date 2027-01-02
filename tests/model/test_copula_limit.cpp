// Limit of three observed discrete margins per row in a Gaussian copula: validation and agreement with the engine.
#include "validate_common.hpp"

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/pdmat/ar1.hpp>

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace validate_test;
using lm::copula_distrib;
using lm::named_distrib;

namespace {

lm::data_table count_table() {
  lm::data_table t = small_table();
  for (const char* name : {"c1", "c2", "c3", "c4", "c5"}) t.add_column(name, numbers{0, 1, 2, 3, 1, 0});
  return t;
}

lm::model_description copula_model(int k) {
  std::vector<std::string> cols;
  std::vector<lm::distrib_description> margins;
  for (int i = 1; i <= k; ++i) {
    cols.push_back("c" + std::to_string(i));
    margins.push_back(named_distrib("poisson"));
  }
  cols.push_back("y");
  margins.push_back(named_distrib("gaussian1"));
  return with_law(cols, copula_distrib(std::move(margins), lm::ar1_correlation()));
}

}  // namespace

TEST_CASE("copula limit: at most three discrete responses in a row") {
  const lm::data_table t = count_table();
  check_valid(copula_model(3), t);
  const lm::model_error_place place = check_error(
      copula_model(4), t, code::capacity_exceeded,
      "response: 4 discrete responses have a value, `c1`, `c2`, `c3` and `c4`, at row 1 (6 such rows), and `copula` "
      "takes at most 3 in a row. Leave out one of these columns, or take a continuous law for one of them");
  CHECK(place.row == 1);
  CHECK(place.capacity.counted == "interval_responses");
  CHECK(place.capacity.needed == 4.0);
  CHECK(place.capacity.limit == 3.0);
}

TEST_CASE("copula limit: missing discrete responses do not count") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  lm::data_table t = small_table();
  t.add_column("c1", numbers{0, 1, 2, 3, 1, 0});
  t.add_column("c2", numbers{0, 1, 2, 3, 1, 0});
  t.add_column("c3", numbers{0, 1, 2, 3, 1, 0});
  t.add_column("c4", numbers{nan, nan, 2, nan, nan, nan});
  const lm::model_error_place place = check_error(
      copula_model(4), t, code::capacity_exceeded,
      "response: 4 discrete responses have a value, `c1`, `c2`, `c3` and `c4`, at row 3, and `copula` takes at most 3 "
      "in a row. Leave out one of these columns, or take a continuous law for one of them",
      lm::missing_rule::keep_observed);
  CHECK(place.row == 3);

  lm::data_table t2 = small_table();
  t2.add_column("c1", numbers{0, 1, nan, 3, 1, 0});
  t2.add_column("c2", numbers{0, 1, 2, 3, 1, 0});
  t2.add_column("c3", numbers{0, 1, 2, 3, 1, 0});
  t2.add_column("c4", numbers{nan, nan, 2, nan, nan, nan});
  CHECK(lm::validate(copula_model(4), t2, lm::missing_rule::keep_observed).size() == 6);
}

TEST_CASE("copula limit: engine check_records agrees") {
  using correlation = laplace::pdmat::ar1_pdmat;
  using copula = laplace::distrib::elliptical_copula_distrib<laplace::distrib::mvgaussian1_distrib<correlation>,
                                                             laplace::distrib::poisson_distrib,
                                                             laplace::distrib::gaussian1_distrib>;
  const copula law(correlation(5), {0, 0, 0, 0, 1});
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (int m = 0; m <= 30; ++m) {
    double records[6 * 5];
    for (double& v : records) v = nan;
    int observed_discrete = 0;
    for (int b = 0; b < 5; ++b) {
      if (((m >> b) & 1) == 0) {
        records[b] = 1.0;
        if (b < 4) ++observed_discrete;
      }
      records[(1 + b) * 5 + b] = 1.0;
    }
    CAPTURE(m);
    if (observed_discrete > 3) {
      CHECK_THROWS_AS(law.check_records(6, 5, records, nullptr), std::invalid_argument);
    } else {
      CHECK_NOTHROW(law.check_records(6, 5, records, nullptr));
    }
  }
}
