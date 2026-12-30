// Explanatory variables on the free start of a gas recursion (row_recursion::start_terms): against a model with one
// free start per series, bit-for-bit equality with a zero covariate, and invalid specifications refused by
// build_row_model().
#include "recursion_start_terms_common.hpp"
#include "regime_k_common.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace start_terms_test;

constexpr double start_bound = 1e-12;

TEST_CASE("engine: gas with explanatory variables of the start, against one start for each series") {
  for (const double d : {0.0, 1.0}) {
    for (const int variant : {0, 1}) {
      const std::string label =
          "gas d=" + std::to_string(static_cast<int>(d)) + " variant " + std::to_string(variant);
      check_start_twin<recursive_distribs>(label, start_reference_spec("free", d), variant, 2, start_bound);
    }
  }
}

TEST_CASE("engine: a start term with a zero covariate changes nothing") {
  le::row_model_spec a = start_reference_spec("shared_level", 0.0);
  le::row_model_spec b = a;
  const int extra_slot = b.n_global;
  b.n_global += 1;
  b.reduction.recursion.n_start_covariates = 1;
  b.reduction.recursion.start_covariates = {0.0, 0.0};
  b.reduction.recursion.start_terms = {{0, 0, extra_slot}};

  const int Na = a.n_global;
  const int Nb = b.n_global;
  std::vector<double> x_a(static_cast<std::size_t>(Na));
  for (int j = 0; j < Na; ++j) x_a[static_cast<std::size_t>(j)] = 0.1 + 0.05 * std::sin(1.0 + 1.7 * j);
  std::vector<double> x_b = x_a;
  x_b.push_back(0.7);

  for (const bool force_union : {false, true}) {
    a.reduction.recursion.force_union = force_union;
    b.reduction.recursion.force_union = force_union;
    const le::row_model ma = le::build_row_model(a, 2, 16);
    const le::row_model mb = le::build_row_model(b, 2, 16);
    REQUIRE(ma.n_coordinates() == Na);
    REQUIRE(mb.n_coordinates() == Nb);

    for (const auto q : {le::row_quantity::value, le::row_quantity::gradient, le::row_quantity::observed_information,
                         le::row_quantity::expected_information}) {
      const auto ra = outer4_test::run_list<recursive_distribs>(ma, x_a, q);
      const auto rb = outer4_test::run_list<recursive_distribs>(mb, x_b, q);
      int differ = ra.value == rb.value ? 0 : 1;
      if (q != le::row_quantity::value) {
        for (int i = 0; i < Na; ++i)
          differ += ra.gradient[static_cast<std::size_t>(i)] != rb.gradient[static_cast<std::size_t>(i)];
        differ += rb.gradient[static_cast<std::size_t>(extra_slot)] != 0.0;
      }
      if (q == le::row_quantity::observed_information || q == le::row_quantity::expected_information) {
        const auto Ha = dense_information(ma, ra);
        const auto Hb = dense_information(mb, rb);
        for (int i = 0; i < Na; ++i)
          for (int j = 0; j < Na; ++j)
            differ += Ha[static_cast<std::size_t>(i) * static_cast<std::size_t>(Na) + static_cast<std::size_t>(j)] !=
                      Hb[static_cast<std::size_t>(i) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(j)];
        for (int j = 0; j < Nb; ++j) {
          differ +=
              Hb[static_cast<std::size_t>(extra_slot) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(j)] !=
              0.0;
          differ +=
              Hb[static_cast<std::size_t>(j) * static_cast<std::size_t>(Nb) + static_cast<std::size_t>(extra_slot)] !=
              0.0;
        }
      }
      INFO(std::string(force_union ? "crossed" : "nested"), " quantity ", static_cast<int>(q));
      CHECK(differ == 0);
    }
  }
}

TEST_CASE("engine: refused start terms") {
  le::row_model_spec base = start_reference_spec("free", 0.0);
  base.reduction.recursion.n_start_covariates = 1;
  base.reduction.recursion.start_covariates = {0.5, -0.5};
  base.reduction.recursion.start_terms = {{0, 0, 0}};
  CHECK_NOTHROW((void)le::build_row_model(base, 2, 16));

  // stationary start
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start = le::row_recursion_start::stationary;
    s.reduction.recursion.start_slot = -1;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  // given start
  {
    le::row_model_spec s = start_reference_spec("given_level", 0.0);
    s.reduction.recursion.n_start_covariates = 1;
    s.reduction.recursion.start_covariates = {0.5, -0.5};
    s.reduction.recursion.start_terms = {{0, 0, 0}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  // level 1 with gas
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_terms = {{1, 0, 0}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  // covariate 1 of 1
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_terms = {{0, 1, 0}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  // slot -1
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_terms = {{0, 0, -1}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  // slot = number of local slots
  {
    le::row_model_spec s = base;
    const int n_local = s.n_global + s.group_width;
    s.reduction.recursion.start_terms = {{0, 0, n_local}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  // start_covariates of another length
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_covariates = {0.5, -0.5, 0.1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  // a NaN in start_covariates
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_covariates = {0.5, std::numeric_limits<double>::quiet_NaN()};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  // n_start_covariates 1 without terms
  {
    le::row_model_spec s = start_reference_spec("free", 0.0);
    s.reduction.recursion.n_start_covariates = 1;
    s.reduction.recursion.start_covariates = {0.5, -0.5};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  // start_slot -1 without a term
  {
    le::row_model_spec s = start_reference_spec("free", 0.0);
    s.reduction.recursion.start_slot = -1;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  // regime with a free start and a start term
  {
    le::row_model_spec s =
        regime_k_test::regime_k_spec(3, regime_k_test::read_data("engine_regime_k3_inner_data.csv"));
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slots = {0, 1};
    CHECK_NOTHROW((void)le::build_row_model(s, regime_k_test::poisson_mixture3::n_params, 16));
    s.reduction.recursion.n_start_covariates = 1;
    s.reduction.recursion.start_covariates.assign(static_cast<std::size_t>(s.n_groups), 1.0);
    s.reduction.recursion.start_terms = {{0, 0, 0}};
    CHECK_THROWS_AS((void)le::build_row_model(s, regime_k_test::poisson_mixture3::n_params, 16), std::invalid_argument);
  }
}
