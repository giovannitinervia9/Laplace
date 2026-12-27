// hidden_chain_distrib_list: the inner passes give the same bytes as those of a recursive_distrib_list, on the scalar route
// (regime2) and on the vector route (regime); what the list refuses, and its capabilities.
#include "hidden_chain_list_common.hpp"

#include <laplace/engine/law_operations.hpp>

#include <stdexcept>

extern template const laplace::engine::law_operations&
laplace::engine::law_operations_on<regime_test::regime_distribs>();

namespace {
using namespace hidden_chain_test;
using le::row_quantity;
using regime_test::regime_distribs;

int assembly_size(const le::row_model& m, row_quantity q) {
  if (q == row_quantity::value) return 1;
  return 1 + m.n_coordinates() + (q == row_quantity::observed_information ? m.view.information_size : 0);
}

template <class D>
std::vector<double> scalar_pass(const le::row_model& m, const D& law, row_quantity q) {
  const device_vector acc("acc", assembly_size(m, q));
  lr::assemble_recursive_at<D, 4>(m, law, coordinates(m.n_coordinates()), q, acc);
  return host(acc);
}

template <class D>
std::vector<double> vector_pass(const le::row_model& m, const D& law, row_quantity q) {
  const device_vector acc("acc", assembly_size(m, q));
  lr::assemble_recursive_vector_at<D, 3>(m, law, coordinates(m.n_coordinates()), q, acc);
  return host(acc);
}

const std::vector<row_quantity> quantities = {row_quantity::value, row_quantity::gradient,
                                              row_quantity::observed_information};

std::string refusal(const le::row_model& m, row_quantity q) {
  try {
    (void)outer4_test::run_list<regime_distribs>(m, std::vector<double>(static_cast<std::size_t>(m.n_coordinates()), 0.1),
                                                 q);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}
}  // namespace

TEST_CASE("engine hidden chain list: the inner passes of regime2 give the bytes of a recursive_distrib_list") {
  const le::row_model m = le::build_row_model(regime_test::regime_reference_spec(), poisson_mixture::n_params);
  REQUIRE(m.view.R == 4);
  for (const auto q : quantities)
    check_same("regime2, quantity " + std::to_string(static_cast<int>(q)), scalar_pass(m, poisson_mixture{}, q),
               scalar_pass(m, poisson_chain{}, q));
}

TEST_CASE("engine hidden chain list: the inner passes of regime give the bytes of a recursive_distrib_list") {
  const le::row_model m = le::build_row_model(regime_k_test::regime2_vector_spec(), poisson_mixture::n_params);
  REQUIRE(m.view.R == 3);
  for (const auto q : quantities)
    check_same("regime, quantity " + std::to_string(static_cast<int>(q)), vector_pass(m, poisson_mixture{}, q),
               vector_pass(m, poisson_chain{}, q));
}

TEST_CASE("engine hidden chain list: what it does not compile is refused") {
  le::row_model_spec s = regime_test::regime_reference_spec();
  s.reduction.recursion.step = static_cast<int>(le::recursion_step_kind::gas);
  const le::row_model gas = le::build_row_model(s, poisson_mixture::n_params);
  const std::string text = "not compiled for a hidden_chain_distrib_list: name the distribs in a recursive_distrib_list";
  CHECK(refusal(gas, row_quantity::value).find(text) != std::string::npos);
  CHECK(refusal(gas, row_quantity::observed_information).find(text) != std::string::npos);
  const le::row_model chain = le::build_row_model(regime_test::regime_reference_spec(), poisson_mixture::n_params);
  CHECK(refusal(chain, row_quantity::value).empty());
  CHECK(refusal(chain, row_quantity::expected_information).find("no expected information in closed form") !=
        std::string::npos);
  le::row_model few = le::build_row_model(regime_k_test::regime2_vector_spec(), poisson_mixture::n_params);
  few.view.R = 1;  // below the number of states
  CHECK(refusal(few, row_quantity::value).find("from K linear predictors on") != std::string::npos);
}

TEST_CASE("engine hidden chain list: the capabilities of its table") {
  const le::law_capabilities c = le::law_operations_on<regime_distribs>().capabilities(0);
  CHECK(c.hidden_states == 2);
  CHECK(!c.score_recursion);
}
