// What each kind of list compiles for a law, the arithmetic and the texts of law_capabilities, and what a built model
// needs. No kernel is compiled here for the lists of the table: the questions are about types.
#include "latent_class_common.hpp"
#include "law_table_common.hpp"
#include "multi_smooth_models.hpp"
#include "vector_unit_common.hpp"

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/poisson.hpp>

namespace {
using namespace law_table_test;
using le::law_capabilities;
using normal = ld::gaussian1_distrib;
using poisson = ld::poisson_distrib;
using censored_normal = ld::censored_distrib<normal>;
template <int K>
using mixture = ld::finite_mixture_distrib<normal, K>;
using vector_normal = vector_unit_test::mvg1_t;

template <template <class...> class List, class D>
constexpr law_capabilities in = le::detail_law::capabilities_in<List<D>, D>();

constexpr law_capabilities plain{.rows = true, .third_cumulant = true};
constexpr law_capabilities plain_vector{
    .rows = true, .smooth_of_value = true, .vector_response = true, .third_cumulant = true};

constexpr law_capabilities with(law_capabilities c, bool law_capabilities::*part) {
  c.*part = true;
  return c;
}
constexpr law_capabilities with(law_capabilities c, int law_capabilities::*part, int K) {
  c.*part = K;
  return c;
}

std::string error_text(const law_capabilities& needed, const law_capabilities& compiled) {
  return le::law_capability_error("f", 2, needed, compiled).what();
}
}  // namespace

TEST_CASE("engine law capabilities: what each kind of list compiles") {
  static_assert(in<le::distrib_list, normal> == plain);
  static_assert(in<le::distrib_list, poisson> == plain);
  static_assert(in<le::distrib_list, mixture<3>> == plain);
  static_assert(in<le::smooth_distrib_list, poisson> == with(plain, &law_capabilities::smooth_of_value));
  static_assert(in<le::response_distrib_list, normal> == with(plain, &law_capabilities::response_through_node));
  static_assert(in<le::response_distrib_list, poisson> == plain);          // discrete
  static_assert(in<le::response_distrib_list, censored_normal> == plain);  // its data field is on the response's scale
  constexpr auto recursion = with(plain, &law_capabilities::score_recursion);
  static_assert(in<le::recursive_distrib_list, normal> == recursion);
  static_assert(in<le::recursive_distrib_list, mixture<2>> == with(recursion, &law_capabilities::hidden_states, 2));
  static_assert(in<le::recursive_distrib_list, mixture<4>> == with(recursion, &law_capabilities::hidden_states, 4));
  static_assert(in<le::recursive_distrib_list, mixture<5>> == recursion);  // a chain has at most 4 states
  static_assert(in<le::hidden_chain_distrib_list, mixture<2>> == with(plain, &law_capabilities::hidden_states, 2));
  static_assert(in<le::hidden_chain_distrib_list, mixture<4>> == with(plain, &law_capabilities::hidden_states, 4));
  static_assert(in<le::latent_class_distrib_list, mixture<5>> == with(plain, &law_capabilities::latent_classes, 5));
  static_assert(in<le::latent_class_distrib_list, normal> == plain);
  static_assert(in<le::distrib_list, vector_normal> == plain_vector);
  static_assert(in<le::response_distrib_list, vector_normal> == plain_vector);

  // the table answers for each law of a list
  const auto& law = le::law_operations_on<engine_test::engine_distribs>();
  CHECK(law.n_laws() >= 2);
  CHECK(law.capabilities(1) == plain);
  CHECK(law.law_type(0) == typeid(normal));
  CHECK_THROWS_AS(law.capabilities(law.n_laws()), std::out_of_range);
  CHECK_THROWS_AS(law.capabilities(-1), std::out_of_range);
  CHECK_THROWS_AS(law.law_type(law.n_laws()), std::out_of_range);
}

TEST_CASE("engine law capabilities: cover, union and texts") {
  const law_capabilities three{.hidden_states = 3}, two{.hidden_states = 2};
  CHECK(le::law_capabilities_cover(plain, {}));
  CHECK(le::law_capabilities_cover(plain, plain));
  CHECK(!le::law_capabilities_cover({}, plain));
  CHECK(le::law_capabilities_cover(three, three));
  CHECK(!le::law_capabilities_cover(three, two));  // the numbers are exact
  CHECK(!le::law_capabilities_cover(plain, three));
  for (auto part : {&law_capabilities::rows, &law_capabilities::smooth_of_value, &law_capabilities::response_through_node,
                    &law_capabilities::score_recursion, &law_capabilities::vector_response,
                    &law_capabilities::third_cumulant}) {
    const auto one = with({}, part);
    CHECK(!le::law_capabilities_cover({}, one));
    CHECK(le::law_capabilities_cover(one, one));
    CHECK((law_capabilities{} | one) == one);
    CHECK((one | law_capabilities{}) == one);
  }
  constexpr auto joined = plain | with({}, &law_capabilities::score_recursion);  // usable in if constexpr
  static_assert(joined.score_recursion && le::law_capabilities_cover(joined, plain));
  const law_capabilities all{true, true, true, true, 3, 3, true, true};
  CHECK((plain | three) == with(plain, &law_capabilities::hidden_states, 3));
  CHECK(le::law_capabilities_text(all) ==
        "plain rows, a smooth of a value, a response through a node, a score-driven recursion, a hidden chain of 3 states, "
        "3 latent classes per group, a vector response, a third cumulant");
  CHECK(le::law_capabilities_text({}) == "nothing");

  CHECK(error_text(three, two) ==
        "f: the model needs a hidden chain of 3 states, which is not compiled for its law (law 2 of the table, compiled "
        "for: a hidden chain of 2 states); attach law_operations_on() with a hidden_chain_distrib_list or a "
        "recursive_distrib_list of a "
        "finite_mixture_distrib of 3 components, alone or joined with other lists");
  CHECK(error_text({.latent_classes = 4}, plain) ==
        "f: the model needs 4 latent classes per group, which is not compiled for its law (law 2 of the table, compiled "
        "for: plain rows, a third cumulant); attach law_operations_on() with a latent_class_distrib_list of a "
        "finite_mixture_distrib of 4 components, alone or joined with other lists");
  const le::law_capability_error e("f", 0, three, two);
  CHECK(e.needed() == three);
  CHECK(e.compiled() == two);
}

TEST_CASE("engine law capabilities: what a built model needs") {
  const law_capabilities rows_only{.rows = true};
  CHECK(le::required_capabilities(le::build_row_model(engine_test::gauss_spec(40, 4, 3u), 2)) == rows_only);
  const auto smooth = multi_smooth_test::make_model("one", 60, 4, 21u);
  CHECK(le::required_capabilities(le::build_row_model(smooth.spec, 2)) ==
        with(rows_only, &law_capabilities::smooth_of_value));
  using p2 = latent_class_test::p2_mixture;
  CHECK(le::required_capabilities(le::build_row_model(latent_class_test::latent_reference_spec("p2"), p2::n_params)) ==
        with(rows_only, &law_capabilities::latent_classes, p2::n_components));
}
