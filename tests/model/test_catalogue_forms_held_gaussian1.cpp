// gaussian1 with its standard deviation held, in the plain and in the windowed form.
#include "catalogue_form_held.hpp"

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::gaussian1_distrib;
constexpr int sigma = ld::coord_of<D>("sigma");

small_model mean_model() {
  return log_mean_model(200, 10, 71, [](auto& r, double mu) { return mu + 0.8 * r.norm(); });
}
}  // namespace

TEST_CASE("compiled forms: gaussian1 with a held standard deviation") {
  check_held(ld::fixed<sigma>(D{0.0, 1.0}, 0.8), lm::named_distrib("gaussian1").hold("sigma", 0.8), {}, mean_model(),
             "sigma", 0.8);
}

TEST_CASE("compiled forms: another held value is seen by the comparison") {
  const auto none = [](auto&) {};
  const auto held = ld::fixed<sigma>(D{0.0, 1.0}, 0.8);
  const law_case a = list_case(held, mean_model());
  const law_case b = catalogue_case(lm::named_distrib("gaussian1").hold("sigma", 0.81), {}, held_by_offset(mean_model(), 0.81));
  CHECK(largest_difference("another value", criterion<le::distrib_list<std::remove_const_t<decltype(held)>>>(a, none),
                           criterion<le::law_table>(b, none)) > 1e-4);
}

TEST_CASE("compiled forms: gaussian1 in a window per row with a held standard deviation") {
  small_model a = mean_model();
  for (double& y : a.spec.y) y = std::max(y, 0.0);
  write_window(a.spec, {});
  for (std::size_t i = 0; i < a.spec.y.size(); i += 5) a.spec.data_column[2][i] = a.spec.y[i] + 0.5;
  check_held(ld::censored(ld::unit_truncated(ld::fixed<sigma>(D{0.0, 1.0}, 0.8))),
             lm::named_distrib("gaussian1").hold("sigma", 0.8), {.windowed = true}, a, "sigma", 0.8);
}
