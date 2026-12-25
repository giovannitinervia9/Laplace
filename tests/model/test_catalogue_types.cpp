// Every entry of the catalogue of laws against the type it is made from (laplace/model/make_catalogue_entry.hpp). The list of
// types is written here apart from the one that fills the catalogue, so an entry with the name of another law, or a law
// left out, fails.
#include "refusal_common.hpp"

#include <doctest/doctest.h>

#include <laplace/model/make_catalogue_entry.hpp>

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/beta.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/chisq.hpp>
#include <laplace/distrib/enet.hpp>
#include <laplace/distrib/exponential.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gamma2.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/geometric.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/invgauss.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/laplace2.hpp>
#include <laplace/distrib/logistic.hpp>
#include <laplace/distrib/lognormal1.hpp>
#include <laplace/distrib/lognormal2.hpp>
#include <laplace/distrib/mcp.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/pig.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/powerexp.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/scad.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/skewt.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>
#include <laplace/distrib/vonmises.hpp>
#include <laplace/distrib/weibull.hpp>

#include <string>

namespace lm = laplace::model;
namespace ld = laplace::distrib;

namespace {

template <class D>
struct named_law {
  const char* name;
};

template <class D>
void check_entry(named_law<D> law) {
  CAPTURE(law.name);
  REQUIRE(lm::distrib_catalogue().contains(law.name));
  const lm::distrib_catalogue_entry& e = lm::distrib_catalogue().entry(law.name);
  CHECK(e.name == law.name);
  CHECK((e.kind == lm::distrib_value_kind::continuous) == (D::kind == ld::distrib_kind::continuous));
  REQUIRE(e.parameters.size() == static_cast<std::size_t>(D::n_params));
  for (int j = 0; j < D::n_params; ++j) {
    const lm::distrib_parameter& p = e.parameters[static_cast<std::size_t>(j)];
    const ld::distrib_param_info& q = D::params[j];
    CAPTURE(p.name);
    CHECK(p.name == q.name);
    CHECK(p.lower == q.lower);
    CHECK(p.upper == q.upper);
    CHECK(p.circular == q.circular);
    CHECK(p.continuous_order.value_or(ld::infinitely_smooth) == q.regularity);
    CHECK(p.kinks.size() == static_cast<std::size_t>(q.axis_kinks.count));
    CHECK(p.default_link == lm::default_link_map(q.lower, q.upper, q.circular));
    CHECK_FALSE(p.meaning.empty());
    CHECK(p.location == (j == 0));
    CHECK(p.extent == lm::parameter_extent::one);
  }
  REQUIRE(e.data_fields.size() == static_cast<std::size_t>(ld::distrib_n_data<D>()));
  for (int j = 0; j < ld::distrib_n_data<D>(); ++j)
    CHECK(e.data_fields[static_cast<std::size_t>(j)].name == ld::distrib_data_fields<D>()[j].name);
}

template <class... D>
int check_entries(named_law<D>... laws) {
  (check_entry(laws), ...);
  return static_cast<int>(sizeof...(D));
}

#define LAPLACE_NAMED_LAW(name) \
  named_law<ld::name##_distrib> { #name }

}  // namespace

TEST_CASE("law catalogue: every entry is that of its type") {
  const int count = check_entries(
      LAPLACE_NAMED_LAW(bernoulli), LAPLACE_NAMED_LAW(beta), LAPLACE_NAMED_LAW(betabinom), LAPLACE_NAMED_LAW(binomial),
      LAPLACE_NAMED_LAW(cauchy), LAPLACE_NAMED_LAW(chisq), LAPLACE_NAMED_LAW(enet), LAPLACE_NAMED_LAW(exponential),
      LAPLACE_NAMED_LAW(gamma1), LAPLACE_NAMED_LAW(gamma2), LAPLACE_NAMED_LAW(gaussian1), LAPLACE_NAMED_LAW(gaussian2),
      LAPLACE_NAMED_LAW(gaussian3), LAPLACE_NAMED_LAW(geometric), LAPLACE_NAMED_LAW(gumbel),
      LAPLACE_NAMED_LAW(invgauss), LAPLACE_NAMED_LAW(laplace1), LAPLACE_NAMED_LAW(laplace2),
      LAPLACE_NAMED_LAW(logistic), LAPLACE_NAMED_LAW(lognormal1), LAPLACE_NAMED_LAW(lognormal2),
      named_law<ld::mcp_distrib<>>{"mcp"}, LAPLACE_NAMED_LAW(negbin1), LAPLACE_NAMED_LAW(negbin2),
      LAPLACE_NAMED_LAW(pig), LAPLACE_NAMED_LAW(poisson), LAPLACE_NAMED_LAW(powerexp), LAPLACE_NAMED_LAW(pseudohuber),
      named_law<ld::scad_distrib<>>{"scad"}, LAPLACE_NAMED_LAW(skewnormal), LAPLACE_NAMED_LAW(skewt),
      LAPLACE_NAMED_LAW(student_t1), LAPLACE_NAMED_LAW(student_t2), LAPLACE_NAMED_LAW(vonmises),
      LAPLACE_NAMED_LAW(weibull));
  int scalar_laws = 0;
  for (const std::string& name : lm::distrib_catalogue().names())
    scalar_laws += lm::distrib_catalogue().entry(name).vector ? 0 : 1;
  CHECK(count == scalar_laws);
}

TEST_CASE("law catalogue: meanings that are not those of the parameters are refused") {
  const std::string text = "the meanings given for the law `g` are not those of its parameters";
  const auto make = [](const lm::parameter_meanings& m) { lm::make_catalogue_entry<ld::gaussian1_distrib>("g", m); };
  check_refused(lm::model_error_code::missing_statement, "", text, [&] { make({{"mu", "mean"}}); });
  check_refused(lm::model_error_code::missing_statement, "", text, [&] { make({{"sigma", "a"}, {"mu", "b"}}); });
}
