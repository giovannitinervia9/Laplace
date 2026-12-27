// The description of the ordinal law: its parameters, meanings, links, refusals and canonical text.
#include <doctest/doctest.h>

#include "new_rows_common.hpp"

#include <laplace/model/description.hpp>
#include <laplace/model/distrib_catalogue.hpp>

#include <string>
#include <vector>

using namespace new_rows_test;

namespace {

labels meanings_of(lm::ordinal_options o, const labels& categories) {
  labels out;
  for (const lm::described_parameter& p : lm::described_parameters(lm::ordinal_distrib(std::move(o)), categories))
    out.push_back(p.meaning);
  return out;
}

template <class Call>
void check_refused_call(Call&& call, code expected, const std::string& text) {
  try {
    (void)call();
  } catch (const lm::model_error& error) {
    CHECK(static_cast<int>(error.code()) == static_cast<int>(expected));
    CHECK(std::string(error.what()) == text);
    return;
  }
  FAIL_CHECK("nothing was refused; expected: " << text);
}

}  // namespace

TEST_CASE("ordinal description: names, bare names and links") {
  const auto params = lm::described_parameters(lm::ordinal_distrib(), {"a", "b", "c", "d"});
  REQUIRE(params.size() == 3);
  for (std::size_t k = 0; k < 3; ++k) {
    CHECK(params[k].name == "mu[" + std::to_string(k + 1) + "]");
    CHECK(params[k].bare_name == "mu");
    CHECK(params[k].on_link_scale);
    CHECK(params[k].default_link == lm::logit_map());
  }

  for (const lm::map_description& link :
       {lm::logit_map(), lm::probit_map(), lm::cauchit_map(), lm::cloglog_map(), lm::loglog_map()}) {
    const auto with_link = lm::described_parameters(lm::ordinal_distrib({.link = link}), {"low", "mid", "high"});
    REQUIRE(with_link.size() == 2);
    CHECK(with_link[0].default_link == link);
    CHECK(with_link[1].default_link == link);
  }
}

TEST_CASE("ordinal description: meanings of the three comparison types and reverse") {
  const labels cats{"low", "mid", "high"};
  CHECK(meanings_of({.type = lm::ordinal_comparison::cumulative, .reverse = false}, cats) ==
        labels{"P(response <= low)", "P(response <= mid)"});
  CHECK(meanings_of({.type = lm::ordinal_comparison::cumulative, .reverse = true}, cats) ==
        labels{"P(response > low)", "P(response > mid)"});
  CHECK(meanings_of({.type = lm::ordinal_comparison::adjacent, .reverse = false}, cats) ==
        labels{"P(response = low | low or mid)", "P(response = mid | mid or high)"});
  CHECK(meanings_of({.type = lm::ordinal_comparison::adjacent, .reverse = true}, cats) ==
        labels{"P(response = mid | low or mid)", "P(response = high | mid or high)"});
  CHECK(meanings_of({.type = lm::ordinal_comparison::sequential, .reverse = false}, cats) ==
        labels{"P(response = low | low or higher)", "P(response = mid | mid or higher)"});
  CHECK(meanings_of({.type = lm::ordinal_comparison::sequential, .reverse = true}, cats) ==
        labels{"P(response > low | low or higher)", "P(response > mid | mid or higher)"});
}

TEST_CASE("ordinal description: refusals of comparison_parameters and of another law with ordinal options") {
  lm::distrib_description with_ref = lm::ordinal_distrib();
  with_ref.reference = "low";
  check_refused_call([&] { return lm::described_parameters(with_ref, {"low", "mid", "high"}); }, code::not_applicable,
                     "the categories of `ordinal` are ordered, so it takes no reference");

  check_refused_call([] { return lm::described_parameters(lm::ordinal_distrib(), {"only"}); }, code::length_mismatch, "`ordinal` needs at least two categories, and the response has 1");

  check_refused_call(
      [] { return lm::described_parameters(lm::ordinal_distrib({.link = lm::log_map()}), {"low", "high"}); },
      code::not_applicable, "`ordinal` has the links `logit`, `probit`, `cauchit`, `cloglog` and `loglog`, not `log`");

  lm::distrib_description other = lm::named_distrib("gaussian1");
  other.ordinal = lm::ordinal_options{};
  check_refused_call([&] { return lm::described_parameters(other); }, code::not_applicable,
                     "`gaussian1` is not the ordinal law, so it takes no comparison of ordered categories");
}

TEST_CASE("ordinal description: text and equality of options") {
  const lm::ordinal_options plain{};
  const lm::ordinal_options same{.type = lm::ordinal_comparison::cumulative, .link = lm::logit_map(), .reverse = false};
  const lm::ordinal_options other_type{.type = lm::ordinal_comparison::adjacent};
  const lm::ordinal_options other_link{.link = lm::probit_map()};
  const lm::ordinal_options reversed{.type = lm::ordinal_comparison::sequential, .link = lm::cloglog_map(), .reverse = true};
  CHECK(plain == same);
  CHECK(plain != other_type);
  CHECK(plain != other_link);
  CHECK(plain != reversed);

  const std::string t_plain = lm::description_text(with_law("g", lm::ordinal_distrib(plain)));
  CHECK(t_plain.find("\"ordinal\"") != std::string::npos);
  CHECK(t_plain.find("\"type\": \"cumulative\"") != std::string::npos);
  CHECK(t_plain.find("\"link\":") != std::string::npos);
  CHECK(t_plain.find("\"name\": \"logit\"") != std::string::npos);
  CHECK(t_plain.find("\"reverse\"") == std::string::npos);

  const std::string t_rev = lm::description_text(with_law("g", lm::ordinal_distrib(reversed)));
  CHECK(t_rev.find("\"ordinal\"") != std::string::npos);
  CHECK(t_rev.find("\"type\": \"sequential\"") != std::string::npos);
  CHECK(t_rev.find("\"name\": \"cloglog\"") != std::string::npos);
  CHECK(t_rev.find("\"reverse\": true") != std::string::npos);

  for (const lm::ordinal_options& o : {plain, other_type, other_link, reversed}) {
    const lm::model_description m = with_law("g", lm::ordinal_distrib(o));
    CHECK(lm::description_from_text(lm::description_text(m)) == m);
  }
}
