// Refusal tests of description_from_text() and fit_options_from_text() (laplace/model/description.hpp).
#include <doctest/doctest.h>

#include "description_models.hpp"

#include <fstream>
#include <sstream>
#include <string>

#ifndef LAPLACE_TEST_MODEL_DIR
#error "LAPLACE_TEST_MODEL_DIR must point to tests/data/model"
#endif

using namespace model_description_test;

namespace {

template <class F>
std::string refusal_message(F&& call) {
  try {
    std::forward<F>(call)();
  } catch (const lm::model_error& error) {
    CHECK(error.code() == lm::model_error_code::invalid_text);
    return error.what();
  }
  FAIL("nothing was refused");
  return {};
}

std::string read_file_text(const std::string& path) {
  std::ifstream file(path);
  REQUIRE(file.is_open());
  std::ostringstream ss;
  ss << file.rdbuf();
  return ss.str();
}

}  // namespace

TEST_CASE("description reader refusals: unknown members") {
  {
    const std::string msg = refusal_message([] { lm::description_from_text(R"json({"format": 1, "bogus": 1})json"); });
    CHECK(contains(msg, "bogus"));
    CHECK(contains(msg, "the text"));
    CHECK(contains(msg, "parameters"));
  }
  {
    const std::string msg = refusal_message(
        [] { lm::description_from_text(R"json({"format": 1, "parameters": {"mu": {"term": []}}})json"); });
    CHECK(contains(msg, "term"));
    CHECK(contains(msg, "`parameters.mu`"));
    CHECK(contains(msg, "terms"));
  }
  {
    const std::string msg = refusal_message([] {
      lm::description_from_text(
          R"json({"format": 1, "parameters": {"mu": {"terms": [{"kind": "intercept"}, {"kind": "offset", "column": "x", "bogus": 1}]}}})json");
    });
    CHECK(contains(msg, "bogus"));
    CHECK(contains(msg, "`parameters.mu.terms[1]`"));
    CHECK(contains(msg, "column"));
  }
}

TEST_CASE("description reader refusals: wrong types") {
  {
    const std::string msg = refusal_message(
        [] { lm::description_from_text(R"json({"format": 1, "response": {"columns": "y"}})json"); });
    CHECK(contains(msg, "`response.columns`"));
    CHECK(contains(msg, "an array"));
    CHECK(contains(msg, "a text"));
  }
  {
    const std::string msg = refusal_message(
        [] { lm::description_from_text(R"json({"format": 1, "response": {"distrib": {"name": 42}}})json"); });
    CHECK(contains(msg, "`response.distrib.name`"));
    CHECK(contains(msg, "a text"));
    CHECK(contains(msg, "a number"));
  }
  {
    const std::string msg = refusal_message([] {
      lm::description_from_text(
          R"json({"format": 1, "parameters": {"mu": {"terms": [{"kind": "smooth", "column": "x", "dimension": 2.5}]}}})json");
    });
    CHECK(contains(msg, "dimension"));
  }
  {
    const std::string msg = refusal_message([] {
      lm::description_from_text(
          R"json({"format": 1, "response": {"distrib": {"name": "gaussian1", "parameters": {"mu": {"state": "hold", "value": NaN}}}}})json");
    });
    CHECK(contains(msg, "not JSON"));
  }
  {
    const std::string msg = refusal_message([] {
      lm::description_from_text(
          R"json({"format": 1, "response": {"distrib": {"name": "gaussian1", "parameters": {"mu": {"state": "hold", "value": Infinity}}}}})json");
    });
    CHECK(contains(msg, "not JSON"));
  }
  {
    const std::string msg = refusal_message([] {
      lm::description_from_text(
          R"json({"format": 1, "response": {"distrib": {"name": "gaussian1", "parameters": {"mu": {"state": "hold", "value": "Inf"}}}}})json");
    });
    CHECK(contains(msg, "\"inf\""));
    CHECK(contains(msg, "\"-inf\""));
  }
}

TEST_CASE("description reader refusals: unknown enumerators and term kinds") {
  {
    const std::string msg = refusal_message([] {
      lm::description_from_text(
          R"json({"format": 1, "parameters": {"mu": {"terms": [{"kind": "intercept", "role": "fixed"}]}}})json");
    });
    CHECK(contains(msg, "fixed"));
    CHECK(contains(msg, "integrated"));
  }
  {
    const std::string msg = refusal_message([] {
      lm::description_from_text(
          R"json({"format": 1, "parameters": {"mu": {"terms": [{"kind": "unknown_term"}]}}})json");
    });
    CHECK(contains(msg, "unknown_term"));
    CHECK(contains(msg, "score_driven"));
  }
}

TEST_CASE("description reader refusals: missing members and unsupported formats") {
  {
    const std::string msg = refusal_message([] { lm::description_from_text(R"json({})json"); });
    CHECK(contains(msg, "format"));
    CHECK(contains(msg, "missing"));
  }
  {
    const std::string msg = refusal_message(
        [] { lm::description_from_text(R"json({"format": 1, "response": {"distrib": {}}})json"); });
    CHECK(contains(msg, "`response.distrib`"));
    CHECK(contains(msg, "`name`"));
    CHECK(contains(msg, "missing"));
  }
  {
    const std::string msg = refusal_message(
        [] { lm::description_from_text(R"json({"format": 1, "parameters": {"mu": {"terms": [{}]}}})json"); });
    CHECK(contains(msg, "`kind`"));
    CHECK(contains(msg, "missing"));
  }
  {
    const std::string msg = refusal_message([] { lm::description_from_text(R"json({"format": 2})json"); });
    CHECK(contains(msg, "the format 2 is newer than 1, the newest that this library reads"));
  }
  {
    const std::string msg = refusal_message([] { lm::description_from_text(R"json({"format": 0})json"); });
    CHECK(contains(msg, "format"));
    CHECK(contains(msg, "0"));
  }
}

TEST_CASE("description reader refusals: contradictory and duplicate entries") {
  {
    const std::string msg = refusal_message([] {
      lm::description_from_text(
          R"json({"format": 1, "response": {"distrib": {"name": "gaussian1", "parameters": {"mu": {"state": "hold", "value": 1, "values": [1]}}}}})json");
    });
    CHECK(contains(msg, "value"));
    CHECK(contains(msg, "values"));
  }
  {
    const std::string msg = refusal_message([] {
      lm::description_from_text(
          R"json({"format": 1, "transitions": [{"from": 1, "to": 2, "terms": []}, {"from": 1, "to": 2, "terms": []}]})json");
    });
    CHECK(contains(msg, "1"));
    CHECK(contains(msg, "2"));
  }
  {
    const std::string msg = refusal_message(
        [] { lm::description_from_text(R"json({"format": 1, "parameters": {"mu": {"components": {"0": {}}}}})json"); });
    CHECK(contains(msg, "0"));
  }
}

TEST_CASE("description reader refusals: texts that are not JSON") {
  {
    const std::string msg = refusal_message([] { lm::description_from_text(""); });
    CHECK(contains(msg, "not JSON"));
  }
  {
    const std::string additive = read_file_text(std::string(LAPLACE_TEST_MODEL_DIR) + "/additive.json");
    REQUIRE(additive.size() > 2);
    for (std::size_t k = 1; k + 2 <= additive.size(); ++k) {
      CAPTURE(k);
      const std::string cut = additive.substr(0, k);
      const std::string msg = refusal_message([&] { lm::description_from_text(cut); });
      CHECK(contains(msg, "not JSON"));
    }
  }
  {
    const std::string msg = refusal_message([] { lm::description_from_text(R"json({"format": 1,})json"); });
    CHECK(contains(msg, "not JSON"));
  }
  {
    const std::string msg = refusal_message([] { lm::description_from_text("{\n  \"format\": 1\n} x"); });
    CHECK(contains(msg, "line 3, column 3"));
    CHECK(contains(msg, "text after the end"));
  }
  {
    const std::string invalid_utf8 = std::string("{\"format\": 1, \"weights\": \"") + '\xff' + "\"}";
    const std::string msg = refusal_message([&] { lm::description_from_text(invalid_utf8); });
    CHECK(contains(msg, "not JSON"));
  }
  {
    const std::string deep = std::string(65, '[') + std::string(65, ']');
    const std::string msg = refusal_message([&] { lm::description_from_text(deep); });
    CHECK(contains(msg, "not JSON"));
  }
}

TEST_CASE("description reader refusals: extra member appended to every valid text") {
  for (const auto& [name, make] : all_models()) {
    CAPTURE(name);
    std::string text = lm::description_text(make());
    const std::size_t pos = text.rfind('}');
    REQUIRE(pos != std::string::npos);
    text.replace(pos, 1, ", \"extra\": 1}");
    const std::string msg = refusal_message([&] { lm::description_from_text(text); });
    CHECK(contains(msg, "extra"));
  }
  {
    std::string text = lm::fit_options_text(lm::fit_options{});
    const std::size_t pos = text.rfind('}');
    REQUIRE(pos != std::string::npos);
    text.replace(pos, 1, ", \"extra\": 1}");
    const std::string msg = refusal_message([&] { lm::fit_options_from_text(text); });
    CHECK(contains(msg, "extra"));
  }
}
