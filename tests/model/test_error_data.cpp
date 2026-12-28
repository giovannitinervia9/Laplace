// Checks that every code of errors, certificates and remarks matches the manual, and tests error data on refusals.
#include "plan_common.hpp"

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace lm = laplace::model;
using code = lm::model_error_code;

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  REQUIRE_MESSAGE(in.good(), path.string());
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void collect_matches(const std::string& text, const std::regex& pattern, std::set<std::string>& out) {
  for (std::sregex_iterator it(text.begin(), text.end(), pattern), end; it != end; ++it) out.insert((*it)[1].str());
}

std::string function_body(const std::string& source, const std::string& signature) {
  const std::size_t start = source.find(signature);
  REQUIRE(start != std::string::npos);
  std::size_t pos = start;
  while (pos < source.size()) {
    const std::size_t nl = source.find('\n', pos);
    const std::size_t end = nl == std::string::npos ? source.size() : nl;
    const std::size_t len = end > pos && source[end - 1] == '\r' ? end - pos - 1 : end - pos;
    if (len == 1 && source[pos] == '}') return source.substr(start, end - start);
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }
  FAIL("end of function not found: " << signature);
  return {};
}

std::vector<std::string> missing_parts_of(const lm::distrib_description& law,
                                          const lm::compiled_form_request& request = {}) {
  try {
    (void)lm::find_compiled_form(law, request);
  } catch (const lm::model_error& e) {
    CHECK(e.code() == code::not_compiled);
    return e.place().missing_parts;
  }
  FAIL_CHECK("nothing was refused for " << law.name);
  return {};
}

void check_capacity(const lm::model_description& m, const lm::data_table& data, bool with_plan,
                    const std::string& expected_sentence_part, const char* counted, double needed, double limit) {
  try {
    if (with_plan)
      (void)plan_test::plan_of(m, data);
    else
      (void)lm::validate(m, data);
  } catch (const lm::model_validation_error& error) {
    REQUIRE(error.errors().size() == 1);
    const lm::model_error& e = error.errors().front();
    CHECK(e.code() == code::capacity_exceeded);
    CHECK(e.sentence().find(expected_sentence_part) != std::string::npos);
    CHECK(e.place().capacity.counted == counted);
    CHECK(e.place().capacity.needed == needed);
    CHECK(e.place().capacity.limit == limit);
    return;
  }
  FAIL_CHECK("nothing was refused; expected: " << expected_sentence_part);
}

}  // namespace

TEST_CASE("error data: every code is in the manual, and the manual has no other") {
  const std::filesystem::path root = std::filesystem::path(LAPLACE_REFERENCE_DIR) / "../../..";
  const std::string manual_text = read_text(root / "docs/manual/pages/model_error_codes.dox");

  std::set<std::string> manual;
  for (std::size_t pos = 0; pos < manual_text.size();) {
    const std::size_t nl = manual_text.find('\n', pos);
    const std::size_t end = nl == std::string::npos ? manual_text.size() : nl;
    const std::string line = manual_text.substr(pos, end - pos);
    if (line.starts_with("| `")) {
      const std::size_t close = line.find('`', 3);
      REQUIRE(close != std::string::npos);
      manual.insert(line.substr(3, close - 3));
    }
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }
  CHECK(manual.size() > 70);

  std::vector<std::pair<std::filesystem::path, std::string>> sources;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(root / "src/model")) {
    if (!entry.is_regular_file()) continue;
    const auto ext = entry.path().extension();
    if (ext != ".cpp" && ext != ".hpp") continue;
    sources.emplace_back(entry.path(), read_text(entry.path()));
  }
  const std::filesystem::path copula_header = root / "include/laplace/model/register_copula.hpp";
  sources.emplace_back(copula_header, read_text(copula_header));

  const std::regex re_capacity(R"re(exceeded_capacity\("(\w+)")re");
  const std::regex re_remark(R"re(remark\("(\w+)")re");
  const std::regex re_reason(R"re(reason_code = "(\w+)")re");
  const std::regex re_missing_field(R"re(\.missing_parts = \{"(\w+)"\})re");
  const std::regex re_argument(R"re((?:say\(\w+,|beyond\(|check_limit\(c,)\s*"([a-z_]+)")re");
  const std::regex re_code_literal(R"re("([a-z]+(?:_[a-z]+)*)")re");

  std::set<std::string> found;
  std::string all_sources;
  for (const auto& [path, text] : sources) {
    all_sources += text;
    all_sources.push_back('\n');
    collect_matches(text, re_capacity, found);
    collect_matches(text, re_remark, found);
    collect_matches(text, re_reason, found);
    collect_matches(text, re_missing_field, found);
    collect_matches(text, re_argument, found);
    if (path.filename() == "compiled_forms.cpp") {
      const std::string body = function_body(text, "missing_parts(const distrib_compiled_form&");
      collect_matches(body, re_code_literal, found);
    }
  }

  for (const std::string& item : found) {
    if (!manual.contains(item)) FAIL_CHECK("code not in manual: " << item);
  }
  for (const std::string& item : manual) {
    const std::string quoted = "\"" + item + "\"";
    if (all_sources.find(quoted) == std::string::npos) FAIL_CHECK("manual code not in sources: " << item);
  }
}

TEST_CASE("error data: the parts that no compiled form has") {
  const plan_test::catalogue_guard guard;
  using texts = std::vector<std::string>;

  CHECK(missing_parts_of(lm::named_distrib("gumbel")) == texts{"law"});

  plan_test::enter_form(lm::named_distrib("poisson"), false, {.rows = true});
  CHECK(missing_parts_of(lm::named_distrib("poisson").truncated({.from = 0.0, .to = 10.0}).inflated_at(0)) ==
        texts{"truncated", "inflated"});

  plan_test::enter_form(lm::named_distrib("negbin2"), false, {.rows = true, .third_cumulant = true});
  CHECK(missing_parts_of(lm::named_distrib("negbin2"), {.capabilities = {.rows = true, .score_recursion = true}}) ==
        texts{"score_recursion"});

  plan_test::enter_form(lm::named_distrib("gamma1"), false, {.rows = true});
  plan_test::enter_form(lm::named_distrib("gamma1").adjusted_at(0), false, {.rows = true});
  CHECK(missing_parts_of(lm::named_distrib("gamma1").inflated_at(2.0).adjusted_at(0)) == texts{"inflated"});

  plan_test::enter_form(lm::named_distrib("poisson").latent_classes(2, {.by = "g"}), false,
                        {.rows = true, .latent_classes = 2});
  CHECK(missing_parts_of(lm::named_distrib("poisson").latent_classes(3, {.by = "g"})) ==
        texts{"components", "latent_classes"});

  plan_test::enter_form(lm::mvgaussian_distrib(), false, {.rows = true, .vector_response = true});
  CHECK(missing_parts_of(lm::mvgaussian_distrib(lm::unstructured_structure())) == texts{"structure"});
}

TEST_CASE("error data: what is counted against a limit") {
  using namespace validate_test;
  const lm::data_table data = small_table();

  {
    lm::distrib_description law = lm::named_distrib("poisson");
    for (int k = 0; k < 7; ++k) law.inflated_at(k);
    check_capacity(with_law("count", law), data, false, "7 points of mass and the engine holds 6", "mass_points", 7.0,
                   6.0);
  }

  check_capacity(with_law("y", lm::named_distrib("gaussian1").mixture(7)), data, false,
                 "7 components and the engine holds 6", "components", 7.0, 6.0);

  {
    lm::model_description m = with_law("y", lm::named_distrib("gaussian1").hidden_states(2, {.order = "x"}));
    m.parameter("mu").per_component() = lm::intercept_term();
    m.parameter("sigma").per_component() = lm::intercept_term();
    check_capacity(m, data, true, "5 linear predictors and a chain of 2 states holds 4", "linear_predictors", 5.0, 4.0);
  }

  {
    lm::term_sum sum = lm::linear_term("x");
    for (int k = 1; k <= 7; ++k)
      sum = sum + lm::formula_term("exp(-" + std::to_string(k) + " * p * x)", {{"p", lm::intercept_term()}});
    check_capacity(gaussian(sum), data, true, "9 nodes and the engine holds 8", "nodes", 9.0, 8.0);
  }

  {
    lm::data_table grouped = small_table();
    lm::term_sum sum = lm::intercept_term();
    for (int k = 1; k <= 5; ++k) {
      const std::string name = "g" + std::to_string(k);
      grouped.add_factor(name, codes{0, 0, 1, 1, 2, 2}, labels{"a", "b", "c"});
      sum = sum + lm::random_term(name);
    }
    check_capacity(gaussian(sum), grouped, false, "5 groupings and the engine holds 4", "groupings", 5.0, 4.0);
  }

  {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    auto f = m.score_driven("f", {.order = "day", .series = "g"});
    f.level("mu");
    f.level("sigma").level_of("sigma", {8});
    m.parameter("mu") = lm::intercept_term() + f["mu"];
    m.parameter("sigma") = lm::intercept_term() + f["sigma"];
    check_capacity(m, data, true, "the sum of the largest lags of its levels is 9 and the engine holds 8",
                   "recursion_states", 9.0, 8.0);
  }
}
