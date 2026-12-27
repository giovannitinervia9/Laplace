// Compiled laws from a second shared library (laplace/model/law_plugin.hpp). The program has no compiled law of its own; the
// libraries are made by tests/CMakeLists.txt from two units and from tests/model/law_plugins/.
#include "law_plugin_common.hpp"
#include "refusal_common.hpp"

#include <laplace/engine/row_model.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/model_plan.hpp>

#include "../../src/model/law_plugin_entry.hpp"

#include <fstream>

namespace {
using namespace law_plugin_test;
using code = lm::model_error_code;

std::string shown(const fs::path& file) { return "`" + fs::absolute(file).lexically_normal().string() + "`"; }

const lm::distrib_description exponential = lm::named_distrib("exponential");
lm::distrib_description student() {
  return lm::copula_distrib({lm::named_distrib("gamma1"), lm::named_distrib("gaussian1")},
                            lm::student_coupling(lm::unstructured_correlation()));
}

int count_of_forms() {
  int n = 0;
  for (const std::string& name : lm::distrib_catalogue().names())
    n += static_cast<int>(lm::distrib_catalogue().entry(name).forms.size());
  return n;
}

// refused, and the catalogue is as it was
template <class F>
void check_left_alone(code c, const std::string& text, F&& call) {
  const int before = count_of_forms();
  check_refused(c, "", text, call);
  CHECK(count_of_forms() == before);
}
}  // namespace

TEST_CASE("law plugin: a library of compiled laws") {
  if (count_of_forms() == 0)  // another case may have loaded it
    CHECK_THROWS_AS(lm::find_compiled_form(exponential), lm::model_error);
  const lm::loaded_law_plugin loaded = load();
  CHECK(loaded.file.is_absolute());
  CHECK(loaded.laws.empty());
  CHECK(loaded.entered ==
        std::vector<std::string>{
            "`copula` in the form `student(unstructured_correlation) of gaussian1, gamma1` for plain rows, "
            "a smooth of a value, a vector response",
            "`exponential` in the form `plain` for plain rows, a third cumulant"});
  CHECK(count_of_forms() == 2);

  // the same file by another path: the first answer, and nothing new
  const lm::loaded_law_plugin again = lm::load_law_plugin(directory / "." / plugin("test_laws").filename());
  CHECK(again.file == loaded.file);
  CHECK(again.entered == loaded.entered);
  CHECK(count_of_forms() == 2);

  CHECK(lm::find_compiled_form(exponential).form.form == lm::distrib_form{});
  CHECK(lm::find_compiled_form(student()).form.form.margins == std::vector<std::string>{"gaussian1", "gamma1"});
}

TEST_CASE("law plugin: a compiled copula reads the catalogue of the program") {
  load();
  laplace::engine::row_model_spec spec;
  CHECK(lm::find_compiled_form(student()).form.write_instance(student(), 2, spec) == 6);
  CHECK(spec.response_dimension == 2);
}

TEST_CASE("law plugin: check() accepts a model of a loaded law") {
  load();
  lm::data_table data;
  data.add_column("y", std::vector<double>{0.4, 1.3, 2.2, 0.7, 1.1, 0.2});
  data.add_column("x", std::vector<double>{0.1, 0.7, 0.3, 0.9, 0.4, 0.6});
  lm::model_description m;
  m.response("y", exponential);
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  CHECK_NOTHROW(lm::check(m, data));
}

TEST_CASE("law plugin: what is refused") {
  load();
  check_left_alone(code::duplicate_name,
                   "`exponential` has already the form `plain` compiled for plain rows, a third cumulant",
                   [] { lm::load_law_plugin(plugin("test_same_law")); });
  check_left_alone(code::library_not_loaded,
                   shown(plugin("test_no_law")) + " has no compiled law. Make the library with the CMake target laplace_law_plugin",
                   [] { lm::load_law_plugin(plugin("test_no_law")); });
  check_left_alone(code::library_not_loaded,
                   shown(plugin("test_no_plugin")) +
                       " is not a library of compiled laws. Make the library with the CMake target laplace_law_plugin",
                   [] { lm::load_law_plugin(plugin("test_no_plugin")); });
  check_left_alone(code::library_not_loaded, "there is no file " + shown(plugin("test_absent")),
                   [] { lm::load_law_plugin(plugin("test_absent")); });
  check_left_alone(code::library_not_loaded, "there is no file " + shown(directory), [] { lm::load_law_plugin(directory); });

  const int before = count_of_forms();
  try {
    lm::load_law_plugin(plugin("test_other_build"));
    FAIL("a library built with other headers was loaded");
  } catch (const lm::model_error& error) {
    CHECK(error.code() == code::incompatible_library);
    CHECK(error.sentence().starts_with(shown(plugin("test_other_build")) +
                                       " was built for another program: it has `headers: 0123456789abcdef`, and this "
                                       "program has `headers: "));
  }
  try {
    lm::load_law_plugin(plugin("test_unknown_law"));
    FAIL("a form of an unknown law was entered");
  } catch (const lm::model_error& error) {
    CHECK(error.code() == code::unknown_name);
    CHECK(error.sentence().starts_with("the catalogue has no law `unheard_law`"));
  }
  const fs::path text = plugin("test_text");
  std::ofstream(text) << "this is not a library\n";
  check_left_alone(code::library_not_loaded,
                   shown(text) + " is not a library of compiled laws. Make the library with the CMake target laplace_law_plugin",
                   [&] { lm::load_law_plugin(text); });
  const fs::path text_record = plugin("test_text_record");
  std::ofstream(text_record, std::ios::binary)
      << (std::string("laplace-law-") + "library/1\n") << lm::detail_plugin::build_text() << "end\n";
  try {
    lm::load_law_plugin(text_record);
    FAIL("a text file with a record was loaded");
  } catch (const lm::model_error& error) {
    CHECK(error.code() == code::library_not_loaded);
#if defined(_WIN32)
    CHECK(error.sentence() ==
          shown(text_record) + " cannot be loaded: it is not a library for this program (Windows error 193)");
#else
    CHECK(error.sentence().starts_with(shown(text_record) + " cannot be loaded: "));
#endif
  }
  // a library that is refused is given back: its file can be written again
  std::error_code failure;
  CHECK(fs::remove(text, failure));
  CHECK(fs::remove(text_record, failure));
  const fs::path copy = plugin("test_copy");
  fs::copy_file(plugin("test_same_law"), copy, fs::copy_options::overwrite_existing);
  CHECK_THROWS_AS(lm::load_law_plugin(copy), lm::model_error);
  CHECK(fs::remove(copy, failure));
  CHECK(count_of_forms() == before);
}
