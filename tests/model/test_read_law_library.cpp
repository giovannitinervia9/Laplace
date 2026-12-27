// Reading a library of compiled laws without loading it (laplace/model/law_plugin.hpp).
#include "law_plugin_common.hpp"
#include "refusal_common.hpp"

#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
using namespace law_plugin_test;
using code = lm::model_error_code;

std::string shown(const fs::path& file) { return "`" + fs::absolute(file).lexically_normal().string() + "`"; }

std::string not_a_library(const fs::path& file) {
  return shown(file) + " is not a library of compiled laws. Make the library with the CMake target laplace_law_plugin";
}

std::string read_bytes(const fs::path& file) {
  std::ifstream input(file, std::ios::binary);
  REQUIRE(input.good());
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

void write_bytes(const fs::path& file, const std::string& bytes) {
  std::ofstream output(file, std::ios::binary | std::ios::trunc);
  REQUIRE(output.good());
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  REQUIRE(output.good());
}
}  // namespace

TEST_CASE("read law library: a sound library") {
  const lm::law_library_description laws = lm::read_law_library(plugin("test_laws"));
  CHECK(laws.file.is_absolute());
  CHECK(laws.matches_this_program);
  CHECK(laws.forms == std::vector<std::string>{"exponential-plain", "student_copula-unstructured-gaussian1-gamma1"});
  REQUIRE(laws.build.size() == 7);
  CHECK(laws.build[0].name == "Laplace");
  for (const lm::law_library_property& p : laws.build) CHECK(p.in_library == p.in_program);

  const lm::law_library_description no_law = lm::read_law_library(plugin("test_no_law"));
  CHECK(no_law.matches_this_program);
  CHECK(no_law.forms.empty());

#ifdef LAPLACE_TEST_HAS_STRIPPED
  const lm::law_library_description stripped = lm::read_law_library(plugin("test_stripped"));
  CHECK(stripped.matches_this_program);
  CHECK(stripped.forms == std::vector<std::string>{"exponential-plain"});
#endif
}

TEST_CASE("read law library: another build") {
  const lm::law_library_description other = lm::read_law_library(plugin("test_other_build"));
  CHECK_FALSE(other.matches_this_program);
  int differing = 0;
  for (const lm::law_library_property& p : other.build) {
    if (p.in_library != p.in_program) {
      ++differing;
      CHECK(p.name == "headers");
      CHECK(p.in_library == "0123456789abcdef");
    }
  }
  CHECK(differing == 1);

  const fs::path ran = directory / "other_build_ran";
  std::error_code failure;
  fs::remove(ran, failure);
  try {
    lm::load_law_plugin(plugin("test_other_build"));
    FAIL("a library built with other headers was loaded");
  } catch (const lm::model_error& error) {
    CHECK(error.code() == code::incompatible_library);
  }
  CHECK_FALSE(fs::exists(ran, failure));
}

TEST_CASE("read law library: what is refused") {
  check_refused(code::library_not_loaded, "", "there is no file " + shown(plugin("test_absent")),
                [] { lm::read_law_library(plugin("test_absent")); });
  check_refused(code::library_not_loaded, "", "there is no file " + shown(directory),
                [] { lm::read_law_library(directory); });
  check_refused(code::library_not_loaded, "", not_a_library(plugin("test_no_plugin")),
                [] { lm::read_law_library(plugin("test_no_plugin")); });

  const fs::path empty = plugin("test_empty");
  write_bytes(empty, "");
  check_refused(code::library_not_loaded, "", not_a_library(empty), [&] { lm::read_law_library(empty); });
  std::error_code failure;
  CHECK(fs::remove(empty, failure));

  const fs::path program = LAPLACE_TEST_PROGRAM;
  check_refused(code::library_not_loaded, "", not_a_library(program), [&] { lm::read_law_library(program); });
}

TEST_CASE("read law library: damaged files") {
  const std::string original = read_bytes(plugin("test_same_law"));
  // Written in two pieces: the test executable must not look like a library.
  const std::string marker = std::string("laplace-law-") + "library/1\n";
  const std::size_t at = original.find(marker);
  REQUIRE(at != std::string::npos);

  const fs::path damaged = plugin("test_damaged");

  write_bytes(damaged, original.substr(0, at + 20));
  check_refused(code::library_not_loaded, "", not_a_library(damaged), [&] { lm::read_law_library(damaged); });

  std::string bad_byte = original;
  bad_byte[at + marker.size() + 2] = '\x01';
  write_bytes(damaged, bad_byte);
  check_refused(code::library_not_loaded, "", not_a_library(damaged), [&] { lm::read_law_library(damaged); });

  std::string no_end = original;
  const std::size_t end_at = no_end.find("\nend\n", at + marker.size());
  REQUIRE(end_at != std::string::npos);
  no_end.replace(end_at + 1, 3, "xxx");
  write_bytes(damaged, no_end);
  check_refused(code::library_not_loaded, "", not_a_library(damaged), [&] { lm::read_law_library(damaged); });

  std::string changed_hash = original;
  const std::size_t hash_at = changed_hash.find("headers: ", at + marker.size());
  REQUIRE(hash_at != std::string::npos);
  const std::size_t digit_at = hash_at + std::string("headers: ").size();
  changed_hash[digit_at] = changed_hash[digit_at] == '0' ? '1' : '0';
  write_bytes(damaged, changed_hash);
  const lm::law_library_description d = lm::read_law_library(damaged);
  CHECK_FALSE(d.matches_this_program);

  std::error_code failure;
  CHECK(fs::remove(damaged, failure));
}
