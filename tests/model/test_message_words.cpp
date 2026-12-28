// Scans the string literals in src/model/ so that no user-facing message names a C++ function or scope.
// Reading the sources directly also catches messages that no test provokes.
#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <string>
#include <utility>
#include <vector>

namespace {

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

bool is_alnum(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

std::vector<std::string> literals_of(const std::string& source) {
  std::vector<std::string> out;
  const auto n = source.size();
  std::string::size_type i = 0;
  bool line_start = true;
  while (i < n) {
    const char c = source[i];
    if (c == '\n') {
      line_start = true;
      ++i;
    } else if (c == ' ' || c == '\t' || c == '\r') {
      ++i;
    } else if (line_start && c == '#') {
      while (i < n && source[i] != '\n') ++i;
    } else if (c == '/' && i + 1 < n && source[i + 1] == '/') {
      line_start = false;
      i += 2;
      while (i < n && source[i] != '\n') ++i;
    } else if (c == '/' && i + 1 < n && source[i + 1] == '*') {
      line_start = false;
      i += 2;
      while (i + 1 < n && !(source[i] == '*' && source[i + 1] == '/')) ++i;
      i = (i + 1 < n) ? i + 2 : n;
    } else if (c == '\'') {
      line_start = false;
      if (i > 0 && is_alnum(source[i - 1])) {
        ++i;
      } else {
        ++i;
        while (i < n) {
          if (source[i] == '\\' && i + 1 < n) {
            i += 2;
          } else if (source[i] == '\'') {
            ++i;
            break;
          } else {
            ++i;
          }
        }
      }
    } else if (c == '"') {
      line_start = false;
      std::string text;
      while (true) {
        ++i;
        while (i < n) {
          if (source[i] == '"') {
            ++i;
            break;
          }
          if (source[i] == '\\' && i + 1 < n) {
            if (source[i + 1] == '"') {
              text.push_back('"');
            } else {
              text.push_back('\\');
              text.push_back(source[i + 1]);
            }
            i += 2;
          } else {
            text.push_back(source[i]);
            ++i;
          }
        }
        auto next = i;
        while (next < n && is_space(source[next])) ++next;
        if (next < n && source[next] == '"') {
          i = next;
        } else {
          break;
        }
      }
      out.push_back(std::move(text));
    } else {
      line_start = false;
      ++i;
    }
  }
  return out;
}

bool names_cpp(const std::string& text) {
  if (text.starts_with("laplace::model::")) return false;
  static const std::regex pattern(
      R"(`[A-Za-z_][A-Za-z0-9_]*\(|[A-Za-z0-9_]\(\)|::|_(term|penalty|distrib|structure|law|rule|map)\()");
  return std::regex_search(text, pattern);
}

}  // namespace

TEST_CASE("message words: the reader of the literals") {
  CHECK(literals_of("f(\"a \" \n \"b\"); // \"c\"") == std::vector<std::string>{"a b"});
  CHECK(literals_of("#include \"x.hpp\"").empty());
  CHECK(literals_of(R"(g('"', "d \"e\""))") == std::vector<std::string>{"d \"e\""});
  CHECK(literals_of("n = 1'000; h(\"k\")") == std::vector<std::string>{"k"});

  CHECK(names_cpp("Use `smooth_term()` for one"));
  CHECK(names_cpp("Give it `penalty(1)`"));
  CHECK(names_cpp("_penalty("));
  CHECK(names_cpp("which fit() does not take"));
  CHECK(names_cpp("Link Laplace::laws"));

  CHECK_FALSE(names_cpp("term `mu`"));
  CHECK_FALSE(names_cpp("a value (or two)"));
  CHECK_FALSE(names_cpp("laplace::model::fit"));
  CHECK_FALSE(names_cpp("`scaled` (a structure)"));
}

TEST_CASE("message words: no message names a function of C++") {
  const std::filesystem::path dir = std::string(LAPLACE_REFERENCE_DIR) + "/../../../src/model";
  int files = 0;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    const auto& path = entry.path();
    const auto ext = path.extension();
    if (ext != ".cpp" && ext != ".hpp") continue;
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    const std::string source{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    ++files;
    // the texts of this file that name laplace:: are the source that it writes
    const bool writes_code = path.filename() == "law_unit_source.cpp";
    for (const auto& text : literals_of(source)) {
      if (writes_code && text.find("laplace::") != std::string::npos) continue;
      if (names_cpp(text)) FAIL_CHECK(path.filename().string() << ": " << text);
    }
  }
  CHECK(files > 40);
}
