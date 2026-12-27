// A library that says it was built with other headers. It has no other function: none must be asked for.
#include "../../../src/model/law_plugin_entry.hpp"

#include <fstream>

namespace {

constexpr std::string other_text() {
  std::string t = laplace::model::detail_plugin::build_text();
  const std::size_t at = t.find(LAPLACE_HEADERS_HASH);
  return t.replace(at, std::string(LAPLACE_HEADERS_HASH).size(), "0123456789abcdef");
}

// The test asks that it never runs: an incompatible library is refused before it is loaded.
struct ran_marker {
  ran_marker() { std::ofstream(LAPLACE_TEST_PLUGIN_DIR "/other_build_ran") << "ran\n"; }
};
[[maybe_unused]] const ran_marker mark_ran{};

}  // namespace

LAPLACE_LAW_LIBRARY_RECORD(other_text())

LAPLACE_LAW_PLUGIN_EXPORT const char* laplace_law_plugin_build() {
  static const std::string text = other_text();
  return text.c_str();
}
