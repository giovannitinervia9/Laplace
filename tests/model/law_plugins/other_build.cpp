// A library that says it was built with other headers. It has no other function: none must be asked for.
#include "../../../src/model/law_plugin_entry.hpp"

LAPLACE_LAW_PLUGIN_EXPORT const char* laplace_law_plugin_build() {
  static const std::string text = [] {
    std::string t = laplace::model::detail_plugin::build_text();
    const std::size_t at = t.find(LAPLACE_HEADERS_HASH);
    return t.replace(at, std::string(LAPLACE_HEADERS_HASH).size(), "0123456789abcdef");
  }();
  return text.c_str();
}
