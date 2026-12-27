// Reading the build description and compiled forms of a library of compiled laws without loading it:
// see include/laplace/model/law_plugin.hpp.
#include <laplace/model/law_plugin.hpp>

#include "law_plugin_entry.hpp"
#include "law_plugin_messages.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace laplace::model {
namespace {

using detail_plugin::how_to_make;
using detail_plugin::not_loaded;
using detail_plugin::path_text;

bool is_printable(char c) { return c >= ' ' && c <= '~'; }

bool is_record_char(char c) { return c == '\n' || is_printable(c); }

std::size_t find_end(std::string_view bytes, std::size_t start) {
  if (bytes.substr(start, 4) == "end\n") return start;
  const std::size_t at = bytes.find("\nend\n", start);
  return at == std::string_view::npos ? std::string_view::npos : at + 1;
}

bool valid_library_record(std::string_view body) {
  if (body.size() > 4096) return false;
  for (char c : body)
    if (!is_record_char(c)) return false;
  std::size_t line_start = 0;
  while (line_start < body.size()) {
    const std::size_t nl = body.find('\n', line_start);
    const std::size_t line_end = nl == std::string_view::npos ? body.size() : nl;
    const std::string_view line = body.substr(line_start, line_end - line_start);
    if (line.find(": ") == std::string_view::npos) return false;
    if (nl == std::string_view::npos) break;
    line_start = nl + 1;
  }
  return true;
}

std::vector<std::pair<std::string, std::string>> parse_properties(std::string_view text) {
  std::vector<std::pair<std::string, std::string>> properties;
  std::size_t line_start = 0;
  while (line_start < text.size()) {
    const std::size_t nl = text.find('\n', line_start);
    const std::size_t line_end = nl == std::string_view::npos ? text.size() : nl;
    const std::string_view line = text.substr(line_start, line_end - line_start);
    const std::size_t sep = line.find(": ");
    if (sep != std::string_view::npos)
      properties.emplace_back(std::string(line.substr(0, sep)), std::string(line.substr(sep + 2)));
    if (nl == std::string_view::npos) break;
    line_start = nl + 1;
  }
  return properties;
}

}  // namespace

law_library_description read_law_library(const std::filesystem::path& file) {
  std::error_code failure;
  const std::filesystem::path full = std::filesystem::absolute(file, failure).lexically_normal();
  const std::string name = path_text(full);
  if (failure || !std::filesystem::is_regular_file(full, failure)) not_loaded("there is no file " + name);

  const std::uintmax_t size = std::filesystem::file_size(full, failure);
  if (failure) not_loaded(name + " cannot be read");
  constexpr std::uintmax_t max_bytes = std::uintmax_t{1} << 30;
  if (size > max_bytes) not_loaded(name + " is too large for a library of compiled laws");

  std::ifstream input(full, std::ios::binary);
  if (!input) not_loaded(name + " cannot be read");
  std::string bytes(static_cast<std::size_t>(size), '\0');
  if (size > 0 && (!input.read(bytes.data(), static_cast<std::streamsize>(size)) ||
                   input.gcount() != static_cast<std::streamsize>(size)))
    not_loaded(name + " cannot be read");

  // Written in two pieces: the program that holds the reader must not look like a library.
  const std::string library_marker = std::string("laplace-law-") + "library/1\n";
  const std::string form_marker = std::string("laplace-law-") + "form/1 ";

  const std::string_view view(bytes);
  std::string_view record;
  bool found_record = false;
  for (std::size_t pos = view.find(library_marker); pos != std::string_view::npos;
       pos = view.find(library_marker, pos + 1)) {
    const std::size_t start = pos + library_marker.size();
    const std::size_t end = find_end(view, start);
    if (end == std::string_view::npos) continue;
    const std::string_view body = view.substr(start, end - start);
    if (valid_library_record(body)) {
      record = body;
      found_record = true;
      break;
    }
  }
  if (!found_record) not_loaded(name + " is not a library of compiled laws", how_to_make);

  std::vector<std::string> forms;
  for (std::size_t pos = view.find(form_marker); pos != std::string_view::npos;
       pos = view.find(form_marker, pos + 1)) {
    const std::size_t start = pos + form_marker.size();
    const std::size_t nl = view.find('\n', start);
    if (nl == std::string_view::npos) break;
    const std::size_t len = nl - start;
    if (len < 1 || len > 4096) continue;
    const std::string_view form = view.substr(start, len);
    bool ok = true;
    for (char c : form)
      if (!is_printable(c)) {
        ok = false;
        break;
      }
    if (ok) forms.emplace_back(form);
  }
  std::sort(forms.begin(), forms.end());
  forms.erase(std::unique(forms.begin(), forms.end()), forms.end());

  const std::string ours = detail_plugin::build_text();
  const auto lib_lines = parse_properties(record);
  const auto our_lines = parse_properties(ours);
  std::vector<law_library_property> build;
  for (const auto& [prop_name, lib_value] : lib_lines) {
    std::string our_value;
    for (const auto& [k, v] : our_lines)
      if (k == prop_name) {
        our_value = v;
        break;
      }
    build.push_back({prop_name, lib_value, std::move(our_value)});
  }
  for (const auto& [prop_name, our_value] : our_lines) {
    bool found = false;
    for (const auto& [k, v] : lib_lines)
      if (k == prop_name) {
        found = true;
        break;
      }
    if (!found) build.push_back({prop_name, {}, our_value});
  }

  return {.file = full,
          .build = std::move(build),
          .forms = std::move(forms),
          .matches_this_program = record == ours};
}

}  // namespace laplace::model
