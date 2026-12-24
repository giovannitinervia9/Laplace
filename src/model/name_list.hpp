// How the messages of laplace::model write names and numbers: names between backquotes, and in a list with the closest to
// the asked one first. Private to src/model.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace laplace::model::detail_names {

// An object and not a function: a call with a std::string would otherwise find std::quoted where <iomanip> is included.
inline constexpr auto quoted = [](std::string_view name) { return "`" + std::string(name) + "`"; };

// the shortest digits that read back equal; zero without a sign
inline std::string number_text(double v) {
  char buffer[32];
  const auto r = std::to_chars(buffer, buffer + sizeof buffer, v == 0.0 ? 0.0 : v);
  return {buffer, r.ptr};
}

inline char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }

// Levenshtein distance on bytes, ASCII letters compared without case.
inline std::size_t edit_distance(std::string_view a, std::string_view b) {
  std::vector<std::size_t> row(b.size() + 1);
  std::iota(row.begin(), row.end(), std::size_t{0});
  for (std::size_t i = 0; i < a.size(); ++i) {
    std::size_t diagonal = row[0];
    row[0] = i + 1;
    for (std::size_t j = 0; j < b.size(); ++j) {
      const std::size_t substituted = diagonal + (lower(a[i]) == lower(b[j]) ? 0 : 1);
      diagonal = row[j + 1];
      row[j + 1] = std::min({substituted, diagonal + 1, row[j] + 1});
    }
  }
  return row[b.size()];
}

// The names, the closest to `asked` first, at most ten of them.
inline std::string listed_names(const std::vector<std::string>& names, std::string_view asked) {
  constexpr std::size_t limit = 10;
  std::vector<std::pair<std::size_t, std::size_t>> order;  // distance, position: ties keep the order of `names`
  for (std::size_t i = 0; i < names.size(); ++i) order.emplace_back(edit_distance(asked, names[i]), i);
  std::sort(order.begin(), order.end());
  std::string text;
  for (std::size_t i = 0; i < std::min(limit, order.size()); ++i)
    text += (i ? ", " : "") + quoted(names[order[i].second]);
  if (order.size() > limit) text += " and " + std::to_string(order.size() - limit) + " more";
  return text;
}

}  // namespace laplace::model::detail_names
