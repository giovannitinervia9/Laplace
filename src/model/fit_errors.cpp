// The exceptions of the engine in the terms of the user.
#include "fit_setup.hpp"

#include <charconv>
#include <optional>

namespace laplace::model::detail_fit {

namespace {
// the number that follows `word` in the text
std::optional<std::size_t> number_after(const std::string& text, const std::string& word) {
  for (std::size_t at = text.find(word); at != std::string::npos; at = text.find(word, at + 1)) {
    std::size_t n = 0;
    const char* first = text.data() + at + word.size();
    if (std::from_chars(first, text.data() + text.size(), n).ec == std::errc{}) return n;
  }
  return {};
}
}  // namespace

void throw_engine_refusal(const std::string& text, const lowered_model* lowered, const std::vector<std::int64_t>& rows) {
  model_error_place place;
  std::string where;
  if (const auto c = number_after(text, "coordinate "); c && lowered && *c < lowered->coordinates.size()) {
    const lowered_coordinate& at = lowered->coordinates[*c];
    place.parameter = at.equation, place.term = at.term;
    where += "; its coordinate " + std::to_string(*c) + " is " + coordinate_text(at);
  }
  if (const auto unit = number_after(text, "unit "); unit && *unit < rows.size()) {
    place.row = rows[*unit] + 1;
    where += "; its unit " + std::to_string(*unit) + " is row " + std::to_string(place.row);
  }
  throw model_error(model_error_code::internal_error, place,
                    "the engine refused the model, which the checks should have done: " + text + where);
}

}  // namespace laplace::model::detail_fit
