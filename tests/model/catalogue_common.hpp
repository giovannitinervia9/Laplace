// Shared by the tests of the catalogue of laws (laplace/model/distrib_catalogue.hpp): the text in which entries and
// parameters are compared with tables written by hand.
#pragma once

#include <laplace/model/distrib_catalogue.hpp>

#include <cstdio>
#include <string>

namespace catalogue_test {

namespace lm = laplace::model;

// six digits: the numbers that need more (the end of a skewness, pi) are compared exactly with the types
inline std::string number(double v) {
  char buffer[32];
  std::snprintf(buffer, sizeof buffer, "%g", v);
  return buffer;
}

inline std::string map_text(const lm::map_description& map) {
  std::string text = map.name;
  for (std::size_t i = 0; i < map.numbers.size(); ++i) text += (i ? ", " : "(") + number(map.numbers[i]);
  return map.numbers.empty() ? text : text + ")";
}

inline std::string parameter_text(const lm::distrib_parameter& p) {
  std::string text = p.name + ": ";
  text += p.circular ? "circular" : number(p.lower) + " to " + number(p.upper);
  text += ", " + map_text(p.default_link);
  if (p.continuous_order) text += ", continuous order " + std::to_string(*p.continuous_order);
  for (const double at : p.kinks)
    text += ", continuous order " + std::to_string(p.kinks_continuous_order) + " at " + number(at);
  return text + "; " + p.meaning;
}

}  // namespace catalogue_test
