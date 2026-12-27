// Helpers for reading a JSON value with path-aware refusals. Private to src/model.
#pragma once

#include <boost/json/value.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace laplace::model::detail_json {

// Reads a text; throws a model_error with invalid_text when it is not JSON.
boost::json::value parse_json(std::string_view text);

// A value and where it is: `parameters.mu.terms[2]`, elements counted from zero as in JSON; empty for the whole text.
struct json_node {
  const boost::json::value* value = nullptr;
  std::string path;
};
[[noreturn]] void refuse(const json_node& at, const std::string& what, std::string remedy = {});

// An object, which remembers the members that were asked for and refuses the others.
class json_object {
 public:
  explicit json_object(json_node at);                     // refuses what is not an object
  std::optional<json_node> find(std::string_view name);   // the member, if it is there
  json_node at(std::string_view name);                    // refuses the object without it
  void finish() const;                                    // refuses the first member that nobody asked for, naming all that were asked for

 private:
  json_node at_;
  const boost::json::object* object_ = nullptr;
  std::vector<std::string> asked_;
};

bool read_bool(const json_node&);
std::string read_text(const json_node&);
double read_number(const json_node&);
std::int64_t read_integer(const json_node&, std::int64_t lowest, std::int64_t highest);
std::uint64_t read_unsigned(const json_node&);
std::vector<json_node> read_elements(const json_node&);                          // of an array
std::vector<std::pair<std::string, json_node>> read_members(const json_node&);   // of an object, in its order

}  // namespace laplace::model::detail_json
