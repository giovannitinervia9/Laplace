// JSON parsing and typed value readers for description_from_text() and fit_options_from_text().
// This is the only translation unit of the library that includes <boost/json/src.hpp>.
#include "json_reader.hpp"

#include "name_list.hpp"

#include <laplace/model/model_error.hpp>

#include <boost/json/src.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace laplace::model::detail_json {
namespace {

bool is_json_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

std::pair<std::size_t, std::size_t> line_and_column(std::string_view text, std::size_t offset) {
  std::size_t line = 1;
  std::size_t column = 1;
  const std::size_t end = std::min(offset, text.size());
  for (std::size_t i = 0; i < end; ++i) {
    if (text[i] == '\n') {
      ++line;
      column = 1;
    } else {
      ++column;
    }
  }
  return {line, column};
}

const char* kind_name(boost::json::kind k) {
  switch (k) {
    case boost::json::kind::object: return "an object";
    case boost::json::kind::array: return "an array";
    case boost::json::kind::string: return "a text";
    case boost::json::kind::int64:
    case boost::json::kind::uint64:
    case boost::json::kind::double_: return "a number";
    case boost::json::kind::bool_: return "true or false";
    case boost::json::kind::null: return "null";
  }
  return "a value";
}

std::string member_path(const json_node& at, std::string_view name) {
  return at.path.empty() ? std::string(name) : at.path + "." + std::string(name);
}

std::string element_path(const json_node& at, std::size_t index) {
  return at.path + "[" + std::to_string(index) + "]";
}

}  // namespace

boost::json::value parse_json(std::string_view text) {
  boost::json::parse_options opt;
  opt.numbers = boost::json::number_precision::precise;
  opt.max_depth = 64;
  boost::json::parser p({}, opt);
  boost::system::error_code ec;
  std::size_t n = p.write_some(text.empty() ? "" : text.data(), text.size(), ec);
  if (ec) {
    const auto [line, column] = line_and_column(text, n);
    throw model_error(model_error_code::invalid_text, {},
                      "the text is not JSON at line " + std::to_string(line) + ", column " + std::to_string(column) +
                          ": " + ec.message());
  }
  while (n < text.size() && is_json_space(text[n])) ++n;
  if (n < text.size()) {
    const auto [line, column] = line_and_column(text, n);
    throw model_error(model_error_code::invalid_text, {},
                      "the text is not JSON at line " + std::to_string(line) + ", column " + std::to_string(column) +
                          ": text after the end");
  }
  return p.release();
}

[[noreturn]] void refuse(const json_node& at, const std::string& what, std::string remedy) {
  const std::string place = at.path.empty() ? "the text" : detail_names::quoted(at.path);
  throw model_error(model_error_code::invalid_text, {}, place + ": " + what, std::move(remedy));
}

json_object::json_object(json_node at) : at_(std::move(at)) {
  if (!at_.value->is_object())
    refuse(at_, std::string("expected an object, found ") + kind_name(at_.value->kind()));
  object_ = &at_.value->as_object();
}

std::optional<json_node> json_object::find(std::string_view name) {
  if (std::find(asked_.begin(), asked_.end(), name) == asked_.end()) asked_.emplace_back(name);
  const auto it = object_->find(name);
  if (it == object_->end()) return std::nullopt;
  return json_node{&it->value(), member_path(at_, name)};
}

json_node json_object::at(std::string_view name) {
  if (const auto node = find(name)) return *node;
  refuse(at_, "the member " + detail_names::quoted(name) + " is missing");
}

void json_object::finish() const {
  for (const auto& entry : *object_) {
    const std::string_view key = entry.key();
    if (std::find(asked_.begin(), asked_.end(), key) == asked_.end()) {
      std::string list;
      for (std::size_t i = 0; i < asked_.size(); ++i) list += (i ? ", " : "") + detail_names::quoted(asked_[i]);
      std::string remedy = asked_.empty() ? std::string{} : "The members are " + list;
      refuse(at_, "unknown member " + detail_names::quoted(key), std::move(remedy));
    }
  }
}

bool read_bool(const json_node& at) {
  if (!at.value->is_bool()) refuse(at, std::string("expected true or false, found ") + kind_name(at.value->kind()));
  return at.value->as_bool();
}

std::string read_text(const json_node& at) {
  if (!at.value->is_string()) refuse(at, std::string("expected a text, found ") + kind_name(at.value->kind()));
  return std::string(at.value->as_string());
}

double read_number(const json_node& at) {
  switch (at.value->kind()) {
    case boost::json::kind::double_: return at.value->as_double();
    case boost::json::kind::int64: return static_cast<double>(at.value->as_int64());
    case boost::json::kind::uint64: return static_cast<double>(at.value->as_uint64());
    case boost::json::kind::string: {
      const std::string_view text = at.value->as_string();
      if (text == "inf") return std::numeric_limits<double>::infinity();
      if (text == "-inf") return -std::numeric_limits<double>::infinity();
      refuse(at, "expected a number, found a text", "Write an infinity as `\"inf\"` or `\"-inf\"`");
    }
    default: refuse(at, std::string("expected a number, found ") + kind_name(at.value->kind()));
  }
}

std::int64_t read_integer(const json_node& at, std::int64_t lowest, std::int64_t highest) {
  const auto bounds_text = [&] {
    return "[" + std::to_string(lowest) + ", " + std::to_string(highest) + "]";
  };
  switch (at.value->kind()) {
    case boost::json::kind::int64: {
      const std::int64_t v = at.value->as_int64();
      if (v < lowest || v > highest) refuse(at, "the number " + std::to_string(v) + " is outside " + bounds_text());
      return v;
    }
    case boost::json::kind::uint64: {
      const std::uint64_t u = at.value->as_uint64();
      if (highest < 0 || u > static_cast<std::uint64_t>(highest))
        refuse(at, "the number " + std::to_string(u) + " is outside " + bounds_text());
      const auto v = static_cast<std::int64_t>(u);
      if (v < lowest) refuse(at, "the number " + std::to_string(v) + " is outside " + bounds_text());
      return v;
    }
    case boost::json::kind::double_: {
      const double d = at.value->as_double();
      if (!std::isfinite(d) || std::trunc(d) != d) refuse(at, "expected a whole number, found a fraction");
      constexpr double max_exact = 9007199254740992.0;  // 2^53
      if (std::abs(d) >= max_exact)
        refuse(at, "the number is outside " + bounds_text() + " or too large to be read as an exact integer");
      const auto v = static_cast<std::int64_t>(d);
      if (v < lowest || v > highest) refuse(at, "the number " + std::to_string(v) + " is outside " + bounds_text());
      return v;
    }
    default: refuse(at, std::string("expected a number, found ") + kind_name(at.value->kind()));
  }
}

std::uint64_t read_unsigned(const json_node& at) {
  const auto bounds_text = [] {
    return "[0, " + std::to_string(std::numeric_limits<std::uint64_t>::max()) + "]";
  };
  switch (at.value->kind()) {
    case boost::json::kind::uint64: return at.value->as_uint64();
    case boost::json::kind::int64: {
      const std::int64_t v = at.value->as_int64();
      if (v < 0) refuse(at, "the number " + std::to_string(v) + " is outside " + bounds_text());
      return static_cast<std::uint64_t>(v);
    }
    case boost::json::kind::double_: {
      const double d = at.value->as_double();
      if (!std::isfinite(d) || std::trunc(d) != d) refuse(at, "expected a whole number, found a fraction");
      if (d < 0.0) refuse(at, "the number is outside " + bounds_text());
      constexpr double max_exact = 9007199254740992.0;  // 2^53
      if (d >= max_exact) refuse(at, "the number is too large to be read as an exact floating-point integer");
      return static_cast<std::uint64_t>(d);
    }
    default: refuse(at, std::string("expected a number, found ") + kind_name(at.value->kind()));
  }
}

std::vector<json_node> read_elements(const json_node& at) {
  if (!at.value->is_array()) refuse(at, std::string("expected an array, found ") + kind_name(at.value->kind()));
  const auto& array = at.value->as_array();
  std::vector<json_node> out;
  out.reserve(array.size());
  for (std::size_t i = 0; i < array.size(); ++i) out.push_back(json_node{&array[i], element_path(at, i)});
  return out;
}

std::vector<std::pair<std::string, json_node>> read_members(const json_node& at) {
  if (!at.value->is_object()) refuse(at, std::string("expected an object, found ") + kind_name(at.value->kind()));
  const auto& object = at.value->as_object();
  std::vector<std::pair<std::string, json_node>> out;
  out.reserve(object.size());
  for (const auto& entry : object) {
    std::string key(entry.key());
    json_node child{&entry.value(), member_path(at, key)};
    out.emplace_back(std::move(key), std::move(child));
  }
  return out;
}

}  // namespace laplace::model::detail_json
