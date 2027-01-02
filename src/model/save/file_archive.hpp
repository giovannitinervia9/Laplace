// JSON + binary archive for fitted_model_data: one list of fields writes and reads. Private to src/model/save.
#pragma once

#include "../description_parts.hpp"
#include "../json_reader.hpp"

#include <laplace/model/description.hpp>
#include <laplace/model/result_table.hpp>

#include <boost/json/value.hpp>

#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::model {
struct fitted_model_data;
}  // namespace laplace::model

namespace laplace::model::detail_save {

// Every supported machine is little-endian.
static_assert(std::endian::native == std::endian::little);

void check_fitted_data(const fitted_model_data& data);

template <class T>
inline constexpr bool is_description_part =
    std::same_as<T, model_term> || std::same_as<T, map_description> || std::same_as<T, distrib_description> ||
    std::same_as<T, structure_description> || std::same_as<T, hyper_setting> || std::same_as<T, smooth_penalty> ||
    std::same_as<T, optimizers::any_optimizer_choice> || std::same_as<T, optimizers::smooth_optimizer_choice>;

template <class T>
struct is_optional_type : std::false_type {};
template <class T>
struct is_optional_type<std::optional<T>> : std::true_type {};
template <class T>
inline constexpr bool is_optional = is_optional_type<T>::value;

template <class T>
struct is_vector_type : std::false_type {};
template <class T>
struct is_vector_type<std::vector<T>> : std::true_type {};
template <class T>
inline constexpr bool is_vector = is_vector_type<T>::value;

template <class T>
inline constexpr bool is_binary_element =
    std::same_as<T, double> || std::same_as<T, int> || std::same_as<T, std::int64_t> || std::same_as<T, char>;

template <class T>
constexpr const char* binary_type_tag() {
  if constexpr (std::same_as<T, double>) {
    static_assert(sizeof(double) == 8);
    return "f8";
  } else if constexpr (std::same_as<T, int>) {
    static_assert(sizeof(int) == 4);
    return "i4";
  } else if constexpr (std::same_as<T, std::int64_t>) {
    static_assert(sizeof(std::int64_t) == 8);
    return "i8";
  } else {
    static_assert(std::same_as<T, char> && sizeof(char) == 1);
    return "i1";
  }
}

inline boost::json::value double_to_json(double value) {
  if (std::isnan(value)) return boost::json::value("nan");
  if (std::isinf(value)) return boost::json::value(value > 0.0 ? "inf" : "-inf");
  return boost::json::value(value);
}

template <class Elem>
boost::json::value binary_vector_to_json(std::vector<std::byte>& arrays, std::span<const Elem> values) {
  if (values.size() > 16) {
    const std::size_t rem = arrays.size() % 8;
    if (rem != 0) arrays.resize(arrays.size() + (8 - rem), std::byte{0});
    const auto offset = static_cast<std::uint64_t>(arrays.size());
    const std::size_t n_bytes = values.size() * sizeof(Elem);
    arrays.resize(arrays.size() + n_bytes);
    std::memcpy(arrays.data() + offset, values.data(), n_bytes);
    boost::json::object obj;
    obj["at"] = offset;
    obj["count"] = static_cast<std::uint64_t>(values.size());
    obj["type"] = binary_type_tag<Elem>();
    return obj;
  }
  boost::json::array arr;
  arr.reserve(values.size());
  for (const Elem& el : values) {
    if constexpr (std::same_as<Elem, double>) {
      arr.push_back(double_to_json(el));
    } else {
      arr.push_back(boost::json::value(static_cast<std::int64_t>(el)));
    }
  }
  return arr;
}

inline boost::json::value result_column_to_json(std::vector<std::byte>& arrays, const result_column& column) {
  boost::json::object obj;
  obj["name"] = column.name;
  if (const auto* texts = std::get_if<std::vector<std::string>>(&column.values)) {
    boost::json::array arr;
    arr.reserve(texts->size());
    for (const auto& s : *texts) arr.emplace_back(s);
    obj["text"] = std::move(arr);
  } else {
    const auto& nums = std::get<std::vector<double>>(column.values);
    obj["numbers"] = binary_vector_to_json(arrays, std::span<const double>(nums));
  }
  return obj;
}

// Forward declarations: to_json, from_json, file_writer, file_reader and fields() call each other.
template <class T>
boost::json::value to_json(std::vector<std::byte>& arrays, T& value);

template <class T>
void from_json(const detail_json::json_node& at, std::span<const std::byte> arrays, T& value);

struct file_writer {
  boost::json::object& object;     // where the members go
  std::vector<std::byte>& arrays;  // the binary part
  template <class T>
  void operator()(std::string_view name, T& value) {
    object[name] = to_json(arrays, value);
  }
};

struct file_reader {
  detail_json::json_node at;  // an object
  std::span<const std::byte> arrays;
  std::size_t read = 0;  // members
  template <class T>
  void operator()(std::string_view name, T& value) {
    const auto& obj = at.value->as_object();
    const auto it = obj.find(name);
    if (it == obj.end()) detail_json::refuse(at, "the member `" + std::string(name) + "` is missing");
    ++read;
    const std::string path = at.path.empty() ? std::string(name) : at.path + "." + std::string(name);
    from_json(detail_json::json_node{&it->value(), path}, arrays, value);
  }
};

template <class T>
boost::json::value to_json(std::vector<std::byte>& arrays, T& value) {
  if constexpr (std::same_as<T, bool>) {
    return boost::json::value(value);
  } else if constexpr (std::same_as<T, std::string>) {
    return boost::json::value(value);
  } else if constexpr (std::same_as<T, double>) {
    return double_to_json(value);
  } else if constexpr (std::same_as<T, char> || std::same_as<T, int> || std::same_as<T, long> ||
                       std::same_as<T, std::int64_t>) {
    return boost::json::value(static_cast<std::int64_t>(value));
  } else if constexpr (std::is_enum_v<T>) {
    const int n = static_cast<int>(value);
    const int last = static_cast<int>(last_of(T{}));
    if (n < 0 || n > last) throw std::logic_error("enumeration value out of range");
    return boost::json::value(static_cast<std::int64_t>(n));
  } else if constexpr (is_optional<T>) {
    if (!value.has_value()) return boost::json::value(nullptr);
    return to_json(arrays, *value);
  } else if constexpr (std::same_as<T, std::pair<int, double>>) {
    boost::json::array arr;
    arr.reserve(2);
    arr.push_back(to_json(arrays, value.first));
    arr.push_back(to_json(arrays, value.second));
    return arr;
  } else if constexpr (is_description_part<T>) {
    return boost::json::value(detail_parts::part_text(value));
  } else if constexpr (std::same_as<T, model_description>) {
    return boost::json::value(description_text(value));
  } else if constexpr (std::same_as<T, result_table>) {
    boost::json::array arr;
    arr.reserve(value.columns().size());
    for (const auto& col : value.columns()) arr.push_back(result_column_to_json(arrays, col));
    return arr;
  } else if constexpr (std::same_as<T, result_column>) {
    return result_column_to_json(arrays, value);
  } else if constexpr (is_vector<T>) {
    using elem = typename T::value_type;
    if constexpr (is_binary_element<elem>) {
      return binary_vector_to_json(arrays, std::span<const elem>(value));
    } else {
      boost::json::array arr;
      arr.reserve(value.size());
      for (auto& el : value) arr.push_back(to_json(arrays, el));
      return arr;
    }
  } else {
    boost::json::object obj;
    file_writer writer{obj, arrays};
    fields(writer, value);
    return obj;
  }
}

template <class T>
void from_json(const detail_json::json_node& at, std::span<const std::byte> arrays, T& value) {
  if constexpr (std::same_as<T, bool>) {
    value = detail_json::read_bool(at);
  } else if constexpr (std::same_as<T, std::string>) {
    value = detail_json::read_text(at);
  } else if constexpr (std::same_as<T, double>) {
    if (at.value->is_string() && at.value->as_string() == "nan") {
      value = std::numeric_limits<double>::quiet_NaN();
    } else {
      value = detail_json::read_number(at);
    }
  } else if constexpr (std::same_as<T, char> || std::same_as<T, int> || std::same_as<T, long> ||
                       std::same_as<T, std::int64_t>) {
    const auto v = detail_json::read_integer(at, static_cast<std::int64_t>(std::numeric_limits<T>::min()),
                                             static_cast<std::int64_t>(std::numeric_limits<T>::max()));
    value = static_cast<T>(v);
  } else if constexpr (std::is_enum_v<T>) {
    const int last = static_cast<int>(last_of(T{}));
    const auto n = detail_json::read_integer(at, 0, static_cast<std::int64_t>(last));
    value = static_cast<T>(n);
  } else if constexpr (is_optional<T>) {
    if (at.value->is_null()) {
      value.reset();
    } else {
      value.emplace();
      from_json(at, arrays, *value);
    }
  } else if constexpr (std::same_as<T, std::pair<int, double>>) {
    const auto elements = detail_json::read_elements(at);
    if (elements.size() != 2) detail_json::refuse(at, "expected an array of 2 elements");
    from_json(elements[0], arrays, value.first);
    from_json(elements[1], arrays, value.second);
  } else if constexpr (is_description_part<T>) {
    value = detail_parts::part_from_text<T>(detail_json::read_text(at));
  } else if constexpr (std::same_as<T, model_description>) {
    value = description_from_text(detail_json::read_text(at));
  } else if constexpr (std::same_as<T, result_table>) {
    const auto elements = detail_json::read_elements(at);
    std::vector<result_column> cols;
    cols.reserve(elements.size());
    for (const auto& el : elements) {
      result_column col;
      from_json(el, arrays, col);
      cols.push_back(std::move(col));
    }
    try {
      value = result_table(std::move(cols));
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception& e) {
      detail_json::refuse(at, e.what());
    }
  } else if constexpr (std::same_as<T, result_column>) {
    detail_json::json_object obj(at);
    value.name = detail_json::read_text(obj.at("name"));
    const auto text_node = obj.find("text");
    const auto numbers_node = obj.find("numbers");
    if (text_node && numbers_node) detail_json::refuse(at, "expected either `text` or `numbers`, not both");
    if (!text_node && !numbers_node) detail_json::refuse(at, "expected `text` or `numbers`");
    if (text_node) {
      std::vector<std::string> texts;
      from_json(*text_node, arrays, texts);
      value.values = std::move(texts);
    } else {
      std::vector<double> nums;
      from_json(*numbers_node, arrays, nums);
      value.values = std::move(nums);
    }
    obj.finish();
  } else if constexpr (is_vector<T>) {
    value.clear();
    using elem = typename T::value_type;
    if constexpr (is_binary_element<elem>) {
      if (at.value->is_object()) {
        detail_json::json_object obj(at);
        const std::uint64_t offset = detail_json::read_unsigned(obj.at("at"));
        const std::uint64_t count = detail_json::read_unsigned(obj.at("count"));
        const std::string type = detail_json::read_text(obj.at("type"));
        obj.finish();
        if (type != binary_type_tag<elem>())
          detail_json::refuse(at, "expected array type `" + std::string(binary_type_tag<elem>()) + "`, found `" + type +
                                      "`");
        if (offset % 8 != 0) detail_json::refuse(at, "the array offset is not a multiple of 8");
        const auto arrays_size = static_cast<std::uint64_t>(arrays.size());
        if (offset > arrays_size) detail_json::refuse(at, "the array offset is past the end of the binary part");
        if (count > (arrays_size - offset) / sizeof(elem))
          detail_json::refuse(at, "the array extends past the end of the binary part");
        value.resize(static_cast<std::size_t>(count));
        if (count > 0)
          std::memcpy(value.data(), arrays.data() + static_cast<std::size_t>(offset),
                      static_cast<std::size_t>(count) * sizeof(elem));
        return;
      }
      if (!at.value->is_array()) detail_json::refuse(at, "expected an array or an object");
    }
    const auto elements = detail_json::read_elements(at);
    value.reserve(elements.size());
    for (const auto& el : elements) {
      value.emplace_back();
      from_json(el, arrays, value.back());
    }
  } else {
    if (!at.value->is_object()) detail_json::refuse(at, "expected an object");
    file_reader reader{at, arrays};
    fields(reader, value);
    // a format has one set of members: a member more is one that this library would lose
    if (reader.read != at.value->as_object().size()) detail_json::refuse(at, "it has members that this format does not have");
  }
}

}  // namespace laplace::model::detail_save
