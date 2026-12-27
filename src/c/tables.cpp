#include "tables.hpp"

#include "call_guard.hpp"

#include <memory>
#include <utility>
#include <variant>

struct laplace_tables {
  std::vector<laplace::c_interface::named_table> tables;
};

namespace laplace::c_interface {

named_table table_of(std::string name, const model::result_table& table) {
  named_table out{std::move(name), {}};
  for (const model::result_column& c : table.columns()) {
    table_column& to = out.columns.emplace_back();
    to.name = c.name;
    to.is_text = std::holds_alternative<std::vector<std::string>>(c.values);
    if (to.is_text)
      to.texts = std::get<std::vector<std::string>>(c.values);
    else
      to.numbers = std::get<std::vector<double>>(c.values);
  }
  return out;
}

laplace_tables* finish_tables(std::vector<named_table> tables) {
  auto out = std::make_unique<laplace_tables>();
  out->tables = std::move(tables);
  for (named_table& t : out->tables)
    for (table_column& c : t.columns) {
      if (!c.is_text) continue;
      c.pointers.reserve(c.texts.size() + 1);
      for (const std::string& s : c.texts) c.pointers.push_back(s.c_str());
      c.pointers.push_back(nullptr);  // a column without rows has an address too
    }
  return out.release();
}

namespace {

const named_table& table_at(const laplace_tables* tables, int table, const char* function) {
  const auto& all = required(tables, function, "tables").tables;
  if (table < 0 || std::size_t(table) >= all.size())
    refuse_argument(function, "`table` is " + std::to_string(table) + ", and there are " + std::to_string(all.size()) +
                                  ", counted from 0");
  return all[std::size_t(table)];
}

}  // namespace
}  // namespace laplace::c_interface

using namespace laplace::c_interface;

int laplace_tables_count(const laplace_tables* tables) { return tables ? int(tables->tables.size()) : 0; }

int laplace_table_describe(const laplace_tables* tables, int table, laplace_table_info* out) {
  return guarded([&] {
    laplace_table_info& answer = required(out, "laplace_table_describe", "out");
    const named_table& t = table_at(tables, table, "laplace_table_describe");
    answer = {t.name.c_str(), int64_t(t.rows()), int64_t(t.columns.size())};
  });
}

int laplace_table_column(const laplace_tables* tables, int table, int64_t column, laplace_column* out) {
  return guarded([&] {
    static constexpr const char* f = "laplace_table_column";
    static constexpr double none = 0.0;  // the address of a column of numbers without rows
    laplace_column& answer = required(out, f, "out");
    const named_table& t = table_at(tables, table, f);
    if (column < 0 || column >= int64_t(t.columns.size()))
      refuse_argument(f, "`column` is " + std::to_string(column) + ", and the table `" + t.name + "` has " +
                             std::to_string(t.columns.size()) + ", counted from 0");
    const table_column& c = t.columns[std::size_t(column)];
    if (c.is_text)
      answer = {c.name.c_str(), nullptr, c.pointers.data()};
    else
      answer = {c.name.c_str(), c.numbers.empty() ? &none : c.numbers.data(), nullptr};
  });
}

void laplace_tables_free(laplace_tables* tables) { delete tables; }
