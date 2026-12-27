// The tables that the C interface gives back.
#pragma once

#include <laplace/c/laplace.h>
#include <laplace/model/result_table.hpp>

#include <string>
#include <vector>

namespace laplace::c_interface {

struct table_column {
  std::string name;
  bool is_text = false;
  std::vector<double> numbers{};
  std::vector<std::string> texts{};
  std::vector<const char*> pointers{};  // to `texts`, written by finish_tables()
};

struct named_table {
  std::string name;
  std::vector<table_column> columns;
  std::size_t rows() const {
    return columns.empty() ? 0 : columns[0].is_text ? columns[0].texts.size() : columns[0].numbers.size();
  }
};

named_table table_of(std::string name, const model::result_table& table);

// Moves the tables into a handle and writes the pointers to their texts.
laplace_tables* finish_tables(std::vector<named_table> tables);

}  // namespace laplace::c_interface
