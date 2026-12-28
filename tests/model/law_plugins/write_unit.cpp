// write_unit <unit> <file>: writes the source of a unit of compiled laws.
#include <laplace/model/law_plugin.hpp>

#include <exception>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) try {
  if (argc != 3) return 2;
  std::ofstream file(argv[2], std::ios::binary);
  file << laplace::model::law_unit_source(argv[1]);
  return file.good() ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
