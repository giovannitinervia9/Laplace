// The vector laws in the catalogue of laplace::model. A name stands for a law in any of its matrix structures, so no
// single type gives the entry: it is written here, and the tests compare it with the types.
#include <laplace/model/distrib_catalogue.hpp>

#include <limits>
#include <string>
#include <utility>

namespace laplace::model {
namespace {

constexpr double inf = std::numeric_limits<double>::infinity();

distrib_parameter per_coordinate(std::string name, std::string meaning) {
  distrib_parameter p{std::move(name), -inf, inf, false, identity_map(), std::move(meaning)};
  p.extent = parameter_extent::per_coordinate;
  p.location = true;
  return p;
}

distrib_parameter shares(std::string meaning) {
  distrib_parameter p{"mu", 0.0, 1.0, false, {"alr", {}}, std::move(meaning)};
  p.extent = parameter_extent::per_label;
  p.location = true;
  return p;
}

distrib_catalogue_entry vector_entry(std::string name, double lower, double upper) {
  distrib_catalogue_entry e;
  e.name = std::move(name);
  e.vector = true;
  e.support_lower = lower;
  e.support_upper = upper;
  return e;
}

bool enter_vector_laws() {
  distrib_catalogue_entry gaussian = vector_entry("mvgaussian", -inf, inf);
  gaussian.parameters = {per_coordinate("mu", "mean")};
  gaussian.takes_structure = gaussian.has_start_value = gaussian.has_expected_info = true;
  distrib_catalogue().add(std::move(gaussian));

  distrib_catalogue_entry student = vector_entry("mvstudent", -inf, inf);
  student.parameters = {per_coordinate("mu", "location"),
                        {"nu", 0.0, inf, false, log_map(), "degrees of freedom, common to the coordinates"}};
  student.takes_structure = student.has_start_value = student.has_expected_info = true;
  distrib_catalogue().add(std::move(student));

  distrib_catalogue_entry multinomial = vector_entry("multinomial", 0.0, inf);
  multinomial.kind = distrib_value_kind::discrete;
  multinomial.parameters = {shares("probability of the label")};
  multinomial.data_fields = {{"size", "number of trials, the sum of the counts"}};
  multinomial.support_upper_field = "size";
  multinomial.has_start_value = multinomial.has_expected_info = true;
  distrib_catalogue().add(std::move(multinomial));

  distrib_catalogue_entry dirichlet = vector_entry("dirichlet", 0.0, 1.0);
  dirichlet.parameters = {shares("mean share of the label"),
                          {"phi", 0.0, inf, false, log_map(), "precision, the sum of the concentrations phi mu"}};
  dirichlet.has_start_value = dirichlet.has_expected_info = true;
  distrib_catalogue().add(std::move(dirichlet));

  distrib_catalogue_entry copula = vector_entry("copula", -inf, inf);
  copula.takes_margins = copula.has_start_value = true;  // each margin has the start of its own law
  distrib_catalogue().add(std::move(copula));
  return true;
}

[[maybe_unused]] const bool vector_laws_entered = enter_vector_laws();

}  // namespace
}  // namespace laplace::model
