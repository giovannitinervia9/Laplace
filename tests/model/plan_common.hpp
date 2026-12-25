// Shared by the tests of check(): a catalogue where the law of a model has every form, and the comparison of refusals.
//
// The forms are entered without kernels, so these tests check the plan and not the laws that a build compiles.
#pragma once

#include "model_tables.hpp"

#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/model_plan.hpp>

#include <algorithm>
#include <string>
#include <vector>

// so that a failed comparison of texts prints them
template <>
struct doctest::StringMaker<std::vector<std::string>> {
  static String convert(const std::vector<std::string>& lines) {
    std::string all;
    for (const std::string& line : lines) all += "\n  " + line;
    return all.c_str();
  }
};

namespace plan_test {

using namespace validate_test;

// The catalogue as it was, given back at the end of a test.
class catalogue_guard {
 public:
  catalogue_guard() : saved_(lm::distrib_catalogue()) {}
  ~catalogue_guard() { lm::distrib_catalogue() = saved_; }
  catalogue_guard(const catalogue_guard&) = delete;
  catalogue_guard& operator=(const catalogue_guard&) = delete;

 private:
  lm::distrib_registry saved_;
};

// Enters the form of the law, whatever it can do.
inline void enter_form(const lm::distrib_description& law, bool windowed, laplace::engine::law_capabilities c) {
  lm::distrib_compiled_form f;
  f.form = lm::described_form(law, windowed);
  f.capabilities = c;
  const lm::distrib_catalogue_entry& entry = lm::distrib_catalogue().entry(law.name);
  if (!entry.vector)
    for (const lm::distrib_parameter& p : entry.parameters) f.law_parameters.push_back(p.name);
  lm::distrib_catalogue().add_form(law.name, f);
}

inline laplace::engine::law_capabilities everything(const lm::distrib_description& law) {
  laplace::engine::law_capabilities c{.rows = true, .smooth_of_value = true, .response_through_node = true,
                                      .score_recursion = true, .vector_response = false, .third_cumulant = true};
  c.vector_response = lm::distrib_catalogue().entry(law.name).vector;
  if (law.components && law.components->kind == lm::component_kind::hidden_states) c.hidden_states = law.components->count;
  if (law.components && law.components->kind == lm::component_kind::latent_classes) c.latent_classes = law.components->count;
  return c;
}

// The plan in a program that compiles the law of the model in the form it has, with and without a window.
inline lm::model_plan plan_of(const lm::model_description& m, const lm::data_table& data = small_table(),
                              const lm::fit_options& options = {}) {
  const catalogue_guard guard;
  if (const auto& law = m.content().distrib) {
    enter_form(*law, false, everything(*law));
    if (!lm::distrib_catalogue().entry(law->name).vector) enter_form(*law, true, everything(*law));
  }
  return lm::check(m, data, options);
}

// The errors of check() as "code: text", in the order found; empty when there is a plan.
inline std::vector<std::string> refusals(const lm::model_description& m, const lm::data_table& data = small_table(),
                                         const lm::fit_options& options = {}) {
  std::vector<std::string> found;
  try {
    plan_of(m, data, options);
  } catch (const lm::model_validation_error& error) {
    for (const lm::model_error& e : error.errors())
      found.push_back(std::to_string(static_cast<int>(e.code())) + ": " + e.what());
  }
  return found;
}

// Exactly one error, with this code and this whole text.
inline void check_refusal(const lm::model_description& m, code expected, const std::string& text,
                          const lm::fit_options& options = {}, const lm::data_table& data = small_table()) {
  CHECK(refusals(m, data, options) == std::vector<std::string>{std::to_string(static_cast<int>(expected)) + ": " + text});
}

// "" when check() gives a plan, otherwise the text of its refusal
inline std::string accepted(const lm::model_description& m, const lm::data_table& data = small_table(),
                            const lm::fit_options& options = {}) {
  std::string all;
  for (const std::string& r : refusals(m, data, options)) all += r + "\n";
  return all;
}

inline std::int64_t count_of(const lm::model_plan& p, const std::string& what) {
  const auto at = std::ranges::find(p.counts, what, &lm::planned_count::what);
  return at == p.counts.end() ? -1 : at->count;
}

// "mu: intercept -> integrated", one line for each entry of the roles, the labels in brackets
inline std::vector<std::string> roles(const lm::model_plan& p) {
  std::vector<std::string> lines;
  for (const lm::planned_term& t : p.terms) {
    std::string line = t.equation + ": " + t.term;
    for (std::size_t k = 0; k < t.coefficients.size(); ++k)
      line += (k ? ", " : " [") + t.coefficients[k] + (k + 1 == t.coefficients.size() ? "]" : "");
    lines.push_back(line + " -> " + (!t.role ? "held" : *t.role == lm::integrated ? "integrated" : "criterion"));
  }
  return lines;
}

}  // namespace plan_test
