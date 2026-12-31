// The step of a recursion driven by scores, chosen from the description, and its fields in the engine's model. Private to
// src/model. The coordinates and the rows of its equations are given by the caller, plain_lowering in lower_plain.cpp.
#pragma once

#include <laplace/engine/recursion_step.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_lowering {

// One coefficient of the step: it multiplies the score, or the level, of parameter `source`, `lag` rows before.
struct step_coefficient {
  std::string name;  // kappa[1], xi[1], kappa[sigma, 1]
  std::size_t level = 0;
  int source = 0;
  bool of_level = false;
  int lag = 1;
  const term_sum* equation = nullptr;  // none: a constant
  int slot = -1;
  int predictor = -1;  // its linear predictor, when it is read from a value
  int value = -1;      // the value of the model that gives it
  bool read = false;
  engine::row_step_start_value start;
};

struct step_level {
  int parameter = 0;
  int predictor = 0;  // the linear predictor that its state enters
  std::string name;  // of the parameter
  const term_sum* inside = nullptr;
  const recursion_start* start = nullptr;  // none: stationary
  bool stationary = false;                 // its coefficients of its own states are kept where it is so
  int constant_slot = -1, start_slot = -1;
};

struct inside_column {
  std::size_t level;
  std::vector<double> value;
  int slot;
};

// a number per series that multiplies one coordinate in the start of a level
struct start_column {
  std::size_t level;
  std::vector<double> value;
  int slot;
};

struct recursion_plan {
  engine::recursion_step_kind step = engine::recursion_step_kind::gas_joint;
  std::string order, series;
  std::optional<double> scaling;
  recursion_start_kind start = recursion_start_kind::stationary;
  std::vector<step_level> levels;              // in the order of the law's parameters
  std::vector<step_coefficient> coefficients;  // own ones by level, then the scores and the levels of others
  std::vector<inside_column> inside;
  std::vector<start_column> start_columns;  // of a free start, beside the coordinate `start_slot` of each level
  std::vector<int> predictors;  // of the parameters, by index
};

// The recursion that `equations` place, one list of terms per linear predictor of `s`; none if there is none. `predictors`
// has, for each parameter, the predictor of the linear terms of its equation, -1 for an equation without them. The step is
// chosen and what it cannot hold is refused.
std::optional<recursion_plan> plan_recursion(const model_content& m, const std::vector<lowered_parameter>& parameters,
                                             const std::vector<std::vector<const model_term*>>& equations,
                                             const std::vector<int>& predictors, const engine::row_model_spec& s);

// Gives a predictor, after the others, to each coefficient that is read, in their order, and the nodes of the scale of
// the own past states. Returns how many predictors.
int add_coefficient_values(recursion_plan& r, engine::row_model_spec& s);

// The weights of the columns, given by rows, whose sum is nearest to one in every row, by least squares (start_values.cpp).
std::vector<double> constant_weights(const std::vector<std::vector<double>>& columns);

// The recursion's fields and its charts, once every slot is known. `series` counts the series from zero, and
// `start_given` holds the starts by series, then by level.
void write_recursion(const recursion_plan& r, std::vector<int> series, std::vector<double> order,
                     std::vector<double> start_given, engine::row_model_spec& s);

// What was chosen for a level, in sentences; `with_constant` says whether its equation has a constant.
std::vector<std::string> recursion_sentences(const recursion_plan& r, const step_level& level, bool with_constant);

[[noreturn]] void refuse_recursion(model_error_code code, const std::string& parameter, const std::string& part,
                                   const std::string& sentence, std::string remedy = {},
                                   exceeded_capacity capacity = {});

}  // namespace laplace::model::detail_lowering
