// The components of a law in the engine's model: which equation each of their parameters reads, how the moves of a hidden
// chain are given to the engine, and what the engine holds of them. Private to src/model. The predictors, the coordinates
// and the rows are given by the caller, plain_lowering in lower_plain.cpp.
#pragma once

#include <laplace/engine/row_model.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/distrib_catalogue.hpp>

#include <string>
#include <vector>

namespace laplace::model::detail_lowering {

// What the description says of a parameter of the law. The components that share an equation have its name in common, and
// one of a component alone has the number of the component in its name: `mu`, `mu[2]`.
struct parameter_source {
  std::string equation;                   // the name of the equation
  const term_sum* terms = nullptr;        // none: a constant
  const map_description* link = nullptr;  // none: the default one
};
parameter_source source_of(const model_content& m, const described_parameter& p);

// A chain of hidden states. The engine follows it on K - 1 linear predictors without terms.
struct chain_plan {
  bool by_coordinate = false;  // each move is a coordinate; otherwise it is a value of the model, for two states only
  std::vector<int> states;     // the predictors that follow the states
  std::vector<int> moves;      // the coordinates, or the values, of the moves, row by row
  std::vector<int> start;      // the coordinates of the first state; empty: uniform
};
// Refuses more than two states whose moves are more than constants.
chain_plan plan_chain(const model_content& m);
void write_chain(const chain_plan& c, std::vector<int> series, std::vector<double> order, engine::row_model_spec& s);

// The limits of build_row_model() for latent classes and hidden states: `law` counts the parameters of the law with the
// weights, and `predictors` the linear predictors.
void check_latent_law(const component_description& c, int law);
void check_latent_predictors(const component_description& c, int predictors);

}  // namespace laplace::model::detail_lowering
