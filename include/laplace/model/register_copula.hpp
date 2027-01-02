// Entering the kernels of a copula in the catalogue of laplace::model: the unit that calls enter_copula_form() compiles
// them. A header of its own, since the units of the other laws do not need the copula.
#pragma once

#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/mv_censored.hpp>
#include <laplace/model/register_law.hpp>
#include <laplace/model/register_structures.hpp>

namespace laplace::model {

namespace detail_register {

template <class T>
struct copula_type;
template <class T>
struct copula_type<distrib::mv_censored_distrib<T>> : copula_type<T> {};
template <class E, class... D>
struct copula_type<distrib::elliptical_copula_distrib<E, D...>> {
  using law = distrib::elliptical_copula_distrib<E, D...>;
  using structure = typename law::structure_type;
  static constexpr std::size_t n_margins = sizeof...(D);

  static coupling_description coupling() {
    const structure_description correlation = structure_of<structure>::description();
    return law::student ? student_coupling(correlation) : gaussian_coupling(correlation);
  }
  static std::vector<std::vector<std::string>> parameters() { return {parameter_names<D>()...}; }
  static std::vector<const engine::unit_law_operations*> margin_operations() {
    return {&engine::unit_law_operations_on<D>()...};
  }
  static law instance(const structure_description& correlation, const std::vector<int>& codes) {
    const int dimension = static_cast<int>(codes.size());
    return law(structure_at<structure>::make(correlation, dimension), codes.data(), dimension, inner_law<D>()...);
  }
};

}  // namespace detail_register

/// \ingroup model_compiled_forms
/// \brief Compiles a copula and enters it as a form of the law `copula`.
///
/// The form serves every `copula_distrib()` with the same coupling and correlation whose margins have laws among
/// `margins`, in any order and each as many times as needed.
/// \tparam T The type: `elliptical_copula_distrib<E, D...>`, with `E` `mvgaussian1_distrib<S>` or
/// `mvstudent_t1_distrib<S>` over the structure `S` of a correlation, or
/// `mvgaussian2_distrib<S>` or `mvstudent_t2_distrib<S>` over `unit_diagonal_inverse_pdmat<graph_pdmat>` for
/// `correlation_inverse_structure(graph_correlation(pairs))`. Or `mv_censored_distrib` of one with a Gaussian copula, which
/// makes the form for censored responses.
/// \tparam Lists The kinds of list to compile it for: `laplace::engine::distrib_list`.
/// \param margins The names of the laws `D...`, in their order.
/// \return `true`, so that a constant with static storage can call it.
/// \throw laplace::model::model_error If the names are not as many as the laws, or as distrib_registry::add_form(). The
/// parameters of a name are compared with those of its type when the form is used, since the catalogue may not be
/// complete before.
template <class T, template <class...> class... Lists>
bool enter_copula_form(std::vector<std::string> margins) {
  using read = detail_register::copula_type<T>;
  if (margins.size() != read::n_margins)
    throw model_error(model_error_code::length_mismatch, {},
                      "enter_copula_form: " + std::to_string(margins.size()) + " names for " +
                          std::to_string(read::n_margins) + " laws of margins");
  const coupling_description coupling = read::coupling();
  distrib_compiled_form f = detail_register::compiled_form<T, Lists...>(
      {.structure = coupling.name + "(" + structure_text(coupling.correlation) + ")", .margins = margins, .windowed = distrib::distrib_is_censored<T>()});
  const auto instance_of = [margins](const distrib_description& law, int dimension) {
    std::vector<int> codes;
    for (const distrib_description& margin : law.margins) {
      std::size_t code = 0;
      while (code < margins.size() && margins[code] != margin.name) ++code;
      if (code == margins.size())
        throw model_error(model_error_code::not_compiled, {.missing_parts = {"margins"}},
                          "the compiled copula has no margin `" + margin.name + "`");
      std::vector<std::string> names;
      for (const distrib_parameter& p : distrib_catalogue().entry(margin.name).parameters) names.push_back(p.name);
      if (names != read::parameters()[code])
        throw model_error(model_error_code::contradictory_statement, {},
                          "the form of `copula` given for a margin `" + margin.name + "` holds a law with other parameters");
      codes.push_back(static_cast<int>(code));
    }
    if (dimension != static_cast<int>(codes.size()))
      throw model_error(model_error_code::length_mismatch, {},
                        "`copula` has " + std::to_string(codes.size()) + " margins for a response of dimension " +
                            std::to_string(dimension));
    return read::instance(law.coupling->correlation, codes);
  };
  f.write_instance = [instance_of](const distrib_description& law, int dimension, engine::row_model_spec& spec) {
    const T instance(instance_of(law, dimension));
    spec.response_dimension = dimension;
    spec.distrib = 0;
    spec.distrib_instance = engine::make_row_distrib_instance(instance);
    return instance.param_size(0);
  };
  f.unit_operations = &engine::unit_law_operations_on<typename read::law>();  // the law before censoring
  f.unit_instance = [instance_of](const distrib_description& law, int dimension) {
    return engine::make_row_distrib_instance(instance_of(law, dimension));
  };
  f.margin_operations = read::margin_operations();
  distrib_catalogue().add_form("copula", std::move(f));
  return true;
}

}  // namespace laplace::model
