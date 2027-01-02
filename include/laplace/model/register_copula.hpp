// Entering the kernels of a copula in the catalogue of laplace::model: the unit that calls enter_copula_form() compiles
// them. A header of its own, since the units of the other laws do not need the copula.
#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>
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
  static std::vector<std::vector<std::string>> parameters() { return {parameter_names<typename form_of<D>::law>()...}; }
  // what follows the name of each law in distrib_form::margins
  static std::vector<std::string> properties() {
    const auto text = [](const distrib_form& form) {
      return form == distrib_form{} ? std::string{} : " (" + form_text(form) + ")";
    };
    return {text(form_of<D>::form())...};
  }
  static std::vector<const engine::unit_law_operations*> margin_operations() {
    return {&engine::unit_law_operations_on<D>()...};
  }
  // `codes`: the law of each margin in `D...`. Two margins with one law have the same points of mass.
  static law instance(const distrib_description& d, const std::vector<int>& codes) {
    const int dimension = static_cast<int>(codes.size());
    return [&]<std::size_t... J>(std::index_sequence<J...>) {
      return law(structure_at<structure>::make(d.coupling->correlation, dimension), codes.data(), dimension,
                 margin_law<D>(d, std::ranges::find(codes, static_cast<int>(J)) - codes.begin())...);
    }(std::index_sequence_for<D...>{});
  }
  template <class M>
  static M margin_law(const distrib_description& d, std::ptrdiff_t k) {
    if (k < std::ssize(d.margins)) return form_of<M>::instance(d.margins[static_cast<std::size_t>(k)], 1);
    if constexpr (is_atom_mixture<M>) return M{};  // no margin reads it
    else return inner_law<M>();
  }
  // the law of a margin alone, `code` being its place in `D...`
  static engine::row_distrib_instance margin_instance(const distrib_description& margin, std::size_t code) {
    engine::row_distrib_instance out;
    std::size_t j = 0;
    ((j++ == code ? void(out = engine::make_row_distrib_instance(form_of<D>::instance(margin, 1))) : void()), ...);
    return out;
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
/// \param margins The laws `D...` in their order, each as margin_text() writes it: `gamma1`, or `gamma1 (adjusted)` for
/// `atom_mixture_distrib<gamma1_distrib, atom_mode::adjusted>`.
/// \return `true`, so that a constant with static storage can call it.
/// \throw laplace::model::model_error If the names are not as many as the laws, or say other points of mass, or as
/// distrib_registry::add_form(). The
/// parameters of a name are compared with those of its type when the form is used, since the catalogue may not be
/// complete before.
template <class T, template <class...> class... Lists>
bool enter_copula_form(std::vector<std::string> margins) {
  using read = detail_register::copula_type<T>;
  if (margins.size() != read::n_margins)
    throw model_error(model_error_code::length_mismatch, {},
                      "enter_copula_form: " + std::to_string(margins.size()) + " names for " +
                          std::to_string(read::n_margins) + " laws of margins");
  const std::vector<std::string> properties = read::properties();
  for (std::size_t j = 0; j < margins.size(); ++j)
    if (margins[j].substr(std::min(margins[j].find(' '), margins[j].size())) != properties[j])
      throw model_error(model_error_code::contradictory_statement, {},
                        "enter_copula_form: the name `" + margins[j] + "` is given to a law whose properties are `" +
                            properties[j] + "`");
  const coupling_description coupling = read::coupling();
  distrib_compiled_form f = detail_register::compiled_form<T, Lists...>(
      {.structure = coupling.name + "(" + structure_text(coupling.correlation) + ")", .margins = margins, .windowed = distrib::distrib_is_censored<T>()});
  const auto code_of = [margins](const distrib_description& margin) {
    return static_cast<std::size_t>(std::ranges::find(margins, margin_text(margin)) - margins.begin());
  };
  const auto instance_of = [margins, code_of](const distrib_description& law, int dimension) {
    std::vector<int> codes;
    for (const distrib_description& margin : law.margins) {
      const std::size_t code = code_of(margin);
      if (code == margins.size())
        throw model_error(model_error_code::not_compiled, {.missing_parts = {"margins"}},
                          "the compiled copula has no margin `" + margin_text(margin) + "`");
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
    return read::instance(law, codes);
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
  f.margin_instance = [code_of](const distrib_description& margin) {
    return read::margin_instance(margin, code_of(margin));
  };
  distrib_catalogue().add_form("copula", std::move(f));
  return true;
}

}  // namespace laplace::model
