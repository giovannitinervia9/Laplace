// The compiled forms of a law and the choice of one: see include/laplace/model/compiled_forms.hpp.
#include <laplace/model/compiled_forms.hpp>

#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/model_error.hpp>

#include "name_list.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <utility>

namespace laplace::model {
namespace {

using detail_names::listed_names;
using detail_names::quoted;

// The laws whose windowed form was compared with the law itself and with its truncation
// (tests/distrib/test_window_form_*.cpp, tests/model/test_catalogue_forms_window_*.cpp). A law is added here with its test.
constexpr std::string_view window_verified[] = {
    "gaussian1", "gaussian2", "gaussian3", "beta", "cauchy", "chisq", "exponential", "gamma1", "gamma2", "gumbel",
    "invgauss", "laplace1", "laplace2", "logistic", "lognormal1", "lognormal2", "pseudohuber", "skewnormal", "skewt",
    "student_t1", "student_t2", "weibull", "bernoulli", "betabinom", "binomial", "geometric", "negbin1", "negbin2",
    "pig", "poisson", "powerexp"};

bool special(const engine::law_capabilities& c) {
  return c.smooth_of_value || c.response_through_node || c.score_recursion || c.hidden_states || c.latent_classes;
}

// what is asked, in the words of a message: a part beyond the plain rows hides them
std::string asked_text(engine::law_capabilities c) {
  c.rows = c.rows && !special(c);
  c.vector_response = false;
  return engine::law_capabilities_text(c);
}

void add_once(std::vector<std::string>& list, const std::string& item) {
  if (std::ranges::find(list, item) == list.end()) list.push_back(item);
}

// The parts of `asked` that `compiled` lacks, as codes.
std::vector<std::string> missing_parts(const distrib_compiled_form& compiled, const distrib_form& asked,
                                       const engine::law_capabilities& needed) {
  const distrib_form& have = compiled.form;
  std::vector<std::string> parts;
  if (!asked.structure.empty() && asked.structure != have.structure) parts.push_back("structure");
  if (std::ranges::any_of(asked.margins, [&](const std::string& m) {
        return std::ranges::find(have.margins, m) == have.margins.end();
      }))
    parts.push_back("margins");
  if (asked.transformed && !have.transformed) parts.push_back("transformed");
  if (asked.truncated && !have.truncated) parts.push_back("truncated");
  if (asked.atoms != have.atoms) {
    const auto asked_inflated = std::ranges::count(asked.atoms, atom_kind::inflated);
    const auto have_inflated = std::ranges::count(have.atoms, atom_kind::inflated);
    const auto asked_adjusted = std::ranges::count(asked.atoms, atom_kind::adjusted);
    const auto have_adjusted = std::ranges::count(have.atoms, atom_kind::adjusted);
    if (asked_inflated == have_inflated && asked_adjusted == have_adjusted) {
      if (asked_inflated > 0) parts.push_back("inflated");
      if (asked_adjusted > 0) parts.push_back("adjusted");
    } else {
      if (asked_inflated > have_inflated) parts.push_back("inflated");
      if (asked_adjusted > have_adjusted) parts.push_back("adjusted");
    }
  }
  if (asked.components > 1 && asked.components != have.components) parts.push_back("components");
  if (asked.windowed && !have.windowed) parts.push_back("windowed");
  if (parts.empty() && !form_serves(have, asked)) parts.push_back("plain");

  const engine::law_capabilities& cap = compiled.capabilities;
  if (needed.rows && !special(needed) && !cap.rows) parts.push_back("rows");
  if (needed.smooth_of_value && !cap.smooth_of_value) parts.push_back("smooth_of_value");
  if (needed.response_through_node && !cap.response_through_node) parts.push_back("response_through_node");
  if (needed.score_recursion && !cap.score_recursion) parts.push_back("score_recursion");
  if (needed.hidden_states != 0 && needed.hidden_states != cap.hidden_states) parts.push_back("hidden_states");
  if (needed.latent_classes != 0 && needed.latent_classes != cap.latent_classes) parts.push_back("latent_classes");
  if (needed.third_cumulant && !cap.third_cumulant) parts.push_back("third_cumulant");
  return parts;
}

[[noreturn]] void refuse(const distrib_catalogue_entry& entry, const distrib_form& form,
                         const engine::law_capabilities& needed) {
  std::vector<std::string> own, same_form, any;  // the forms of this law; the laws that serve the request; those with a form
  engine::law_capabilities here;                 // what the asked form of this law does
  bool form_exists = false;
  for (const std::string& name : distrib_catalogue().names()) {
    for (const distrib_compiled_form& f : distrib_catalogue().entry(name).forms) {
      add_once(any, name);
      if (name == entry.name) add_once(own, form_text(f.form));
      if (!form_serves(f.form, form)) continue;
      if (name == entry.name) here = here | f.capabilities, form_exists = true;
      else if (law_capabilities_cover(f.capabilities, needed)) add_once(same_form, name);
    }
  }
  std::vector<std::string> parts = {"law"};
  if (!entry.forms.empty()) {
    parts = missing_parts(entry.forms.front(), form, needed);
    for (std::size_t i = 1; i < entry.forms.size(); ++i)
      if (std::vector<std::string> one = missing_parts(entry.forms[i], form, needed); one.size() < parts.size())
        parts = std::move(one);
  }
  const auto fail = [&](const std::string& sentence) {
    const std::string unit = law_unit_name(entry.name, form, needed);
    throw model_error(model_error_code::not_compiled, {.unit = unit, .missing_parts = parts}, sentence);
  };
  if (any.empty()) fail("no law has a compiled form in this program");
  if (own.empty())
    fail(quoted(entry.name) + " has no compiled form in this program; the laws that have one are " +
             listed_names(any, entry.name));
  std::string sentence = quoted(entry.name) + " in the form " + quoted(form_text(form));
  if (form_exists)
    sentence += " is not compiled for " + asked_text(needed) + "; it is compiled for " +
                engine::law_capabilities_text(here);
  else
    sentence += " is not compiled; its compiled forms are " + listed_names(own, form_text(form));
  if (!same_form.empty())
    sentence += "; the laws compiled in that form for " + asked_text(needed) + " are " + listed_names(same_form, entry.name);
  fail(sentence);
  std::abort();  // not reached
}

[[noreturn]] void not_verified(const std::string& sentence, std::string remedy, std::string unit = {}) {
  throw model_error(model_error_code::unsupported_combination, {.unit = std::move(unit)},
                    sentence + ": not verified in this version", std::move(remedy));
}

// `gamma1`, `gamma1_adjusted` or `gamma1_adjusted2` from the text of a margin; empty for a property that no unit has
std::string unit_of_margin(const std::string& margin) {
  const std::size_t open = margin.find(" (");
  if (open == std::string::npos) return margin;
  for (const std::string kind : {"adjusted", "inflated"}) {
    std::string points = kind;
    for (int count = 1; count <= 6; ++count, points += ", " + kind)
      if (margin.compare(open, std::string::npos, " (" + points + ")") == 0)
        return margin.substr(0, open) + "_" + kind + (count > 1 ? std::to_string(count) : "");
  }
  return "";
}

const distrib_compiled_form* compiled(const distrib_catalogue_entry& entry, const distrib_form& form,
                                      const engine::law_capabilities& needed) {
  for (const distrib_compiled_form& f : entry.forms)
    if (form_serves(f.form, form) && law_capabilities_cover(f.capabilities, needed)) return &f;
  return nullptr;
}

}  // namespace

std::string structure_text(const structure_description& structure) {
  std::string text = structure.name;
  for (const structure_description& inner : structure.correlation) text += "(" + structure_text(inner) + ")";
  return text;
}

std::string form_text(const distrib_form& form) {
  std::string text;
  const auto add = [&](const std::string& part) { text += (text.empty() ? "" : ", ") + part; };
  if (!form.structure.empty()) add(form.structure);
  for (const std::string& margin : form.margins) text += (&margin == &form.margins.front() ? " of " : ", ") + margin;
  if (form.transformed) add("transformed");
  if (form.truncated) add("truncated");
  for (const atom_kind kind : form.atoms) add(kind == atom_kind::inflated ? "inflated" : "adjusted");
  if (form.components > 1) add(std::to_string(form.components) + " components");
  if (form.windowed) add("windowed");
  return text.empty() ? "plain" : text;
}

bool form_serves(const distrib_form& compiled, const distrib_form& described) {
  distrib_form same = compiled;
  same.margins = described.margins;
  return same == described && std::ranges::all_of(described.margins, [&](const std::string& margin) {
           return std::ranges::find(compiled.margins, margin) != compiled.margins.end();
         });
}

distrib_form described_form(const distrib_description& law, bool windowed) {
  distrib_form form;
  if (law.coupling) form.structure = law.coupling->name + "(" + structure_text(law.coupling->correlation) + ")";
  for (const distrib_description& margin : law.margins) add_once(form.margins, margin_text(margin));
  if (distrib_catalogue().entry(law.name).takes_structure) {
    structure_description s = law.structure.value_or(scaled_structure(unstructured_correlation()));
    if (s.name == "common_scale") s.name = "scaled";  // one type serves both: a flag of the instance says which
    form.structure = structure_text(s);
  }
  form.transformed = law.transformation.has_value();
  for (const atom_description& atom : law.atoms) form.atoms.push_back(atom.kind);
  if (law.components) form.components = law.components->count;
  form.windowed = windowed;
  // the bounds act before the points of mass and the components, the window of a row after them
  form.truncated = law.truncation.has_value() && !(windowed && form.atoms.empty() && form.components == 1);
  return form;
}

std::string margin_text(const distrib_description& margin) {
  const distrib_form own = described_form(margin);
  return own == distrib_form{} ? margin.name : margin.name + " (" + form_text(own) + ")";
}

std::string law_unit_name(const std::string& law, const distrib_form& form, const engine::law_capabilities& c) {
  if (!form.margins.empty()) {  // <copula>-<correlation>-<law>-<law>...
    static constexpr std::pair<std::string_view, std::string_view> correlations[] = {
        {"unstructured_correlation", "unstructured"},
        {"ar1_correlation", "ar1"},
        {"compound_symmetry_correlation", "compound_symmetry"},
        {"toeplitz_correlation", "toeplitz"},
        {"graph_correlation", "graph"},
        {"correlation_inverse(graph_correlation)", "inversegraph"}};
    const std::size_t open = form.structure.find('(');
    if (open == std::string::npos || special(c) ||
        form != distrib_form{.structure = form.structure, .margins = form.margins, .windowed = form.windowed})
      return "";
    const std::string correlation = form.structure.substr(open + 1, form.structure.size() - open - 2);
    const auto* const found = std::ranges::find(correlations, correlation, &std::pair<std::string_view, std::string_view>::first);
    if (found == std::end(correlations)) return "";
    if (form.windowed && form.structure.substr(0, open) != "gaussian") return "";
    std::string unit = (form.windowed ? "censored_" : "") + form.structure.substr(0, open) + "_" + law + "-" + std::string(found->second);
    for (const std::string& margin : form.margins) {
      const std::string part = unit_of_margin(margin);
      if (part.empty()) return "";
      unit += "-" + part;
    }
    return unit;
  }
  std::string kind;
  if (c.vector_response) kind = "";  // a vector law has one unit per structure, which does all that it can
  else if (c.latent_classes) kind = "latent" + std::to_string(c.latent_classes);
  else if (c.hidden_states) kind = "regime" + std::to_string(c.hidden_states);
  else if (c.score_recursion) kind = "recursion";
  else if (c.response_through_node) kind = "response";
  else if (c.smooth_of_value) kind = "smooth";
  const bool components = form == distrib_form{.components = form.components};  // nothing else wraps the law
  if (!kind.empty()) return components && (form.components > 1) == (c.latent_classes || c.hidden_states) ? law + "-" + kind : "";
  if (form == distrib_form{}) kind = "plain";
  else if (components) kind = "mixture" + std::to_string(form.components);
  else if (form == distrib_form{.windowed = true}) kind = "windowed";
  else if (form == distrib_form{.truncated = true}) kind = "truncated";
  else if (form == distrib_form{.transformed = true}) kind = "transformed";
  else if (!form.atoms.empty() && form == distrib_form{.atoms = std::vector(form.atoms.size(), form.atoms[0])}) {
    kind = form.atoms[0] == atom_kind::inflated ? "inflated" : "adjusted";  // points of one kind
    if (form.atoms.size() > 1) kind += std::to_string(form.atoms.size());
  }
  else if (!form.structure.empty() && form == distrib_form{.structure = form.structure}) {
    static constexpr std::pair<std::string_view, std::string_view> structures[] = {
        {"unstructured", "unstructured"},
        {"scaled(unstructured_correlation)", "scaled"},
        {"scaled_identity", "scaledidentity"},
        {"diagonal", "diagonal"},
        {"factor", "factor"},
        {"scaled(ar1_correlation)", "scaledar1"},
        {"scaled(compound_symmetry_correlation)", "scaledcompound"},
        {"scaled(toeplitz_correlation)", "scaledtoeplitz"},
        {"scaled(graph_correlation)", "scaledgraph"},
        {"scaled(correlation_inverse(graph_correlation))", "scaledinversegraph"}};
    for (const auto& [name, unit] : structures)
      if (form.structure == name && (unit != "scaledinversegraph" || law.ends_with('2'))) kind = unit;
  }
  return kind.empty() ? "" : law + "-" + kind;
}

constant_window truncation_window(const truncation_bounds& bounds) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  constant_window w;
  if (bounds.above) w.after = *bounds.above;
  if (bounds.from) w.after = std::nextafter(*bounds.from, -inf);
  if (bounds.to) w.up_to = *bounds.to;
  if (bounds.below) w.up_to = std::nextafter(*bounds.below, -inf);
  return w;
}

compiled_form_choice find_compiled_form(const distrib_description& law, const compiled_form_request& request) {
  const distrib_catalogue_entry& entry = distrib_catalogue().entry(law.name);
  const distrib_form form = described_form(law, request.windowed);
  engine::law_capabilities needed = request.capabilities;
  needed.vector_response = entry.vector;
  if (law.components && law.components->kind == component_kind::latent_classes)
    needed.latent_classes = law.components->count;
  if (law.components && law.components->kind == component_kind::hidden_states)
    needed.hidden_states = law.components->count;

  compiled_form_choice choice;
  const distrib_compiled_form* found = compiled(entry, form, needed);
  if (!found && (form == distrib_form{} || form == distrib_form{.truncated = true})) {
    found = compiled(entry, {.windowed = true}, needed);
    if (found && std::ranges::find(window_verified, entry.name) == std::end(window_verified))
      not_verified(quoted(entry.name) + " in the form " + quoted(form_text(form)) +
                       " is not compiled, and its form `windowed` in its place",
                   {}, law_unit_name(entry.name, form, needed));
    if (found)
      choice.cost = "the form `windowed` in place of " + quoted(form_text(form)) +
                    " has no expected information and is slower";
  }
  if (!found && entry.takes_margins && !form.windowed) {
    distrib_form censored = form;
    censored.windowed = true;
    found = compiled(entry, censored, needed);
    if (found) choice.cost = "the form " + quoted(form_text(censored)) + " in place of " + quoted(form_text(form)) + " is slower";
  }
  if (!found) refuse(entry, form, needed);
  choice.form = *found;
  if (found->form.windowed && !found->form.truncated) choice.window = truncation_window(law.truncation.value_or(truncation_bounds{}));

  for (const auto& [name, setting] : law.parameters)
    if (setting.state == hyper_state::hold) choice.held_by_offset.push_back(name);
  for (std::size_t k = 0; k < law.margins.size(); ++k)
    for (const auto& [name, setting] : law.margins[k].parameters)
      if (setting.state == hyper_state::hold)
        choice.held_by_offset.push_back("margin " + std::to_string(k + 1) + ": " + name);
  if (!choice.held_by_offset.empty())
    choice.cost += (choice.cost.empty() ? "" : "; ") + std::string("one linear predictor for each held parameter");
  return choice;
}

}  // namespace laplace::model
