// The probabilities of the categories of a discrete vector response: see category_probabilities.hpp.
#include "category_probabilities.hpp"

#include "engine_map.hpp"
#include "name_list.hpp"
#include "ordinal_response.hpp"

#include <laplace/distrib/ordinal.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace laplace::model::detail_fit {

std::vector<std::vector<double>> category_probabilities(const lowered_model& fitted,
                                                        const std::vector<std::vector<double>>& read) {
  if (detail_ordinal::is_ordinal(fitted.law)) {
    const std::size_t P = read.size();
    const std::size_t K = P + 1;
    const std::size_t n = P == 0 ? 0 : read.front().size();
    const ordinal_options o = detail_ordinal::options_of(fitted.law);
    const distrib::ordinal_distrib law(static_cast<int>(K), o.type, detail_lowering::engine_map(o.link).map, o.reverse,
                                       0.0);
    const auto core = law.core();
    std::vector<std::vector<double>> out(K, std::vector<double>(n, std::numeric_limits<double>::quiet_NaN()));
    std::vector<double> eta(P);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t p = 0; p < P; ++p) eta[p] = read[p][i];
      if (!core.in_domain(eta.data())) continue;
      for (std::size_t j = 0; j < K; ++j) out[j][i] = std::exp(core.log_probability(eta.data(), static_cast<int>(j)));
    }
    return out;
  }

  if (fitted.law.name == "multinomial") {
    const std::vector<std::string>& coords = fitted.response_coordinates;
    const std::size_t K = coords.size();
    const std::size_t n = read.empty() ? 0 : read.front().size();
    const std::string& reference = fitted.law.reference.empty() ? coords.back() : fitted.law.reference;
    std::size_t ref_index = K - 1;
    for (std::size_t k = 0; k < K; ++k)
      if (coords[k] == reference) {
        ref_index = k;
        break;
      }
    std::vector<std::vector<double>> out(K, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
      double largest = 0.0;
      for (std::size_t p = 0; p < read.size(); ++p)
        if (read[p][i] > largest) largest = read[p][i];
      double sum = std::exp(-largest);
      out[ref_index][i] = sum;
      std::size_t p = 0;
      for (std::size_t k = 0; k < K; ++k) {
        if (k == ref_index) continue;
        const double e = std::exp(read[p++][i] - largest);
        out[k][i] = e;
        sum += e;
      }
      for (std::size_t k = 0; k < K; ++k) out[k][i] /= sum;
    }
    return out;
  }

  throw model_error(model_error_code::not_applicable, {},
                    detail_names::quoted(fitted.law.name) + " has no categories, so it has no probabilities of them",
                    "Ask for the parameters");
}

std::vector<double> category_probability_derivatives(const lowered_model& fitted,
                                                     const std::vector<std::vector<double>>& read,
                                                     const std::vector<std::vector<double>>& probabilities, std::size_t i) {
  const std::size_t P = read.size(), K = P + 1;
  std::vector<double> out(K * P);
  if (!detail_ordinal::is_ordinal(fitted.law)) {  // multinomial: d p_k / d eta_p = p_k (1{k is the category of p} - p_p)
    const std::vector<std::string>& coords = fitted.response_coordinates;
    const std::string& reference = fitted.law.reference.empty() ? coords.back() : fitted.law.reference;
    std::vector<std::size_t> category;  // of each parameter
    for (std::size_t k = 0; k < K; ++k)
      if (coords[k] != reference) category.push_back(k);
    for (std::size_t k = 0; k < K; ++k)
      for (std::size_t p = 0; p < P; ++p)
        out[k * P + p] = probabilities[k][i] * ((category[p] == k ? 1.0 : 0.0) - probabilities[category[p]][i]);
    return out;
  }
  const ordinal_options o = detail_ordinal::options_of(fitted.law);
  const distrib::mv_unit_kernel<distrib::ordinal_distrib> law(distrib::ordinal_distrib(
      static_cast<int>(K), o.type, detail_lowering::engine_map(o.link).map, o.reverse, 0.0));
  std::vector<double> eta(P), y(K), work(static_cast<std::size_t>(law.scratch_size(1, 0)));
  for (std::size_t p = 0; p < P; ++p) eta[p] = read[p][i];
  for (std::size_t k = 0; k < K; ++k) {
    y.assign(K, 0.0);
    y[k] = 1.0;
    const auto unit = law.prepare(y.data(), eta.data(), 1, 0, work.data());
    law.d1(unit, &out[k * P]);  // of the log-probability; zero outside the domain, where the probability is NaN
    for (std::size_t p = 0; p < P; ++p) out[k * P + p] *= probabilities[k][i];
  }
  return out;
}

}  // namespace laplace::model::detail_fit
