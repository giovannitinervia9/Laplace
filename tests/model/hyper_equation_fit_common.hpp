// Shared by the tests of equations of hyperparameters where a standard deviation goes to zero.
#pragma once

#include "after_fit_common.hpp"

#include <cstdint>
#include <functional>

namespace hyper_equation_test {

using namespace after_fit_test;

// Subjects in groups. The effects of a subject have the standard deviation of its group; where that is 0 the mean of the
// responses of the subject is made exactly that of the model, so that the estimate is 0 for any noise.
struct grouped_subjects {
  numbers y, x;                        // rows; x varies within the subject
  std::vector<int> g, group;           // rows: subject, group
  labels subject_names, group_names;   // "s0", "s1", ...; "A", "B", "C", ...
  numbers z;                           // rows: a number for each subject
  std::vector<numbers> indicator;      // for each group its 0/1 column
  lm::data_table table;                // y, x, z, factors `g` and `group`, columns `in_A`, `in_B`, ...

  grouped_subjects(std::uint64_t seed, const numbers& sd_of_group, int subjects_of_group, int rows_of_subject,
                   double noise) {
    std::vector<int> subject_group;
    numbers subject_z, subject_sd;
    for (std::size_t j = 0; j < sd_of_group.size(); ++j)
      for (int k = 0; k < subjects_of_group; ++k) {
        subject_group.push_back(static_cast<int>(j));
        subject_z.push_back(static_cast<double>(j));
        subject_sd.push_back(sd_of_group[j]);
      }
    fill(seed, subject_group, subject_z, subject_sd, static_cast<int>(sd_of_group.size()), rows_of_subject, noise);
  }

  grouped_subjects(std::uint64_t seed, const numbers& z_of_subject, const std::function<double(double)>& sd_of_z,
                   int rows_of_subject, double noise) {
    std::vector<int> subject_group(z_of_subject.size(), 0);
    numbers subject_sd;
    subject_sd.reserve(z_of_subject.size());
    for (const double zv : z_of_subject) subject_sd.push_back(sd_of_z(zv));
    fill(seed, subject_group, z_of_subject, subject_sd, 1, rows_of_subject, noise);
  }

  grouped_subjects(const grouped_subjects&) = delete;
  grouped_subjects& operator=(const grouped_subjects&) = delete;

 private:
  void fill(std::uint64_t seed, const std::vector<int>& subject_group, const numbers& subject_z,
            const numbers& subject_sd, int n_groups, int rows_of_subject, double noise) {
    et::rng r(seed);
    const auto groups = static_cast<std::size_t>(n_groups);
    for (std::size_t j = 0; j < groups; ++j) group_names.push_back(std::string(1, static_cast<char>('A' + j)));
    indicator.resize(groups);
    for (std::size_t s = 0; s < subject_sd.size(); ++s) {
      subject_names.push_back("s" + std::to_string(s));
      const double sd = subject_sd[s];
      const double b = sd * r.norm();
      numbers xs(static_cast<std::size_t>(rows_of_subject));
      numbers es(static_cast<std::size_t>(rows_of_subject));
      double mean_x = 0.0;
      for (int m = 0; m < rows_of_subject; ++m) {
        const auto sm = static_cast<std::size_t>(m);
        xs[sm] = r.norm();
        es[sm] = noise * r.norm();
        mean_x += xs[sm];
      }
      mean_x /= static_cast<double>(rows_of_subject);
      for (double& v : xs) v -= mean_x;
      double mean_shift = 0.0;
      if (sd == 0.0) {
        for (int m = 0; m < rows_of_subject; ++m) {
          const auto sm = static_cast<std::size_t>(m);
          mean_shift += es[sm] + 0.3 * xs[sm];
        }
        mean_shift /= static_cast<double>(rows_of_subject);
      }
      const int grp = subject_group[s];
      const double zs = subject_z[s];
      for (int m = 0; m < rows_of_subject; ++m) {
        const auto sm = static_cast<std::size_t>(m);
        g.push_back(static_cast<int>(s));
        group.push_back(grp);
        z.push_back(zs);
        x.push_back(xs[sm]);
        y.push_back(0.5 + 0.3 * xs[sm] + b + es[sm] - mean_shift);
        for (std::size_t j = 0; j < groups; ++j) indicator[j].push_back(j == static_cast<std::size_t>(grp) ? 1.0 : 0.0);
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_column("z", z);
    table.add_factor("g", g, subject_names);
    table.add_factor("group", group, group_names);
    for (std::size_t j = 0; j < groups; ++j) table.add_column("in_" + group_names[j], indicator[j]);
  }
};

// Poisson counts for subjects in groups: arrivals before time 1 of a process with rate exp(0.2 + 0.3 x + b).
struct poisson_subjects {
  numbers y, x;
  std::vector<int> g, group;
  labels subject_names, group_names;
  std::vector<numbers> indicator;
  lm::data_table table;

  poisson_subjects(std::uint64_t seed, const numbers& sd_of_group, int subjects_of_group, int rows_of_subject) {
    et::rng r(seed);
    const std::size_t groups = sd_of_group.size();
    for (std::size_t j = 0; j < groups; ++j) group_names.push_back(std::string(1, static_cast<char>('A' + j)));
    indicator.resize(groups);
    int s = 0;
    for (std::size_t j = 0; j < groups; ++j) {
      for (int k = 0; k < subjects_of_group; ++k, ++s) {
        subject_names.push_back("s" + std::to_string(s));
        const double b = sd_of_group[j] * r.norm();
        numbers xs(static_cast<std::size_t>(rows_of_subject));
        double mean_x = 0.0;
        for (int m = 0; m < rows_of_subject; ++m) {
          xs[static_cast<std::size_t>(m)] = r.norm();
          mean_x += xs[static_cast<std::size_t>(m)];
        }
        mean_x /= static_cast<double>(rows_of_subject);
        for (double& v : xs) v -= mean_x;
        for (int m = 0; m < rows_of_subject; ++m) {
          const double xi = xs[static_cast<std::size_t>(m)];
          const double rate = std::exp(0.2 + 0.3 * xi + b);
          double t = 0.0;
          int arrivals = 0;
          for (;;) {
            t -= std::log(r.unif()) / rate;
            if (t > 1.0) break;
            ++arrivals;
          }
          g.push_back(s);
          group.push_back(static_cast<int>(j));
          x.push_back(xi);
          y.push_back(static_cast<double>(arrivals));
          for (std::size_t q = 0; q < groups; ++q) indicator[q].push_back(q == j ? 1.0 : 0.0);
        }
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("g", g, subject_names);
    table.add_factor("group", group, group_names);
    for (std::size_t j = 0; j < groups; ++j) table.add_column("in_" + group_names[j], indicator[j]);
  }

  poisson_subjects(const poisson_subjects&) = delete;
  poisson_subjects& operator=(const poisson_subjects&) = delete;
};

// y ~ 1 + x + a constant for each subject, whose standard deviation has this equation
inline lm::model_description model_with_sd(const lm::term_sum& equation, const std::string& law = "gaussian1") {
  lm::model_description d;
  auto u = d.effects("u", {.by = "g", .size = 1});
  u.hyper("sd") = equation;
  d.response("y", lm::named_distrib(law));
  d.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u[1];
  return d;
}

// the variance of v'u, u the numbers on the criterion, from f.data().criterion_covariance (by columns, zeros where nothing is estimated)
inline double variance_of(const lm::fitted_model& f, const numbers& v) {
  const std::size_t m = f.data().u.size();
  const numbers& cov = f.data().criterion_covariance;
  REQUIRE(v.size() == m);
  REQUIRE(cov.size() == m * m);
  double sum = 0.0;
  for (std::size_t c = 0; c < m; ++c)
    for (std::size_t r = 0; r < m; ++r) sum += v[r] * cov[c * m + r] * v[c];
  return sum;
}

// the row of hyper_table() whose `label` is this one
inline std::size_t row_of_label(const lm::fitted_model& f, const std::string& label) {
  return row_of(f.hyper_table(), {{"label", label}});
}

// prints the certificate and hyper_table() (name, label, free_estimate, free_standard_error, state) where LAPLACE_PRINT_ERRORS is set
inline void print_fit(const std::string& what, const lm::fitted_model& f) {
  if (std::getenv("LAPLACE_PRINT_ERRORS") == nullptr) return;
  const lm::fit_certificate& cert = f.certificate();
  const char* state_name = "unknown";
  switch (cert.state) {
    case lm::certificate_state::converged: state_name = "converged"; break;
    case lm::certificate_state::boundary: state_name = "boundary"; break;
    case lm::certificate_state::not_converged: state_name = "not_converged"; break;
    case lm::certificate_state::unknown: state_name = "unknown"; break;
  }
  std::printf("%s: state=%s boundary=%zu reason=%s\n", what.c_str(), state_name, cert.boundary.size(),
              cert.reason.c_str());
  for (const lm::boundary_coordinate& b : cert.boundary)
    std::printf("  boundary %-16s %-16s value=%12.6g dir=%d\n", b.owner.c_str(), b.name.c_str(), b.value, b.direction);
  const lm::result_table& h = f.hyper_table();
  for (std::size_t i = 0; i < h.row_count(); ++i)
    std::printf("  %-16s %-16s %12.6g %12.6g %s\n", h.text("name")[i].c_str(), h.text("label")[i].c_str(),
                h.numbers("free_estimate")[i], h.numbers("free_standard_error")[i], h.text("state")[i].c_str());
}

}  // namespace hyper_equation_test
