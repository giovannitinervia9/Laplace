// Shared CSV reader and Kokkos verification harness for the correlation
// matrix structures (tests/data/reference/pdmat_correlation.csv).
#pragma once

#include <doctest/doctest.h>
#include <laplace/pdmat/core.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace laplace_test_corr {

namespace lp = laplace::pdmat;

struct CorrRow {
  std::string case_name;
  int point = 0;
  std::string quantity;
  int order = 0;
  int idx[6] = {-1, -1, -1, -1, -1, -1};
  std::vector<double> values;
};

inline std::vector<CorrRow> read_correlation_csv(const std::string& path) {
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), (std::string("failed to open ") + path));
  std::string line;
  std::getline(in, line);  // header
  std::vector<CorrRow> rows;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string x;
    while (std::getline(ss, x, ',')) f.push_back(x);
    if (f.size() < 11) continue;
    CorrRow r;
    r.case_name = f[0];
    r.point = std::stoi(f[1]);
    r.quantity = f[2];
    r.order = std::stoi(f[3]);
    for (int k = 0; k < 6; ++k) r.idx[k] = std::stoi(f[4 + k]);
    r.values.reserve(f.size() - 10);
    for (std::size_t k = 10; k < f.size(); ++k) r.values.push_back(std::strtod(f[k].c_str(), nullptr));
    rows.push_back(std::move(r));
  }
  return rows;
}

inline std::map<int, std::vector<double>> case_thetas(const std::vector<CorrRow>& rows, const char* name) {
  std::map<int, std::vector<double>> out;
  for (const auto& r : rows)
    if (r.case_name == name && r.quantity == "theta") out[r.point] = r.values;
  return out;
}

inline int quantity_id(const std::string& q) {
  if (q == "M") return 0;
  if (q == "Minv") return 1;
  if (q == "L") return 2;
  if (q == "logdet") return 3;
  return -1;
}

template <int K, class S>
KOKKOS_INLINE_FUNCTION bool eval_struct_k(const S& s, int q, const int* tup, const double* t, double* out, double* w) {
  int idx[K];
  for (int k = 0; k < K; ++k) idx[k] = tup[k];
  if (q == 0) return s.template matrix_dk<K>(t, idx, out, w);
  if (q == 1) return s.template inverse_dk<K>(t, idx, out, w);
  if (q == 2) {
    if constexpr (S::closed_factor) {
      return s.template cholesky_dk<K>(t, idx, out, w);
    } else {
      return false;
    }
  }
  out[0] = s.template log_det_dk<K>(t, idx, w);
  return true;
}

template <class S>
KOKKOS_INLINE_FUNCTION void eval_struct(const S& s, int q, int K, const int* tup, const double* t, double* out, double* w) {
  const int n = q == 3 ? 1 : lp::packed_size(s.dim);
  bool nz = true;
  switch (K) {
    case 0:
      if (q == 0) s.matrix(t, out, w);
      else if (q == 1) s.inverse(t, out, w);
      else if (q == 2) {
        if constexpr (S::closed_factor) {
          s.cholesky(t, out, w);
        } else {
          nz = false;
        }
      } else {
        out[0] = s.log_det(t, w);
      }
      break;
    case 1: nz = eval_struct_k<1>(s, q, tup, t, out, w); break;
    case 2: nz = eval_struct_k<2>(s, q, tup, t, out, w); break;
    case 3: nz = eval_struct_k<3>(s, q, tup, t, out, w); break;
    case 4: nz = eval_struct_k<4>(s, q, tup, t, out, w); break;
    case 5: nz = eval_struct_k<5>(s, q, tup, t, out, w); break;
    default: nz = eval_struct_k<6>(s, q, tup, t, out, w); break;
  }
  if (!nz)
    for (int k = 0; k < n; ++k) out[k] = 0.0;
}

// Unscale packed entry k of a structure M_ij = e^(-s_i - s_j) R_ij before
// measuring norms and errors: without it the small entries of a matrix with
// very different scales would not be checked.
inline double entry_unscale(int q, int p, int n_scales, const std::vector<double>& theta, std::size_t k) {
  if (n_scales <= 0 || q == 3) return 1.0;
  int i = 0;
  int kk = int(k);
  while (i + 1 < p && kk >= i + 1) {
    kk -= i + 1;
    ++i;
  }
  const int j = kk;
  const double si = theta[n_scales == 1 ? 0 : i];
  const double sj = theta[n_scales == 1 ? 0 : j];
  if (q == 0) return std::exp(si) * std::exp(sj);
  if (q == 1) return std::exp(-si) * std::exp(-sj);
  return std::exp(si);
}

template <class S>
void check_case(const char* name, const S& s, const double (&bound)[4][7], int n_scales = 0) {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/pdmat_correlation.csv";
  const auto all_rows = read_correlation_csv(path);
  const auto thetas = case_thetas(all_rows, name);
  REQUIRE_MESSAGE(!thetas.empty(), (std::string("no theta rows for case ") + std::string(name)));

  std::vector<const CorrRow*> eval_rows;
  for (const auto& r : all_rows) {
    if (r.case_name != name) continue;
    const int q = quantity_id(r.quantity);
    if (q < 0) continue;
    eval_rows.push_back(&r);
  }
  REQUIRE_MESSAGE(!eval_rows.empty(), (std::string("no data rows for case ") + std::string(name)));

  const int nr = int(eval_rows.size());
  const int npar = std::max(1, s.n_params());
  const int nout = lp::packed_size(s.dim);
  const int sw = std::max(1, s.scratch_size());

  Kokkos::View<int**, Kokkos::LayoutRight> meta("corr_meta", nr, 8);
  Kokkos::View<double**, Kokkos::LayoutRight> tt("corr_theta", nr, npar);
  auto hm = Kokkos::create_mirror_view(meta);
  auto ht = Kokkos::create_mirror_view(tt);
  for (int i = 0; i < nr; ++i) {
    const CorrRow& r = *eval_rows[i];
    hm(i, 0) = quantity_id(r.quantity);
    hm(i, 1) = r.order;
    for (int k = 0; k < 6; ++k) hm(i, 2 + k) = r.idx[k];
    const auto& tv = thetas.at(r.point);
    for (int k = 0; k < npar; ++k) ht(i, k) = k < int(tv.size()) ? tv[k] : 0.0;
  }
  Kokkos::deep_copy(meta, hm);
  Kokkos::deep_copy(tt, ht);

  Kokkos::View<double**, Kokkos::LayoutRight> y("corr_y", nr, nout);
  const int chunk = std::min(nr, 64);
  Kokkos::View<double**, Kokkos::LayoutRight> scratch("corr_scratch", chunk, sw);
  const S sc = s;

  for (int i0 = 0; i0 < nr; i0 += chunk) {
    const int i1 = std::min(nr, i0 + chunk);
    Kokkos::parallel_for(
      "pdmat_correlation_check", Kokkos::RangePolicy<>(i0, i1), KOKKOS_LAMBDA(int i) {
        const int q = meta(i, 0);
        const int K = meta(i, 1);
        int tup[6];
        for (int k = 0; k < 6; ++k) tup[k] = meta(i, 2 + k);
        const double* t = &tt(i, 0);
        double* out = &y(i, 0);
        double* w = &scratch(i - i0, 0);
        for (int k = 0; k < nout; ++k) out[k] = 0.0;
        eval_struct(sc, q, K, tup, t, out, w);
      });
    Kokkos::fence();
  }

  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);

  std::map<std::pair<int, int>, double> q0_max;
  for (const CorrRow* rp : eval_rows) {
    if (rp->order != 0) continue;
    const int q = quantity_id(rp->quantity);
    const auto& tv = thetas.at(rp->point);
    double mx = 0.0;
    for (std::size_t k = 0; k < rp->values.size(); ++k) {
      const double u = entry_unscale(q, s.dim, n_scales, tv, k);
      mx = std::fmax(mx, std::fabs(rp->values[k] * u));
    }
    q0_max[{rp->point, q}] = mx;
  }

  const char* qnames[4] = {"M", "Minv", "L", "logdet"};
  double worst[4][7] = {};
  int count[4][7] = {};
  const double eps = std::ldexp(1.0, -52);

  for (int i = 0; i < nr; ++i) {
    const CorrRow& r = *eval_rows[i];
    const int q = quantity_id(r.quantity);
    const int K = r.order;
    ++count[q][K];
    const auto& tv = thetas.at(r.point);
    double d_max = 0.0;
    for (std::size_t k = 0; k < r.values.size(); ++k) {
      const double u = entry_unscale(q, s.dim, n_scales, tv, k);
      d_max = std::fmax(d_max, std::fabs(r.values[k] * u));
    }
    double scale = std::fmax(q0_max[{r.point, q}], d_max);
    if (scale == 0.0) scale = 1.0;
    double err = 0.0;
    for (std::size_t k = 0; k < r.values.size(); ++k) {
      const double u = entry_unscale(q, s.dim, n_scales, tv, k);
      const double e = std::fabs(hy(i, int(k)) * u - r.values[k] * u);
      err = std::fmax(err, std::isfinite(e) ? e : INFINITY);
    }
    const double ulp = err / (scale * eps);
    if (!(ulp <= worst[q][K])) worst[q][K] = ulp;
  }

  for (int q = 0; q < 4; ++q) {
    for (int K = 0; K <= 6; ++K) {
      if (count[q][K] == 0) continue;
      MESSAGE(std::string(name) << " " << std::string(qnames[q]) << " K=" << K << " worst=" << worst[q][K] << " ulp");
      CHECK_MESSAGE(worst[q][K] <= bound[q][K],
                    std::string(name) << " " << std::string(qnames[q]) << " K=" << K << " worst=" << worst[q][K]);
    }
  }
}

}  // namespace laplace_test_corr
