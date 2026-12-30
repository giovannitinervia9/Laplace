#pragma once

// The score of every observation unit of a built model at given coordinates (laplace::engine): the gradient of each
// unit's log-density (or, with a latent class per group, of each group's log-density) in the model's coordinates,
// stored by rows in sparse form.
//
// The kernels are few on purpose: one per scalar law (two if its list compiles a response through a node), one per
// vector law, and for a recursion the gradient pass that exists plus kernels that do not name the law.

#include <laplace/core/config.hpp>
#include <laplace/engine/unit_values.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_unit_scores
 * \brief The score rows of every observation unit (or group, with a latent class per group), on the host, in sparse
 *        compressed row format.
 *
 * Row `r` spans indices `[row_begin[r], row_begin[r + 1])` of `coordinate` and `value`, with coordinates strictly
 * increasing and no repetition.
 * \see row_model_unit_scores(), \ref engine_unit_scores
 */
struct unit_score_rows {
  int n_rows = 0;                      ///< units in the order of the data; the groups with a latent class per group
  int n_coordinates = 0;               ///< \f$N\f$
  bool by_group = false;               ///< the rows are the groups of a latent class
  std::vector<int> group;              ///< `n_rows`: group of the row in the first grouping, -1 without groups; the row's own index when `by_group`
  std::vector<std::size_t> row_begin;  ///< `n_rows + 1`
  std::vector<int> coordinate;         ///< increasing within a row, no repetition
  std::vector<double> value;           ///< score entries matching `coordinate`
};

namespace detail_unit_scores {

using detail_unit_values::mem;
using detail_unit_values::table;
using detail_unit_values::xview;

struct latent_data {
  bool on = false;
  Kokkos::View<int*, mem> group_block;
  table probability;
};

template <bool Resp, class D>
LAPLACE_HD void score_in_inputs(const row_model_view& M, const latent_data& lat, const D& d, double y, int i, int b,
                                double* l1) {
  if constexpr (detail_latent::latent_mixture_distrib<D>) {
    if (lat.on) {
      constexpr int K = D::n_components;
      constexpr int Q = detail_latent::latent_component_t<D>::n_params;
      const int g = M.block_groups(b, 0);
      const double w = M.has_weight ? M.weight(i) : 1.0;
      for (int k = 0; k < K; ++k) {
        const double pk = lat.probability(g, k);
        const auto c1 = detail_rows::log_density_d1(d.component[k], y);
        for (int j = 0; j < Q; ++j) l1[k * Q + j] = w * pk * c1.v[j];
      }
      if (i == M.block_begin(lat.group_block(g))) {
        double A[K];
        d.log_weights(A);
        for (int j = 0; j + 1 < K; ++j) l1[K * Q + j] = lat.probability(g, j) - Kokkos::exp(A[j]);
      } else {
        for (int j = 0; j + 1 < K; ++j) l1[K * Q + j] = 0.0;
      }
      return;
    }
  }
  (void)lat, (void)i, (void)b;
  const auto t = detail_rows::unit_log_density_dk<1, Resp>(M, d, y);
  constexpr int P = D::n_params + (Resp ? 1 : 0);
  for (int j = 0; j < P; ++j) l1[j] = t.v[j];
}

template <bool Resp, class D>
void scalar_scores(const row_model_view& M, const latent_data& lat, const D& instance, const xview& x,
                   const table& value) {
  const int L = M.n_local();
  const int doubles =
      L + detail_runtime::rt_row_ws_doubles(M.R + M.n_smooths, M.n_nodes, 1, M.n_inputs(), M.smooth_node >= 0) +
      (M.smooths ? detail_smooths::list_rows_ws_doubles(*M.host_smooths, M.R, M.width, 1) : 0);
  detail_unit_values::for_each_block(
      "laplace::engine::unit_scores", M, doubles,
      LAPLACE_KERNEL_LAMBDA(const int b, double* xl) {
        const int Lb = M.n_local();
        double* const ws = xl + Lb;
        for (int s = 0; s < Lb; ++s) xl[s] = x(M.global_index(s, b));
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          double th[D::n_params + 2], l1[D::n_params + 1];
          detail_runtime::rt_forward(M, i, xl, 1, M.n_inputs(), ws, th);
          const double* const rec = &M.unit_record(i, 0);
          const D d = distrib::distrib_at_unit(instance, th, rec + 1);
          const double y = detail_rows::unit_response<Resp, D>(th, rec);
          score_in_inputs<Resp>(M, lat, d, y, i, b, l1);
          detail_runtime::rt_row_backward<row_quantity::gradient>(M, i, xl, M.n_inputs(), ws, -1.0, l1, nullptr,
                                                                  Lb > 0 ? &value(i, 0) : nullptr, nullptr);
        }
      },
      "row_model_unit_scores");
}

template <distrib::multivariate_distrib D>
void vector_scores(const row_model_view& M, const D& law, const xview& x, const table& value) {
  const distrib::mv_unit_incomplete_kernel<D> kernel(law, M.has_missing);
  const int P = kernel.param_size();
  const detail_vector::unit_value_layout Y = detail_vector::build_unit_value_layout("row_model_unit_scores", M, P, 1);
  const int L = M.n_local();
  const int kws_doubles = kernel.scratch_size(1, 0);
  const int doubles = L + 2 * P + Y.NB + Y.n_values + Y.table_doubles + Y.work_doubles + 2 * Y.n_leaves + kws_doubles;
  detail_unit_values::for_each_block(
      "laplace::engine::unit_scores_vector", M, doubles,
      LAPLACE_KERNEL_LAMBDA(const int b, double* cur) {
        const int Lb = M.n_local();
        double* const xl = cur;
        cur += Lb;
        double* const theta = cur;
        cur += P;
        double* const l1 = cur;
        cur += P;
        double* const G = cur;
        cur += Y.NB;
        double* const val = cur;
        cur += Y.n_values;
        double* const T = cur;
        cur += Y.table_doubles;
        double* const work = cur;
        cur += Y.work_doubles;
        double* const lv_val = cur;
        cur += Y.n_leaves;
        int* const lv_slot = reinterpret_cast<int*>(cur);
        int* const lv_base = lv_slot + Y.n_leaves;
        cur += Y.n_leaves;
        double* const kws = cur;
        for (int s = 0; s < Lb; ++s) xl[s] = x(M.global_index(s, b));
        const detail_vector::unit_leaves lv{Y.n_leaves, lv_slot, lv_base, lv_val};
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          detail_vector::eval_unit_values<1>(M, Y, i, xl, val, T, work, lv);
          for (int j = 0; j < P; ++j) theta[j] = val[M.parameter_value(j)];
          const auto u = kernel.prepare(&M.unit_record(i, 0), theta, 1, 0, kws);
          kernel.d1(u, l1);
          detail_vector::general_add_gradient(M, Y, P, -1.0, l1, T, lv, G, Lb > 0 ? &value(i, 0) : nullptr);
        }
      },
      "row_model_unit_scores");
}

inline row_model_view offset_with_states(const row_model& m) {
  row_model_view V = m.view;
  const row_model_view M = m.view;
  const detail_recursion::recursion_view rv = m.rec;
  table off("laplace::engine::unit_scores_offset", M.n, M.R);
  Kokkos::parallel_for(
      "laplace::engine::unit_scores_offset", Kokkos::RangePolicy<row_model_view::exec>(0, M.n),
      LAPLACE_KERNEL_LAMBDA(const int i) {
        for (int r = 0; r < M.R; ++r) off(i, r) = M.has_offset ? M.offset(i, r) : 0.0;
        if (rv.step == 2 || rv.step == 4) {
          for (int k = 0; k < rv.n_levels; ++k) off(i, rv.score_predictor[k]) += rv.store(i, rv.level_offset[k]);
        } else {
          off(i, rv.state_predictor) += rv.store(i, 0);
        }
      });
  V.offset = off;
  V.has_offset = true;
  return V;
}

inline void add_nested_state_scores(const row_model& m, const table& value) {
  const row_model_view M = m.view;
  const detail_recursion::recursion_view rv = m.rec;
  const int L = M.n_local();
  const detail_recursion::recursion_store_columns cols(M.R, rv.n_states, rv.n_terms, L, rv.n_levels);
  Kokkos::parallel_for(
      "laplace::engine::unit_scores_nested", Kokkos::RangePolicy<row_model_view::exec>(0, M.n),
      LAPLACE_KERNEL_LAMBDA(const int i) {
        for (int l = 0; l < L; ++l) {
          double s = 0.0;
          for (int k = 0; k < rv.n_levels; ++k)
            s += rv.store(i, cols.lz + k) * rv.store(i, cols.Z + rv.level_offset[k] * L + l);
          value(i, l) += s;
        }
      });
}

inline row_model_view::dview carried_scores(const row_model& m, std::vector<std::size_t>& row_at) {
  const row_model_view M = m.view;
  detail_recursion::recursion_view rv = m.rec;
  if (rv.step == 0 || rv.step == 3) {
    rv.level_slot_of[0] = rv.level_slot;
    rv.start_slot_of[0] = rv.start_slot;
  }
  const auto h_sb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rv.series_begin);
  const auto h_units = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rv.units);
  const auto h_slot_b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rv.slot_begin);

  row_at.assign(static_cast<std::size_t>(M.n), 0);
  std::vector<std::size_t> state_at_h(static_cast<std::size_t>(rv.n_series), 0);
  std::size_t total_out = 0, total_Z = 0;
  for (int s = 0; s < rv.n_series; ++s) {
    const std::size_t ms = static_cast<std::size_t>(h_slot_b(s + 1) - h_slot_b(s));
    state_at_h[static_cast<std::size_t>(s)] = total_Z;
    total_Z += static_cast<std::size_t>(rv.n_states) * ms;
    for (int idx = h_sb(s); idx < h_sb(s + 1); ++idx) {
      row_at[static_cast<std::size_t>(h_units(idx))] = total_out;
      total_out += ms;
    }
  }

  Kokkos::View<std::size_t*, mem> d_row_at("laplace::engine::unit_scores_row_at", row_at.size());
  Kokkos::View<std::size_t*, mem> d_state_at("laplace::engine::unit_scores_state_at", state_at_h.size());
  {
    const auto hr = Kokkos::create_mirror_view(d_row_at);
    for (std::size_t i = 0; i < row_at.size(); ++i) hr(i) = row_at[i];
    Kokkos::deep_copy(d_row_at, hr);
    const auto hs = Kokkos::create_mirror_view(d_state_at);
    for (std::size_t s = 0; s < state_at_h.size(); ++s) hs(s) = state_at_h[s];
    Kokkos::deep_copy(d_state_at, hs);
  }

  row_model_view::dview out("laplace::engine::unit_scores_carried", total_out);
  row_model_view::dview Zbuf("laplace::engine::unit_scores_Z", total_Z);
  Kokkos::parallel_for(
      "laplace::engine::unit_scores_carried", Kokkos::RangePolicy<row_model_view::exec>(0, rv.n_series),
      LAPLACE_KERNEL_LAMBDA(const int s) {
        const int E = M.R;
        const int S = rv.n_states, n_theta = rv.n_terms, NQ = E + S + n_theta;
        const detail_recursion::recursion_store_columns cols(E, S, n_theta, M.n_local(), rv.n_levels);
        const int ms = rv.slot_begin(s + 1) - rv.slot_begin(s);
        double* const Z = Zbuf.data() + d_state_at(s);
        if (rv.start == 1 && rv.series_begin(s) < rv.series_begin(s + 1)) {
          const int i0 = rv.units(rv.series_begin(s));
          for (int lk = 0; lk < rv.n_levels; ++lk) {
            detail_recursion::for_each_start_slot(rv, s, lk, rv.start_slot_of[lk], [&](int l, double a) {
              const int p = rv.unit_slot(i0, l);
              if (p >= 0) Z[rv.level_offset[lk] * ms + p] += a;
            });
          }
        }
        for (int idx = rv.series_begin(s); idx < rv.series_begin(s + 1); ++idx) {
          const int i = rv.units(idx);
          double* const o = out.data() + d_row_at(i);
          for (int p = 0; p < ms; ++p) {
            double v = 0.0;
            for (int lk = 0; lk < rv.n_levels; ++lk)
              v += rv.store(i, cols.lz + lk) * Z[rv.level_offset[lk] * ms + p];
            o[p] = v;
          }
          for (int l = 0; l < ms; ++l) {
            double zn[8];
            for (int k = 0; k < S; ++k) {
              double v = 0.0;
              for (int j = 0; j < S; ++j) v += rv.store(i, cols.P + k * NQ + E + j) * Z[j * ms + l];
              zn[k] = v;
            }
            for (int k = 0; k < S; ++k) Z[k * ms + l] = zn[k];
          }
          for (int k = 0; k < S; ++k) {
            for (int e = 0; e < M.width; ++e) {
              const int l = M.design_slot(i, e);
              if (l >= 0) {
                const int p = rv.unit_slot(i, l);
                if (p >= 0) Z[k * ms + p] += rv.store(i, cols.P + k * NQ + M.entry_predictor(e)) * M.design_value(i, e);
              }
            }
            for (int t = 0; t < n_theta; ++t) {
              for (int c = 0; c < detail_recursion::coefficient_row_size(rv, t); ++c) {
                const detail_recursion::coefficient_row_entry r = detail_recursion::coefficient_row(rv, i, t, c);
                const int p = rv.unit_slot(i, r.slot);
                if (p >= 0) Z[k * ms + p] += rv.store(i, cols.P + k * NQ + E + S + t) * r.value;
              }
            }
            for (int lk = 0; lk < rv.n_levels; ++lk) {
              if (k == rv.level_offset[lk] && rv.level_slot_of[lk] >= 0) {
                const int p = rv.unit_slot(i, rv.level_slot_of[lk]);
                if (p >= 0) Z[k * ms + p] += 1.0;
              }
            }
            for (int t = 0; t < rv.n_exog_terms; ++t) {
              if (k == rv.level_offset[rv.exog_level[t]]) {
                const int p = rv.unit_slot(i, rv.exog_slot[t]);
                if (p >= 0) Z[k * ms + p] += rv.exog(i, rv.exog_covariate[t]);
              }
            }
          }
        }
      });
  return out;
}

inline void block_metadata(const row_model_view& M, const Kokkos::View<int**, Kokkos::LayoutRight, mem>& coordinate,
                           const Kokkos::View<int*, mem>& group) {
  Kokkos::parallel_for(
      "laplace::engine::unit_scores_metadata", Kokkos::RangePolicy<row_model_view::exec>(0, M.n_blocks),
      LAPLACE_KERNEL_LAMBDA(const int b) {
        const int L = M.n_local();
        const int g = M.n_groupings > 0 ? M.block_groups(b, 0) : -1;
        for (int i = M.block_begin(b); i < M.block_end(b); ++i) {
          group(i) = g;
          for (int l = 0; l < L; ++l) coordinate(i, l) = M.global_index(l, b);
        }
      });
}

inline unit_score_rows collect_rows(const row_model& m, const table& value,
                                    const Kokkos::View<int**, Kokkos::LayoutRight, mem>& coordinate,
                                    const Kokkos::View<int*, mem>& group, const row_model_view::dview& carried,
                                    const std::vector<std::size_t>& row_at) {
  const int n = m.view.n, L = m.view.n_local(), N = m.n_coordinates(), n_d = m.n_data_units();
  const bool by_group = m.latent.n_classes > 0;
  const int n_rows = by_group ? m.latent.n_groups : n_d;
  const bool crossed = m.rec.n_series > 0 && m.rec.crossed;

  const auto h_val = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), value);
  const auto h_coord = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), coordinate);
  const auto h_group = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), group);

  Kokkos::View<double*, Kokkos::HostSpace> h_carried;
  Kokkos::View<int*, Kokkos::HostSpace> h_slot_b, h_slots;
  std::vector<int> series_of;
  if (crossed) {
    h_carried = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), carried);
    h_slot_b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.slot_begin);
    h_slots = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.slots);
    const auto h_sb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.series_begin);
    const auto h_units = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.rec.units);
    series_of.assign(static_cast<std::size_t>(n), -1);
    for (int s = 0; s < m.rec.n_series; ++s)
      for (int idx = h_sb(s); idx < h_sb(s + 1); ++idx) series_of[static_cast<std::size_t>(h_units(idx))] = s;
  }

  unit_score_rows r;
  r.n_rows = n_rows;
  r.n_coordinates = N;
  r.by_group = by_group;
  r.group.assign(static_cast<std::size_t>(n_rows), -1);
  if (by_group)
    for (int g = 0; g < n_rows; ++g) r.group[static_cast<std::size_t>(g)] = g;
  r.row_begin.assign(static_cast<std::size_t>(n_rows) + 1, 0);

  std::vector<std::vector<std::pair<int, double>>> rows(static_cast<std::size_t>(n_rows));
  for (int i = 0; i < n; ++i) {
    if (!by_group && m.order[static_cast<std::size_t>(i)] >= n_d) continue;
    const int row = by_group ? h_group(i) : m.order[static_cast<std::size_t>(i)];
    if (!by_group) r.group[static_cast<std::size_t>(row)] = h_group(i);
    auto& entries = rows[static_cast<std::size_t>(row)];
    for (int l = 0; l < L; ++l) entries.emplace_back(h_coord(i, l), h_val(i, l));
    if (crossed) {
      const int s = series_of[static_cast<std::size_t>(i)];
      const int sb = h_slot_b(s), ms = h_slot_b(s + 1) - sb;
      const std::size_t base = row_at[static_cast<std::size_t>(i)];
      for (int p = 0; p < ms; ++p)
        entries.emplace_back(h_slots(sb + p), h_carried(base + static_cast<std::size_t>(p)));
    }
  }

  for (int row = 0; row < n_rows; ++row) {
    r.row_begin[static_cast<std::size_t>(row)] = r.coordinate.size();
    auto& entries = rows[static_cast<std::size_t>(row)];
    std::stable_sort(entries.begin(), entries.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    for (std::size_t k = 0; k < entries.size();) {
      const int c = entries[k].first;
      double v = entries[k].second;
      ++k;
      while (k < entries.size() && entries[k].first == c) {
        v += entries[k].second;
        ++k;
      }
      r.coordinate.push_back(c);
      r.value.push_back(v);
    }
  }
  r.row_begin[static_cast<std::size_t>(n_rows)] = r.coordinate.size();
  return r;
}

inline void apply_charts(const row_model& m, const std::vector<double>& y, unit_score_rows& r) {
  if (!row_model_has_charts(m)) return;
  const auto d = row_chart_tensors(m, y.data(), 1);
  const int N = m.n_coordinates();
  std::vector<int> chart_of(static_cast<std::size_t>(N), -1);
  std::vector<int> pos_of(static_cast<std::size_t>(N), -1);
  for (int c = 0; c < static_cast<int>(m.chart_instances.size()); ++c) {
    const auto& C = m.chart_instances[static_cast<std::size_t>(c)].coordinates;
    for (int a = 0; a < static_cast<int>(C.size()); ++a) {
      chart_of[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])] = c;
      pos_of[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])] = a;
    }
  }
  std::vector<std::size_t> new_begin(static_cast<std::size_t>(r.n_rows) + 1, 0);
  std::vector<int> new_coord;
  std::vector<double> new_val;
  new_coord.reserve(r.coordinate.size());
  new_val.reserve(r.value.size());
  std::vector<std::pair<int, double>> row_entries;
  std::vector<int> touched;
  std::vector<char> seen(m.chart_instances.size(), 0);
  std::vector<double> g_chart;
  for (int row = 0; row < r.n_rows; ++row) {
    new_begin[static_cast<std::size_t>(row)] = new_coord.size();
    row_entries.clear();
    touched.clear();
    const std::size_t b = r.row_begin[static_cast<std::size_t>(row)];
    const std::size_t e = r.row_begin[static_cast<std::size_t>(row + 1)];
    for (std::size_t k = b; k < e; ++k) {
      const int coord = r.coordinate[k];
      const int c = chart_of[static_cast<std::size_t>(coord)];
      if (c < 0) {
        row_entries.emplace_back(coord, r.value[k]);
      } else if (!seen[static_cast<std::size_t>(c)]) {
        seen[static_cast<std::size_t>(c)] = 1;
        touched.push_back(c);
      }
    }
    for (int c : touched) {
      seen[static_cast<std::size_t>(c)] = 0;
      const auto& C = m.chart_instances[static_cast<std::size_t>(c)].coordinates;
      const int q = static_cast<int>(C.size());
      const auto& J = d[static_cast<std::size_t>(c)].J;
      g_chart.assign(static_cast<std::size_t>(q), 0.0);
      for (std::size_t k = b; k < e; ++k) {
        const int coord = r.coordinate[k];
        if (chart_of[static_cast<std::size_t>(coord)] == c)
          g_chart[static_cast<std::size_t>(pos_of[static_cast<std::size_t>(coord)])] = r.value[k];
      }
      for (int j = 0; j < q; ++j) {
        double s = 0.0;
        for (int a = 0; a < q; ++a)
          s += J[static_cast<std::size_t>(a) * static_cast<std::size_t>(q) + static_cast<std::size_t>(j)] *
               g_chart[static_cast<std::size_t>(a)];
        row_entries.emplace_back(C[static_cast<std::size_t>(j)], s);
      }
    }
    std::sort(row_entries.begin(), row_entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [coord, val] : row_entries) {
      new_coord.push_back(coord);
      new_val.push_back(val);
    }
  }
  new_begin[static_cast<std::size_t>(r.n_rows)] = new_coord.size();
  r.row_begin = std::move(new_begin);
  r.coordinate = std::move(new_coord);
  r.value = std::move(new_val);
}

// RecursionLaw: detail_recursion::law_in_passes of the list and D
template <class D, class RecursionLaw, bool CompileResp>
unit_score_rows evaluate_scores(const row_model& m, const xview& x) {
  const char* const who = "row_model_unit_scores";
  detail_rows::check_distrib<D>(m);
  detail_rows::check_response_compiled<D>(m, CompileResp, who);
  const D instance = detail_rows::model_instance<D>(m);
  constexpr int K = detail_unit_values::mixture_components<D>();
  if (m.latent.n_classes > 0 && K != m.latent.n_classes)
    throw std::invalid_argument(std::string(who) + ": a latent class per group needs a finite_mixture_distrib with the "
                                "model's latent_classes components");
  const int n = m.view.n, L = m.view.n_local();
  table value("laplace::engine::unit_scores_value", n, L);
  row_model_view::dview carried;
  std::vector<std::size_t> row_at;
  if constexpr (distrib::multivariate_distrib<D>) {
    vector_scores(m.view, instance, x, value);
  } else {
    latent_data lat;
    if (m.latent.n_classes > 0) {
      const unit_law_values uv = detail_unit_values::evaluate_law<D, RecursionLaw>(m, x);
      lat.on = true;
      lat.group_block = m.latent.group_block;
      lat.probability = table("laplace::engine::unit_scores_prob", m.latent.n_groups, K);
      const auto hp = Kokkos::create_mirror_view(lat.probability);
      for (int g = 0; g < m.latent.n_groups; ++g)
        for (int k = 0; k < K; ++k)
          hp(g, k) = uv.class_probability[static_cast<std::size_t>(g) * static_cast<std::size_t>(K) +
                                          static_cast<std::size_t>(k)];
      Kokkos::deep_copy(lat.probability, hp);
    }
    if (m.rec.n_series > 0) {
      if constexpr (!std::is_void_v<RecursionLaw>) {
        detail_unit_values::clear_states(m);
        row_model_view::dview acc("laplace::engine::unit_scores_gradient", 1 + m.n_coordinates());
        detail_recursion::assemble_recursive<RecursionLaw>(m, RecursionLaw{instance}, x, row_quantity::gradient, acc);
        const row_model_view V = offset_with_states(m);
        scalar_scores<false>(V, lat, instance, x, value);
        if (!m.rec.crossed) add_nested_state_scores(m, value);
        else carried = carried_scores(m, row_at);
      } else {
        throw std::invalid_argument(std::string(who) +
                                    ": the model has a recursion, whose kernels are compiled only for "
                                    "a recursive_distrib_list: name the distribs in a recursive_distrib_list, or the "
                                    "mixtures of a hidden Markov chain in a hidden_chain_distrib_list");
      }
    } else {
      if constexpr (CompileResp && D::kind == distrib::distrib_kind::continuous &&
                    !distrib::distrib_has_response_bounds<D>()) {
        if (m.view.has_response) scalar_scores<true>(m.view, lat, instance, x, value);
        else scalar_scores<false>(m.view, lat, instance, x, value);
      } else {
        scalar_scores<false>(m.view, lat, instance, x, value);
      }
    }
  }
  Kokkos::View<int**, Kokkos::LayoutRight, mem> coordinate("laplace::engine::unit_scores_coordinate", n, L);
  Kokkos::View<int*, mem> group("laplace::engine::unit_scores_group", n);
  block_metadata(m.view, coordinate, group);
  return collect_rows(m, value, coordinate, group, carried, row_at);
}

// at the natural coordinates x, after the coordinate charts
template <class List>
unit_score_rows unit_scores_x(const row_model& m, const xview& x) {
  unit_score_rows r;
  bool found = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((k++ == m.distrib
          ? (r = evaluate_scores<Ds, detail_recursion::law_in_passes<List, Ds>,
                                 distrib_list_compiles_response_v<List>>(m, x),
             found = true)
          : false),
     ...);
  }(List{});
  if (!found) throw std::invalid_argument("row_model_unit_scores: the distrib index is outside the list");
  return r;
}

}  // namespace detail_unit_scores

/**
 * \ingroup engine_unit_scores
 * \brief The score of every observation unit of model `m` at the coordinates `x`.
 *
 * Each row is \f$s_i = \partial \ell_i / \partial x\f$, where \f$\ell_i\f$ is the unit's `log_density` from
 * row_model_unit_law_values(), not multiplied by the unit's weight; with a latent class per group the rows are the
 * groups, \f$s_g = \partial F_g / \partial x\f$, with the unit weights inside \f$F_g\f$. With a response through a
 * node, the log Jacobian of the transformation (row_model_spec::contribution_value) is included in \f$\ell_i\f$. In a
 * recursion the past of the series is given, and a row holds every coordinate that the state at that unit can depend
 * on. Penalties do not enter.
 *
 * On a model with coordinate charts, `x` and the rows are in the free coordinates. A row may hold entries equal to 0.
 * In a series whose scaled score does not exist at a unit, the rows of the units after it are NaN. The table holds
 * \f$n L\f$ entries, or for series crossed with a grouping the sum over the series of units times coordinates. A
 * recursive model keeps its states in `m`, so two calls on one recursive model must not run at the same time.
 *
 * Throws `std::invalid_argument` if `x` does not have `m.n_coordinates()` numbers, if `m.distrib` is outside `List`, if
 * the model does not fit its law, if it has a response through a node and `List` is not a response_distrib_list, if it
 * has a latent class with a mismatched component count, or if it has a recursion and `List` compiles none;
 * law_capability_error on law_table when the law does not compile what the model needs. Runs on the host.
 * \tparam List A distrib list type that `m.distrib` indexes, or law_table (law_operations.hpp).
 * \param m Built model from build_row_model().
 * \param x Coordinates; on a model with coordinate charts, the free ones, as in assemble_row_model().
 * \return The score rows, in the order of the data (or by group with a latent class).
 * \see unit_score_rows, row_model_unit_law_values(), assemble_row_model(), \ref engine_unit_scores
 */
template <class List>
unit_score_rows row_model_unit_scores(const row_model& m, const std::vector<double>& x) {
  const std::vector<double> natural = row_model_chart_values(m, x);  // refuses an x of another length
  Kokkos::View<double*, row_model_view::mem> xd("laplace::engine::unit_scores_x", natural.size());
  const auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t j = 0; j < natural.size(); ++j) h(j) = natural[j];
  Kokkos::deep_copy(xd, h);
  unit_score_rows r = detail_unit_scores::unit_scores_x<List>(m, xd);
  detail_unit_scores::apply_charts(m, x, r);
  return r;
}

}  // namespace laplace::engine
