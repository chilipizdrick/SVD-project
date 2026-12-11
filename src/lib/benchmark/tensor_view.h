#pragma once

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "query.h"
#include "types.h"

namespace SVD_Project::Benchmark {

inline std::string get_axis_value(const BenchmarkRecord& r,
                                  const std::string& axis) {
  std::string a = to_lower_copy(axis);
  if (a == "algo" || a == "algorithm") return r.coord.algorithm;
  if (a == "diag_solver" || a == "solver") return r.coord.solver_key();
  if (a == "diag" || a == "diagonalizer") return r.coord.diagonalizer;
  if (a == "matrix" || a == "matrix_kind" || a == "kind")
    return r.coord.matrix_kind;
  if (a == "size" || a == "matrix_size") return r.coord.size.label();
  if (a == "problem") return r.coord.problem_key();
  if (a == "dtype") return r.coord.dtype;
  if (a == "trial") return std::to_string(r.coord.trial);
  if (a == "concurrency") return to_string(r.concurrency);
  return "";
}

enum class TrialMode { Exact, Mean, Max, Min };

struct SliceOptions {
  std::string metric{"omega_U"};
  std::string row_axis{"solver"};
  std::string col_axis{"matrix_kind"};
  std::string table_axis;  // empty for 2D slice; e.g. "diagonalizer" for 3D
  TrialMode trial_mode{TrialMode::Mean};
  int exact_trial{0};
  bool broadcast_baselines{false};
  std::string format{"ascii"};  // ascii | csv
  QueryExprPtr filter;
};

struct CellStats {
  double value{std::numeric_limits<double>::quiet_NaN()};
  int count{0};
  bool is_broadcast{false};
  bool internally_parallel{false};
  ConcurrencyModel concurrency{ConcurrencyModel::Serial};
  int rank{0};  // 1-based rank within its column (problem)
};

struct SliceTable2D {
  std::string title;
  std::vector<std::string> rows;
  std::vector<std::string> cols;
  std::vector<std::vector<CellStats>> cells;
};

inline double aggregate_trials(const std::vector<double>& vals, TrialMode mode) {
  std::vector<double> valid;
  for (double v : vals) {
    if (std::isfinite(v)) valid.push_back(v);
  }
  if (valid.empty()) return std::numeric_limits<double>::quiet_NaN();
  if (mode == TrialMode::Max) {
    return *std::max_element(valid.begin(), valid.end());
  }
  if (mode == TrialMode::Min) {
    return *std::min_element(valid.begin(), valid.end());
  }
  double sum = std::accumulate(valid.begin(), valid.end(), 0.0);
  return sum / static_cast<double>(valid.size());
}

inline std::vector<BenchmarkRecord> filter_records(
    const std::vector<BenchmarkRecord>& all, const QueryExprPtr& filter) {
  if (!filter) return all;
  std::vector<BenchmarkRecord> out;
  for (const auto& r : all) {
    if (filter->eval(QueryContext::from_record(r))) out.push_back(r);
  }
  return out;
}

inline std::vector<SliceTable2D> build_slice_tables(
    const std::vector<BenchmarkRecord>& records_in, const SliceOptions& opt) {
  auto filtered = filter_records(records_in, opt.filter);
  if (opt.trial_mode == TrialMode::Exact) {
    std::vector<BenchmarkRecord> exact;
    for (const auto& r : filtered) {
      if (r.coord.trial == opt.exact_trial) exact.push_back(r);
    }
    filtered = std::move(exact);
  }

  std::vector<std::string> table_keys;
  if (opt.table_axis.empty()) {
    table_keys.push_back("");
  } else {
    std::set<std::string> seen;
    for (const auto& r : filtered) {
      std::string tk = get_axis_value(r, opt.table_axis);
      if (opt.broadcast_baselines &&
          (opt.table_axis == "diag" || opt.table_axis == "diagonalizer") &&
          tk == "none") {
        continue;
      }
      if (seen.insert(tk).second) table_keys.push_back(tk);
    }
    if (table_keys.empty()) table_keys.push_back("none");
  }

  bool split_by_diag =
      (opt.table_axis == "diag" || opt.table_axis == "diagonalizer");

  std::vector<SliceTable2D> tables;
  const bool row_is_metric = (to_lower_copy(opt.row_axis) == "metric");
  const bool col_is_metric = (to_lower_copy(opt.col_axis) == "metric");
  const auto& metric_defs = all_metrics_info();

  for (const auto& tk : table_keys) {
    SliceTable2D tbl;
    if (row_is_metric || col_is_metric) {
      tbl.title = opt.table_axis.empty()
                      ? "All Metrics"
                      : (opt.table_axis + " = " + tk);
    } else {
      tbl.title = opt.table_axis.empty()
                      ? ("metric = " + opt.metric)
                      : (opt.table_axis + " = " + tk + " | metric = " + opt.metric);
    }

    std::vector<std::string> row_order;
    std::vector<std::string> col_order;
    std::set<std::string> row_set, col_set;

    struct Bucket {
      std::vector<double> vals;
      bool broadcast{false};
      ConcurrencyModel cm{ConcurrencyModel::Serial};
    };
    std::map<std::pair<std::string, std::string>, Bucket> buckets;

    if (row_is_metric) {
      for (const auto& m : metric_defs) {
        row_set.insert(m.key);
        row_order.push_back(m.key);
      }
    }
    if (col_is_metric) {
      for (const auto& m : metric_defs) {
        col_set.insert(m.key);
        col_order.push_back(m.key);
      }
    }

    for (const auto& r : filtered) {
      bool is_bc = false;
      if (!opt.table_axis.empty()) {
        std::string rtk = get_axis_value(r, opt.table_axis);
        if (rtk != tk) {
          if (opt.broadcast_baselines && split_by_diag && rtk == "none") {
            is_bc = true;
          } else {
            continue;
          }
        }
      }
      if (col_is_metric && !row_is_metric) {
        std::string rk = get_axis_value(r, opt.row_axis);
        if (is_bc) rk += " [baseline]";
        if (row_set.insert(rk).second) row_order.push_back(rk);
        for (const auto& m : metric_defs) {
          auto& b = buckets[{rk, m.key}];
          b.vals.push_back(r.metrics.get(m.key));
          b.broadcast = b.broadcast || is_bc;
          b.cm = r.concurrency;
        }
      } else if (row_is_metric && !col_is_metric) {
        std::string ck = get_axis_value(r, opt.col_axis);
        if (is_bc) ck += " [baseline]";
        if (col_set.insert(ck).second) col_order.push_back(ck);
        for (const auto& m : metric_defs) {
          auto& b = buckets[{m.key, ck}];
          b.vals.push_back(r.metrics.get(m.key));
          b.broadcast = b.broadcast || is_bc;
          b.cm = r.concurrency;
        }
      } else {
        std::string rk = get_axis_value(r, opt.row_axis);
        if (is_bc) rk += " [baseline]";
        std::string ck = get_axis_value(r, opt.col_axis);
        if (row_set.insert(rk).second) row_order.push_back(rk);
        if (col_set.insert(ck).second) col_order.push_back(ck);

        auto& b = buckets[{rk, ck}];
        b.vals.push_back(r.metrics.get(opt.metric));
        b.broadcast = b.broadcast || is_bc;
        b.cm = r.concurrency;
      }
    }

    tbl.rows = std::move(row_order);
    tbl.cols = std::move(col_order);
    tbl.cells.assign(tbl.rows.size(), std::vector<CellStats>(tbl.cols.size()));

    for (size_t ri = 0; ri < tbl.rows.size(); ++ri) {
      for (size_t ci = 0; ci < tbl.cols.size(); ++ci) {
        auto it = buckets.find({tbl.rows[ri], tbl.cols[ci]});
        if (it != buckets.end()) {
          CellStats cs;
          cs.value = aggregate_trials(it->second.vals, opt.trial_mode);
          cs.count = static_cast<int>(it->second.vals.size());
          cs.is_broadcast = it->second.broadcast;
          cs.concurrency = it->second.cm;
          cs.internally_parallel = is_internally_parallel(cs.concurrency);
          tbl.cells[ri][ci] = cs;
        }
      }
    }

    if (row_is_metric && !col_is_metric) {
      // Rank columns within each directional metric row
      for (size_t ri = 0; ri < tbl.rows.size(); ++ri) {
        auto mi = find_metric_info(tbl.rows[ri]);
        if (mi && !mi->directional) continue;
        std::vector<std::pair<double, size_t>> order;
        for (size_t ci = 0; ci < tbl.cols.size(); ++ci) {
          if (std::isfinite(tbl.cells[ri][ci].value)) {
            order.emplace_back(tbl.cells[ri][ci].value, ci);
          }
        }
        std::sort(order.begin(), order.end());
        for (size_t k = 0; k < order.size(); ++k) {
          tbl.cells[ri][order[k].second].rank = static_cast<int>(k + 1);
        }
      }
    } else {
      // Rank rows within each column (skipping non-directional metrics if col_is_metric)
      for (size_t ci = 0; ci < tbl.cols.size(); ++ci) {
        if (col_is_metric) {
          auto mi = find_metric_info(tbl.cols[ci]);
          if (mi && !mi->directional) continue;
        }
        std::vector<std::pair<double, size_t>> order;
        for (size_t ri = 0; ri < tbl.rows.size(); ++ri) {
          if (std::isfinite(tbl.cells[ri][ci].value)) {
            order.emplace_back(tbl.cells[ri][ci].value, ri);
          }
        }
        std::sort(order.begin(), order.end());
        for (size_t k = 0; k < order.size(); ++k) {
          tbl.cells[order[k].second][ci].rank = static_cast<int>(k + 1);
        }
      }
    }

    tables.push_back(std::move(tbl));
  }
  return tables;
}

inline std::string format_metric_value(const std::string& metric, double v) {
  if (!std::isfinite(v)) return "N/A";
  std::ostringstream oss;
  if (metric == "time_ms") {
    oss << std::fixed << std::setprecision(2) << v;
  } else {
    oss << std::scientific << std::setprecision(2) << v;
  }
  return oss.str();
}

inline void render_tables(std::ostream& out,
                          const std::vector<SliceTable2D>& tables,
                          const SliceOptions& opt) {
  const bool row_is_metric = (to_lower_copy(opt.row_axis) == "metric");
  const bool col_is_metric = (to_lower_copy(opt.col_axis) == "metric");
  auto cell_metric = [&](const SliceTable2D& tbl, size_t r, size_t c) -> std::string {
    if (col_is_metric) return tbl.cols[c];
    if (row_is_metric) return tbl.rows[r];
    return opt.metric;
  };

  for (const auto& tbl : tables) {
    if (opt.format == "csv") {
      out << "# " << tbl.title << "\n";
      out << opt.row_axis;
      for (const auto& c : tbl.cols) out << "," << c;
      out << "\n";
      for (size_t r = 0; r < tbl.rows.size(); ++r) {
        out << tbl.rows[r];
        for (size_t c = 0; c < tbl.cols.size(); ++c) {
          out << "," << format_metric_value(cell_metric(tbl, r, c), tbl.cells[r][c].value);
        }
        out << "\n";
      }
      out << "\n";
    } else {
      // Pretty ASCII
      std::vector<size_t> widths(tbl.cols.size() + 1, 10);
      widths[0] = std::max<size_t>(opt.row_axis.size(), 16);
      for (const auto& r : tbl.rows) widths[0] = std::max(widths[0], r.size());
      for (size_t c = 0; c < tbl.cols.size(); ++c) {
        widths[c + 1] = std::max<size_t>(tbl.cols[c].size(), 12);
      }
      size_t total_w = widths[0] + 2;
      for (size_t c = 0; c < tbl.cols.size(); ++c) total_w += widths[c + 1] + 2;

      out << "\n" << std::string(total_w, '=') << "\n";
      out << "  " << tbl.title << "\n";
      out << std::string(total_w, '=') << "\n";
      out << std::left << std::setw(static_cast<int>(widths[0]) + 2)
          << opt.row_axis;
      for (size_t c = 0; c < tbl.cols.size(); ++c) {
        out << std::right << std::setw(static_cast<int>(widths[c + 1]) + 2)
            << tbl.cols[c];
      }
      out << "\n" << std::string(total_w, '-') << "\n";
      for (size_t r = 0; r < tbl.rows.size(); ++r) {
        out << std::left << std::setw(static_cast<int>(widths[0]) + 2)
            << tbl.rows[r];
        for (size_t c = 0; c < tbl.cols.size(); ++c) {
          const auto& cs = tbl.cells[r][c];
          std::string s = format_metric_value(cell_metric(tbl, r, c), cs.value);
          if (cs.rank == 1) s = "*" + s;
          out << std::right << std::setw(static_cast<int>(widths[c + 1]) + 2)
              << s;
        }
        out << "\n";
      }
      out << std::string(total_w, '=') << "\n";
      out << "  * = best in group\n";
    }
  }
}

}  // namespace SVD_Project::Benchmark
