#pragma once

#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <string>

#include "types.h"

namespace SVD_Project::Benchmark {

inline std::string current_iso8601_utc() {
  auto now = std::chrono::system_clock::now();
  std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm utc_tm{};
#if defined(_WIN32)
  gmtime_s(&utc_tm, &tt);
#else
  gmtime_r(&tt, &utc_tm);
#endif
  std::ostringstream oss;
  oss << std::put_time(&utc_tm, "%Y-%m-%dT%H:%M:%SZ");
  return oss.str();
}

inline std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          std::ostringstream hex;
          hex << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << static_cast<int>(static_cast<unsigned char>(c));
          out += hex.str();
        } else {
          out.push_back(c);
        }
    }
  }
  return out;
}

inline std::string json_double(double v) {
  if (!std::isfinite(v)) return "null";
  std::ostringstream oss;
  oss << std::setprecision(17) << v;
  return oss.str();
}

struct RunHeader {
  int schema_version{kSchemaVersion};
  int metrics_schema_version{kMetricsSchemaVersion};
  std::string timestamp;
  uint64_t base_seed{42};
};

inline std::string serialize_header_jsonl(const RunHeader& h) {
  std::ostringstream oss;
  oss << "{"
      << "\"record_type\":\"run_header\","
      << "\"schema_version\":" << h.schema_version << ","
      << "\"metrics_schema_version\":" << h.metrics_schema_version << ","
      << "\"timestamp\":\"" << json_escape(h.timestamp) << "\","
      << "\"seed\":" << h.base_seed
      << "}";
  return oss.str();
}

inline std::string serialize_record_jsonl(const BenchmarkRecord& r) {
  std::ostringstream oss;
  oss << "{"
      << "\"record_type\":\"result\","
      << "\"algorithm\":\"" << json_escape(r.coord.algorithm) << "\","
      << "\"diagonalizer\":\"" << json_escape(r.coord.diagonalizer) << "\","
      << "\"matrix_kind\":\"" << json_escape(r.coord.matrix_kind) << "\","
      << "\"matrix_size\":\"" << json_escape(r.coord.size.label()) << "\","
      << "\"rows\":" << r.coord.size.rows << ","
      << "\"cols\":" << r.coord.size.cols << ","
      << "\"dtype\":\"" << json_escape(r.coord.dtype) << "\","
      << "\"trial\":" << r.coord.trial << ","
      << "\"seed\":" << r.seed << ","
      << "\"status\":\"" << to_string(r.status) << "\","
      << "\"error_msg\":\"" << json_escape(r.error_msg) << "\","
      << "\"metrics\":{"
      << "\"time_ms\":" << json_double(r.metrics.time_ms) << ","
      << "\"omega_U\":" << json_double(r.metrics.omega_U) << ","
      << "\"omega_V\":" << json_double(r.metrics.omega_V) << ","
      << "\"rho\":" << json_double(r.metrics.rho) << ","
      << "\"delta\":" << json_double(r.metrics.delta) << ","
      << "\"Delta\":" << json_double(r.metrics.Delta) << ","
      << "\"sigma_min\":" << json_double(r.metrics.sigma_min) << ","
      << "\"sigma_max\":" << json_double(r.metrics.sigma_max) << "}}";
  return oss.str();
}

}  // namespace SVD_Project::Benchmark
