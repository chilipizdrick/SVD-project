#pragma once

#include <Eigen/Dense>
#include <cctype>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace SVD_Project::Benchmark {

inline std::string to_lower_copy(std::string s) {
  for (char& ch : s) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return s;
}

inline constexpr int kSchemaVersion = 1;
inline constexpr int kMetricsSchemaVersion = 2;

enum class RunStatus { Ok = 0, Failed = 1, NonFinite = 2, Unsupported = 3 };

inline std::string to_string(RunStatus s) {
  switch (s) {
    case RunStatus::Ok:
      return "ok";
    case RunStatus::Failed:
      return "failed";
    case RunStatus::NonFinite:
      return "non_finite";
    case RunStatus::Unsupported:
      return "unsupported";
  }
  return "failed";
}

struct MatrixSize {
  int rows{0};
  int cols{0};

  std::string label() const {
    return std::to_string(rows) + "x" + std::to_string(cols);
  }

  bool operator==(const MatrixSize& o) const {
    return rows == o.rows && cols == o.cols;
  }
  bool operator<(const MatrixSize& o) const {
    int64_t area_a = static_cast<int64_t>(rows) * cols;
    int64_t area_b = static_cast<int64_t>(o.rows) * o.cols;
    if (area_a != area_b) return area_a < area_b;
    if (rows != o.rows) return rows < o.rows;
    return cols < o.cols;
  }
};

inline std::optional<MatrixSize> parse_matrix_size(const std::string& s) {
  auto pos = s.find('x');
  if (pos == std::string::npos) pos = s.find('X');
  try {
    if (pos == std::string::npos) {
      int n = std::stoi(s);
      if (n <= 0) return std::nullopt;
      return MatrixSize{n, n};
    }
    int r = std::stoi(s.substr(0, pos));
    int c = std::stoi(s.substr(pos + 1));
    if (r <= 0 || c <= 0) return std::nullopt;
    return MatrixSize{r, c};
  } catch (...) {
    return std::nullopt;
  }
}

struct TestCoord {
  std::string algorithm;
  std::string diagonalizer;  // "none" for non-polar baselines
  std::string matrix_kind;
  MatrixSize size;
  std::string dtype{"double"};
  int trial{0};
};

struct MetricValues {
  double time_ms{std::numeric_limits<double>::quiet_NaN()};
  double omega_U{std::numeric_limits<double>::quiet_NaN()};
  double omega_V{std::numeric_limits<double>::quiet_NaN()};
  double rho{std::numeric_limits<double>::quiet_NaN()};
  double delta{std::numeric_limits<double>::quiet_NaN()};
  double Delta{std::numeric_limits<double>::quiet_NaN()};
  double sigma_min{std::numeric_limits<double>::quiet_NaN()};
  double sigma_max{std::numeric_limits<double>::quiet_NaN()};
};

struct BenchmarkRecord {
  TestCoord coord;
  uint64_t seed{0};
  RunStatus status{RunStatus::Ok};
  std::string error_msg;
  MetricValues metrics;
};

struct MatrixInstance {
  Eigen::MatrixXd A;
  Eigen::VectorXd S_true;
  uint64_t seed{0};
};

struct SVDOutput {
  Eigen::MatrixXd U;
  Eigen::VectorXd S;
  Eigen::MatrixXd V;
};

}  // namespace SVD_Project::Benchmark
