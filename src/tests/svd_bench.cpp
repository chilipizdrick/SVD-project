#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lib/benchmark/runner.h"
#include "lib/benchmark/types.h"

using namespace SVD_Project::Benchmark;

namespace {

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

RunOptions parse_options(const std::vector<std::string>& args) {
  RunOptions opt;

  for (size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    auto need = [&](const std::string& flag) -> std::string {
      if (i + 1 >= args.size()) {
        throw std::invalid_argument("Missing value for " + flag);
      }
      return args[++i];
    };

    if (a == "--algo") {
      for (const auto& v : split_csv(need(a))) {
        opt.algorithms.insert(to_lower_copy(v));
      }
    } else if (a == "--diag") {
      for (const auto& v : split_csv(need(a))) {
        opt.diagonalizers.insert(to_lower_copy(v));
      }
    } else if (a == "--matrix") {
      for (const auto& v : split_csv(need(a))) {
        opt.matrices.insert(to_lower_copy(v));
      }
    } else if (a == "--size") {
      opt.sizes.clear();
      for (const auto& tok : split_csv(need(a))) {
        auto sz = parse_matrix_size(tok);
        if (!sz) throw std::invalid_argument("Invalid matrix size: " + tok);
        opt.sizes.push_back(*sz);
      }
    } else if (a == "--trials") {
      opt.trials = std::stoi(need(a));
      if (opt.trials <= 0) throw std::invalid_argument("--trials must be >= 1");
    } else if (a == "--seed") {
      opt.base_seed = std::stoull(need(a));
    } else if (a == "-o" || a == "--output") {
      opt.output_path = need(a);
    } else if (a == "--quiet") {
      opt.quiet = true;
    } else {
      throw std::invalid_argument("Unknown option: " + a);
    }
  }

  return opt;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);

  try {
    execute_benchmark_run(parse_options(args));
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
