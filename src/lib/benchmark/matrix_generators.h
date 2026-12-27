#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "types.h"

namespace SVD_Project::Benchmark {

inline uint64_t derive_instance_seed(uint64_t base_seed,
                                     const std::string& kind, int m, int n,
                                     int trial) {
  std::vector<uint32_t> data;
  data.reserve(5 + kind.size());
  data.push_back(static_cast<uint32_t>(base_seed));
  data.push_back(static_cast<uint32_t>(base_seed >> 32));
  data.push_back(static_cast<uint32_t>(m));
  data.push_back(static_cast<uint32_t>(n));
  data.push_back(static_cast<uint32_t>(trial));
  for (unsigned char ch : kind) data.push_back(ch);

  std::seed_seq seq(data.begin(), data.end());
  uint32_t out[2];
  seq.generate(out, out + 2);
  return (static_cast<uint64_t>(out[1]) << 32) | out[0];
}

inline std::mt19937_64 make_rng(uint64_t seed, uint32_t stream = 0) {
  std::seed_seq seq{static_cast<uint32_t>(seed),
                    static_cast<uint32_t>(seed >> 32), stream};
  return std::mt19937_64(seq);
}

inline void clamp_min_entries(Eigen::MatrixXd& A) {
  for (Eigen::Index j = 0; j < A.cols(); ++j) {
    for (Eigen::Index i = 0; i < A.rows(); ++i) {
      if (std::abs(A(i, j)) < 1e-16) {
        A(i, j) = (A(i, j) >= 0.0) ? 1e-16 : -1e-16;
      }
    }
  }
}

// Haar-distributed random orthogonal matrix via Householder QR with R_ii > 0
inline Eigen::MatrixXd generate_orthogonal_matrix(int n, std::mt19937_64& rng) {
  std::normal_distribution<double> dist(0.0, 1.0);
  Eigen::MatrixXd M(n, n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      M(i, j) = dist(rng);
    }
  }
  Eigen::HouseholderQR<Eigen::MatrixXd> qr(M);
  Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(n, n);
  Eigen::MatrixXd R = qr.matrixQR().triangularView<Eigen::Upper>();
  for (int i = 0; i < n; ++i) {
    if (R(i, i) < 0.0) {
      Q.col(i) = -Q.col(i);
    }
  }
  return Q;
}

inline MatrixInstance build_from_spectrum(int m, int n,
                                          const Eigen::VectorXd& S_true_in,
                                          uint64_t seed) {
  int p = std::min(m, n);
  Eigen::VectorXd S_true = S_true_in;
  std::sort(S_true.data(), S_true.data() + p, std::greater<double>());

  auto rng = make_rng(seed);
  Eigen::MatrixXd U = generate_orthogonal_matrix(m, rng);
  Eigen::MatrixXd V = generate_orthogonal_matrix(n, rng);

  MatrixInstance inst;
  inst.A = U.leftCols(p) * S_true.asDiagonal() * V.leftCols(p).transpose();
  clamp_min_entries(inst.A);
  inst.S_true = std::move(S_true);
  inst.seed = seed;
  return inst;
}

inline MatrixInstance build_graded_spiked_instance(
    int m, int n, const std::vector<int>& block_cols, Eigen::VectorXd S,
    uint64_t seed) {
  int p = std::min(m, n);
  auto rng = make_rng(seed);

  // Block-orthogonal U_graded (m x p) so each cluster's rows live at its own
  // scale without O(eps * sigma_max) entry contamination, then randomly
  // permute rows (orthogonal) and apply dense Haar V^T.
  Eigen::MatrixXd U_blocks = Eigen::MatrixXd::Zero(m, p);
  int row_off = 0;
  int col_off = 0;
  for (size_t b = 0; b < block_cols.size(); ++b) {
    int c_sz = block_cols[b];
    int r_sz = c_sz + (b + 1 == block_cols.size() ? (m - p) : 0);
    Eigen::MatrixXd Qb = generate_orthogonal_matrix(r_sz, rng);
    U_blocks.block(row_off, col_off, r_sz, c_sz) = Qb.leftCols(c_sz);
    row_off += r_sz;
    col_off += c_sz;
  }

  std::vector<int> perm(m);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  Eigen::MatrixXd U_perm(m, p);
  for (int i = 0; i < m; ++i) U_perm.row(i) = U_blocks.row(perm[i]);

  Eigen::MatrixXd V = generate_orthogonal_matrix(n, rng);

  MatrixInstance inst;
  inst.A = U_perm * S.asDiagonal() * V.leftCols(p).transpose();
  // Do not clamp entries to 1e-16: graded small-cluster rows are legitimately
  // O(1e-6) and preserve exact relative precision.
  std::sort(S.data(), S.data() + p, std::greater<double>());
  inst.S_true = std::move(S);
  inst.seed = seed;
  return inst;
}

struct MatrixFamilyEntry {
  std::string name;
  std::string description;
  std::function<MatrixInstance(int m, int n, int trial, int total_trials,
                               uint64_t seed)>
      generator;
};

class MatrixRegistry {
 public:
  static const MatrixRegistry& instance() {
    static const MatrixRegistry reg = create_default();
    return reg;
  }

  const std::vector<MatrixFamilyEntry>& entries() const { return entries_; }

  const MatrixFamilyEntry* find(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &entries_[it->second];
  }

  std::vector<std::string> names() const {
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto& e : entries_) out.push_back(e.name);
    return out;
  }

  void register_family(MatrixFamilyEntry entry) {
    auto generate = std::move(entry.generator);
    entry.generator = [generate](int m, int n, int trial, int total,
                                 uint64_t seed) {
      if (m <= 0 || n <= 0)
        throw std::invalid_argument("Matrix dimensions must be positive");
      return generate(m, n, trial, total, seed);
    };
    index_[entry.name] = entries_.size();
    entries_.push_back(std::move(entry));
  }

 private:
  std::vector<MatrixFamilyEntry> entries_;
  std::map<std::string, size_t> index_;

  static MatrixRegistry create_default() {
    MatrixRegistry reg;

    // 1. Wide Dynamic Range (10^-9 to 10^+9)
    reg.register_family(
        {"wide_hdr", "Log-spaced spectrum from 1e-9 to 1e+9 (cond ~ 1e18)",
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           Eigen::VectorXd S(p);
           for (int i = 0; i < p; ++i) {
             double t = static_cast<double>(i) / std::max(1, p - 1);
             S(i) = std::pow(10.0, 9.0 - 18.0 * t);
           }
           return build_from_spectrum(m, n, S, seed);
         }});

    // 2. Clustered High Dynamic Range (10^-6 to 10^+6, delta 1e-15..1e-10,
    // spacing 1e-10..1e+2)
    reg.register_family(
        {"clustered_hdr",
         "Clustered HDR 1e-6..1e6 (internal delta 1e-15..1e-10, spacing "
         "1e-10..1e2)",
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           const std::vector<double> centers = {
               1e-6,        1e-6 + 1e-10, 1e-4, 1e-2,  1.0,
               1.0 + 1e-10, 1.0 + 1e-4,   2.0,  102.0, 1e6};
           const std::vector<double> deltas = {1e-15, 1e-14, 1e-13, 1e-12,
                                               1e-15, 1e-13, 1e-11, 1e-10,
                                               1e-10, 1e-10};
           int K = static_cast<int>(centers.size());
           Eigen::VectorXd S(p);
           int cur = 0;
           for (int k = 0; k < K && cur < p; ++k) {
             int n_k = (k == K - 1) ? (p - cur) : std::max(1, p / K);
             if (cur + n_k > p) n_k = p - cur;
             double C_k = centers[k];
             double delta = deltas[k];
             for (int j = 0; j < n_k; ++j) {
               double rel = (n_k > 1)
                                ? (static_cast<double>(j) / (n_k - 1)) * delta
                                : 0.0;
               S(cur + j) = C_k * (1.0 + rel);
             }
             cur += n_k;
           }
           return build_from_spectrum(m, n, S, seed);
         }});

    // 3. Random Uniform Spectrum
    reg.register_family(
        {"random_uniform",
         "Uniform singular values in [1.0, 100.0] with Haar U, V",
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           auto rng = make_rng(seed, 1);
           std::uniform_real_distribution<double> dist(1.0, 100.0);
           Eigen::VectorXd S(p);
           for (int i = 0; i < p; ++i) S(i) = dist(rng);
           if (p >= 2) {
             S(0) = 1.0;
             S(1) = 100.0;
           }
           return build_from_spectrum(m, n, S, seed);
         }});

    // 4. Spiked Equal Clusters (graded block-orthogonal U + dominant 1e10 spike
    //     + 4 large exact-multiplicity plateaus in 2 near-touching pairs, cond
    //     ~ 1e15)
    reg.register_family(
        {"spiked_clusters",
         "Graded spiked clusters: 1e10 spike + twin exact plateaus {1+1e-12, "
         "1} & {1e-5(1+1e-8), 1e-5} (cond=1e15)",
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           Eigen::VectorXd S(p);
           if (p > 0) {
             S(0) = 1e10;
           }
           const std::vector<double> plateaus = {1.0 + 1e-12, 1.0,
                                                 1e-5 * (1.0 + 1e-8), 1e-5};
           int rem = std::max(0, p - 1);
           int K = static_cast<int>(plateaus.size());

           std::vector<int> block_cols;
           if (p > 0) block_cols.push_back(1);
           int cur = 1;
           for (int k = 0; k < K && cur < p; ++k) {
             int n_k = rem / K + (k < (rem % K) ? 1 : 0);
             if (n_k > 0) {
               block_cols.push_back(n_k);
               for (int j = 0; j < n_k && cur < p; ++j) {
                 S(cur++) = plateaus[k];
               }
             }
           }
           return build_graded_spiked_instance(m, n, block_cols, std::move(S),
                                               seed);
         }});

    // 5. Spiked Noisy Clusters (graded block-orthogonal U + jittered ~1e10
    // spike
    //     + 4 large tight noisy clusters with randomized centers &
    //     intra-cluster noise)
    reg.register_family(
        {"spiked_clusters_noisy",
         "Graded spiked noisy clusters: ~1e10 spike + 4 randomized tight noisy "
         "clusters around {1, 1e-5} (cond~1e15)",
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           auto s_rng = make_rng(seed, 1);
           std::uniform_real_distribution<double> scale_dist(0.8, 1.2);
           std::uniform_real_distribution<double> log_gap_hi(-12.5, -11.5);
           std::uniform_real_distribution<double> log_gap_lo(-8.5, -7.5);
           std::uniform_real_distribution<double> unit_noise(-1.0, 1.0);

           Eigen::VectorXd S(p);
           double spike = 1e10 * scale_dist(s_rng);
           if (p > 0) {
             S(0) = spike;
           }

           double c_hi = scale_dist(s_rng);
           double gap_hi = std::pow(10.0, log_gap_hi(s_rng));
           // Keep lower cluster safely above 1e-15 * spike so all values count
           // in delta/eta
           double c_lo = std::max(1.2e-15 * spike, 1e-5 * scale_dist(s_rng));
           double gap_lo = std::pow(10.0, log_gap_lo(s_rng));

           const std::vector<double> centers = {c_hi * (1.0 + gap_hi), c_hi,
                                                c_lo * (1.0 + gap_lo), c_lo};
           const std::vector<double> rel_noise = {1e-13, 1e-13, 1e-9, 1e-9};

           int rem = std::max(0, p - 1);
           int K = static_cast<int>(centers.size());

           std::vector<int> block_cols;
           if (p > 0) block_cols.push_back(1);
           int cur = 1;
           for (int k = 0; k < K && cur < p; ++k) {
             int n_k = rem / K + (k < (rem % K) ? 1 : 0);
             if (n_k > 0) {
               block_cols.push_back(n_k);
               for (int j = 0; j < n_k && cur < p; ++j) {
                 double jitter = 1.0 + rel_noise[k] * unit_noise(s_rng);
                 S(cur++) = centers[k] * jitter;
               }
             }
           }
           return build_graded_spiked_instance(m, n, block_cols, std::move(S),
                                               seed);
         }});

    return reg;
  }
};

}  // namespace SVD_Project::Benchmark
