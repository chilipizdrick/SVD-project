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

#include "metrics.h"
#include "types.h"

namespace SVD_Project::Benchmark {

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t derive_instance_seed(uint64_t base_seed,
                                     const std::string& kind, int m, int n,
                                     int trial) {
  uint64_t h = fnv1a_update(14695981039346656037ULL, kind.data(), kind.size());
  uint64_t combined = splitmix64(base_seed ^ h);
  combined = splitmix64(combined ^ (static_cast<uint64_t>(m) << 32) ^
                        static_cast<uint64_t>(n));
  combined = splitmix64(combined ^ static_cast<uint64_t>(trial + 1));
  return combined;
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

inline void apply_hdr_row_grading(Eigen::MatrixXd& A, int lo_exp, int hi_exp) {
  const double amax = A.cwiseAbs().maxCoeff();
  if (amax > 0.0) A /= amax;
  const Eigen::Index m = A.rows();
  for (Eigen::Index i = 0; i < m; ++i) {
    const double t = (m > 1) ? static_cast<double>(i) / (m - 1) : 0.5;
    A.row(i) *= std::pow(10.0, lo_exp + (hi_exp - lo_exp) * t);
  }
}


// Scale only the non-padded block. Mirror each rounded entry exactly.
inline void grade_symmetric_block(Eigen::MatrixXd& A, int k, int lo, int hi) {
  auto B = A.topLeftCorner(k, k);
  const double peak = B.cwiseAbs().maxCoeff();
  if (peak == 0.0) return;
  Eigen::VectorXd d(k);
  for (int i = 0; i < k; ++i) {
    double t = k > 1 ? double(i) / (k - 1) : 0.5;
    d(i) = std::pow(10.0, 0.5 * (lo + (hi - lo) * t));
  }
  for (int i = 0; i < k; ++i)
    for (int j = 0; j <= i; ++j) {
      B(i,j) = (B(i,j) / peak) * (d(i) * d(j));
      B(j,i) = B(i,j);
    }
}

inline void apply_hdr_sym_grading(Eigen::MatrixXd& A, int lo_exp, int hi_exp) {
  const double amax = A.cwiseAbs().maxCoeff();
  if (amax > 0.0) A /= amax;
  const Eigen::Index m = A.rows(), n = A.cols();
  for (Eigen::Index i = 0; i < std::min(m, n); ++i) {
    const double t = (n > 1) ? static_cast<double>(i) / (n - 1) : 0.5;
    const double d = std::pow(10.0, 0.5 * (lo_exp + (hi_exp - lo_exp) * t));
    A.row(i) *= d;
    A.col(i) *= d;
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

// Combine exponents before rounding to double.
inline double scaled_power(double decades, double q, int i) {
  return static_cast<double>(std::pow(10.0L, static_cast<long double>(decades)
      + i * std::log10(static_cast<long double>(q))));
}

// Dense mixing can destroy tiny target values. Keep the Haar ensemble,
// but never report its prescribed spectrum as a measured reference.
inline MatrixInstance dense_demmel(int m, int n, const Eigen::VectorXd& S,
                                   uint64_t seed) {
  std::mt19937_64 rng(seed);
  auto U = generate_orthogonal_matrix(m, rng);
  auto V = generate_orthogonal_matrix(n, rng);
  MatrixInstance inst;
  inst.A = U.leftCols(S.size()) * S.asDiagonal() * V.leftCols(S.size()).transpose();
  inst.has_ground_truth = false;
  inst.seed = seed;
  inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
  return inst;
}

inline MatrixInstance build_from_spectrum(int m, int n,
                                          const Eigen::VectorXd& S_true_in,
                                          uint64_t seed) {
  int p = std::min(m, n);
  Eigen::VectorXd S_true = S_true_in;
  std::sort(S_true.data(), S_true.data() + p, std::greater<double>());

  std::mt19937_64 rng(seed);
  Eigen::MatrixXd U = generate_orthogonal_matrix(m, rng);
  Eigen::MatrixXd V = generate_orthogonal_matrix(n, rng);

  MatrixInstance inst;
  inst.A = U.leftCols(p) * S_true.asDiagonal() * V.leftCols(p).transpose();
  clamp_min_entries(inst.A);
  inst.S_true = std::move(S_true);
  inst.has_ground_truth = true;
  inst.seed = seed;
  inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, true);
  return inst;
}

inline MatrixInstance build_graded_spiked_instance(
    int m, int n, const std::vector<int>& block_cols, Eigen::VectorXd S,
    uint64_t seed) {
  int p = std::min(m, n);
  std::mt19937_64 rng(seed);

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
  inst.has_ground_truth = true;
  inst.seed = seed;
  inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, true);
  return inst;
}

struct MatrixFamilyEntry {
  std::string name;
  std::string description;
  bool has_ground_truth{false};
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
    entry.generator = [generate](int m, int n, int trial, int total, uint64_t seed) {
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

    // 1. Twin Mega-Clusters
    reg.register_family(
        {"twin_clusters",
         "Two mega-clusters: half at 1.0 + 1e-14, half at 1.0", true,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           Eigen::VectorXd S(p);
           int half = p / 2;
           for (int i = 0; i < half; ++i) S(i) = 1.0 + 1e-14;
           for (int i = half; i < p; ++i) S(i) = 1.0;
           return build_from_spectrum(m, n, S, seed);
         }});

    // 2. 10 Tight Clusters
    reg.register_family(
        {"tight_10_clusters",
         "10 tight clusters around 1.0 (delta=1e-15, spacing=1e-14)", true,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           Eigen::VectorXd S(p);
           for (int i = 0; i < p; ++i) {
             int cid = i % 10;
             double base = 1.0 + cid * 1e-14;
             double intra = (i / 10) * 1e-15;
             S(i) = base + intra;
           }
           return build_from_spectrum(m, n, S, seed);
         }});

    // 3. Wide Dynamic Range (10^-9 to 10^+9)
    reg.register_family(
        {"wide_hdr", "Log-spaced spectrum from 1e-9 to 1e+9 (cond ~ 1e18)",
         true, [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           Eigen::VectorXd S(p);
           for (int i = 0; i < p; ++i) {
             double t = static_cast<double>(i) / std::max(1, p - 1);
             S(i) = std::pow(10.0, 9.0 - 18.0 * t);
           }
           return build_from_spectrum(m, n, S, seed);
         }});

    // 4. Lauchli Matrix
    reg.register_family(
        {"lauchli", "Lauchli matrix (row 0 = 1, diag = mu in [1e-9, 1e-7])",
         false, [](int m, int n, int trial, int total, uint64_t seed) {
           int p = std::min(m, n);
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double mu = 1e-8 * std::pow(10.0, -1.0 + 2.0 * frac);
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           A.row(0).setOnes();
           for (int i = 1; i < p; ++i) A(i, i) = mu;
           clamp_min_entries(A);
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 5. Golub Integer Matrix (A = L * U with integer entries)
    reg.register_family(
        {"golub_int", "Golub integer matrix A = L*U (unit triangular in [-10,10])",
         false, [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           std::mt19937_64 rng(seed);
           std::uniform_int_distribution<int> dist(-10, 10);
           Eigen::MatrixXd L = Eigen::MatrixXd::Zero(m, p);
           Eigen::MatrixXd U = Eigen::MatrixXd::Zero(p, n);
           for (int i = 0; i < m; ++i) {
             for (int j = 0; j < p; ++j) {
               if (i == j) L(i, j) = 1.0;
               else if (i > j) L(i, j) = static_cast<double>(dist(rng));
             }
           }
           for (int i = 0; i < p; ++i) {
             for (int j = 0; j < n; ++j) {
               if (i == j) U(i, j) = 1.0;
               else if (j > i) U(i, j) = static_cast<double>(dist(rng));
             }
           }
           MatrixInstance inst;
           inst.A = L * U;
           clamp_min_entries(inst.A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 6. Kahan Matrix
    reg.register_family(
        {"kahan", "Kahan upper-triangular matrix (theta in [1.10, 1.28])",
         false, [](int m, int n, int trial, int total, uint64_t seed) {
           int p = std::min(m, n);
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double theta = 1.10 + 0.18 * frac;
           double s = std::sin(theta);
           double c = std::cos(theta);
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < p; ++i) {
             double scale = std::pow(s, i);
             A(i, i) = scale;
             for (int j = i + 1; j < n; ++j) A(i, j) = -c * scale;
           }
           clamp_min_entries(A);
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 7. Hilbert / Cauchy Matrix
    reg.register_family(
        {"hilbert", "Hilbert-Cauchy matrix 1/(i+j+alpha), alpha in [0.5, 1.4]",
         false, [](int m, int n, int trial, int total, uint64_t seed) {
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double alpha = 0.5 + 0.9 * frac;
           Eigen::MatrixXd A(m, n);
           for (int i = 0; i < m; ++i) {
             for (int j = 0; j < n; ++j) {
               A(i, j) = 1.0 / (static_cast<double>(i + j) + alpha);
             }
           }
           clamp_min_entries(A);
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 8. Non-Normal Jordan Block
    reg.register_family(
        {"jordan", "Perturbed Jordan block (superdiag=1, corner eps in [1e-15,1e-13])",
         true, [](int m, int n, int trial, int total, uint64_t seed) {
           int p = std::min(m, n);
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double eps = 1e-14 * std::pow(10.0, -1.0 + 2.0 * frac);
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < p - 1; ++i) A(i, i + 1) = 1.0;
           if (p > 0) A(p - 1, 0) = eps;
           clamp_min_entries(A);

           Eigen::VectorXd S(p);
           for (int i = 0; i < p - 1; ++i) S(i) = 1.0;
           if (p > 0) S(p - 1) = eps;

           MatrixInstance inst;
           inst.A = std::move(A);
           inst.S_true = std::move(S);
           inst.has_ground_truth = (m == n);
           inst.seed = seed;
           inst.matrix_hash =
               hash_matrix_instance(inst.A, inst.S_true, inst.has_ground_truth);
           return inst;
         }});

    // 9. Golub-Kahan Bidiagonal
    reg.register_family(
        {"golub_kahan", "Golub-Kahan bidiagonal (diag in [0.38, 0.62], superdiag=1)",
         false, [](int m, int n, int trial, int total, uint64_t seed) {
           int p = std::min(m, n);
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double d = 0.38 + (0.62 - 0.38) * frac;
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < p; ++i) {
             A(i, i) = d;
             if (i < n - 1) A(i, i + 1) = 1.0;
           }
           clamp_min_entries(A);
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 10. Clustered High Dynamic Range (10^-6 to 10^+6, delta 1e-15..1e-10, spacing 1e-10..1e+2)
    reg.register_family(
        {"clustered_hdr",
         "Clustered HDR 1e-6..1e6 (internal delta 1e-15..1e-10, spacing 1e-10..1e2)",
         true, [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           const std::vector<double> centers = {
               1e-6,        1e-6 + 1e-10, 1e-4, 1e-2, 1.0,
               1.0 + 1e-10, 1.0 + 1e-4,   2.0,  102.0, 1e6};
           const std::vector<double> deltas = {
               1e-15, 1e-14, 1e-13, 1e-12, 1e-15,
               1e-13, 1e-11, 1e-10, 1e-10, 1e-10};
           int K = static_cast<int>(centers.size());
           Eigen::VectorXd S(p);
           int cur = 0;
           for (int k = 0; k < K && cur < p; ++k) {
             int n_k = (k == K - 1) ? (p - cur) : std::max(1, p / K);
             if (cur + n_k > p) n_k = p - cur;
             double C_k = centers[k];
             double delta = deltas[k];
             for (int j = 0; j < n_k; ++j) {
               double rel =
                   (n_k > 1) ? (static_cast<double>(j) / (n_k - 1)) * delta : 0.0;
               S(cur + j) = C_k * (1.0 + rel);
             }
             cur += n_k;
           }
           return build_from_spectrum(m, n, S, seed);
         }});

    // 11. Random Uniform Spectrum
    reg.register_family(
        {"random_uniform", "Uniform singular values in [1.0, 100.0] with Haar U, V",
         true, [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           std::mt19937_64 rng(splitmix64(seed ^ 0x55aa55aaULL));
           std::uniform_real_distribution<double> dist(1.0, 100.0);
           Eigen::VectorXd S(p);
           for (int i = 0; i < p; ++i) S(i) = dist(rng);
           if (p >= 2) {
             S(0) = 1.0;
             S(1) = 100.0;
           }
           return build_from_spectrum(m, n, S, seed);
         }});
    
    // 12. Wilkinson W+ (symmetric tridiagonal, nearly paired eigenvalues)
    reg.register_family(
        {"wilkinson",
         "Wilkinson W+ tridiagonal (diag m..0..m, offdiag 1, odd order "
         "embedded): nearly paired eigenvalues, polar structure stress",
         false,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           int w = (p % 2 == 1) ? p : p - 1;  // W+ is defined for odd order
           int half = (w - 1) / 2;
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < w; ++i) {
             A(i, i) = std::abs(static_cast<double>(half - i));
             if (i + 1 < w) {
               A(i, i + 1) = 1.0;
               A(i + 1, i) = 1.0;
             }
           }
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 13. Rosser matrix
    reg.register_family(
        {"rosser",
         "Rosser 8x8 integer symmetric (embedded): double sigma=1000, "
         "nearly-equal triple near 1020, exact zero sigma and small sigma "
         "510-100*sqrt(26); ground truth in radicals",
         true,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           static const int kRosser[8][8] = {
               {611, 196, -192, 407, -8, -52, -49, 29},
               {196, 899, 113, -192, -71, -43, -8, -44},
               {-192, 113, 899, 196, 61, 49, 8, 52},
               {407, -192, 196, 611, 8, 44, 59, -23},
               {-8, -71, 61, 8, 411, -599, 208, 208},
               {-52, -43, 49, 44, -599, 411, 208, 208},
               {-49, -8, 8, 59, 208, 208, 99, -911},
               {29, -44, 52, -23, 208, 208, -911, 99}};
           int q = std::min(p, 8);
           for (int i = 0; i < q; ++i)
             for (int j = 0; j < q; ++j) A(i, j) = kRosser[i][j];

           MatrixInstance inst;
           inst.A = std::move(A);
           bool full = (p >= 8 && m >= 8 && n >= 8);
           if (full) {
             Eigen::VectorXd S(p);
             double s_top = 10.0 * std::sqrt(10405.0);    
             double s_hi = 510.0 + 100.0 * std::sqrt(26.0); 
             double s_lo = 1.0 / (5.1 + std::sqrt(26.0));     
             S(0) = s_top;
             S(1) = s_top;  
             S(2) = 1020.0;
             S(3) = s_hi;
             S(4) = 1000.0;
             S(5) = 1000.0;
             S(6) = s_lo;
             S(7) = 0.0;
             for (int i = 8; i < p; ++i) S(i) = 0.0;
             inst.S_true = std::move(S);
           }
           inst.has_ground_truth = full;
           inst.seed = seed;
           inst.matrix_hash =
               hash_matrix_instance(inst.A, inst.S_true, inst.has_ground_truth);
           return inst;
         }});

    // 14. Frank matrix
    reg.register_family(
        {"frank",
         "Frank matrix A(i,j) = p - max(i,j) (i <= j+1): det=1, reciprocal "
         "eigenvalue pairs, condition number grows exponentially with n",
         false,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < p; ++i) {
             for (int j = 0; j < p; ++j) {
               if (i <= j + 1) A(i, j) = static_cast<double>(p - std::max(i, j));
             }
           }
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 15. Lotkin matrix
    reg.register_family(
        {"lotkin",
         "Lotkin matrix: Hilbert 1/(i+j+1) with first row all ones; more "
         "ill-conditioned than Hilbert, many small negative eigenvalues",
         false,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int j = 0; j < n; ++j) A(0, j) = 1.0;
           for (int i = 1; i < m; ++i)
             for (int j = 0; j < n; ++j)
               A(i, j) = 1.0 / (static_cast<double>(i + j) + 1.0);
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 16. Vandermonde matrix
    reg.register_family(
        {"vandermonde",
         "Column-normalized Vandermonde with log-spaced nodes in [1/q, 1]",
         false,
         [](int m, int n, int trial, int total, uint64_t seed) {
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double q = 1.6 + 0.8 * frac;
           double logq = std::log(q);
           Eigen::MatrixXd A(m, n);
           for (int j = 0; j < n; ++j) {
             double x = (n > 1)
                            ? std::exp(-logq * static_cast<double>(n - 1 - j) /
                                       static_cast<double>(n - 1))
                            : 1.0;
             for (int i = 0; i < m; ++i) A(i, j) = std::pow(x, i);
             double nrm = A.col(j).norm();
             if (nrm > 0.0) A.col(j) /= nrm;
           }
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 17. Demmel matrix 
    reg.register_family(
        {"demmel",
         "Dense Haar factors, target sigma_i = eps^i; rounded spectrum unknown",
         false,
         [](int m, int n, int trial, int total, uint64_t seed) {
           int p = std::min(m, n);
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double eps = 0.3 + 0.4 * frac;
           Eigen::VectorXd S(p);
           for (int i = 0; i < p; ++i) S(i) = std::pow(eps, i);
           return dense_demmel(m, n, S, seed);
         }});

    // 18. Grcar matrix 
    reg.register_family(
        {"grcar",
         "Grcar: -1 on first subdiagonal, +1 on diagonal and first three superdiagonals",
         false,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < m; ++i) {
             for (int j = 0; j < n; ++j) {
               int di = i - j;
               if (di == 1) A(i, j) = -1.0;
               else if (di >= -3 && di <= 0) A(i, j) = 1.0;
             }
           }
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 19. Gu-Eisenstat style clustered bidiagonal (D&C SVD stress)
    reg.register_family(
        {"gu_eisenstat",
         "Bidiagonal unit-diagonal with tiny superdiagonal (eps in [1e-14, "
         "1e-7]): one dense cluster of p nearly equal singular values, "
         "D&C (dgesdd) deflation/orthogonality stress",
         false,
         [](int m, int n, int trial, int total, uint64_t seed) {
           int p = std::min(m, n);
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double eps = 1e-14 * std::pow(10.0, 7.0 * frac);
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < p; ++i) {
             A(i, i) = 1.0;
             if (i + 1 < n) A(i, i + 1) = eps;
           }
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 20. Demmel-Kahan graded bidiagonal (relative accuracy stress)
    reg.register_family(
        {"demmel_kahan",
         "Demmel-Kahan graded bidiagonal B = D*G (D = diag(q^i), q in "
         "[0.05, 0.45]): singular values decay geometrically, relative "
         "accuracy stress for shifted QR (dgesvd)",
         false,
         [](int m, int n, int trial, int total, uint64_t seed) {
           int p = std::min(m, n);
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double q = 0.05 + 0.40 * frac;
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < p; ++i) {
             A(i, i) = std::pow(q, i);
             if (i + 1 < n) A(i, i + 1) = std::pow(q, i + 1);
           }
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});
    
    // 21. Wilkinson W+ with symmetric HDR grading
    reg.register_family(
        {"wilkinson_hdr",
         "Symmetrically graded odd Wilkinson block, zero padded; pairing may be lost",
         false,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           int w = (p % 2 == 1) ? p : p - 1;
           int half = (w - 1) / 2;
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < w; ++i) {
             A(i, i) = std::abs(static_cast<double>(half - i));
             if (i + 1 < w) {
               A(i, i + 1) = 1.0;
               A(i + 1, i) = 1.0;
             }
           }
           grade_symmetric_block(A, w, -9, 9);
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 22. Rosser with symmetric HDR grading
    reg.register_family(
        {"rosser_hdr",
         "Symmetrically graded Rosser block; rounding may lift zero, clusters may split",
         false,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           static const int kRosser[8][8] = {
               {611, 196, -192, 407, -8, -52, -49, 29},
               {196, 899, 113, -192, -71, -43, -8, -44},
               {-192, 113, 899, 196, 61, 49, 8, 52},
               {407, -192, 196, 611, 8, 44, 59, -23},
               {-8, -71, 61, 8, 411, -599, 208, 208},
               {-52, -43, 49, 44, -599, 411, 208, 208},
               {-49, -8, 8, 59, 208, 208, 99, -911},
               {29, -44, 52, -23, 208, 208, -911, 99}};
           int q = std::min(p, 8);
           for (int i = 0; i < q; ++i)
             for (int j = 0; j < q; ++j) A(i, j) = kRosser[i][j];
           grade_symmetric_block(A, q, -9, 9);
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 23. Frank with row HDR grading
    reg.register_family(
        {"frank_hdr",
         "Frank block with increasing row factors 1e-9 to 1e9; zero padded",
         false,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < p; ++i) {
             for (int j = 0; j < p; ++j) {
               if (i <= j + 1) A(i, j) = static_cast<double>(p - std::max(i, j));
             }
           }
           const int active = p;
           for (int i = 0; i < active; ++i) {
             double t = active > 1 ? double(i) / (active - 1) : 0.5;
             A.row(i) *= std::pow(10.0, -9.0 + 18.0 * t) / p;
           }
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 24. Lotkin with row HDR grading
    reg.register_family(
        {"lotkin_hdr",
         "Lotkin matrix with HDR row grading (entries span 1e-9..1e+9): the "
         "all-ones first row sits at the 1e-9 end, the Hilbert tail is "
         "scaled up to 1e+9",
         false,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int j = 0; j < n; ++j) A(0, j) = 1.0;
           for (int i = 1; i < m; ++i)
             for (int j = 0; j < n; ++j)
               A(i, j) = 1.0 / (static_cast<double>(i + j) + 1.0);
           apply_hdr_row_grading(A, -9, 9);
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 25. Vandermonde with row HDR grading
    reg.register_family(
        {"vandermonde_hdr",
         "Column-normalized Vandermonde followed by HDR row scaling",
         false,
         [](int m, int n, int trial, int total, uint64_t seed) {
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double q = 1.6 + 0.8 * frac;
           double logq = std::log(q);
           Eigen::MatrixXd A(m, n);
           for (int j = 0; j < n; ++j) {
             double x = (n > 1)
                            ? std::exp(-logq * static_cast<double>(n - 1 - j) /
                                       static_cast<double>(n - 1))
                            : 1.0;
             for (int i = 0; i < m; ++i) A(i, j) = std::pow(x, i);
             double nrm = A.col(j).norm();
             if (nrm > 0.0) A.col(j) /= nrm;
           }
           apply_hdr_row_grading(A, -9, 9);
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 26. Demmel with HDR spectrum 
    reg.register_family(
        {"demmel_hdr",
         "Dense Haar factors, target sigma_i = 1e9 * eps^i; rounded spectrum unknown",
         false,
         [](int m, int n, int trial, int total, uint64_t seed) {
           int p = std::min(m, n);
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double eps = 0.3 + 0.4 * frac;
           Eigen::VectorXd S(p);
           for (int i = 0; i < p; ++i) S(i) = scaled_power(9.0, eps, i);
           return dense_demmel(m, n, S, seed);
         }});

    // 27. Grcar with row HDR grading
    reg.register_family(
        {"grcar_hdr",
         "Classical Grcar band with HDR scaling of nonzero rows",
         false,
         [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < m; ++i) {
             for (int j = 0; j < n; ++j) {
               int di = i - j;
               if (di == 1) A(i, j) = -1.0;
               else if (di >= -3 && di <= 0) A(i, j) = 1.0;
             }
           }
           const int active = (m > n ? n + 1 : m);
           for (int i = 0; i < active; ++i) {
             double t = active > 1 ? double(i) / (active - 1) : 0.5;
             A.row(i) *= std::pow(10.0, -9.0 + 18.0 * t);
           }
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 28. Gu-Eisenstat style bidiagonal with row HDR grading
    reg.register_family(
        {"gu_eisenstat_hdr",
         "Graded bidiagonal, diagonal factors 1e-9 to 1e9, superdiagonal ratio eps",
         false,
         [](int m, int n, int trial, int total, uint64_t seed) {
           int p = std::min(m, n);
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double eps = 1e-14 * std::pow(10.0, 7.0 * frac);
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < p; ++i) {
             double t = (p > 1) ? static_cast<double>(i) / (p - 1) : 0.5;
             double g = std::pow(10.0, -9.0 + 18.0 * t);
             A(i, i) = g;
             if (i + 1 < n) A(i, i + 1) = g * eps;
           }
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 29. Demmel-Kahan with descending HDR grading
    reg.register_family(
        {"demmel_kahan_hdr",
         "Demmel-Kahan bidiagonal with descending HDR grading A(i,i) = "
         "10^(9-18i/(p-1)) * q^i (q in [0.05, 0.45]): entries from 1e+9 "
         "down through the double range to full underflow",
         false,
         [](int m, int n, int trial, int total, uint64_t seed) {
           int p = std::min(m, n);
           double frac =
               (total > 1) ? static_cast<double>(trial) / (total - 1) : 0.5;
           double q = 0.05 + 0.40 * frac;
           Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, n);
           for (int i = 0; i < p; ++i) {
             double t = (p > 1) ? static_cast<double>(i) / (p - 1) : 0.5;
             double decades = 9.0 - 18.0 * t;
             A(i, i) = scaled_power(decades, q, i);
             if (i + 1 < n) A(i, i + 1) = scaled_power(decades, q, i + 1);
           }
           MatrixInstance inst;
           inst.A = std::move(A);
           inst.has_ground_truth = false;
           inst.seed = seed;
           inst.matrix_hash = hash_matrix_instance(inst.A, inst.S_true, false);
           return inst;
         }});

    // 30. Spiked Equal Clusters (graded block-orthogonal U + dominant 1e10 spike
    //     + 4 large exact-multiplicity plateaus in 2 near-touching pairs, cond ~ 1e15)
    reg.register_family(
        {"spiked_clusters",
         "Graded spiked clusters: 1e10 spike + twin exact plateaus {1+1e-12, 1} & {1e-5(1+1e-8), 1e-5} (cond=1e15)",
         true, [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           Eigen::VectorXd S(p);
           if (p > 0) {
             S(0) = 1e10;
           }
           const std::vector<double> plateaus = {
               1.0 + 1e-12, 1.0, 1e-5 * (1.0 + 1e-8), 1e-5};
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

    // 31. Spiked Noisy Clusters (graded block-orthogonal U + jittered ~1e10 spike
    //     + 4 large tight noisy clusters with randomized centers & intra-cluster noise)
    reg.register_family(
        {"spiked_clusters_noisy",
         "Graded spiked noisy clusters: ~1e10 spike + 4 randomized tight noisy clusters around {1, 1e-5} (cond~1e15)",
         true, [](int m, int n, int /*trial*/, int /*total*/, uint64_t seed) {
           int p = std::min(m, n);
           std::mt19937_64 s_rng(splitmix64(seed ^ 0x9e3779b97f4a7c15ULL));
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
           // Keep lower cluster safely above 1e-15 * spike so all values count in delta/eta
           double c_lo = std::max(1.2e-15 * spike, 1e-5 * scale_dist(s_rng));
           double gap_lo = std::pow(10.0, log_gap_lo(s_rng));

           const std::vector<double> centers = {
               c_hi * (1.0 + gap_hi), c_hi, c_lo * (1.0 + gap_lo), c_lo};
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
