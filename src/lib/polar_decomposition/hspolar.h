#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <string>
#include <utility>

namespace SVD_Project {
namespace haghani {

// (1.6), (1.17), (1.20), (1.30), (1.31), (1.33)
template <typename MatrixType>
inline MatrixType sym(const MatrixType& M) {
  using RealScalar =
      typename Eigen::NumTraits<typename MatrixType::Scalar>::Real;
  return RealScalar(0.5) * (M + M.adjoint());
}

template <typename T>
constexpr T p_poly(T x) {
  return T(7.0) + T(22.0) * x + T(3.0) * (x * x);
}

template <typename T>
constexpr T q_poly(T x) {
  return T(1.0) + T(18.0) * x + T(13.0) * (x * x);
}

template <typename T>
constexpr T r_rat(T x) {
  return p_poly(x) / q_poly(x);
}

template <typename T>
constexpr T phi(T d) {
  return d * (d * d + T(3.0)) / (T(3.0) * d * d + T(1.0));
}

template <typename T>
constexpr T psi(T d) {
  T d2 = d * d;
  T d4 = d2 * d2;
  return d * (T(7.0) + T(22.0) * d2 + T(3.0) * d4) /
         (T(1.0) + T(18.0) * d2 + T(13.0) * d4);
}

template <typename T>
constexpr T c_error(T d) {
  T d2 = d * d;
  T d4 = d2 * d2;
  return (T(3.0) * d - T(1.0)) / (T(13.0) * d4 + T(18.0) * d2 + T(1.0));
}

template <typename T>
constexpr T cayley_s(T d) {
  return (T(1.0) - d) / (T(1.0) + d);
}

template <typename T>
constexpr T cayley_s_next(T s) {
  T s4 = s * s * s * s;
  return s4 * (T(2.0) * s - T(1.0)) / (T(2.0) - s);
}

template <typename T>
constexpr T psi_deriv(T d) {
  T d2 = d * d;
  T d4 = d2 * d2;
  T num =
      (d2 - T(1.0)) * (d2 - T(1.0)) * (d2 - T(1.0)) * (T(39.0) * d2 - T(7.0));
  T den = T(13.0) * d4 + T(18.0) * d2 + T(1.0);
  return num / (den * den);
}

template <typename MatrixType>
struct HSPolarResult {
  MatrixType Q;
  MatrixType H;
  std::string status;
  int iters{0};

  bool converged() const { return status == "converged"; }
};

// 1 / 2 (HSPolar) ( haghani.pdf ) (Section 2)
template <typename MatrixType>
HSPolarResult<MatrixType> hspolar(
    const MatrixType& A, bool scaling = false,
    typename Eigen::NumTraits<typename MatrixType::Scalar>::Real tau_step =
        1e-12,
    typename Eigen::NumTraits<typename MatrixType::Scalar>::Real tau_orth =
        1e-12,
    typename Eigen::NumTraits<typename MatrixType::Scalar>::Real tau_res = 1e-6,
    int K_max = 100,
    typename Eigen::NumTraits<typename MatrixType::Scalar>::Real eta = 1e-2) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
  using Index = typename MatrixType::Index;

  Index m = A.rows();
  Index n = A.cols();

  if (m < n) {  // Section 2: m < n applied to A*
    auto res_adj = hspolar(MatrixType(A.adjoint()), scaling, tau_step, tau_orth,
                           tau_res, K_max, eta);
    MatrixType Q = res_adj.Q.adjoint();
    MatrixType H = sym(MatrixType(res_adj.Q * A));
    return {Q, H, res_adj.status, res_adj.iters};
  }

  RealScalar norm_F = A.norm();
  if (norm_F == RealScalar(0)) norm_F = RealScalar(1.0);
  RealScalar norm_1 = A.colwise().template lpNorm<1>().maxCoeff();
  if (norm_1 == RealScalar(0)) norm_1 = RealScalar(1.0);

  MatrixType I = MatrixType::Identity(n, n);
  MatrixType X = A / norm_F;
  MatrixType G = sym(MatrixType(X.adjoint() * X));
  bool converged = false;
  bool scale = scaling;
  int iters = 0;

  for (int k = 0; k < K_max; ++k) {
    iters = k + 1;
    if (scale) {  // Alg 2, steps 1-3
      Eigen::LLT<MatrixType> lltG(G);
      if (lltG.info() != Eigen::Success) {
        scale = false;
      } else {
        MatrixType L_G = lltG.matrixL();
        MatrixType inv_LG =
            L_G.template triangularView<Eigen::Lower>().solve(I);
        RealScalar tr_G = std::real(G.trace());
        RealScalar inv_sq = inv_LG.squaredNorm();
        RealScalar gamma = (tr_G > RealScalar(0) && inv_sq > RealScalar(0))
                               ? std::pow(inv_sq / tr_G, RealScalar(0.25))
                               : RealScalar(1.0);
        X *= gamma;
        G *= (gamma * gamma);
      }
    }

    // Alg 1, steps 3-7
    MatrixType G2 = sym(MatrixType(G.adjoint() * G));
    MatrixType P =
        RealScalar(7.0) * I + RealScalar(22.0) * G + RealScalar(3.0) * G2;
    MatrixType T = I + RealScalar(18.0) * G + RealScalar(13.0) * G2;

    Eigen::LLT<MatrixType> lltT(T);
    if (lltT.info() != Eigen::Success) {
      break;
    }

    MatrixType L = lltT.matrixL();
    MatrixType N = X * P;
    MatrixType Y = L.template triangularView<Eigen::Lower>().solve(N.adjoint());
    MatrixType X_new =
        L.adjoint().template triangularView<Eigen::Upper>().solve(Y).adjoint();

    RealScalar norm_1_X = X.colwise().template lpNorm<1>().maxCoeff();
    if (norm_1_X == RealScalar(0)) norm_1_X = RealScalar(1.0);
    RealScalar delta =
        (X_new - X).colwise().template lpNorm<1>().maxCoeff() / norm_1_X;
    MatrixType G_new = sym(MatrixType(X_new.adjoint() * X_new));

    X = X_new;
    G = G_new;

    if (scale && delta <= eta) {  // Alg 2, step 4
      scale = false;
    }

    RealScalar orth_err = (G - I).colwise().template lpNorm<1>().maxCoeff();
    if (delta <= tau_step && orth_err <= tau_orth) {  // Alg 1, steps 8-9
      converged = true;
      break;
    }
  }

  // Alg 1, steps 12-14
  MatrixType Q_hat = X;
  MatrixType H_hat = sym(MatrixType(X.adjoint() * A));

  RealScalar res_err =
      (A - Q_hat * H_hat).colwise().template lpNorm<1>().maxCoeff();
  bool res_ok = (res_err / norm_1) <= tau_res;

  Eigen::SelfAdjointEigenSolver<MatrixType> es(H_hat, Eigen::EigenvaluesOnly);
  bool posdef_ok = (es.eigenvalues().minCoeff() >= -tau_res * norm_1);

  std::string status = (converged && res_ok && posdef_ok)
                           ? "converged"
                           : (!converged ? "max_iterations" : "failed");

  return {Q_hat, H_hat, status, iters};
}

// Compute SVD A = U * S * V^* from polar factors A = Q * H
template <typename MatrixType, typename VectorType>
void polar_to_svd(const MatrixType& Q, const MatrixType& H, MatrixType& U,
                  VectorType& S, MatrixType& V) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
  using Index = typename MatrixType::Index;

  Index n = H.rows();
  if (n == 0) {
    U.resize(Q.rows(), 0);
    S.resize(0);
    V.resize(0, 0);
    return;
  }

  Eigen::SelfAdjointEigenSolver<MatrixType> es(H);
  S.resize(n);
  V.resize(n, n);
  for (Index i = 0; i < n; ++i) {
    RealScalar val = es.eigenvalues()(n - 1 - i);
    S(i) = (val > RealScalar(0)) ? val : RealScalar(0);
    V.col(i) = es.eigenvectors().col(n - 1 - i);
  }
  U = Q * V;
}

}  // namespace haghani
}  // namespace SVD_Project
