#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <string>

namespace SVD_Project {
namespace haghani {

template <typename MatrixType>
inline MatrixType sym(const MatrixType& M) {
  using RealScalar =
      typename Eigen::NumTraits<typename MatrixType::Scalar>::Real;
  return RealScalar(0.5) * (M + M.adjoint());
}

template <typename MatrixType>
struct HSPolarResult {
  MatrixType Q;
  MatrixType H;
  std::string status;
  int iters{0};

  bool converged() const { return status == "converged"; }
};

// Alg. 1 & 2 (HSPolar), haghani.pdf (Section 2)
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

  RealScalar norm_F = A.norm();
  if (norm_F == RealScalar(0)) {
    return {MatrixType::Identity(m, n), MatrixType::Zero(n, n), "converged", 0};
  }

  if (m < n) {  // Section 2: m < n applied to A*
    auto res_adj = hspolar(MatrixType(A.adjoint()), scaling, tau_step, tau_orth,
                           tau_res, K_max, eta);
    MatrixType Q = res_adj.Q.adjoint();
    MatrixType H = sym(MatrixType(res_adj.Q * A));
    return {Q, H, res_adj.status, res_adj.iters};
  }

  RealScalar norm_1 = A.colwise().template lpNorm<1>().maxCoeff();
  if (norm_1 == RealScalar(0)) norm_1 = RealScalar(1.0);

  MatrixType I = MatrixType::Identity(n, n);
  MatrixType X = A / norm_F;
  MatrixType G = sym(MatrixType(X.adjoint() * X));

  bool converged = false;
  bool llt_failed = false;
  bool scale = scaling;
  int iters = 0;

  for (int k = 0; k < K_max; ++k) {
    iters = k + 1;

    if (scale) {  // Alg. 2, steps 1-3 (1.38)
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
        RealScalar norm_1_G = G.colwise().template lpNorm<1>().maxCoeff();
        RealScalar max_g_scaled =
            std::pow(Eigen::NumTraits<RealScalar>::epsilon(), RealScalar(-0.25));
        if (!std::isfinite(gamma) ||
            !(gamma * gamma * norm_1_G <= max_g_scaled)) {
          scale = false;
        } else {
          X *= gamma;
          G *= (gamma * gamma);
        }
      }
    }

    // Alg. 1, steps 3-7 (1.21)
    MatrixType G2 = sym(MatrixType(G.adjoint() * G));
    MatrixType P =
        RealScalar(7.0) * I + RealScalar(22.0) * G + RealScalar(3.0) * G2;
    MatrixType T = I + RealScalar(18.0) * G + RealScalar(13.0) * G2;

    Eigen::LLT<MatrixType> lltT(T);
    if (lltT.info() != Eigen::Success) {
      llt_failed = true;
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

    X = X_new;
    G = sym(MatrixType(X.adjoint() * X));

    if (scale && delta <= eta) {  // Alg. 2, step 4
      scale = false;
    }

    RealScalar orth_err = (G - I).colwise().template lpNorm<1>().maxCoeff();
    if (delta <= tau_step && orth_err <= tau_orth) {  // Alg. 1, steps 8-9 (1.42)
      converged = true;
      break;
    }
  }

  // Alg. 1, steps 12-14 (1.40)
  MatrixType Q_hat = X;
  MatrixType H_hat = sym(MatrixType(X.adjoint() * A));

  RealScalar res_err =
      (A - Q_hat * H_hat).colwise().template lpNorm<1>().maxCoeff();
  bool res_ok = (res_err / norm_1) <= tau_res;

  std::string status =
      llt_failed ? "llt_failed"
                 : (!res_ok ? "failed"
                            : (converged ? "converged" : "max_iterations"));

  return {Q_hat, H_hat, status, iters};
}

}  // namespace haghani
}  // namespace SVD_Project
