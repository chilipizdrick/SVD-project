#pragma once

#include "haghani_svd.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace SVD_Project {

template <typename _MatrixType, HaghaniDiagonalizer _DiagMethod>
Haghani_SVD<_MatrixType, _DiagMethod>::Haghani_SVD() {}

template <typename _MatrixType, HaghaniDiagonalizer _DiagMethod>
Haghani_SVD<_MatrixType, _DiagMethod>::Haghani_SVD(
    const MatrixType& A, unsigned int computationOptions) {
  compute(A, computationOptions);
}

template <typename _MatrixType, HaghaniDiagonalizer _DiagMethod>
Haghani_SVD<_MatrixType, _DiagMethod>::Haghani_SVD(
    const MatrixType& A, std::ostream* os, unsigned int computationOptions)
    : m_divOstream(os) {
  compute(A, computationOptions);
}

template <typename _MatrixType, HaghaniDiagonalizer _DiagMethod>
void Haghani_SVD<_MatrixType, _DiagMethod>::compute_selfadjoint_evd(
    const MatrixDynamic& H, VectorDynamic& singularValues, MatrixDynamic& V) {
  Index n = H.rows();
  if (n == 0) {
    singularValues.resize(0);
    V.resize(0, 0);
    return;
  }

  Eigen::SelfAdjointEigenSolver<MatrixDynamic> es(H);
  singularValues.resize(n);
  V.resize(n, n);
  for (Index i = 0; i < n; ++i) {
    RealScalar val = es.eigenvalues()(n - 1 - i);
    singularValues(i) = (val > RealScalar(0)) ? val : RealScalar(0);
    V.col(i) = es.eigenvectors().col(n - 1 - i);
  }
}

template <typename _MatrixType, HaghaniDiagonalizer _DiagMethod>
void Haghani_SVD<_MatrixType, _DiagMethod>::compute_tridiag_dc_evd(
    const MatrixDynamic& H, VectorDynamic& singularValues, MatrixDynamic& V) {
  int n = static_cast<int>(H.rows());
  if (n == 0) {
    singularValues.resize(0);
    V.resize(0, 0);
    return;
  }

  if constexpr (std::is_same_v<Scalar, double>) {
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>
        H_work = H;
    Eigen::Matrix<double, Eigen::Dynamic, 1> S(n);

    int info = LAPACKE_dsyevd(LAPACK_COL_MAJOR, 'V', 'U', n, H_work.data(), n,
                              S.data());
    if (info != 0) {
      compute_selfadjoint_evd(H, singularValues, V);
      return;
    }

    singularValues.resize(n);
    V.resize(n, n);
    for (int i = 0; i < n; ++i) {
      double val = S(n - 1 - i);
      singularValues(i) = static_cast<Scalar>(std::max(0.0, val));
      V.col(i) = H_work.col(n - 1 - i);
    }
  } else {
    compute_selfadjoint_evd(H, singularValues, V);
  }
}

template <typename _MatrixType, HaghaniDiagonalizer _DiagMethod>
void Haghani_SVD<_MatrixType, _DiagMethod>::compute_two_sided_jacobi(
    const MatrixDynamic& H, VectorDynamic& singularValues, MatrixDynamic& V) {
  Index n = H.rows();
  V = MatrixDynamic::Identity(n, n);
  MatrixDynamic A_work = H;

  RealScalar eps = std::numeric_limits<RealScalar>::epsilon();
  RealScalar h_norm = H.norm();
  if (h_norm == RealScalar(0)) {
    singularValues = VectorDynamic::Zero(n);
    return;
  }

  const int max_sweeps = 100;
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    RealScalar off_norm_sq = RealScalar(0);
    for (Index p = 0; p < n; ++p) {
      for (Index q = p + 1; q < n; ++q) {
        RealScalar val = std::abs(A_work(p, q));
        off_norm_sq += val * val;
      }
    }
    RealScalar off_norm = std::sqrt(RealScalar(2) * off_norm_sq);
    if (off_norm <= eps * h_norm) {
      break;
    }

    RealScalar threshold =
        (sweep < 3)
            ? (RealScalar(0.2) * off_norm / static_cast<RealScalar>(n * n))
            : RealScalar(0);

    for (Index p = 0; p < n; ++p) {
      for (Index q = p + 1; q < n; ++q) {
        RealScalar apq = std::real(A_work(p, q));
        if (std::abs(apq) <= threshold && sweep < 3) continue;

        RealScalar app = std::real(A_work(p, p));
        RealScalar aqq = std::real(A_work(q, q));

        if (std::abs(apq) <= eps * (std::abs(app) + std::abs(aqq))) {
          A_work(p, q) = RealScalar(0);
          A_work(q, p) = RealScalar(0);
          continue;
        }

        RealScalar tau = (aqq - app) / (RealScalar(2) * apq);
        RealScalar t;
        if (tau >= RealScalar(0)) {
          t = RealScalar(1) / (tau + std::sqrt(RealScalar(1) + tau * tau));
        } else {
          t = -RealScalar(1) / (-tau + std::sqrt(RealScalar(1) + tau * tau));
        }

        RealScalar c = RealScalar(1) / std::sqrt(RealScalar(1) + t * t);
        RealScalar s = t * c;

        for (Index i = 0; i < n; ++i) {
          if (i != p && i != q) {
            Scalar aip = A_work(i, p);
            Scalar aiq = A_work(i, q);
            A_work(i, p) = c * aip - s * aiq;
            A_work(p, i) = Eigen::numext::conj(A_work(i, p));
            A_work(i, q) = s * aip + c * aiq;
            A_work(q, i) = Eigen::numext::conj(A_work(i, q));
          }
        }

        A_work(p, p) = app - t * apq;
        A_work(q, q) = aqq + t * apq;
        A_work(p, q) = RealScalar(0);
        A_work(q, p) = RealScalar(0);

        for (Index i = 0; i < n; ++i) {
          Scalar vip = V(i, p);
          Scalar viq = V(i, q);
          V(i, p) = c * vip - s * viq;
          V(i, q) = s * vip + c * viq;
        }
      }
    }
  }

  singularValues.resize(n);
  for (Index i = 0; i < n; ++i) {
    RealScalar val = std::real(A_work(i, i));
    if (val < RealScalar(0)) {
      val = -val;
      V.col(i) = -V.col(i);
    }
    singularValues(i) = val;
  }

  std::vector<Index> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](Index i, Index j) {
    return singularValues(i) > singularValues(j);
  });

  VectorDynamic sorted_S(n);
  MatrixDynamic sorted_V(n, n);
  for (Index i = 0; i < n; ++i) {
    sorted_S(i) = singularValues(order[i]);
    sorted_V.col(i) = V.col(order[i]);
  }
  singularValues = sorted_S;
  V = sorted_V;
}

template <typename _MatrixType, HaghaniDiagonalizer _DiagMethod>
Haghani_SVD<_MatrixType, _DiagMethod>&
Haghani_SVD<_MatrixType, _DiagMethod>::compute(
    const MatrixType& A, unsigned int computationOptions) {
  Index m = A.rows();
  Index n = A.cols();

  if (m == 0 || n == 0) {
    this->m_singularValues.resize(0);
    this->m_isInitialized = true;
    return *this;
  }

  if (m < n) {
    Haghani_SVD<MatrixType, _DiagMethod> svd_adj;
    svd_adj.setDiagonalizer(m_diagonalizer);
    svd_adj.setScaling(m_scaling);
    svd_adj.setThreshold(m_threshold);
    svd_adj.setTolerances(m_tau_step, m_tau_orth, m_tau_res, m_max_iters,
                          m_eta);

    unsigned int adjOptions = 0;
    if (computationOptions & Eigen::ComputeFullU)
      adjOptions |= Eigen::ComputeFullV;
    if (computationOptions & Eigen::ComputeThinU)
      adjOptions |= Eigen::ComputeThinV;
    if (computationOptions & Eigen::ComputeFullV)
      adjOptions |= Eigen::ComputeFullU;
    if (computationOptions & Eigen::ComputeThinV)
      adjOptions |= Eigen::ComputeThinU;

    svd_adj.compute(MatrixType(A.adjoint()), adjOptions);
    this->m_singularValues = svd_adj.singularValues();

    if (computationOptions & Eigen::ComputeFullU) {
      this->m_matrixU = svd_adj.matrixV();
      this->m_computeFullU = true;
    } else if (computationOptions & Eigen::ComputeThinU) {
      this->m_matrixU = svd_adj.matrixV();
      this->m_computeThinU = true;
    }

    if (computationOptions & Eigen::ComputeFullV) {
      this->m_matrixV = svd_adj.matrixU();
      this->m_computeFullV = true;
    } else if (computationOptions & Eigen::ComputeThinV) {
      this->m_matrixV = svd_adj.matrixU();
      this->m_computeThinV = true;
    }
    this->m_isInitialized = true;
    m_status = svd_adj.status();
    m_iters = svd_adj.iterations();
    return *this;
  }

  auto polar_res = haghani::hspolar(A, m_scaling, m_tau_step, m_tau_orth,
                                    m_tau_res, m_max_iters, m_eta);
  m_matrixQ = polar_res.Q;
  m_matrixH = polar_res.H;
  m_status = polar_res.status;
  m_iters = polar_res.iters;

  VectorDynamic S;
  MatrixDynamic V;

  switch (m_diagonalizer) {
    case HaghaniDiagonalizer::TridiagDC:
      compute_tridiag_dc_evd(m_matrixH, S, V);
      break;
    case HaghaniDiagonalizer::TwoSidedJacobi:
      compute_two_sided_jacobi(m_matrixH, S, V);
      break;
    case HaghaniDiagonalizer::SelfAdjointEigen:
    default:
      compute_selfadjoint_evd(m_matrixH, S, V);
      break;
  }

  if (m_threshold > RealScalar(0)) {
    RealScalar cutoff = m_threshold * A.norm();
    for (Index i = 0; i < S.size(); ++i) {
      if (S(i) <= cutoff) {
        S(i) = RealScalar(0);
      }
    }
  }

  this->m_singularValues = S;

  MatrixDynamic thinU = m_matrixQ * V;

  bool computeU =
      (computationOptions & (Eigen::ComputeThinU | Eigen::ComputeFullU)) != 0;
  bool computeV =
      (computationOptions & (Eigen::ComputeThinV | Eigen::ComputeFullV)) != 0;
  bool fullU = (computationOptions & Eigen::ComputeFullU) != 0;
  bool fullV = (computationOptions & Eigen::ComputeFullV) != 0;

  if (computeU) {
    if (fullU && m > n) {
      Eigen::HouseholderQR<MatrixDynamic> qrU(thinU);
      MatrixDynamic full_U = qrU.householderQ() * MatrixDynamic::Identity(m, m);
      for (Index j = 0; j < n; ++j) {
        if (full_U.col(j).dot(thinU.col(j)) < RealScalar(0)) {
          full_U.col(j) = -full_U.col(j);
        }
      }
      this->m_matrixU = full_U;
      this->m_computeFullU = true;
    } else {
      this->m_matrixU = thinU;
      if (fullU) {
        this->m_computeFullU = true;
      } else {
        this->m_computeThinU = true;
      }
    }
  }

  if (computeV) {
    this->m_matrixV = fullV ? V : V.leftCols(std::min(m, n));
    if (fullV) {
      this->m_computeFullV = true;
    } else {
      this->m_computeThinV = true;
    }
  }

  this->m_isInitialized = true;
  return *this;
}

}  // namespace SVD_Project
