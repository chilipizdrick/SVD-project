#pragma once

#include <lapacke.h>

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <ostream>
#include <string>

#include "hspolar.h"

namespace SVD_Project {

enum class HaghaniDiagonalizer {
  TridiagDC = 0,         // LAPACK dsyevd (Divide & Conquer)
  SelfAdjointEigen = 1,  // Eigen::SelfAdjointEigenSolver
  TwoSidedJacobi = 2     // Two-sided cyclic Jacobi on H
};

template <typename _MatrixType,
          HaghaniDiagonalizer _DiagMethod = HaghaniDiagonalizer::TridiagDC>
class Haghani_SVD;

}  // namespace SVD_Project

namespace Eigen {
namespace internal {
template <typename _MatrixType, SVD_Project::HaghaniDiagonalizer _DiagMethod>
struct traits<SVD_Project::Haghani_SVD<_MatrixType, _DiagMethod>>
    : public traits<_MatrixType> {
  typedef _MatrixType MatrixType;
};
}  // namespace internal
}  // namespace Eigen

namespace SVD_Project {

template <typename _MatrixType, HaghaniDiagonalizer _DiagMethod>
class Haghani_SVD
    : public Eigen::SVDBase<Haghani_SVD<_MatrixType, _DiagMethod>> {
 public:
  using Base = Eigen::SVDBase<Haghani_SVD<_MatrixType, _DiagMethod>>;
  using MatrixType = _MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
  using Index = typename MatrixType::Index;
  typedef Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> MatrixDynamic;
  typedef Eigen::Matrix<Scalar, Eigen::Dynamic, 1> VectorDynamic;

  using Base::matrixU;
  using Base::matrixV;
  using Base::singularValues;

  Haghani_SVD();

  Haghani_SVD(const MatrixType& A,
              unsigned int computationOptions = Eigen::ComputeThinU |
                                                Eigen::ComputeThinV);

  Haghani_SVD(const MatrixType& A, std::ostream* os,
              unsigned int computationOptions = Eigen::ComputeThinU |
                                                Eigen::ComputeThinV);

  Haghani_SVD& compute(const MatrixType& A,
                       unsigned int computationOptions = Eigen::ComputeThinU |
                                                         Eigen::ComputeThinV);

  Haghani_SVD& compute(const MatrixType& A) {
    return compute(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
  }

  const MatrixDynamic& matrixQ() const { return m_matrixQ; }
  const MatrixDynamic& matrixH() const { return m_matrixH; }
  const std::string& status() const { return m_status; }
  int iterations() const { return m_iters; }

  Haghani_SVD& setScaling(bool scaling) {
    m_scaling = scaling;
    return *this;
  }
  bool scaling() const { return m_scaling; }

  Haghani_SVD& setThreshold(RealScalar threshold) {
    m_threshold = threshold;
    return *this;
  }
  RealScalar threshold() const { return m_threshold; }

  Haghani_SVD& setDiagonalizer(HaghaniDiagonalizer method) {
    m_diagonalizer = method;
    return *this;
  }
  HaghaniDiagonalizer diagonalizer() const { return m_diagonalizer; }

  Haghani_SVD& setTolerances(RealScalar tau_step, RealScalar tau_orth,
                             RealScalar tau_res, int K_max = 100,
                             RealScalar eta = 1e-2) {
    m_tau_step = tau_step;
    m_tau_orth = tau_orth;
    m_tau_res = tau_res;
    m_max_iters = K_max;
    m_eta = eta;
    return *this;
  }

 private:
  MatrixDynamic m_matrixQ;
  MatrixDynamic m_matrixH;
  std::string m_status{"uninitialized"};
  int m_iters{0};
  std::ostream* m_divOstream{nullptr};

  bool m_scaling{true};
  RealScalar m_threshold{RealScalar(0)};
  HaghaniDiagonalizer m_diagonalizer{_DiagMethod};

  RealScalar m_tau_step{1e-12};
  RealScalar m_tau_orth{1e-12};
  RealScalar m_tau_res{1e-6};
  int m_max_iters{100};
  RealScalar m_eta{1e-2};

  void compute_tridiag_dc_evd(const MatrixDynamic& H,
                              VectorDynamic& singularValues, MatrixDynamic& V);
  void compute_selfadjoint_evd(const MatrixDynamic& H,
                               VectorDynamic& singularValues, MatrixDynamic& V);
  void compute_two_sided_jacobi(const MatrixDynamic& H,
                                VectorDynamic& singularValues,
                                MatrixDynamic& V);
};

template <typename _MatrixType>
using Haghani_SVD_TridiagDC =
    Haghani_SVD<_MatrixType, HaghaniDiagonalizer::TridiagDC>;

template <typename _MatrixType>
using Haghani_SVD_SelfAdjoint =
    Haghani_SVD<_MatrixType, HaghaniDiagonalizer::SelfAdjointEigen>;

template <typename _MatrixType>
using Haghani_SVD_Jacobi =
    Haghani_SVD<_MatrixType, HaghaniDiagonalizer::TwoSidedJacobi>;

}  // namespace SVD_Project

#include "haghani_svd.cpp"
