// priv_growth_weight - a Lyapunov weight for a linear system that may grow
//
// A weight of A bounds e^{tA} for a stable A only. A - growth I is stable for every growth above
// the spectral abscissa of A, the largest real part of an eigenvalue; its weight bounds e^{tA} by a
// constant times e^{growth t}. With growth = max(0, abscissa) + 1 / T the errors that the steps
// carry in the weight grow over the horizon T like the system itself and one factor e. The abscissa
// and the solve are not trusted: the certificate check proves the weight.
//
// Syntax:
//           std::optional<GrowthWeight> w = priv_growth_weight(A, horizon);
//
// Inputs:
//           A - system matrix (n, n)
//           horizon - the time T that the weight is used for
//
// Outputs:
//           w - the weight that the certificate check accepts, none if it accepts none
//
// See also: priv_krylov, priv_verify_zonotope_step

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the choice of a weight, which the certificate check proves
// CORA.cpp: coracpp/linearSys/lyapunov_weight
// CORALean: ContDynamics/LinearSys/Krylov/Operations/LyapunovCertificateFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_growth_weight.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The largest real part of an eigenvalue of the (n, n) matrix; NaN if they are not computed.
double aux_abscissa(const std::vector<double> &a, int64_t n) {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const Eigen::Map<const Matrix> A(a.data(), n, n);
    const Eigen::EigenSolver<Matrix> es(A, false);
    return es.info() == Eigen::Success ? es.eigenvalues().real().maxCoeff() : std::nan("");
}

/// The growth above that of the system: max(0, abscissa) + 1 / horizon; NaN if there is none.
double aux_growth(const Tensor &A, double horizon) {
    const std::vector<double> a = A.data();
    const bool finite = std::all_of(a.begin(), a.end(), [](double x) { return std::isfinite(x); });
    return finite ? std::max(0.0, aux_abscissa(a, A.shape()[0])) + 1.0 / horizon : std::nan("");
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<GrowthWeight> priv_growth_weight(const Tensor &A, double horizon) {
    // 1. the growth above that of the system
    const double growth = aux_growth(A, horizon);
    // 2. none without a finite one
    if (!std::isfinite(growth)) {
        return std::nullopt;
    }
    // 3. A - growth I, which is stable, and A for the check
    const SparseMatrix shifted = SparseMatrix::from_dense(A - A.eye_like() * growth);
    const SparseMatrix checked = SparseMatrix::from_dense(A);
    // 4. the first weight that the check accepts, the fastest method first
    for (const LyapunovMethod method :
         {LyapunovMethod::sign_single, LyapunovMethod::sign, LyapunovMethod::schur}) {
        LyapunovWeight w = priv_lyapunov_solve(shifted, method);
        if (!w.P.empty() && priv_lyapunov_certificate(checked, w.P, w.L, w.a, growth).ok) {
            return GrowthWeight{std::move(w), growth};
        }
    }
    // 5. none
    return std::nullopt;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
