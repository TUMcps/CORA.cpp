// priv_inner_sets - see priv_inner_sets.h
//
// A polytope is a parallelotope if its 2n rows are n pairs of opposite normals that span the space.
// The box of priv_miranda_box is the theorem of Poincare-Miranda applied to f - v [1]: component i
// changes its sign between the faces a_j = -1 and a_j = 1 of its factor j, whatever the other
// factors are, where the derivative by a_j is larger than the others together.
//
// Syntax:
//           Parallelotope X = priv_parallelotope(P, n);
//           std::optional<MidRad> B = priv_miranda_box(f0, J, true);
//
// See also: priv_inner_sets.h
//
// References:
//    [1] E. Goubault, S. Putot. "Robust under-approximations and application to reachability of
//        non-linear control systems with disturbances", IEEE Control Systems Letters, 2021.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: shared helpers of the inner approximations of nonlinearSys.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/nonlinear_sys/private/priv_inner_sets.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/within_tol.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;
using cora::tensor::Expr;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The systems -------------------------------------------------------------------------------------

/// The index of the row after i that is a negative multiple of row i, and the factor; -1 if none.
std::pair<Eigen::Index, double> aux_opposite(const Eigen::MatrixXd &A, Eigen::Index i) {
    const Eigen::RowVectorXd a = A.row(i) / A.row(i).norm();
    for (Eigen::Index j = i + 1; j < A.rows(); ++j) {
        const Eigen::RowVectorXd b = A.row(j) / A.row(j).norm();
        bool opposite = true;
        for (Eigen::Index k = 0; k < A.cols(); ++k) {
            opposite = opposite && within_tol(a(k), -b(k));
        }
        if (opposite) {
            return {j, A.row(j).norm() / A.row(i).norm()};
        }
    }
    return {-1, 0.0};
}

/// The slabs lo <= N x <= hi (n each) of the 2n rows of a parallelotope.
struct Slabs {
    Eigen::MatrixXd N;
    Eigen::VectorXd lo, hi;
};

/// The pairs of opposite rows; refused if some row has no partner.
Slabs aux_slabs(const Eigen::MatrixXd &A, const Eigen::VectorXd &b) {
    const Eigen::Index n = A.cols();
    Slabs s{Eigen::MatrixXd(n, n), Eigen::VectorXd(n), Eigen::VectorXd(n)};
    std::set<Eigen::Index> used;
    Eigen::Index k = 0;
    for (Eigen::Index i = 0; i < A.rows(); ++i) {
        if (used.count(i) > 0) {
            continue;
        }
        const auto [j, factor] = aux_opposite(A, i);
        if (j < 0 || used.count(j) > 0 || k >= n) {
            CORA_FAIL(Error::not_supported, "the initial set must be a parallelotope");
        }
        used.insert(j);
        s.N.row(k) = A.row(i);
        s.hi(k) = b(i);
        s.lo(k++) = -b(j) / factor;
    }
    return s;
}

/// The field of z = (x, vec J) of f and its derivatives df, which are written on (x, u).
std::vector<Expr> aux_field(const std::vector<Expr> &f, const std::vector<Expr> &df,
                            const std::vector<Expr> &z, const std::vector<Expr> &u) {
    // the values of the variables of f: the states, then the inputs
    const std::size_t n = f.size();
    std::vector<Expr> values(z.begin(), z.begin() + std::ptrdiff_t(n));
    values.insert(values.end(), u.begin(), u.end());
    std::vector<Expr> out = tensor::substitute(f, values);
    // J' = df/dx J
    const std::vector<Expr> D = tensor::substitute(df, values);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            Expr sum(0.0);
            for (std::size_t j = 0; j < n; ++j) {
                sum = sum + D[i * n + j] * z[n + j * n + k];
            }
            out.push_back(sum);
        }
    }
    return out;
}


// The sets ----------------------------------------------------------------------------------------

/// The parallelotope of a polytope of dimension n.
Parallelotope aux_parallelotope_of(const Polytope &P, int64_t n) {
    // 1. one polytope of the states, of 2n half-spaces
    const Polytope::Constraints con = P.constraints();
    if (!(P.dim() == n && con.A.shape().size() == 2 && con.Ae.size(0) == 0 &&
          con.A.size(0) == 2 * n)) {
        CORA_FAIL(Error::not_supported, "the initial set must be a parallelotope of dimension " +
                                            std::to_string(n) +
                                            " (2n half-spaces in n pairs of opposite normals)");
    }
    // 2. its slabs
    const Slabs s = aux_slabs(priv_matrix_of(con.A), priv_matrix_of(con.b));
    const Eigen::FullPivLU<Eigen::MatrixXd> lu(s.N);
    if (!lu.isInvertible() || !(s.hi.array() > s.lo.array()).all()) {
        CORA_FAIL(Error::not_supported, "the initial set must have full dimension");
    }
    // 3. x = N^-1 (mid + diag(rad) a)
    const Eigen::MatrixXd inverse = lu.inverse();
    return {inverse * (0.5 * (s.lo + s.hi)), inverse * (0.5 * (s.hi - s.lo)).asDiagonal()};
}

/// The system of the states and their sensitivities.
NonlinearSys aux_sensitivity(const NonlinearSys &sys, bool zero_input) {
    // 1. the sizes and the derivatives of f by the states
    const int64_t n = sys.dim();
    const int64_t m = sys.input_dim();
    const std::vector<Expr> &f = sys.expressions();
    std::vector<Expr> df;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            df.push_back(f[std::size_t(i)].diff(int(j)));
        }
    }
    const int64_t size = n + n * n;
    // 2. without inputs: the inputs of f are zero
    if (zero_input || m == 0) {
        const std::vector<Expr> zero(std::size_t(m), Expr(0.0));
        return {[&](const std::vector<Expr> &z) { return aux_field(f, df, z, zero); }, size};
    }
    // 3. with the inputs of the system
    return {[&](const std::vector<Expr> &z, const std::vector<Expr> &u) {
                return aux_field(f, df, z, u);
            },
            size, m};
}

/// The box of factors of the Miranda test.
std::optional<MidRad> aux_miranda(const MidRad &f0, const MidRad &J, bool distinct) {
    // 1. the least and the largest |df_i/da_j|
    const Eigen::Index n = J.mid.rows();
    const Eigen::MatrixXd mig = (J.mid.cwiseAbs() - J.rad).cwiseMax(0.0);
    const Eigen::MatrixXd mag = J.mid.cwiseAbs() + J.rad;
    // 2. per component the factor with the widest side
    MidRad B{f0.mid, Eigen::MatrixXd::Zero(n, 1)};
    std::set<Eigen::Index> taken;
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::RowVectorXd others =
            Eigen::RowVectorXd::Constant(n, mag.row(i).sum()) - mag.row(i);
        Eigen::Index j = 0;
        const double joint = (mig.row(i) - others).maxCoeff(&j);
        // a component alone takes all factors
        const double half = (distinct ? joint : mig.row(i).sum()) - f0.rad(i, 0);
        // empty where no side has a width, or two components need one factor
        if (!(half > 0.0) || (distinct && !taken.insert(j).second)) {
            return std::nullopt;
        }
        B.rad(i, 0) = half;
    }
    return B;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Eigen::MatrixXd priv_matrix_of(const Tensor &t) {
    // 1. the sizes and entries
    const int64_t rows = t.size(0);
    const int64_t cols = t.shape().size() > 1 ? t.size(1) : 1;
    const std::vector<double> data = t.data();
    // 2. row by row, the layout of a tensor
    Eigen::MatrixXd M(rows, cols);
    // 3. the entries
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            M(i, j) = data[std::size_t(i * cols + j)];
        }
    }
    // 4. the matrix
    return M;
}

Tensor priv_tensor_of(const Tensor &like, const Eigen::MatrixXd &M) {
    // 1. row by row, the layout of a tensor
    std::vector<double> data;
    // 2. the entries
    for (Eigen::Index i = 0; i < M.rows(); ++i) {
        for (Eigen::Index j = 0; j < M.cols(); ++j) {
            data.push_back(M(i, j));
        }
    }
    // 3. the tensor
    return Tensor::like(like, data, {M.rows(), M.cols()});
}

Zonotope Parallelotope::zonotope(const Tensor &like) const {
    // 1. the center and one generator per row
    return {priv_tensor_of(like, c).squeeze(-1), priv_tensor_of(like, G.transpose())};
}

Parallelotope priv_parallelotope(const Polytope &P, int64_t n) {
    // 1. the slabs of the polytope
    return aux_parallelotope_of(P, n);
}

NonlinearSys priv_sensitivity_system(const NonlinearSys &sys, bool zero_input) {
    // 1. the system of (x, vec J)
    return aux_sensitivity(sys, zero_input);
}

std::optional<MidRad> priv_miranda_box(const MidRad &f0, const MidRad &J, bool distinct) {
    // 1. one factor per component
    return aux_miranda(f0, J, distinct);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
