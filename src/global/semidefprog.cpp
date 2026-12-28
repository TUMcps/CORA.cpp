// semidefprog - a semidefinite program with log det terms solved, and its answer checked
//
// The program is reduced to independent matrices of norm 1 per variable without equalities, which
// priv_semidefprog_path solves; then x, the slacks and the multipliers are computed again in the
// data of the program. An answer is optimal if the violation of the constraints, the residual of
// the multipliers and the gap between the two values are at most 1e-7, relative; infeasible if the
// multipliers prove it: sum_j <F_ji, Z_j> = (Aineq' lambda + Aeq' mu)_i up to 1e-7 while
// -sum_j <F_j0, Z_j> - lambda' bineq - mu' beq = 1; unbounded if x is a direction in which every
// constraint holds without end and the cost falls. A program without interior points (matrices
// that are singular at every feasible point) may end as not solved.
//
// Syntax:
//           SemidefProgResult r = semidefprog(p);
//           SemidefProgResult r = semidefprog_optimal(p);
//
// Inputs:
//           p - the program: cost, blocks, inequality and equality constraints
//
// Outputs:
//           r - status, the point x (n), the values and the multipliers
//
// See also: linprog, priv_semidefprog_path
//
// References:
//    [1] L. Vandenberghe, S. Boyd. "Semidefinite programming", SIAM Review 38(1), 1996, pp. 49-95.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/global/semidefprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/semidefprog.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/priv_semidefprog.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using Status = SemidefProgResult::Status;
using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;


// The program on the host -------------------------------------------------------------------------

/// The program in host matrices; every inequality is a block of size 1 after the given blocks. A
/// last variable z of no cost with the last block [1, z; z, 1] keeps every program nonempty.
struct Host {
    detail::SemidefCore core; ///< the cost and the blocks in (x, z)
    Matrix Aeq;               ///< the equalities (m_eq, n + 1)
    Vector beq;               ///< their right-hand sides
    std::size_t given = 0;    ///< the number of blocks that are not inequalities
};

/// The matrix (rows, cols) of a tensor; without rows if the tensor is undefined.
Matrix aux_matrix(const Tensor &A, int64_t rows, int64_t cols) {
    if (!A.defined()) {
        return Matrix::Zero(rows, cols);
    }
    const std::vector<double> data = A.detach().data();
    return Eigen::Map<const RowMajor>(data.data(), rows, cols);
}

/// The vector of a tensor, zeros (size) if it is undefined.
Vector aux_vector(const Tensor &a, int64_t size) {
    if (!a.defined()) {
        return Vector::Zero(size);
    }
    const std::vector<double> data = a.detach().data();
    return Eigen::Map<const Vector>(data.data(), size);
}

/// The program on the host, the matrices symmetrized.
Host aux_host(const SemidefProg &p) {
    Host h;
    const int64_t n = p.n + 1;
    h.core.c = Vector::Zero(n);
    h.core.c.head(p.n) = aux_vector(p.c, p.n);
    for (const SemidefBlock &given : p.blocks) {
        const int64_t s = given.F.shape()[1];
        const Matrix all = aux_matrix(given.F, p.n + 1, s * s);
        detail::SemidefCoreBlock b{Matrix::Zero(s, s), Matrix::Zero(s * s, n), given.log_det};
        const auto symmetric = [&](int64_t i) -> Matrix {
            const Matrix Fi = all.row(i).reshaped(s, s);
            return 0.5 * (Fi + Fi.transpose());
        };
        b.F0 = symmetric(0);
        for (int64_t i = 0; i < p.n; ++i) {
            b.F.col(i) = symmetric(i + 1).reshaped();
        }
        h.core.blocks.push_back(std::move(b));
    }
    h.given = p.blocks.size();
    // the inequality rows b - a'x >= 0
    const int64_t rows = p.Aineq.defined() ? p.Aineq.shape()[0] : 0;
    const Matrix A = aux_matrix(p.Aineq, rows, p.n);
    const Vector b = aux_vector(p.bineq, rows);
    for (int64_t i = 0; i < rows; ++i) {
        Matrix row = Matrix::Zero(1, n);
        row.leftCols(p.n) = -A.row(i);
        h.core.blocks.push_back({Matrix::Constant(1, 1, b(i)), row, 0.0});
    }
    // the block of z
    Matrix last = Matrix::Zero(4, n);
    last(1, p.n) = last(2, p.n) = 1.0;
    h.core.blocks.push_back({Matrix::Identity(2, 2), last, 0.0});
    const int64_t equal = p.Aeq.defined() ? p.Aeq.shape()[0] : 0;
    h.Aeq = Matrix::Zero(equal, n);
    h.Aeq.leftCols(p.n) = aux_matrix(p.Aeq, equal, p.n);
    h.beq = aux_vector(p.beq, equal);
    return h;
}


// The reduction -----------------------------------------------------------------------------------

/// The reduced program and the way back: x = origin + T v, S_j = scale_j S_j(x) of the program.
struct Reduced {
    detail::SemidefCore core;  ///< the reduced program
    Vector origin;             ///< the point of v = 0
    Matrix T;                  ///< the change of variables (n, m)
    std::vector<double> scale; ///< the factor of every block
    double cost = 1.0;         ///< the factor of the cost
    Vector free;               ///< a direction that changes no block but the cost, or empty
};

/// A solution of the equalities and a basis (n, k) of their null space.
std::pair<Vector, Matrix> aux_affine(const Host &h) {
    const Eigen::Index n = h.core.c.size();
    if (h.Aeq.rows() == 0) {
        return {Vector::Zero(n), Matrix::Identity(n, n)};
    }
    Eigen::JacobiSVD<Matrix> svd(h.Aeq, Eigen::ComputeFullU | Eigen::ComputeFullV);
    svd.setThreshold(numerics::kSemidefRank);
    return {svd.solve(h.beq), svd.matrixV().rightCols(n - svd.rank())};
}

/// The program in the coordinates v in which the matrices of all blocks, stacked, are orthonormal
/// columns; the blocks, the point and the cost scaled to norms of about 1.
Reduced aux_reduce(const Host &h) {
    // 1. the equalities solved
    Reduced r;
    auto [origin, N] = aux_affine(h);
    r.origin = origin;
    // 2. the blocks in the remaining variables, scaled to norm 1
    Eigen::Index rows = 0;
    for (const detail::SemidefCoreBlock &b : h.core.blocks) {
        rows += b.F.rows();
    }
    Matrix stacked(rows, N.cols());
    double far = 1.0;
    Eigen::Index row = 0;
    for (const detail::SemidefCoreBlock &b : h.core.blocks) {
        Matrix F = b.F * N;
        // a block that is constant on the equalities keeps no rounding, which the scale would grow
        if (F.norm() <= numerics::kSemidefRank * b.F.norm()) {
            F.setZero();
        }
        const Vector F0 = b.F0.reshaped() + b.F * r.origin;
        const double size = F.norm() > 0.0 ? F.norm() : std::max(1.0, F0.norm());
        r.scale.push_back(1.0 / size);
        r.core.blocks.push_back(
            {(F0 / size).reshaped(b.F0.rows(), b.F0.cols()), Matrix(), b.log_det});
        stacked.middleRows(row, F.rows()) = F / size;
        far = std::max(far, F0.norm() / size);
        row += F.rows();
    }
    // 3. orthonormal columns: stacked P = Q R, the independent ones first
    Eigen::ColPivHouseholderQR<Matrix> qr(stacked);
    qr.setThreshold(numerics::kSemidefRank);
    const Eigen::Index m = qr.rank(), k = N.cols();
    const Matrix P = qr.colsPermutation();
    const Matrix upper = qr.matrixQR().topLeftCorner(m, k);
    const auto R = upper.leftCols(m).triangularView<Eigen::Upper>();
    r.T = N * P.leftCols(m) * R.solve(Matrix::Identity(m, m)) * far;
    // 4. the directions that change no block: the cost must be constant along them
    Matrix still(k, k - m);
    still << -R.solve(upper.rightCols(k - m)), Matrix::Identity(k - m, k - m);
    const Matrix kernel = N * P * still;
    const Vector slope = kernel.transpose() * h.core.c;
    if (slope.norm() > numerics::kSemidefRay * kernel.norm() * h.core.c.norm()) {
        r.free = -kernel * slope;
        r.free /= r.free.norm();
    }
    // 5. the blocks and the cost in v
    const Matrix Q = qr.householderQ() * Matrix::Identity(rows, m);
    row = 0;
    double weight = 0.0;
    for (std::size_t j = 0; j < r.core.blocks.size(); ++j) {
        detail::SemidefCoreBlock &b = r.core.blocks[j];
        b.F0 /= far;
        r.scale[j] /= far;
        b.F = Q.middleRows(row, b.F0.size());
        row += b.F0.size();
        weight = std::max(weight, b.log_det);
    }
    r.core.c = r.T.transpose() * h.core.c;
    if (r.free.size() > 0) {
        r.core.c.setZero();
    }
    const double size = std::max(r.core.c.norm(), weight);
    r.cost = size > 0.0 ? 1.0 / size : 1.0;
    r.core.c *= r.cost;
    for (detail::SemidefCoreBlock &b : r.core.blocks) {
        b.log_det *= r.cost;
    }
    return r;
}


// The answer in the data of the program -----------------------------------------------------------

/// F_j(x) of the program.
Matrix aux_slack(const detail::SemidefCoreBlock &b, const Vector &x) {
    const Vector sum = b.F0.reshaped() + b.F * x;
    return sum.reshaped(b.F0.rows(), b.F0.cols());
}

/// The largest violation of a constraint at x, and the same relative to the size of its data.
std::pair<double, double> aux_violation(const Host &h, const Vector &x) {
    double worst = 0.0, relative = 0.0;
    const auto count = [&](double violation, double size) {
        worst = std::max(worst, violation);
        relative = std::max(relative, violation / (1.0 + size));
    };
    for (const detail::SemidefCoreBlock &b : h.core.blocks) {
        const Matrix S = aux_slack(b, x);
        const Eigen::SelfAdjointEigenSolver<Matrix> eig(S, Eigen::EigenvaluesOnly);
        count(-eig.eigenvalues().minCoeff(), b.F0.norm() + (b.F * x).norm());
    }
    for (Eigen::Index i = 0; i < h.Aeq.rows(); ++i) {
        count(std::abs(h.Aeq.row(i).dot(x) - h.beq(i)),
              std::abs(h.beq(i)) + h.Aeq.row(i).norm() * x.norm());
    }
    return {worst, relative};
}

/// The multipliers of a program: those of the blocks, and of the equalities.
struct Multipliers {
    std::vector<Matrix> Z; ///< per block
    Vector mu;             ///< per equality
    Vector residual;       ///< cost - sum_j <F_ji, Z_j> + Aeq' mu
    double size = 0.0;     ///< the size of the terms of the residual
    double value = 0.0;    ///< -sum_j <F_j0, Z_j> - mu' beq
};

/// The multipliers of the program for the cost c (zero for a certificate), those of the equalities
/// by least squares.
Multipliers aux_multipliers(const Host &h, const Reduced &r, const std::vector<Matrix> &Z,
                            const Vector &c, double factor) {
    Multipliers out;
    out.residual = c;
    out.size = c.norm();
    for (std::size_t j = 0; j < Z.size(); ++j) {
        const detail::SemidefCoreBlock &b = h.core.blocks[j];
        out.Z.emplace_back(Z[j] * (r.scale[j] * factor));
        const Vector part = b.F.transpose() * out.Z[j].reshaped();
        out.residual -= part;
        out.size += part.norm();
        out.value -= b.F0.cwiseProduct(out.Z[j]).sum();
    }
    out.mu = Vector::Zero(h.Aeq.rows());
    if (h.Aeq.rows() > 0) {
        const Matrix transposed = h.Aeq.transpose();
        out.mu = -transposed.completeOrthogonalDecomposition().solve(out.residual);
        out.residual += transposed * out.mu;
        out.value -= out.mu.dot(h.beq);
    }
    return out;
}

/// The values of the log det terms at x and in the dual value.
std::pair<double, double> aux_log_dets(const Host &h, const Vector &x,
                                       const std::vector<Matrix> &Z) {
    double primal = 0.0, dual = 0.0;
    for (std::size_t j = 0; j < h.core.blocks.size(); ++j) {
        const detail::SemidefCoreBlock &b = h.core.blocks[j];
        if (b.log_det > 0.0) {
            const double w = b.log_det, s = double(b.F0.rows());
            const auto log_det = [](const Matrix &A) {
                return Eigen::SelfAdjointEigenSolver<Matrix>(A, Eigen::EigenvaluesOnly)
                    .eigenvalues()
                    .array()
                    .log()
                    .sum();
            };
            primal -= w * log_det(aux_slack(b, x));
            dual += w * (log_det(Z[j]) - s * std::log(w) + s);
        }
    }
    return {primal, dual};
}

/// Writes the multipliers into the result: the blocks, then the inequalities, not that of z.
void aux_store(SemidefProgResult &out, const Host &h, const Multipliers &m) {
    for (std::size_t j = 0; j + 1 < m.Z.size(); ++j) {
        const std::vector<double> data(m.Z[j].data(), m.Z[j].data() + m.Z[j].size());
        if (j < h.given) {
            out.dual_blocks.push_back(data);
        } else {
            out.dual_ineq.push_back(data.front());
        }
    }
    out.dual_eq.assign(m.mu.data(), m.mu.data() + m.mu.size());
    out.dual_residual = m.residual.norm() / (1.0 + m.size);
    out.dual = m.value;
}

/// The solution, optimal if the residuals and the gap pass.
SemidefProgResult aux_solution(const Host &h, const Reduced &r, const detail::SemidefPoint &p) {
    SemidefProgResult out;
    const Vector x = r.origin + r.T * p.v;
    out.x.assign(x.data(), x.data() + x.size() - 1);
    const auto [worst, relative] = aux_violation(h, x);
    out.violation = worst;
    aux_store(out, h, aux_multipliers(h, r, p.Z, h.core.c, 1.0 / r.cost));
    // the values, with the log det terms
    std::vector<Matrix> Z;
    Z.reserve(p.Z.size());
    for (std::size_t j = 0; j < p.Z.size(); ++j) {
        Z.emplace_back(p.Z[j] * (r.scale[j] / r.cost));
    }
    const auto [primal, dual] = aux_log_dets(h, x, Z);
    const double value = h.core.c.dot(x) + primal;
    out.dual += dual;
    const double gap = std::abs(value - out.dual) / (1.0 + std::abs(value) + std::abs(out.dual));
    if (std::max({relative, out.dual_residual, gap}) <= numerics::kSemidefAccept) {
        out.status = Status::optimal;
        out.fval = value;
    }
    return out;
}

/// The certificate that no point is feasible, if it passes: multipliers of value 1 whose residual
/// is small against their terms.
SemidefProgResult aux_infeasible(const Host &h, const Reduced &r, std::vector<Matrix> Z) {
    SemidefProgResult out;
    // the block of z proves nothing
    Z.back().setZero();
    const Vector zero = Vector::Zero(h.core.c.size());
    const double value = aux_multipliers(h, r, Z, zero, 1.0).value;
    if (value > 0.0) {
        const Multipliers m = aux_multipliers(h, r, Z, zero, 1.0 / value);
        aux_store(out, h, m);
        out.status = m.residual.norm() <= numerics::kSemidefAccept * (1.0 + m.size)
                         ? Status::infeasible
                         : Status::not_solved;
    }
    return out;
}

/// The multipliers of zero for the equalities alone: Aeq' mu = 0 with mu' beq < 0.
SemidefProgResult aux_inconsistent(const Host &h, const Reduced &r) {
    const Vector off = h.Aeq * r.origin - h.beq;
    const double value = -off.dot(h.beq);
    SemidefProgResult out;
    if (off.norm() > numerics::kSemidefRay * (1.0 + h.beq.norm()) && value > 0.0) {
        Multipliers m;
        for (const detail::SemidefCoreBlock &b : h.core.blocks) {
            m.Z.emplace_back(Matrix::Zero(b.F0.rows(), b.F0.cols()));
        }
        m.mu = off / value;
        m.residual = h.Aeq.transpose() * m.mu;
        m.value = 1.0;
        aux_store(out, h, m);
        out.status = Status::infeasible;
    }
    return out;
}

/// The answer of an unbounded program: the direction d of length 1.
SemidefProgResult aux_unbounded(const Vector &d) {
    SemidefProgResult out;
    out.status = Status::unbounded;
    const Vector unit = d / d.norm();
    out.x.assign(unit.data(), unit.data() + unit.size() - 1);
    return out;
}

/// The answer to the program from that of the reduced one.
SemidefProgResult aux_answer(const Host &h, const Reduced &r, const detail::SemidefPoint &p) {
    if (p.status == Status::infeasible) {
        return aux_infeasible(h, r, p.Z);
    }
    if (p.status == Status::unbounded) {
        return aux_unbounded(r.T * p.v);
    }
    // from a feasible point the cost falls along a variable in no constraint
    if (r.free.size() > 0 &&
        aux_violation(h, r.origin + r.T * p.v).second <= numerics::kSemidefAccept) {
        return aux_unbounded(r.free);
    }
    return aux_solution(h, r, p);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if a tensor of the program has the wrong shape or a weight is negative.
void aux_check_inputs(const SemidefProg &p) {
    const auto rows = [&](const Tensor &A, const Tensor &b, const char *names) {
        const bool both = A.defined() == b.defined();
        if (!both || (A.defined() && !(A.ndim() == 2 && A.shape()[1] == p.n && b.ndim() == 1 &&
                                       b.shape()[0] == A.shape()[0]))) {
            CORA_FAIL(Error::dimension_mismatch,
                      std::string(names) + " must be (m, " + std::to_string(p.n) + ") and (m)");
        }
    };
    if (p.c.defined() && !(p.c.ndim() == 1 && p.c.shape()[0] == p.n)) {
        CORA_FAIL(Error::dimension_mismatch, "the cost must be (" + std::to_string(p.n) + ")");
    }
    for (const SemidefBlock &b : p.blocks) {
        if (!(b.F.defined() && b.F.ndim() == 3 && b.F.shape()[0] == p.n + 1 &&
              b.F.shape()[1] == b.F.shape()[2])) {
            CORA_FAIL(Error::dimension_mismatch,
                      "a block must be (" + std::to_string(p.n + 1) + ", s, s)");
        }
        if (!(b.log_det >= 0.0)) {
            CORA_FAIL(Error::wrong_value,
                      std::string("the weight of a log det term must be nonnegative"));
        }
    }
    rows(p.Aineq, p.bineq, "Aineq and bineq");
    rows(p.Aeq, p.beq, "Aeq and beq");
}

/// Fails if the data of the program needs gradients: the solution has none.
void aux_refuse_gradients(const SemidefProg &p) {
    std::vector<Tensor> data = {p.c, p.Aineq, p.bineq, p.Aeq, p.beq};
    for (const SemidefBlock &b : p.blocks) {
        data.push_back(b.F);
    }
    if (std::any_of(data.begin(), data.end(),
                    [](const Tensor &t) { return t.defined() && t.requires_grad(); })) {
        CORA_FAIL(Error::not_supported,
                  std::string("the solution of a semidefinite program has no gradient; detach"));
    }
}


// The method --------------------------------------------------------------------------------------

/// The answer of the interior-point method; phase one tells an infeasible program it did not solve.
SemidefProgResult aux_solve(const Host &h, const Reduced &r) {
    const SemidefProgResult out = aux_answer(h, r, detail::priv_semidefprog_path(r.core));
    if (out.status != Status::not_solved) {
        return out;
    }
    const SemidefProgResult empty = aux_answer(h, r, detail::priv_semidefprog_phase_one(r.core));
    return empty.status == Status::infeasible ? empty : out;
}

/// What a status that is not optimal says, for the message.
std::string aux_failure(Status status) {
    return status == Status::infeasible  ? "has no feasible point"
           : status == Status::unbounded ? "is unbounded"
                                         : "was not solved";
}

} // namespace


// ===========================================  MAIN  =========================================== //

SemidefProgResult semidefprog(const SemidefProg &p) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p);
    }

    // 1. no gradients
    aux_refuse_gradients(p);
    // 2. the program on the host
    const Host h = aux_host(p);
    // 3. without equalities, scaled
    const Reduced r = aux_reduce(h);
    // 4. the equalities
    const SemidefProgResult none = aux_inconsistent(h, r);
    // 5. that contradict each other
    if (none.status == Status::infeasible) {
        return none;
    }
    // 6. the interior-point method, and its answer checked in the data of the program
    return aux_solve(h, r);
}

SemidefProgResult semidefprog_optimal(const SemidefProg &p) {
    // 1. the answer
    SemidefProgResult r = semidefprog(p);
    // 2. it must be optimal
    if (r.status != Status::optimal) {
        CORA_FAIL(Error::solver_issue, "the semidefinite program " + aux_failure(r.status));
    }
    // 3. so it is
    return r;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
