// priv_semidefprog_path - the primal-dual interior-point iteration for the reduced program
//
// Newton steps for the optimality conditions of the program with the barrier mu,
//
//           S = F0 + sum_i v_i F_i,   <F_i, Z> = c_i,   S Z = (w + mu) I,
//
// from an infeasible start, mu to 0, in the direction of [1] with the predictor and corrector of
// [2]. A weight w > 0 of a log det term only shifts the target of its block, as in [3]. The normal
// equations are G'G, G the scaled matrices, and are solved by the QR decomposition of G. It ends
// with a point of small residuals and gap, with multipliers that prove the program infeasible, or
// with a direction along which the cost falls without end; else with the best iterate. Phase one,
// the least t such that all S + t I are psd, decides then whether the program is infeasible: it
// has interior points, and its multipliers at a positive t are the certificate.
//
// Syntax:
//           detail::SemidefPoint r = detail::priv_semidefprog_path(core);
//           detail::SemidefPoint r = detail::priv_semidefprog_phase_one(core);
//
// Inputs:
//           core - the reduced program: matrices of norm at most 1, independent per variable
//
// Outputs:
//           r - the iterate and what it suggests (to be checked)
//
// See also: semidefprog
//
// References:
//    [1] C. Helmberg, F. Rendl, R. Vanderbei, H. Wolkowicz. "An interior-point method for
//        semidefinite programming", SIAM Journal on Optimization 6(2), 1996, pp. 342-361.
//    [2] S. Mehrotra. "On the implementation of a primal-dual interior point method", SIAM Journal
//        on Optimization 2(4), 1992, pp. 575-601.
//    [3] K.-C. Toh, M. J. Todd, R. H. Tutuncu. "On the implementation and usage of SDPT3", Handbook
//        on Semidefinite, Conic and Polynomial Optimization, Springer, 2012, pp. 715-754.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/global/semidefprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tolerance.h"
#include "global/priv_semidefprog.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cora::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using Status = SemidefProgResult::Status;

/// How fast the iteration goes: the share of the way to the boundary of the cone that a step takes,
/// and the least factor of the barrier in a step, 0 for the one that the predictor promises.
struct Pace {
    double share, barrier;
};

/// The usual pace, and the one for a program that it does not solve.
constexpr Pace kFast{0.98, 0.0}, kPatient{0.7, 0.3};

/// A step this long is taken as it is.
constexpr double kGoodStep = 0.2;

constexpr int kMaxSteps = 150;

/// So many steps without a smaller error end the iteration.
constexpr int kMaxIdle = 15;

/// So often the normal equations are solved: the later solves remove the rounding of the first.
constexpr int kSolves = 3;


// Matrices ----------------------------------------------------------------------------------------

/// The symmetric part of A.
Matrix aux_symmetric(const Matrix &A) { return 0.5 * (A + A.transpose()); }

/// The inner product of two matrices.
double aux_dot(const Matrix &A, const Matrix &B) { return A.cwiseProduct(B).sum(); }

/// sum_i v_i F_i of a block.
Matrix aux_combine(const SemidefCoreBlock &b, const Vector &v) {
    const Vector sum = b.F * v;
    return sum.reshaped(b.F0.rows(), b.F0.cols());
}

/// The inner products <F_i, X> of a block.
Vector aux_products(const SemidefCoreBlock &b, const Matrix &X) {
    return b.F.transpose() * X.reshaped();
}

/// log det of L L' for a triangular L.
double aux_log_det(const Matrix &L) { return 2.0 * L.diagonal().array().log().sum(); }

/// The largest step in [0, 1] that keeps L L' + step D positive definite, with a margin.
double aux_step(const Matrix &L, const Matrix &D, double share) {
    const auto lower = L.triangularView<Eigen::Lower>();
    const Matrix half = lower.solve(D);
    const Matrix scaled = aux_symmetric(lower.solve(half.transpose()));
    const double least = Eigen::SelfAdjointEigenSolver<Matrix>(scaled, Eigen::EigenvaluesOnly)
                             .eigenvalues()
                             .minCoeff();
    return least < 0.0 ? std::min(1.0, -share / least) : 1.0;
}


// The iterate -------------------------------------------------------------------------------------

/// What an iteration needs of its point: the factors, the residuals and the values.
struct Frame {
    std::vector<Matrix> LS, LZ; ///< the Cholesky factors of the slacks and the multipliers
    std::vector<Matrix> Rp;     ///< F(v) - S
    Vector adjoint;             ///< sum_j <F_ji, Z_j>
    double primal = 0.0;        ///< the norm of Rp
    double dual = 0.0;          ///< the norm of c - adjoint, relative
    double gap = 0.0;           ///< the gap of the values, relative
    double centering = 0.0;     ///< the mean distance of the eigenvalues of S Z from w
    double falls = 0.0; ///< -sum_j <F_j0, Z_j>, the value of the multipliers as a certificate

    /// The largest of the three errors.
    double error() const { return std::max({primal, dual, gap}); }
};

/// The frame of the point, none if a matrix is not positive definite in floating point.
std::optional<Frame> aux_frame(const SemidefCore &core, const SemidefPoint &p) {
    Frame f;
    f.adjoint = Vector::Zero(core.c.size());
    double primal_value = core.c.dot(p.v), dual_value = 0.0, squared = 0.0;
    Eigen::Index sizes = 0;
    for (std::size_t j = 0; j < core.blocks.size(); ++j) {
        const SemidefCoreBlock &b = core.blocks[j];
        const Eigen::LLT<Matrix> llt_s(p.S[j]), llt_z(p.Z[j]);
        if (llt_s.info() != Eigen::Success || llt_z.info() != Eigen::Success) {
            return std::nullopt;
        }
        f.LS.emplace_back(llt_s.matrixL());
        f.LZ.emplace_back(llt_z.matrixL());
        f.Rp.emplace_back(b.F0 + aux_combine(b, p.v) - p.S[j]);
        squared += f.Rp.back().squaredNorm();
        f.adjoint += aux_products(b, p.Z[j]);
        f.falls -= aux_dot(b.F0, p.Z[j]);
        // the distance of the block from its target w I
        const Matrix root = f.LS.back().transpose() * f.LZ.back();
        const Vector values = root.jacobiSvd().singularValues().cwiseAbs2();
        f.centering += (values.array() - b.log_det).abs().sum();
        sizes += b.F0.rows();
        // the terms of the log det in both values
        if (b.log_det > 0.0) {
            const double w = b.log_det, s = double(b.F0.rows());
            primal_value -= w * aux_log_det(f.LS.back());
            dual_value += w * (aux_log_det(f.LZ.back()) - s * std::log(w) + s);
        }
    }
    dual_value += f.falls;
    f.primal = std::sqrt(squared);
    f.dual = (core.c - f.adjoint).norm() / (1.0 + core.c.norm());
    f.gap =
        std::abs(primal_value - dual_value) / (1.0 + std::abs(primal_value) + std::abs(dual_value));
    f.centering /= double(sizes);
    return f;
}

/// The start S = Z = t I, v = 0.
SemidefPoint aux_start(const SemidefCore &core) {
    SemidefPoint p;
    p.v = Vector::Zero(core.c.size());
    for (const SemidefCoreBlock &b : core.blocks) {
        const Eigen::Index s = b.F0.rows();
        const double t = std::max(10.0, std::sqrt(double(s)));
        p.S.emplace_back(t * Matrix::Identity(s, s));
        p.Z.emplace_back(t * Matrix::Identity(s, s));
    }
    return p;
}


// The Newton step ---------------------------------------------------------------------------------

/// A step of the point.
struct Step {
    Vector dv;
    std::vector<Matrix> ds, dz;
};

/// The matrices of the normal equations: R of the QR decomposition of G, whose column i holds the
/// matrices L_S^-1 F_ji L_Z of all blocks.
Matrix aux_normal_root(const SemidefCore &core, const Frame &f) {
    Eigen::Index rows = 0;
    for (const SemidefCoreBlock &b : core.blocks) {
        rows += b.F.rows();
    }
    const Eigen::Index m = core.c.size();
    Matrix G(std::max(rows, m), m);
    G.setZero();
    Eigen::Index row = 0;
    for (std::size_t j = 0; j < core.blocks.size(); ++j) {
        const SemidefCoreBlock &b = core.blocks[j];
        const Eigen::Index s = b.F0.rows();
        for (Eigen::Index i = 0; i < m; ++i) {
            const Matrix half = b.F.col(i).reshaped(s, s) * f.LZ[j];
            G.col(i).segment(row, s * s) =
                f.LS[j].triangularView<Eigen::Lower>().solve(half).reshaped();
        }
        row += s * s;
    }
    const Eigen::HouseholderQR<Matrix> qr(G);
    return qr.matrixQR().topRows(m).triangularView<Eigen::Upper>();
}

/// X S^-1 for S = L L'.
Matrix aux_over(const Matrix &X, const Matrix &L) {
    const Matrix half = L.triangularView<Eigen::Lower>().solve(X.transpose());
    return L.transpose().triangularView<Eigen::Upper>().solve(half).transpose();
}

/// The Newton step for S Z = (w + mu) I; `before` is the predictor whose second-order term is
/// corrected by the given share, or null.
Step aux_newton(const SemidefCore &core, const SemidefPoint &p, const Frame &f, const Matrix &R,
                double mu, const Step *before, double share) {
    // 1. the step for dv = 0
    Step d;
    d.dv = Vector::Zero(core.c.size());
    for (std::size_t j = 0; j < core.blocks.size(); ++j) {
        const Eigen::Index s = p.S[j].rows();
        Matrix right = (core.blocks[j].log_det + mu) * Matrix::Identity(s, s) - p.Z[j] * f.Rp[j];
        if (before) {
            right -= share * before->dz[j] * before->ds[j];
        }
        d.ds.push_back(aux_symmetric(f.Rp[j]));
        d.dz.emplace_back(aux_symmetric(aux_over(right, f.LS[j])) - p.Z[j]);
    }
    const auto upper = R.triangularView<Eigen::Upper>();
    for (int solve = 0; solve < kSolves; ++solve) {
        // 2. what the multipliers miss of the cost, and the normal equations R'R dv = rhs for it
        Vector rhs = -core.c;
        for (std::size_t j = 0; j < core.blocks.size(); ++j) {
            rhs += aux_products(core.blocks[j], p.Z[j] + d.dz[j]);
        }
        const Vector dv = upper.solve(R.transpose().triangularView<Eigen::Lower>().solve(rhs));
        // 3. the steps of the slacks and the multipliers
        d.dv += dv;
        for (std::size_t j = 0; j < core.blocks.size(); ++j) {
            const Matrix moved = aux_combine(core.blocks[j], dv);
            d.ds[j] += aux_symmetric(moved);
            d.dz[j] -= aux_symmetric(aux_over(p.Z[j] * moved, f.LS[j]));
        }
    }
    return d;
}

/// The steps in [0, 1] of the slacks and of the multipliers that keep them positive definite.
std::pair<double, double> aux_steps(const Frame &f, const Step &d, double share) {
    double primal = 1.0, dual = 1.0;
    for (std::size_t j = 0; j < d.ds.size(); ++j) {
        primal = std::min(primal, aux_step(f.LS[j], d.ds[j], share));
        dual = std::min(dual, aux_step(f.LZ[j], d.dz[j], share));
    }
    return {primal, dual};
}

/// The point after the step.
SemidefPoint aux_moved(const SemidefPoint &p, const Step &d, double primal, double dual) {
    SemidefPoint q = p;
    q.v += primal * d.dv;
    for (std::size_t j = 0; j < p.S.size(); ++j) {
        q.S[j] += primal * d.ds[j];
        q.Z[j] += dual * d.dz[j];
    }
    return q;
}

/// The next point: the predictor to mu = 0, then the corrected step to the mu it promises.
std::optional<SemidefPoint> aux_next(const SemidefCore &core, const SemidefPoint &p, const Frame &f,
                                     const Pace &pace) {
    const Matrix R = aux_normal_root(core, f);
    const Step predictor = aux_newton(core, p, f, R, 0.0, nullptr, 0.0);
    if (!predictor.dv.allFinite()) {
        return std::nullopt;
    }
    // the barrier falls as far as the predictor got; a short one is corrected less
    const auto [a, b] = aux_steps(f, predictor, pace.share);
    const std::optional<Frame> ahead = aux_frame(core, aux_moved(p, predictor, a, b));
    const double ratio = ahead ? std::min(1.0, ahead->centering / f.centering) : 1.0;
    const double least = std::min(a, b);
    const double power = std::max(1.0, 3.0 * least * least);
    const double mu =
        f.centering * std::max({std::pow(ratio, power), numerics::kSemidefLeastMu, pace.barrier});
    // the corrected step; where it is short, steps back to the middle of the cone, without the
    // second-order term; the longest one counts
    std::optional<SemidefPoint> next;
    double longest = numerics::kSemidefShortStep;
    for (const double back : {0.0, 0.3, 1.0}) {
        const bool first = back == 0.0;
        const Step d = aux_newton(core, p, f, R, std::max(mu, back * f.centering),
                                  first ? &predictor : nullptr, a * b);
        if (!d.dv.allFinite()) {
            break;
        }
        const auto [primal, dual] = aux_steps(f, d, pace.share);
        const double both = std::min(primal, dual);
        if (both > longest || (!next && std::max(primal, dual) >= numerics::kSemidefShortStep)) {
            longest = std::max(both, longest);
            next = aux_moved(p, d, primal, dual);
        }
        if (longest >= kGoodStep) {
            break;
        }
    }
    return next;
}


// Certificates ------------------------------------------------------------------------------------

/// Whether the multipliers prove that no point is feasible: <F_i, Z> = 0 for all i, <F0, Z> < 0.
bool aux_proves_infeasible(const Frame &f) {
    return f.falls > 0.0 && f.adjoint.norm() <= numerics::kSemidefRay * f.falls;
}

/// Whether v is a direction in which the matrices stay positive semidefinite and the cost falls
/// without end, from a feasible point.
bool aux_proves_unbounded(const SemidefCore &core, const SemidefPoint &p, const Frame &f) {
    const double length = p.v.norm();
    if (!(length > 1.0 / numerics::kSemidefFarPoint && f.primal <= numerics::kSemidefAccept)) {
        return false;
    }
    const Vector d = p.v / length;
    double fall = -core.c.dot(d);
    if (fall < -numerics::kSemidefRay) {
        return false;
    }
    for (const SemidefCoreBlock &b : core.blocks) {
        const Vector values =
            Eigen::SelfAdjointEigenSolver<Matrix>(aux_combine(b, d), Eigen::EigenvaluesOnly)
                .eigenvalues();
        if (values.minCoeff() < -numerics::kSemidefFarPoint) {
            return false;
        }
        // a growing determinant lowers the cost as well
        fall += b.log_det > 0.0 ? std::max(0.0, values.sum()) : 0.0;
    }
    return fall > std::sqrt(numerics::kSemidefFarPoint);
}


// The path ----------------------------------------------------------------------------------------

/// The iterates: the current one, the one of the least error, and the step it was found at.
struct Search {
    SemidefPoint p, best;
    double least = std::numeric_limits<double>::infinity();
    int last = 0;
};

/// One Newton step from the current iterate; false if the search ends: the errors are small, a
/// certificate was found (then the best iterate is that one) or no step is left.
bool aux_advance(const SemidefCore &core, Search &s, int step, const Pace &pace) {
    const std::optional<Frame> f = aux_frame(core, s.p);
    if (!f) {
        return false;
    }
    if (f->error() < s.least) {
        s.least = f->error();
        s.last = step;
        s.best = s.p;
    }
    if (s.least <= numerics::kSemidefGoal) {
        return false;
    }
    // a certificate
    const bool none = aux_proves_infeasible(*f);
    if (none || aux_proves_unbounded(core, s.p, *f)) {
        s.best = s.p;
        s.best.status = none ? Status::infeasible : Status::unbounded;
        return false;
    }
    std::optional<SemidefPoint> next = aux_next(core, s.p, *f, pace);
    if (next) {
        s.p = std::move(*next);
    }
    return next.has_value();
}

/// The best iterate of the path at a pace, or the certificate it met.
SemidefPoint aux_path(const SemidefCore &core, const Pace &pace) {
    Search s;
    s.p = s.best = aux_start(core);
    int step = 0;
    // Newton steps, not many after the last one that lowered the error
    while (step < std::min(kMaxSteps, s.last + kMaxIdle) && aux_advance(core, s, step, pace)) {
        ++step;
    }
    if (s.best.status == Status::not_solved && s.least <= numerics::kSemidefAccept) {
        s.best.status = Status::optimal;
    }
    return s.best;
}

/// The program min t with S_j(v) + t I psd and t >= -1.
SemidefCore aux_phase_one(const SemidefCore &core) {
    const Eigen::Index m = core.c.size();
    SemidefCore phase;
    phase.c = Vector::Unit(m + 1, m);
    for (const SemidefCoreBlock &b : core.blocks) {
        const Eigen::Index s = b.F0.rows();
        Matrix F(s * s, m + 1);
        F << b.F, Matrix::Identity(s, s).reshaped();
        phase.blocks.push_back({b.F0, F, 0.0});
    }
    phase.blocks.push_back({Matrix::Ones(1, 1), phase.c.transpose(), 0.0});
    return phase;
}

} // namespace


// ===========================================  MAIN  =========================================== //

SemidefPoint priv_semidefprog_path(const SemidefCore &core) {
    // 1. at the usual pace
    SemidefPoint p = aux_path(core, kFast);
    // 2. again with short steps if that stalled
    return p.status == Status::not_solved ? aux_path(core, kPatient) : p;
}

SemidefPoint priv_semidefprog_phase_one(const SemidefCore &core) {
    // 1. the solution of the program min t with S_j(v) + t I psd and t >= -1
    SemidefPoint p = priv_semidefprog_path(aux_phase_one(core));
    // 2. a positive t proves the program infeasible
    const Eigen::Index m = core.c.size();
    const bool none = p.status == Status::optimal && p.v(m) > numerics::kSemidefAccept;
    p.status = none ? Status::infeasible : Status::not_solved;
    // 3. the multipliers of the blocks of the program
    p.v.conservativeResize(m);
    p.S.pop_back();
    p.Z.pop_back();
    // 4. the answer
    return p;
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
