// priv_semidefprog - the reduced program behind semidefprog and its interior-point iteration
//
// The reduced program has no equalities and independent matrices of norm 1 per variable, so the
// iteration needs no scaling of its own. Matrices are column-major on the host.
//
// Syntax:
//           detail::SemidefPoint r = detail::priv_semidefprog_path(core)
//           detail::SemidefPoint r = detail::priv_semidefprog_phase_one(core)
//
// Inputs:
//           core - the reduced program
//
// Outputs:
//           r - the last or best iterate and how the iteration ended
//
// See also: semidefprog

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/global/semidefprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/semidefprog.h"

#include <Eigen/Dense>

#include <vector>

namespace cora::detail {

/// A block S = F0 + sum_i v_i F_i of the reduced program.
struct SemidefCoreBlock {
    Eigen::MatrixXd F0;   ///< the constant (s, s)
    Eigen::MatrixXd F;    ///< (s^2, m), column i the matrix F_i
    double log_det = 0.0; ///< the weight w of -w log det S
};

/// min c'v - sum_j w_j log det S_j(v)  s.t.  S_j(v) psd, in v (m).
struct SemidefCore {
    Eigen::VectorXd c;                    ///< the cost (m)
    std::vector<SemidefCoreBlock> blocks; ///< the blocks
};

/// An iterate: the point, the slacks and the multipliers of the blocks, all positive definite.
struct SemidefPoint {
    Eigen::VectorXd v;              ///< the variables, or the direction of an unbounded program
    std::vector<Eigen::MatrixXd> S; ///< the slacks
    std::vector<Eigen::MatrixXd> Z; ///< the multipliers
    /// What the point suggests; the caller checks it in the data of its program.
    SemidefProgResult::Status status = SemidefProgResult::Status::not_solved;
};

/// The primal-dual path following iteration from the start S = Z = t I.
SemidefPoint priv_semidefprog_path(const SemidefCore &core);

/// Phase one: the status infeasible with multipliers that prove it, else not_solved.
SemidefPoint priv_semidefprog_phase_one(const SemidefCore &core);

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
