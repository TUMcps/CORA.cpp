// priv_dae_stacked - f and g as one system over the states and the algebraic variables
//
// The rows of f then g over (x, y, u) as one NonlinearSys, derived on the first call: the steps of
// reach linearize it, take its Hessians and check its domain.
//
// Syntax:
//           const NonlinearSys &s = priv_dae_stacked(sys);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//
// Outputs:
//           s - the system with the n + p states (x, y) and the m inputs
//
// See also: priv_dae_reach.cpp

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's step linearizes f and g apart
// CORA.cpp: coracpp/nonlinDASys/reach

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
// NOLINTNEXTLINE(misc-include-cleaner): Second is complete only here
#include "dynamics/nonlin_das_sys/private/priv_second.h"

#include <memory>
#include <mutex>
#include <vector>

using cora::tensor::Expr;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

const NonlinearSys &priv_dae_stacked(const NonlinDASys &sys) {
    // 1. the rows of f then g over the variables (x, y, u) as they stand
    std::call_once(sys.second_->once_stacked, [&] {
        std::vector<Expr> rows = sys.f_;
        rows.insert(rows.end(), sys.g_.begin(), sys.g_.end());
        sys.second_->stacked = std::make_shared<const NonlinearSys>(
            [rows](const std::vector<Expr> &, const std::vector<Expr> &) { return rows; },
            sys.n_ + sys.p_, sys.m_);
    });
    // 2. the system
    return *sys.second_->stacked;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
