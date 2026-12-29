// priv_refuted_run - whether a run is proved to violate a set of a specification
//
// See also: falsify

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "sets/polytope/private/priv.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// A run by its start state and the input held over every step; one more input is read by the
/// output at the end. The lengths of the steps are empty in discrete time.
struct HeldRun {
    Tensor x0;                          ///< the start state (n)
    std::vector<std::vector<double>> u; ///< the inputs, one more than steps
    std::vector<double> dt = {};        ///< the length of every step
};

/// The set of a specification by its rows: the one to stay out of, or the one to stay in.
struct RefutedSet {
    sets::HostH H;       ///< the rows as given
    bool unsafe = false; ///< whether the set is to be avoided
};

/// The rows M x + N u + c as expressions of the n states and the m inputs; without M the states.
std::vector<tensor::Expr> priv_affine_rows(const std::optional<Tensor> &M,
                                           const std::optional<Tensor> &N,
                                           const std::optional<Tensor> &c, int64_t n, int64_t m);

/// The options of the reach that proves a run in continuous time.
alg::Linearization priv_refuting_reach();

/// Whether the run of x' = f(x, u) ends with an output g(x, u) that violates the set: the reach
/// from the start state shows it, and f is regular about every step, so that the run exists.
bool priv_refuted_run(const NonlinearSys &sys, const std::vector<tensor::Expr> &g,
                      const HeldRun &run, const RefutedSet &set);

/// The same for x+ = f(x, u) with n states, by the boxes of the run.
bool priv_refuted_run(const std::vector<tensor::Expr> &f, const std::vector<tensor::Expr> &g,
                      const HeldRun &run, const RefutedSet &set);

/// The same for a linear system in discrete time without disturbance and noise, the run computed
/// exactly.
bool priv_refuted_run(const LinearSysDT &sys, const HeldRun &run, const RefutedSet &set);

/// The run in continuous time up to `end`, its inputs u (one row per piece) held from the times tu
/// on: every piece in steps in which the state moves little against its rate.
HeldRun priv_held_run(const NonlinearSys &sys, const Tensor &x0, const std::vector<double> &tu,
                      const std::vector<double> &u, double start, double end, int finer);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
