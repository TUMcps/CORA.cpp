// decomposition - the "decomposition" algorithm of LinearSys::reach, block by block
//
// As FromStart, but the state is split into the blocks of partition (0-based [first, last] pairs
// that cover 0..n-1 in order), and each block is propagated on its own with low-dimensional sets
// and a high-dimensional matrix [1]. Choose it for systems of high dimension, where the sets of the
// whole state are too costly; the output sets are those of the blocks.
//
// Syntax:
//           sys.reach(problem, alg::Decomposition{.time_step = 0.01, .partition = {{0, 2}}});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the curvature enlargement; >= 1;
//             default: 10
//           zonotope_order - with an input set, the order the input solution is reduced to; >= 1;
//             default: 50
//           partition - the blocks of the state, required; blocks from 0 without a gap; required
//
// See also: linear_sys.h, from_start.h
//
// References:
//    [1] S. Bogomolov, M. Forets, G. Frehse, A. Podelski, C. Schilling. "Decomposing reach set
//        computations with low-dimensional sets and high-dimensional matrices", Information and
//        Computation 289, 2022.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_decomp.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/options.h"

#include <array>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace cora::dynamics {
class LinearSys;
}

namespace cora::dynamics::alg {
/// The linear algorithm "decomp": as fromStart, but the state is split into the blocks of
/// `partition` (0-based [first, last] pairs that cover 0..n-1 in order), and each block is
/// propagated on its own.
struct Decomposition {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50; ///< with an input set, the order the input solution is reduced to
    std::vector<std::array<int64_t, 2>> partition; ///< the blocks of the state, required

    /// The name of the algorithm, "decomposition".
    static constexpr const char *name = "decomposition";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Decomposition";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Decomposition";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &Decomposition::time_step, options::time_step),
            field("taylor_terms", &Decomposition::taylor_terms, options::taylor_terms),
            field("zonotope_order", &Decomposition::zonotope_order, options::zonotope_order),
            field("partition", &Decomposition::partition));
    }

    /// Refuses the rules across options only; the limits of each option are checked by
    /// validate_options, which calls this: call that, not this, for the full check.
    void validate_across() const {
        if (!(!partition.empty())) {
            CORA_FAIL(Error::wrong_value,
                      std::string(type) +
                          ": partition must list the blocks of the state, e.g. {{0, 1}, {2, 2}}");
        }
        int64_t next = 0;
        for (const std::array<int64_t, 2> &block : partition) {
            if (!(block[0] == next && block[1] >= block[0])) {
                CORA_FAIL(Error::wrong_value,
                          std::string(type) +
                              ": the blocks of partition must follow each other from 0 "
                              "without a gap, each [first, last] with first <= last");
            }
            next = block[1] + 1;
        }
    }

    /// Raises if the partition does not end at the last state of `sys`.
    void check(const LinearSys &sys, const ReachProblem<> &problem) const;

    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<> start(const LinearSys &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
