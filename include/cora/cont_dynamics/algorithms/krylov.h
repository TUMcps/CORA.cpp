// krylov - the "krylov" algorithm of LinearSys::reach, in Krylov subspaces
//
// The center and each generator of the initial set are propagated in their own Krylov subspace,
// restarted in windows; a window ends where the error bound of the subspace would exceed
// krylov_error [1]. The sets are the output's (y = C x), and A is only multiplied, so it may be
// sparse. Choose it for systems of very high dimension, where e^{A dt} cannot be formed.
//
// Syntax:
//           sys.reach(problem, alg::Krylov{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the curvature enlargement; >= 1;
//             default: 10
//           zonotope_order - the order the sets are reduced to per step; >= 1; default: 50
//           krylov_error - the tolerance of the error bound per window; >= 0 and finite; default:
//             1e-10
//           krylov_step - how much the order of a subspace grows per try; >= 1; default: 20
//
// See also: linear_sys.h, decomposition.h
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_krylov.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/common_options.h"
#include "cora/cont_dynamics/algorithms/steps.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tolerance.h"

#include <memory>
#include <optional>
#include <tuple>

namespace cora::dynamics {
class LinearSys;
}

namespace cora::dynamics::alg {
/// The linear algorithm "krylov": the center and each generator of the initial set are propagated
/// in their own Krylov subspace, restarted in windows; a window ends where the error bound of the
/// subspace would exceed krylov_error. The sets are the output's.
struct Krylov {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50; ///< the order the sets are reduced to per step
    double krylov_error = numerics::kKrylovError; ///< the tolerance of the error bound per window
    int krylov_step = 20; ///< how much the order of a subspace grows per try

    /// The name of the algorithm, "krylov".
    static constexpr const char *name = "krylov";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Krylov";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Krylov";
    /// Marks an algorithm of the library: its system dispatches it itself, not through Custom.
    static constexpr bool built_in = true;

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &Krylov::time_step, options::time_step),
            field("taylor_terms", &Krylov::taylor_terms, options::taylor_terms),
            field("zonotope_order", &Krylov::zonotope_order, options::zonotope_order),
            field("krylov_error", &Krylov::krylov_error, options::krylov_error),
            field("krylov_step", &Krylov::krylov_step, options::krylov_step));
    }

    /// The steps of the algorithm, as sets of the output; what start returns.
    class Steps {
      public:
        /// The output set before the first step.
        sets::Zonotope initial() const;
        /// The step size.
        double time_step() const;
        /// The next step, none after the last.
        std::optional<Step<>> next();

      private:
        struct Impl;
        explicit Steps(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<Impl> impl_;
        friend struct Krylov;
    };

    /// The steps of the algorithm on `sys` (a single system and initial set) from `problem`.
    Steps start(const LinearSys &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
