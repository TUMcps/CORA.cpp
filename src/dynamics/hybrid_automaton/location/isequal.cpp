// isequal - whether two locations are equal
//
// The invariants are equal regions, the flows are equal (the offset c and the outputs included)
// and every transition of one has an equal transition of its own in the other, in any order. The
// names are not compared, as in CORA. A linear flow equals a nonlinear one of the same function.
//
// Syntax:
//           bool res = location.isequal(other);
//           bool res = location.isequal(other, tol);
//           bool res = (location == other);
//           bool res = (location != other);
//
// Inputs:
//           location - a location
//           other - a location
//           tol - the tolerance; optional, default: the repository tolerance
//
// Outputs:
//           res - whether the locations are equal
//
// See also: Transition::isequal, HybridAutomaton::isequal

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@location/isequal.m
// CORA: hybridDynamics/@location/eq.m
// CORA: hybridDynamics/@location/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

#include <cstddef>
#include <type_traits>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether two flows are equal: one kind of system, or a linear and a nonlinear one.
bool aux_flows(const Flow &a, const Flow &b, double tol) {
    return std::visit(
        [tol](const auto &f, const auto &g) {
            using F = std::decay_t<decltype(f)>;
            using G = std::decay_t<decltype(g)>;
            if constexpr (std::is_same_v<F, G> && std::is_same_v<F, LinParamSys>) {
                return f.type() == g.type() && f.A().isequal(g.A(), tol) &&
                       all_within_tol(f.B(), g.B(), tol) && all_within_tol(f.c(), g.c(), tol);
            } else if constexpr (std::is_same_v<F, G> || (std::is_same_v<F, NonlinearSys> &&
                                                          std::is_same_v<G, LinearSys>)) {
                return f.isequal(g, tol);
            } else if constexpr (std::is_same_v<F, LinearSys> && std::is_same_v<G, NonlinearSys>) {
                return g.isequal(f, tol);
            } else {
                return false;
            }
        },
        a, b);
}

/// Whether every transition of a has an equal one of its own in b.
bool aux_matched(const std::vector<Transition> &a, const std::vector<Transition> &b, double tol) {
    std::vector<bool> used(b.size(), false);
    for (const Transition &t : a) {
        std::size_t j = 0;
        while (j < b.size() && (used[j] || !t.isequal(b[j], tol))) {
            ++j;
        }
        if (j == b.size()) {
            return false;
        }
        used[j] = true;
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Location::isequal(const Location &other, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        check_tol(tol_arg);
    }

    // 1. the tolerance as a number
    const double tol = resolve_tol(tol_arg);
    // 2. the same dimension and number of transitions
    if (dim() != other.dim() || transitions_.size() != other.transitions_.size()) {
        return false;
    }
    // 3. the invariants, the flows with their offsets, the outputs
    if (!region_isequal(invariant_, other.invariant_, tol) || !aux_flows(flow_, other.flow_, tol) ||
        !all_within_tol(c_, other.c_, tol) || !tensor::isequal(output_, other.output_, tol)) {
        return false;
    }
    // 4. the transitions in any order
    return aux_matched(transitions_, other.transitions_, tol);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
