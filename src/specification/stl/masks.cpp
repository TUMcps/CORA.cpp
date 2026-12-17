// masks - the times at which the value of each proposition matters for a formula
//
// The formula is read at the times of dom. A proposition (or a comparison, named by its text)
// matters at the times its operator reads it: an operand of & and | at the times of the formula,
// the operand of F[I], G[I] and X[a] at those times plus I (a), the left operand of U[I] and R[I]
// at those times plus [0, sup I], the right one plus I. A ~ flips the direction: a proposition
// under an even number of negations occurs as "true", under an odd one as "false". The mask of a
// proposition is the Boolean signal of duration sup(dom) + maximum_time() that is true where it
// matters in the direction val. A time interval of one point is no cell of a finite signal and is
// left out.
//
// Syntax:
//           M = phi.masks();
//           M = phi.masks(dom);
//           M = phi.masks(dom, val);
//
// Inputs:
//           phi - a formula
//           dom - the times at which the formula is read; optional, default: [0, 0]
//           val - the occurrences that count; optional, default: "any":
//             "any" (default)   all of them
//             "true"            the un-negated ones
//             "false"           the negated ones
//
// Outputs:
//           M - the mask of each proposition by name
//
// See also: combine_atomic_propositions, maximum_time, reach_set_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/@stl/masks.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The times at which each proposition is read, with its direction.
using Occurrences = std::map<std::string, std::vector<std::pair<StlInterval, bool>>>;

/// The occurrences below phi, read at the times dom in the direction dir.
void aux_collect(const Stl &phi, const StlInterval &dom, bool dir, Occurrences &out) {
    switch (phi.kind()) {
    case StlKind::proposition:
    case StlKind::comparison:
        out[phi.to_string()].emplace_back(dom, dir);
        return;
    case StlKind::not_:
        aux_collect(phi.lhs(), dom, !dir, out);
        return;
    case StlKind::and_:
    case StlKind::or_:
        aux_collect(phi.lhs(), dom, dir, out);
        aux_collect(phi.rhs(), dom, dir, out);
        return;
    // the left operand of until and release is read up to the end of the window
    case StlKind::until:
    case StlKind::release:
        aux_collect(phi.lhs(), dom.plus(StlInterval(0.0, phi.to())), dir, out);
        aux_collect(phi.rhs(), dom.plus(phi.interval()), dir, out);
        return;
    case StlKind::finally:
    case StlKind::globally:
    case StlKind::next:
        aux_collect(phi.lhs(), dom.plus(phi.interval()), dir, out);
        return;
    default:
        return;
    }
}

/// The mask of one proposition: true on its occurrences in the direction val.
FiniteSignal<bool> aux_mask(const std::vector<std::pair<StlInterval, bool>> &occ, double dur,
                            const std::string &val) {
    FiniteSignal<bool> mask({dur}, {false});
    for (const auto &[I, dir] : occ) {
        const bool counts = val == "any" || val == (dir ? "true" : "false");
        // a point is no cell of a finite signal
        if (counts && I.lower() < I.upper()) {
            mask = mask | FiniteSignal<bool>::indicator(dur, I);
        }
    }
    return mask;
}


/// The mask of every proposition, by name.
std::map<std::string, FiniteSignal<bool>> aux_masks(const Occurrences &occ, double dur,
                                                    const std::string &val) {
    std::map<std::string, FiniteSignal<bool>> out;
    for (const auto &[name, o] : occ) {
        out.emplace(name, aux_mask(o, dur, val));
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises for an empty domain or an unknown direction.
void aux_check_inputs(const StlInterval &dom, const std::string &val) {
    if (!(!dom.is_empty_object())) {
        CORA_FAIL(Error::wrong_value, std::string("the domain must not be empty"));
    }
    if (!(val == "any" || val == "true" || val == "false")) {
        CORA_FAIL(Error::wrong_value, "val must be any, true or false, got '" + val + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::map<std::string, FiniteSignal<bool>> Stl::masks(const StlInterval &dom,
                                                     const std::string &val) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dom, val);
    }

    // 1. where each proposition is read, and in which direction
    Occurrences occ;
    aux_collect(*this, dom, true, occ);
    // 2. the duration: the last time of the domain plus the horizon of the formula
    const double dur = dom.upper() + maximum_time();
    // 3. one mask per proposition
    return aux_masks(occ, dur, val);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
