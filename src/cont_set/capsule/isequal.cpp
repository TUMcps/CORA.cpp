// isequal - whether two capsules are the same set
//
// Two capsules are equal if their centers, generators and radii agree up to tol, or if both are
// empty. A different dimension gives false. Of a batch, every member must be equal.
//
// Syntax:
//           res = C.isequal(S);
//           res = C.isequal(S, tol);
//
// Inputs:
//           C - a capsule of dimension n
//           S - a capsule
//           tol - how far the entries may differ (as within_tol); optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           res - whether the capsules are equal
//
// See also: contains, Interval::isequal

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::isequal are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &cc) {
    check_tol(tol_arg, cc.dtype(), "isequal");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Capsule::isequal(const Capsule &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, cc());
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, cc().dtype());
    // 2. other dimension
    if (S.dim() != dim()) {
        return false;
    }
    // 3. fields agree within the tolerance
    const auto agree = [&](const Tensor &a, const Tensor &b) {
        return within_tol(a, b, tol).min(-2, true);
    };
    // 4. all three fields agree
    const Tensor same =
        agree(cc(), S.cc()).multiply(agree(gc(), S.gc())).multiply(agree(rc(), S.rc()));
    // 5. which capsules are empty
    const Tensor mine = priv_empty_mask(*this), theirs = priv_empty_mask(S);
    // 6. two empty capsules are equal whatever their other fields hold
    const Tensor both_empty = mine.multiply(theirs);
    // 7. two nonempty capsules are equal if their fields agree
    const Tensor both_set = (1.0 - mine).multiply(1.0 - theirs).multiply(same);
    // 8. equal
    return priv_all(both_empty.maximum(both_set));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
