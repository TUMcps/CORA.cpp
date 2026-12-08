// is_full_dim - whether an interval has a nonempty interior
//
// True if no half-width is within the tolerance of zero (the comparison is within_tol). An empty
// member is not full-dimensional.
//
// Syntax:
//           mask = I.is_full_dim();
//           mask = I.is_full_dim(tol);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           tol - how close to zero a half-width may be; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           mask - for each member of the batch whether it is full-dimensional (batch...)
//
// See also: is_bounded, isequal

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_present.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/mask.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::is_full_dim are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &inf) {
    check_tol(tol_arg, inf.dtype(), "is_full_dim");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Interval::is_full_dim(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, inf_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, inf_.dtype());

    // 2. half-widths
    const Tensor r = half_width();
    // 3. no radius within tol of zero, and not empty
    const Tensor wide = r.ones_like() - within_tol(r, r.zeros_like(), tol);
    // 4. the mask
    return Mask(priv_all_entries(wide, *this).minimum(priv_present(*this)));
}

bool Interval::is_full_dim_impl(Tol tol) const { return is_full_dim(tol).all(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
