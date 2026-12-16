// priv_box_cut - the interval enclosure of the cut of a set by a polytope guard
//
// The cut keeps the guard's rows on the factors (ConZonotope::cut). Its interval comes from one of
// three methods: `fm` from Fourier-Motzkin passes (never tighter than the exact ranges), `cert`
// from the dual solutions of linear programs, checked by weak duality in directed order (as
// tight as the exact ranges, outer for any solution), `both` the coordinatewise cut of the two.
// The difference to boxing by linear programs is in docs/cora-differences.md.
//
// Syntax:
//           Interval I = priv_box_cut(cut, box, fm_passes);
//
// Inputs:
//           cut - the set with its rows, box - the method (alg::CutBox)
//           fm_passes - the passes of the methods fm and both
//
// Outputs:
//           I - an interval that holds the cut; empty if the cut has no point
//
// See also: priv_guard_intersect_nondet_guard, ConZonotope::interval_cert

// Authors:       Claude Sonnet 5.5
// Written:       10-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORALean's float definition replaces CORA's boxing of a cut by programs
// CORA.cpp: coracpp/location/box_cut

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/cut_box.h"
#include "cora/global/error.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Interval priv_box_cut(const ConZonotope::Cut &cut, alg::CutBox box, int fm_passes) {
    // 1. the interval of the cut by the method
    switch (box) {
    case alg::CutBox::fm:
        return cut.interval_tight(fm_passes);
    case alg::CutBox::cert:
        return cut.interval_cert();
    case alg::CutBox::both:
        return cut.interval_cert_tight(fm_passes);
    }
    // 2. no other method exists
    CORA_FAIL(Error::wrong_value, "the box method is not one of the known ones");
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
