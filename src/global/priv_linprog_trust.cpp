// priv_linprog_trust - the solver's answer taken as it is, without a check
//
// Syntax:
//           detail::priv_linprog_trust(r, offset);
//
// Inputs:
//           r - the solver's answer
//           offset - added to the value: d'c of an affine function, else 0
//
// Outputs:
//           r - lower = upper = offset + fval and feasible of an optimum with a finite value, empty
//               where the solver found no point; nothing of it is proved
//
// See also: linprog

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: split from linprog.cpp
// CORA.cpp: coracpp/global/linprog_unchecked

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "global/priv_linprog.h"

#include <cmath>

namespace cora::detail {


// ===========================================  MAIN  =========================================== //

void priv_linprog_trust(LinProgResult &r, double offset) {
    // 1. the solver's verdict of infeasibility as emptiness
    r.empty = r.status == LinProgResult::Status::infeasible;
    // 2. a finite optimal value as both bounds, with its point
    if (r.status == LinProgResult::Status::optimal && std::isfinite(r.fval)) {
        r.lower = offset + r.fval;
        r.upper = offset + r.fval;
        r.feasible = true;
    }
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
