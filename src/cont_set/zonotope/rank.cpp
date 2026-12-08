// rank - the rank of the generators of a zonotope
//
// Syntax:
//           r = Z.rank();
//           r = Z.rank(tol);
//
// Inputs:
//           Z - a zonotope of dimension n
//           tol - singular values up to tol count as zero; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           r - the number of singular values of the generators above tol; 0 without generators
//
// See also: is_full_dim, compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/rank.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::rank are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &G) {
    check_tol(tol_arg, G.dtype(), "rank");
    if (!(G.ndim() == 2)) {
        CORA_FAIL(
            Error::not_supported,
            std::string("rank: a rank per zonotope: it supports a single zonotope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int64_t Zonotope::rank(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, G_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, G_.dtype());
    // 2. rank of the generators
    return nr_generators() == 0 ? 0 : G_.matrix_rank(tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
