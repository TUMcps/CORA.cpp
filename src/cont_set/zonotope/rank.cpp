// rank - the rank of the generators of a zonotope
//
// CORA's own default is 0.
//
// Syntax:
//           r = Z.rank();   r = Z.rank(tol);
//
// Inputs:
//           tol - singular values up to tol count as zero; default: the repository tolerance
//
// Outputs:
//           r - the number of singular values of the generators above tol; 0 without generators
//
// See also: is_full_dim, compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/rank.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

int64_t Zonotope::rank(Tol tol_arg) const {
    detail::InputChecks checks; // ---
    const double tol = resolve_tol(checks, tol_arg, G_.dtype(), "rank");
    CORA_CHECK(G_.ndim() == 2, Error::not_supported, [] {
        return std::string("rank: a rank per zonotope: it supports a single zonotope, not a batch");
    });
    // end of input checks ---

    return nr_generators() == 0 ? 0 : G_.matrix_rank(tol);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
