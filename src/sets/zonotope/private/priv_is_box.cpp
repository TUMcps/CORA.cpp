// priv_is_box - whether a zonotope is a box
//
// Of a batch, true if it holds for every member.
//
// Syntax:
//           bool box = priv_is_box(Z, tol);
//
// Inputs:
//           Z - zonotope
//           tol - generator entries up to tol count as zero (as within_tol)
//
// Outputs:
//           box - true if every generator has at most one entry beyond tol, or Z is one-dimensional
//
// See also: Zonotope::intersect, Zonotope::contains

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/representsa_.m
// CORALean: ContSet/Zonotope/Float/Operations/RepresentsaInterval

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool priv_is_box(const Zonotope &Z, double tol) {
    // 1. a one-dimensional zonotope is a box
    if (Z.dim() == 1) {
        return true;
    }
    // 2. the generators, one per row
    const Tensor G = Z.generators().detach();
    // 3. which entries are beyond tol (not zero up to tol)
    const Tensor beyond = within_tol(G, G.zeros_like(), tol).negative() + 1.0;
    // 4. the number of such entries per generator
    const Tensor per_generator = beyond.sum(-1);
    // 5. at most one per generator
    return per_generator.numel() == 0 || per_generator.max().item() <= 1;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
