// lift - a constrained polynomial zonotope with its coordinates permuted or selected
//
// lift puts coordinate i at position dims[i]: dims is a permutation of the n coordinates and N = n,
// since new dimensions would be unbounded. project keeps the coordinates dims, in this order. The
// factors and the constraint stay.
//
// Syntax:
//           S = cPZ.lift(N, dims);
//           S = cPZ.project(dims);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           N - the dimension of the new space, equal to n (Error::not_supported otherwise)
//           dims - for lift the new position of each coordinate, a permutation of 0..n-1 (0-based);
//             for project the coordinates to keep, 0-based
//
// Outputs:
//           S - the set in the new coordinates
//
// See also: linear_map

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/lift_.m
// CORA: contSet/@conPolyZono/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set of the coordinates idx of every column (c, G, GI).
ConPolyZono aux_take(const ConPolyZono &S, const std::vector<int64_t> &idx) {
    return {PolyZonotope(S.c().take(idx, 0), S.generators().take(idx, 1),
                         S.independent_generators().take(idx, 1), S.exponents(), S.ids(),
                         detail::Verbatim{}),
            S.constraints()};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConPolyZono::lift are wrong.
void aux_check_inputs(const ConPolyZono &self, int64_t N, const std::vector<int64_t> &dims) {
    std::vector<int64_t> sorted = dims;
    std::sort(sorted.begin(), sorted.end());
    bool perm = N == self.dim() && int64_t(dims.size()) == N;
    for (int64_t i = 0; perm && i < N; ++i) {
        perm = sorted[std::size_t(i)] == i;
    }
    if (!(perm)) {
        CORA_FAIL(Error::not_supported,
                  std::string("lift: only a permutation of the coordinates (N = n), as CORALean's "
                              "reindex"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::lift(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N, dims);
    }

    // 1. the inverse permutation: position dims[i] reads state i
    std::vector<int64_t> inv(dims.size());
    // 2. each position reads its state
    for (std::size_t i = 0; i < dims.size(); ++i) {
        inv[std::size_t(dims[i])] = int64_t(i);
    }
    // 3. the permuted set
    return aux_take(*this, inv);
}

Set ConPolyZono::lift_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. the lift by its permutation
    return lift(N, proj);
}

Set ConPolyZono::project_impl(const std::vector<int64_t> &dims) const {
    // 1. the chosen coordinates
    return aux_take(*this, dims);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
