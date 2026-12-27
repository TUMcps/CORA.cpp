// facet_generators - the generators that span the facets of a zonotope
//
// A facet of a full-dimensional zonotope is spanned by n - 1 generators: its normal is their cross
// product. polytope() has a pair of halfspaces C x <= d and -C x <= d' for every choice of n - 1
// generators whose cross product is not zero, the rows of C first; entry i of the result is the
// choice of row i of C. Generators that are parallel give no facet, so no entry is without its
// rows.
//
// Syntax:
//           auto facets = Z.facet_generators();
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//
// Outputs:
//           facets - n - 1 indices of generators (0-based, ascending) per row of C, or none at all
//
// See also: polytope, is_full_dim
//
// References: none (the facets are those of private/priv_zonotope_facet_normals.cpp)

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: contSet/@zonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises for a batch.
void aux_check_inputs(const Zonotope &Z) {
    if (Z.center().ndim() != 1) {
        CORA_FAIL(Error::not_supported, "it supports a single zonotope, not a batch");
    }
}

/// The flat list cut into lists of k, the last one first.
std::vector<std::vector<int64_t>> aux_reversed(const std::vector<int64_t> &columns, int64_t k) {
    std::vector<std::vector<int64_t>> lists;
    for (auto end = columns.end(); end != columns.begin(); end -= k) {
        lists.emplace_back(end - k, end);
    }
    return lists;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<int64_t>> Zonotope::facet_generators() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the dimension
    const int64_t n = dim();
    // 2. a flat zonotope has the facets of its projection, a line has no generators to choose
    if (n == 1 || nr_generators() < n || G_.matrix_rank(numerics::kDegenerateZonotope) < n) {
        return {};
    }
    // 3. the choices, in the reverse of the order of the normals as the halfspaces
    return aux_reversed(priv_zonotope_facet_columns(*this), n - 1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
