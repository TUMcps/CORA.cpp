// exact_intersecting_cells - the share of the volume of a set in every cell of a partition
//
// For a set of positive finite volume, vol(P intersect cell) / vol(P) of every cell that
// intersecting_cells returns, and the rest as the share outside; P is the polytope of the set. A
// set without volume, or with an infinite one, counts as outside. The shares are computed in
// floating point.
//
// Syntax:
//           R = C.exact_intersecting_cells(S);
//
// Inputs:
//           C - a partition of dimension n
//           S - a set of dimension n: a polytope, or a set that Polytope converts
//             (Interval, Zonotope, ConZonotope, ZonoBundle, Capsule, PolyZonotope); not a batch
//
// Outputs:
//           R - R.cells -1 and the cells with a part of S of positive volume, R.shares the share
//             outside, then that of every cell
//
// See also: Partition::intersecting_cells

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/exactIntersectingCells.m
// CORALean: DiscrDynamics/GridPartition/Operations/ExactIntersectingCells.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set as a polytope.
Polytope aux_polytope(const ContSet &S) {
    if (const auto *P = dynamic_cast<const Polytope *>(&S)) {
        return *P;
    }
    if (const auto *I = dynamic_cast<const Interval *>(&S)) {
        return Polytope(*I);
    }
    if (const auto *Z = dynamic_cast<const Zonotope *>(&S)) {
        return Polytope(*Z);
    }
    if (const auto *constrained = dynamic_cast<const ConZonotope *>(&S)) {
        return Polytope(*constrained);
    }
    if (const auto *bundle = dynamic_cast<const ZonoBundle *>(&S)) {
        return Polytope(*bundle);
    }
    if (const auto *C = dynamic_cast<const Capsule *>(&S)) {
        return Polytope(*C);
    }
    if (const auto *polynomial = dynamic_cast<const PolyZonotope *>(&S)) {
        return Polytope(*polynomial);
    }
    CORA_FAIL(Error::not_supported, std::string("no polytope of this class of set"));
}

/// The cells that P may meet; none if it has no finite positive volume.
std::vector<int64_t> aux_candidates(const Partition &C, const Polytope &P, double total) {
    std::vector<int64_t> cells;
    if (total > 0.0 && std::isfinite(total)) {
        cells = C.intersecting_cells(P).cells;
    }
    std::erase(cells, int64_t{-1});
    return cells;
}

/// The share of P in each of the cells, of the volume total; a set without a volume is outside.
CellShares aux_shares(const Polytope &P, double total, const std::vector<int64_t> &cells,
                      const std::vector<Polytope> &boxes, int64_t count) {
    CellShares result{{-1}, std::vector<double>(std::size_t(count) + 1, 0.0)};
    double inside = 0.0;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const double part = P.intersect(boxes[i]).volume();
        if (part > 0.0) {
            result.cells.push_back(cells[i]);
            result.shares[std::size_t(cells[i]) + 1] = part / total;
            inside += part / total;
        }
    }
    result.shares[0] = 1.0 - inside;
    return result;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the dimensions differ.
void aux_check_inputs(const ContSet &S, int64_t dim) {
    if (!(S.dim() == dim)) {
        CORA_FAIL(Error::dimension_mismatch, "the set has dimension " + std::to_string(S.dim()) +
                                                 ", the partition " + std::to_string(dim));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CellShares Partition::exact_intersecting_cells(const ContSet &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S, dim());
    }

    // 1. the set as a polytope, and its volume
    const Polytope P = aux_polytope(S);
    const double total = P.volume();
    // 2. the cells that the set may meet
    const std::vector<int64_t> cells = aux_candidates(*this, P, total);
    // 3. the share in each, the rest is outside
    return aux_shares(P, total, cells, cell_polytopes(cells), nr_of_cells());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
