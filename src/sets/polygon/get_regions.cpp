// get_regions - the connected regions of a polygon
//
// The pieces are grouped by the relation of meeting (a shared point counts, as for
// is_intersecting); each group is a polygon. A polygon without pieces has no region.
//
// Syntax:
//           std::vector<Polygon> regions = pgon.get_regions();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           regions - the polygons of the groups of pieces that meet, in order of the first piece
//
// Guarantee: exact
//
// See also: split_into_convex_sets, is_intersecting

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/getRegions.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Groups ------------------------------------------------------------------------------------------

/// The group (smallest index) of the piece i in the union-find parents.
std::size_t aux_find(std::vector<std::size_t> &parent, std::size_t i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

/// The group of every piece: two pieces that meet share a group.
std::vector<std::size_t> aux_groups(const std::vector<Polytope> &pieces) {
    std::vector<std::size_t> parent(pieces.size());
    std::iota(parent.begin(), parent.end(), std::size_t{0});
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        for (std::size_t j = i + 1; j < pieces.size(); ++j) {
            if (Polygon(std::vector<Polytope>{pieces[i]})
                    .is_intersecting(Polygon(std::vector<Polytope>{pieces[j]}))) {
                parent[aux_find(parent, j)] = aux_find(parent, i);
            }
        }
    }
    // the group of a piece is the smallest index in its component
    std::vector<std::size_t> first(pieces.size(), pieces.size()), group(pieces.size());
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        const std::size_t root = aux_find(parent, i);
        first[root] = std::min(first[root], i);
        group[i] = root;
    }
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        group[i] = first[group[i]];
    }
    return group;
}

/// The polygon of the pieces of group g (the pieces whose group is g).
Polygon aux_region(const std::vector<Polytope> &pieces, const std::vector<std::size_t> &group,
                   std::size_t g) {
    std::vector<Polytope> members;
    for (std::size_t i = g; i < group.size(); ++i) {
        if (group[i] == g) {
            members.push_back(pieces[i]);
        }
    }
    return Polygon(members);
}

/// The polygon of every group, in the order of the first piece of the group.
std::vector<Polygon> aux_regions(const std::vector<Polytope> &pieces,
                                 const std::vector<std::size_t> &group) {
    std::vector<Polygon> regions;
    for (std::size_t g = 0; g < group.size(); ++g) {
        if (group[g] == g) {
            regions.push_back(aux_region(pieces, group, g));
        }
    }
    return regions;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Polygon> Polygon::get_regions() const {
    // check inputs
    InputChecks checks;

    // 1. the group of every piece
    const std::vector<std::size_t> group = aux_groups(pieces_);
    // 2. the polygon of each group, in the order of the first piece
    return aux_regions(pieces_, group);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
