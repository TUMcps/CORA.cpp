// enclose - how a guard intersection is enclosed: box, pca or flow
//
// The basis of the enclosure of a guard intersection: the axes (box), the principal axes of the
// generators (pca), or orthogonal to the flow (flow). Several give a zonotope bundle, the
// intersection of the enclosures.
//
// See also: zono_girard.h
//
// References: none (an option of the algorithms, not a method)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the choices of the options of reach, as CORA's strings

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora::dynamics::alg {
/// How a guard intersection is enclosed: in the axes ("box"), in the
/// principal axes of the generators ("pca"), or orthogonal to the flow ("flow"). Several give a
/// zonotope bundle, the intersection of the enclosures.
enum class Enclose {
    /// Enclose the set by a box.
    box,
    /// Enclose the set by the box of its principal axes.
    pca,
    /// Enclose the set by a box along the flow.
    flow,
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
