// priv_meet_held - ellipsoids and boxes that are proved to hold ellipsoids or their common points
//
// See also: priv_meet_held.cpp

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/zonotope/zonotope.h"

#include <vector>

namespace cora::sets {

/// The halfspace a'x <= hi, and a value lo that a'x is not below in the ellipsoid it cuts.
struct MeetCut {
    std::vector<double> a;
    double lo, hi;
};

/// The halfspace a'x <= beta that cuts E.
MeetCut priv_meet_cut(const Ellipsoid &E, const std::vector<double> &a, double beta);

/// The weights of the ellipsoids, then of the cuts, whose sum of forms is nearest to that of R.
std::vector<double> priv_meet_weights(const Ellipsoid &R, const std::vector<Ellipsoid> &Es,
                                      const std::vector<MeetCut> &cuts);

/// Whether the weights prove, in exact arithmetic, that R holds the common points of the
/// ellipsoids and the cuts, which lie as stated in the first ellipsoid.
bool priv_meet_proved(const Ellipsoid &R, const std::vector<Ellipsoid> &Es,
                      const std::vector<MeetCut> &cuts, const std::vector<double> &weights);

/// While the programs are checked (linprog_checked), an R with an interior grown until it is proved
/// to hold the common points; Error::solver_issue if that fails. Else R itself.
Ellipsoid priv_proved_meet(const Ellipsoid &R, const std::vector<Ellipsoid> &Es,
                           const std::vector<MeetCut> &cuts);

/// Whether a zonotope of n generators is proved, in exact arithmetic, to hold the ellipsoid E of
/// the same center.
bool priv_box_proved(const Zonotope &Z, const Ellipsoid &E);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
