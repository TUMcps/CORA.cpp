// rauch_tung_striebel - the smoother "rauch_tung_striebel" of LinearSysDT::observe, points
//
// A Kalman filter over all measurements, then the backward pass of Rauch, Tung and Striebel. The
// covariances are G' G / 9 of the generators G of X0, W and V, whose centers must be 0. The
// result is one point per measurement, no set: it does not enclose the state. Choose it to
// compare a set-based observer with the classical estimate.
//
// Syntax:
//           ReachSet<Set> R = sys.observe(problem, alg::RauchTungStriebel{});
//
// Options:
//           none
//
// See also: linear_observe.h, linear_sys_dt.h

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_RauchTungStriebel.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"

#include <string>
#include <tuple>

namespace cora::dynamics::alg {
/// The smoother "rauch_tung_striebel": the classical estimates, points and no enclosure.
struct RauchTungStriebel {

    /// The name of the algorithm, "rauch_tung_striebel".
    static constexpr const char *name = "rauch_tung_striebel";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "RauchTungStriebel";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::RauchTungStriebel";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() { return std::make_tuple(); }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
