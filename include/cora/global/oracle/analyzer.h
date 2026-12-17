// analyzer - the wire form of the oracle's rtl and analyzer ops (CORALean)
//
// Syntax:
//           Json f = lean::rtl_json(psi);
//           Json a = lean::aps_json(aps);
//           Json s = lean::signals_json(sigs);
//           Json R = lean::reach_json(branches);
//           Json f = lean::online_json(phi.desugar());
//
// Meaning:
//           the RTL formulas, atomic propositions, finite signals and reachable sets of the
//           rtl, trajectoryAnalyzer, reachSetAnalyzer and onlineReachSetAnalyzer ops, as
//           CORALean's RtlOps, AnalyzerOps and OnlineAnalyzerOps read and write them, the members
//           in the oracle's (alphabetical) order: a reply and the json of CORA.cpp's result have
//           the same dump when they are the same; every set is a box (Interval), and a location, a
//           parent and the locations of a proposition are CORA's numbers, from 1
//
// See also: lean/stl.h, cora/specification/rtl.h, cora/specification/reach_set_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/json.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"

#include <map>
#include <string>
#include <vector>

namespace cora::lean {

/// The wire form of an RTL formula, its leaves STL formulas.
Json rtl_json(const specification::Rtl &psi);

/// The wire form of a desugared formula over atomic propositions, for the online analyzer: each
/// proposition by its name; Error::not_supported for a comparison or a temporal operator but until.
Json online_json(const specification::Stl &phi);

/// The wire form of named atomic propositions, each over a box.
Json aps_json(const std::map<std::string, specification::AtomicProposition> &aps);

/// The wire form of a Boolean finite signal.
Json finite_json(const specification::FiniteSignal<bool> &s);

/// The wire form of a Kleene finite signal.
Json finite_json(const specification::FiniteSignal<specification::Kleene> &s);

/// The wire form of Boolean signals by name.
Json signals_json(const std::map<std::string, specification::FiniteSignal<bool>> &sigs);

/// The wire form of Kleene signals by name.
Json signals_json(
    const std::map<std::string, specification::FiniteSignal<specification::Kleene>> &sigs);

/// The wire form of one branch of a reachable set of boxes.
Json branch_json(const dynamics::ReachSet<sets::Set> &R);

/// The wire form of the branches of a reachable set of boxes.
Json reach_json(const std::vector<dynamics::ReachSet<sets::Set>> &R);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
