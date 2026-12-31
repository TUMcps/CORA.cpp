// zonotope_enclose_points - the methods of Zonotope::enclose_points by name
//
// A method is given the points (N, n) and returns a zonotope that holds them. Of an own one it is
// checked that its box holds them.
//
// Syntax:
//           table = methods::zonotope_enclose_points();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: cora/global/methods.h
//
// References: none (a table of names; the papers are with the methods it calls)

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "sets/cont_set/private/priv_check_set.h"
#include "sets/zonotope/private/priv.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Zonotope(const Tensor &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Zonotope &R, const Tensor &points) {
    priv_check_set(name, R, points.size(-1));
    priv_check_set_holds(name, R, Interval(points.min(-2), points.max(-2)));
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table(
        {typeid(Zonotope), "Zonotope", "enclose_points"},
        {"a zonotope around points",
         "  @cora.register(Zonotope.enclose_points, \"own\")\n"
         "  def own(points): return cora.sets.Interval(points.min(0), points.max(0)).zonotope()",
         "  cora::sets::methods::zonotope_enclose_points().add(\"name\", f);"},
        {{"maiga", "the compression of the cloud of least trace; tight",
          [](const Tensor &points) { return priv_enclose_points_by(points, false); }},
         {"stursberg", "the box in the frame of the principal axes; fast",
          [](const Tensor &points) { return priv_enclose_points_by(points, true); }}},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &zonotope_enclose_points() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
