// ellipsoid_enclose_points - the methods of Ellipsoid::enclose_points by name
//
// A method is given the points (N, n). That an own ellipsoid holds them is not checked.
//
// Syntax:
//           table = methods::ellipsoid_enclose_points();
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

// CORA authors: Niklas Kochdumper, Victor Gassmann
// CORA: contSet/@ellipsoid/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/cont_set/private/priv_check_set.h"
#include "sets/ellipsoid/private/priv.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Ellipsoid(const Tensor &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Ellipsoid &R, const Tensor &points) {
    priv_check_set(name, R, points.size(-1));
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table(
        {typeid(Ellipsoid), "Ellipsoid", "enclose_points"},
        {"an ellipsoid around points",
         "  @cora.register(Ellipsoid.enclose_points, \"own\")\n"
         "  def own(points): return cora.sets.Ellipsoid.enclose_points(points)",
         "  cora::sets::methods::ellipsoid_enclose_points().add(\"name\", f);"},
        {{"cov", "from the covariance of the points; fast",
          [](const Tensor &points) { return priv_enclose_points_by(points, "cov"); }},
         {"min-vol", "of least volume, by a semidefinite program; tight and slower",
          [](const Tensor &points) { return priv_enclose_points_by(points, "min-vol"); }}},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &ellipsoid_enclose_points() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
