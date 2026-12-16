// scalars - the wire form of doubles for the oracle ops that may send NaN and the infinities
//
// Syntax:
//           Json j = lean::wire_scalars({1.0, INFINITY});
//           std::vector<double> x = lean::read_scalars(reply.get<Json>("x"));
//
// Values:
//           a double is its exact text; null is NaN, "inf" and "-inf" the infinities
//
// See also: lean/request.h, lean/tensor.h

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"

#include <vector>

namespace cora::lean {

/// A double on the wire.
Json wire_scalar(double x);

/// A list of doubles on the wire.
Json wire_scalars(const std::vector<double> &values);

/// A list of lists of doubles (the rows of a matrix, the points of a cloud) on the wire.
Json wire_rows(const std::vector<std::vector<double>> &rows);

/// A double of the reply.
double read_scalar(const Json &j);

/// A list of doubles of the reply.
std::vector<double> read_scalars(const Json &list);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
