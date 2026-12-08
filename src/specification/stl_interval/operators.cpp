// operators - the stream operator of a time interval
//
// The operator << writes the text of to_string to a stream.
//
// Syntax:
//           os << I;
//
// Inputs:
//           os - an output stream
//           I - a time interval
//
// Outputs:
//           os - the stream, for chaining
//
// See also: to_string

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl_interval.h"

#include <cmath>
#include <ostream>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

/// Prints an interval.
std::ostream &operator<<(std::ostream &os, const StlInterval &I) { return os << I.to_string(); }

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
