// to_string - the text of a formula of reachset temporal logic
//
// A(phi) for all, X[a](psi) for next, (psi & chi) and (psi | chi) for the connectives; phi is
// written by Stl::to_string.
//
// Syntax:
//           str = psi.to_string();
//
// Inputs:
//           psi - a formula
//
// Outputs:
//           str - the text of the formula
//
// See also: rtl.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@rtl/disp.m
// CORALean: Specification/Rtl/Rtl.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"

#include <iomanip>
#include <ios>
#include <sstream>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The shift as MATLAB's num2str prints it: up to four decimals, no trailing zeros.
std::string aux_number(double a) {
    std::ostringstream out;
    out << std::setprecision(4) << std::noshowpoint << a;
    return out.str();
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string Rtl::to_string() const {
    // check inputs
    InputChecks checks;

    // 1. written by kind
    switch (kind()) {
    case RtlKind::all:
        return "A(" + formula().to_string() + ")";
    case RtlKind::next:
        return "X[" + aux_number(time()) + "](" + lhs().to_string() + ")";
    case RtlKind::and_:
        return "(" + lhs().to_string() + " & " + rhs().to_string() + ")";
    case RtlKind::or_:
        return "(" + lhs().to_string() + " | " + rhs().to_string() + ")";
    }
    // 2. no such kind
    CORA_FAIL(Error::report_to_dev, "unknown formula kind");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
