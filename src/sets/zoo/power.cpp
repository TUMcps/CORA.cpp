// power - an integer power of a zoo
//
// The power of every member by its own arithmetic: the exact image of an interval, repeated
// products of a Taylor model. A negative power is the quotient of 1 and the positive one.
//
// Syntax:
//           Z = A.power(n);
//
// Inputs:
//           A - the base, a zoo
//           n - the exponent, an integer; a negative one needs ranges without 0
//
// Outputs:
//           Z - the power, with the methods of A
//
// Guarantee: outer
//
// See also: apply, times, rdivide

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/zoo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/zoo/zoo.h"
#include "sets/zoo/private/priv_members.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zoo Zoo::power(int n) const {
    // check inputs
    InputChecks checks;

    // 1. a negative power divides 1
    if (n < 0) {
        return rdivide(1.0, power(-n));
    }
    // 2. the power of every member
    return priv_each(*this, [n](const auto &a) { return a.power(n); });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
