// times - the product of zoos
//
// The members of the methods that both zoos have are multiplied, each with its own arithmetic; a
// method that only one of them has is dropped. A zoo is a scalar, so the matrix product is the same
// product. A number or an interval multiplies every member.
//
// Syntax:
//           Z = A.times(B);
//           Z = A.times(s);
//           Z = A.times(I);
//
// Inputs:
//           A - the first operand, a zoo
//           B - the second operand, a zoo over the same variables as A (Error::dimension_mismatch)
//           s - the operand as a number
//           I - the operand as a bounded interval of dimension 1 (Error::wrong_value)
//
// Outputs:
//           Z - the product, with the methods that both operands have
//
// Guarantee: outer
//
// See also: plus, rdivide, power

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/times.m
// CORA: contSet/@zoo/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zoo/zoo.h"
#include "sets/zoo/private/priv_members.h"
#include "sets/zoo/private/priv_operand.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zoo Zoo::times(const Zoo &S) const {
    // check inputs
    InputChecks checks;

    // 1. the methods that both have, each with its own arithmetic
    return priv_common(*this, S, []<class T>(const T &a, const T &b) { return a.times(b); });
}

Zoo Zoo::times(double s) const {
    // check inputs
    InputChecks checks;

    // 1. the number is a zoo of one point
    return times(constant_like(priv_point(*this, s)));
}

Zoo Zoo::times(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_operand(I);
    }

    // 1. the interval is a zoo without dependency
    return times(constant_like(I));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
