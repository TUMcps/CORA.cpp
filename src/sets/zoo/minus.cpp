// minus - the difference of zoos and the negation
//
// The members of the methods that both zoos have are subtracted, each with its own arithmetic, so
// that x - x is 0 for a Taylor model; a method that only one of them has is dropped. A number or an
// interval is subtracted from every member. The negation negates every member.
//
// Syntax:
//           Z = A.minus(B);
//           Z = A.minus(s);
//           Z = A.minus(I);
//           Z = A.uminus();
//
// Inputs:
//           A - the first operand, a zoo
//           B - the second operand, a zoo over the same variables as A (Error::dimension_mismatch)
//           s - the operand as a number
//           I - the operand as a bounded interval of dimension 1 (Error::wrong_value)
//
// Outputs:
//           Z - the difference, with the methods that A and B have in common, or the negation of A
//
// Guarantee: outer
//
// See also: plus, interval

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/minus.m
// CORA: contSet/@zoo/uminus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zoo/zoo.h"
#include "sets/zoo/private/priv_members.h"
#include "sets/zoo/private/priv_operand.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zoo Zoo::minus(const Zoo &S) const {
    // check inputs
    InputChecks checks;

    // 1. the methods that both have, each with its own arithmetic
    return priv_common(*this, S, []<class T>(const T &a, const T &b) { return a.minus(b); });
}

Zoo Zoo::minus(double s) const {
    // check inputs
    InputChecks checks;

    // 1. the number is a zoo of one point
    return minus(constant_like(priv_point(*this, s)));
}

Zoo Zoo::minus(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_operand(I);
    }

    // 1. the interval is a zoo without dependency
    return minus(constant_like(I));
}

Zoo Zoo::uminus() const {
    // check inputs
    InputChecks checks;

    // 1. every member negated
    return priv_each(*this, [](const auto &a) { return a.uminus(); });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
