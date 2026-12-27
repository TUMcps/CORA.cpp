// rdivide - the quotient of zoos
//
// The members of the methods that both zoos have are divided, each with its own arithmetic; a
// method that only one of them has is dropped. A zoo is a scalar, so the matrix quotient is the
// same quotient. The range of every member of the divisor must exclude 0, also where the range of
// the zoo does.
//
// Syntax:
//           Z = A.rdivide(B);
//           Z = A.rdivide(s);
//           Z = A.rdivide(I);
//           Z = Zoo::rdivide(s, B);
//
// Inputs:
//           A - the first operand, a zoo
//           B - the second operand, a zoo over the same variables as A (Error::dimension_mismatch)
//           s - the operand as a number, nonzero as a divisor (Error::out_of_domain)
//           I - the operand as a bounded interval of dimension 1 (Error::wrong_value)
//
// Outputs:
//           Z - the quotient, with the methods that both operands have
//
// Guarantee: outer
//
// See also: times, power

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/rdivide.m
// CORA: contSet/@zoo/mrdivide.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zoo/zoo.h"
#include "sets/zoo/private/priv_members.h"
#include "sets/zoo/private/priv_operand.h"

#include <string>
#include <variant>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the interval holds 0 or is no operand.
void aux_check_divisor(const Interval &I) {
    priv_check_operand(I);
    if (!(I.inf().data()[0] > 0.0 || I.sup().data()[0] < 0.0)) {
        CORA_FAIL(Error::out_of_domain, std::string("the divisor holds 0"));
    }
}

/// Raises if the interval member of the divisor holds 0; a model checks its own expansion.
void aux_check_divisor(const Zoo &S) {
    for (const Zoo::Member &m : S.members()) {
        if (const auto *I = std::get_if<Interval>(&m.object)) {
            aux_check_divisor(*I);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zoo Zoo::rdivide(const Zoo &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_divisor(S);
    }

    // 1. the methods that both have, each with its own arithmetic
    return priv_common(*this, S, []<class T>(const T &a, const T &b) { return a.rdivide(b); });
}

Zoo Zoo::rdivide(double s) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_divisor(priv_point(*this, s));
    }

    // 1. the number is a zoo of one point
    return rdivide(constant_like(priv_point(*this, s)));
}

Zoo Zoo::rdivide(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_divisor(I);
    }

    // 1. the interval is a zoo without dependency
    return rdivide(constant_like(I));
}

Zoo Zoo::rdivide(double s, const Zoo &S) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_divisor(S);
    }

    // 1. the number is a zoo of one point with the methods of the divisor
    return S.constant_like(priv_point(S, s)).rdivide(S);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
