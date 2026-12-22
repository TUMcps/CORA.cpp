// combine_next - the formula with nested next operators merged
//
// next is pushed into the operands of a temporal & or |, and through ~; the next of a next is one
// next of the summed delays where both are non-negative and their sum is exact (Dekker's Fast2Sum
// test); else they stay nested. Other operators are left as they are.
//
// Syntax:
//           res = phi.combine_next();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           res - the formula with the next operators merged and moved inwards
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       24-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/combineNext.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include <algorithm>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// X[a] of the operand in, pushed through a temporal & | and through ~, merged with a next; the
/// formula self itself if nothing can be combined.
Stl aux_push_next(const Stl &self, const Stl &in, double a) {
    if ((in.kind() == StlKind::and_ || in.kind() == StlKind::or_) && in.temporal()) {
        const Stl l = in.lhs().next(a).combine_next(), r = in.rhs().next(a).combine_next();
        return in.kind() == StlKind::and_ ? l.and_(r) : l.or_(r);
    }
    if (in.kind() == StlKind::not_) {
        return in.lhs().next(a).combine_next().not_();
    }
    if (in.kind() != StlKind::next) {
        return self;
    }
    // the delays add where the sum is exact: less the larger delay it is the smaller one (Fast2Sum)
    const double b = in.from(), sum = a + b;
    if (a >= 0 && b >= 0 && sum - std::max(a, b) == std::min(a, b)) {
        return in.lhs().next(sum).combine_next();
    }
    return in.lhs().next(b).combine_next().next(a);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::combine_next() const {
    // check inputs
    InputChecks checks;

    // 1. the kind of the formula
    const StlKind k = kind();
    // 2. and: combine each operand
    if (k == StlKind::and_) {
        return lhs().combine_next().and_(rhs().combine_next());
    }
    // 3. or: combine each operand
    if (k == StlKind::or_) {
        return lhs().combine_next().or_(rhs().combine_next());
    }
    // 4. not: combine the operand
    if (k == StlKind::not_) {
        return lhs().combine_next().not_();
    }
    // 5. other than next: nothing to combine
    if (k != StlKind::next) {
        return *this;
    }
    // 6. next: push X[a] into its operand
    return aux_push_next(*this, lhs(), from());
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
