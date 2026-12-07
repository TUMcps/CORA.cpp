// combine_next - the formula with nested next operators merged
//
// Syntax:
//           res = phi.combine_next();
//
// Inputs:
//           none
//
// Outputs:
//           res - next applied to temporal & and | pushed inside, next of next summed (where the
//             sum is exact)
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/combineNext.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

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
    // keep the sum where exact: CORALean's addUp <= addDown (at nearest, fails for NaN only)
    const double b = in.from(), sum = a + b;
    if (a >= 0 && b >= 0 && sum <= sum) {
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
