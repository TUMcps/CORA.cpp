// eliminate_true_false - the formula without true and false below the operators
//
// The constants are propagated upwards: false & psi is false, true & psi is psi, true | psi is
// true, false | psi is psi, ~true is false, and next, finally and globally of a constant is that
// constant. true U psi is F psi, phi U false is false, and phi U true stays as it is
// (docs/cora-differences.md). false R psi is G psi, and a release with a true operand is true. A
// sub-formula carrying an identifier is kept as it is.
//
// Syntax:
//           res = phi.eliminate_true_false();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           res - the formula; true and false remain only as the whole formula
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/eliminateTrueFalse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The rules ---------------------------------------------------------------------------------------

/// Whether the formula is the constant of the kind.
bool aux_is(const Stl &p, StlKind k) { return p.kind() == k; }

/// phi and psi: false if either is false, the other if one is true.
Stl aux_and(const Stl &f) {
    const Stl l = f.lhs().eliminate_true_false(), r = f.rhs().eliminate_true_false();
    if (aux_is(l, StlKind::false_) || aux_is(r, StlKind::false_)) {
        return Stl(false);
    }
    if (aux_is(l, StlKind::true_)) {
        return r;
    }
    return aux_is(r, StlKind::true_) ? l : l.and_(r);
}

/// phi or psi: true if either is true, the other if one is false.
Stl aux_or(const Stl &f) {
    const Stl l = f.lhs().eliminate_true_false(), r = f.rhs().eliminate_true_false();
    if (aux_is(l, StlKind::true_) || aux_is(r, StlKind::true_)) {
        return Stl(true);
    }
    if (aux_is(l, StlKind::false_)) {
        return r;
    }
    return aux_is(r, StlKind::false_) ? l : l.or_(r);
}

/// not phi: the negated constant for a constant.
Stl aux_not(const Stl &f) {
    const Stl in = f.lhs().eliminate_true_false();
    if (aux_is(in, StlKind::false_) || aux_is(in, StlKind::true_)) {
        return Stl(aux_is(in, StlKind::false_));
    }
    return in.not_();
}

/// next, finally and globally: a constant operand decides.
Stl aux_temporal(const Stl &f) {
    const Stl in = f.lhs().eliminate_true_false();
    if (aux_is(in, StlKind::false_) || aux_is(in, StlKind::true_)) {
        return in;
    }
    if (f.kind() == StlKind::next) {
        return in.next(f.from());
    }
    return f.kind() == StlKind::finally ? in.finally(f.interval()) : in.globally(f.interval());
}

/// phi until psi.
Stl aux_until(const Stl &f) {
    const Stl l = f.lhs().eliminate_true_false(), r = f.rhs().eliminate_true_false();
    if (aux_is(l, StlKind::true_)) {
        return r.finally(f.interval());
    }
    // CORA rewrites phi U true to true; CORALean keeps the node (see docs/cora-differences.md)
    if (aux_is(r, StlKind::true_)) {
        return l.until(r, f.interval());
    }
    return aux_is(r, StlKind::false_) ? Stl(false) : l.until(r, f.interval());
}

/// phi release psi.
Stl aux_release(const Stl &f) {
    const Stl l = f.lhs().eliminate_true_false(), r = f.rhs().eliminate_true_false();
    if (aux_is(l, StlKind::false_)) {
        return r.globally(f.interval());
    }
    // true R[a, b] psi stays: it says psi now for a = 0 and true for a > 0
    if (aux_is(r, StlKind::true_)) {
        return Stl(true);
    }
    return l.release(r, f.interval());
}

/// The rule of the formula's operator; a constant or a comparison stays.
Stl aux_eliminate(const Stl &f) {
    // the operator decides which rule applies
    switch (f.kind()) {
    case StlKind::and_:
        return aux_and(f);
    case StlKind::or_:
        return aux_or(f);
    case StlKind::not_:
        return aux_not(f);
    // the temporal operators of one operand
    case StlKind::next:
    case StlKind::finally:
    case StlKind::globally:
        return aux_temporal(f);
    case StlKind::until:
        return aux_until(f);
    case StlKind::release:
        return aux_release(f);
    case StlKind::true_:
    case StlKind::false_:
    case StlKind::comparison:
    case StlKind::proposition:
        return f;
    }
    CORA_FAIL(Error::report_to_dev, "unknown formula kind");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::eliminate_true_false() const {
    // check inputs
    InputChecks checks;

    // 1. an identified sub-formula stays as it is
    if (id() != 0) {
        return *this;
    }

    // 2. the rule of the operator: a constant operand decides
    return aux_eliminate(*this);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
