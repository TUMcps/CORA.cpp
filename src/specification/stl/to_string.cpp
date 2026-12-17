// to_string - the text of a formula
//
// Comparisons as "x1 < 5", constants as true and false, temporal operators as "F[0, 2](phi)",
// "G[...](phi)", "X[a, a](phi)" and "(phi U[0, 2] psi)", "(phi R[0, 2] psi)", with the window as
// StlInterval::to_string writes it. ~, &, |, until and release bracket their operands unless those
// are temporal operators (until, finally, globally, next) or constants: "~(x1 < 5)", "((x1 < 5) &
// F[0, 2](x2 >= 0))", "((x1 < 5) U[1, 3] (x2 >= 0))" (MATLAB CORA leaves the operands of until and
// release bare).
//
// Syntax:
//           text = phi.to_string();
//           std::cout << phi;
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           text - the formula as text, e.g. "((x1 < 5) & F[0, 2](x2 >= 0))"
//
// See also: stl.h, stl_expr_to_string

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/disp.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the formula is written without brackets inside & | ~: temporal operators, constants.
bool aux_bare(const Stl &p) {
    const StlKind k = p.kind();
    return k == StlKind::until || k == StlKind::globally || k == StlKind::finally ||
           k == StlKind::next || k == StlKind::true_ || k == StlKind::false_;
}

/// A constant or a comparison, written plainly.
std::string aux_leaf(const Stl &phi) {
    if (phi.kind() == StlKind::true_) {
        return "true";
    }
    if (phi.kind() == StlKind::false_) {
        return "false";
    }
    if (phi.kind() == StlKind::proposition) {
        return phi.name();
    }
    const StlCmp op = phi.cmp();
    return phi.expr_lhs().to_string() +
           (op == StlCmp::lt   ? " < "
            : op == StlCmp::le ? " <= "
            : op == StlCmp::gt ? " > "
                               : " >= ") +
           phi.expr_rhs().to_string();
}

/// An operand of & | until release: bracketed unless it is a temporal operator or a constant.
std::string aux_side(const Stl &p) {
    return aux_bare(p) ? p.to_string() : "(" + p.to_string() + ")";
}

/// ~, & and |: ~ brackets its operand unless that is a temporal operator or a constant, and an
/// operand of & and | is bracketed unless it is one.
std::string aux_connective(const Stl &phi) {
    if (phi.kind() == StlKind::not_) {
        return (aux_bare(phi.lhs()) ? "~" : "~(") + phi.lhs().to_string() +
               (aux_bare(phi.lhs()) ? "" : ")");
    }
    return "(" + aux_side(phi.lhs()) + (phi.kind() == StlKind::and_ ? " & " : " | ") +
           aux_side(phi.rhs()) + ")";
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string Stl::to_string() const {
    // check inputs
    InputChecks checks;

    // 1. the window of a temporal operator
    const std::string w = kind() == StlKind::comparison || kind() == StlKind::proposition ||
                                  kind() == StlKind::true_ || kind() == StlKind::false_
                              ? ""
                              : interval().to_string();
    // 2. written by kind
    switch (kind()) {
    case StlKind::true_:
    case StlKind::false_:
    case StlKind::comparison:
    case StlKind::proposition:
        return aux_leaf(*this);
    // 3. the temporal operators with their windows, the connectives
    case StlKind::until:
        return "(" + aux_side(lhs()) + " U" + w + " " + aux_side(rhs()) + ")";
    case StlKind::release:
        return "(" + aux_side(lhs()) + " R" + w + " " + aux_side(rhs()) + ")";
    case StlKind::globally:
        return "G" + w + "(" + lhs().to_string() + ")";
    case StlKind::finally:
        return "F" + w + "(" + lhs().to_string() + ")";
    case StlKind::next:
        return "X" + w + "(" + lhs().to_string() + ")";
    case StlKind::not_:
    case StlKind::and_:
    case StlKind::or_:
        return aux_connective(*this);
    }
    // 4. no such kind
    CORA_FAIL(Error::report_to_dev, "unknown formula kind");
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
