// polytope2stl - the formula that a state lies in a polytope
//
// Each inequality row A(i,:) x <= b(i) of the polytope becomes the comparison sum_j A(i,j) x_j <=
// b(i) over the nonzero entries of the row (a coefficient 1 is left out), each equality row
// Ae(i,:) x = be(i) the two comparisons <= and >=, and the formula is their conjunction, in the
// order of the rows. A row without a nonzero entry is the constant 0 <= b(i), true or false. A
// polytope without rows is true. Raises Error::wrong_value if x does not have one expression per
// dimension of P.
//
// Syntax:
//           phi = Stl::polytope2stl(x, P);
//
// Inputs:
//           x - the state, one expression per dimension of P (StlExpr::variables)
//           P - a polytope
//
// Outputs:
//           phi - the formula that x lies in P
//
// See also: in, convert2set

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/polytope2stl.m
// CORALean: Specification/STL/Operations/TreePolytope2stl.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/stl.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The comparison of one row a x <= c (or >= c), over the nonzero entries of a.
Stl aux_row(const std::vector<StlExpr> &x, const double *a, double c, bool below) {
    std::optional<StlExpr> lhs;
    for (std::size_t j = 0; j < x.size(); ++j) {
        if (a[j] != 0) {
            const StlExpr term = a[j] == 1 ? x[j] : StlExpr(a[j]) * x[j];
            lhs = lhs ? *lhs + term : term;
        }
    }
    // a row without a nonzero entry is the constant 0 <= c
    if (!lhs) {
        return Stl(below ? 0 <= c : 0 >= c);
    }
    return below ? *lhs <= c : *lhs >= c;
}

/// The conjunction of the rows of (A, b), each as `below` says, added to phi.
void aux_rows(const std::vector<StlExpr> &x, const Tensor &A, const Tensor &b, bool below,
              std::optional<Stl> &phi) {
    if (!b.defined()) {
        return;
    }
    const std::vector<double> a = A.data(), c = b.data();
    for (std::size_t i = 0; i < c.size(); ++i) {
        const Stl row = aux_row(x, a.data() + i * x.size(), c[i], below);
        phi = phi ? *phi & row : row;
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if x has not one expression per dimension of P.
void aux_check_inputs(const std::vector<StlExpr> &x, const Polytope &P) {
    if (!(static_cast<int64_t>(x.size()) == P.dim())) {
        CORA_FAIL(Error::wrong_value, "the state has " + std::to_string(x.size()) +
                                          " expressions, the polytope " + std::to_string(P.dim()) +
                                          " dimensions");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::polytope2stl(const std::vector<StlExpr> &x, const Polytope &P) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, P);
    }

    // 1. the halfspace form
    const Polytope::Constraints H = P.constraints();
    // 2. the inequality rows, then each equality row as <= and >=
    std::optional<Stl> phi;
    aux_rows(x, H.A, H.b, true, phi);
    aux_rows(x, H.Ae, H.be, true, phi);
    // 3. the equality rows from below
    aux_rows(x, H.Ae, H.be, false, phi);
    // 4. their conjunction; true without rows
    return phi ? *phi : Stl(true);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
