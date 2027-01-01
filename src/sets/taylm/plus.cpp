// plus - the sum, the difference and the negation of Taylor models
//
// The polynomial parts and the remainders add; a number joins the constant term. The models must
// range over the same variables (Error::dimension_mismatch). The difference is the sum with the
// negation. The negation changes the sign of every coefficient and swaps the ends of the remainder.
//
// Syntax:
//           T = A.plus(B);
//           T = A.plus(s);
//           T = A.minus(B);
//           T = A.minus(s);
//           T = A.uminus();
//
// Inputs:
//           A - a Taylor model
//           B - a Taylor model over the same variables as A
//           s - the number that is added or subtracted
//
// Outputs:
//           T - the sum, the difference or the negation, a model over the variables of A
//
// See also: times, interval
//
// References:
//    [1] K. Makino, M. Berz. "Taylor models and other validated functional inclusion methods",
//        International Journal of Pure and Applied Mathematics, 2003.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/plus.m
// CORA: contSet/@taylm/minus.m
// CORA: contSet/@taylm/uminus.m
// CORA: contSet/@taylm/uplus.m
// CORA: contSet/@taylm/private/priv_compress.m
// CORA: contSet/@taylm/private/priv_mergeProperties.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"

#include <algorithm>
#include <cstddef>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of aux_same_vars are wrong.
void aux_check_inputs(const Taylm &a, const Taylm &b) {
    if (!(a.num_vars() == b.num_vars())) {
        CORA_FAIL(Error::dimension_mismatch, std::string("the models have ") +
                                                 std::to_string(a.num_vars()) + " and " +
                                                 std::to_string(b.num_vars()) + " variables");
    }
}

/// Both models range over the same variables, else their sum has no meaning.
void aux_same_vars(const Taylm &a, const Taylm &b) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(a, b);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm Taylm::plus(const Taylm &S) const {
    // check inputs
    InputChecks checks;

    // 1. both models range over the same variables
    aux_same_vars(*this, S);
    // 2. the sum starts as this model, of the larger order of the two
    Taylm out = *this;
    out.max_order_ = std::max(max_order_, S.max_order_);
    // 3. the coefficients add monomial by monomial, the remainders as intervals
    for (const auto &[m, c] : S.terms_) {
        out.terms_[m] += c;
    }
    // 4. the lower end of the remainder
    out.rem_lo_ += S.rem_lo_;
    // 5. the upper end
    out.rem_hi_ += S.rem_hi_;
    // 6. the sum
    return out;
}


// A number joins the constant term ---------------------------------------------------------------

Taylm Taylm::plus(double s) const {
    // check inputs
    InputChecks checks;

    // 1. the sum starts as this model
    Taylm out = *this;
    // 2. a number joins the constant term
    out.terms_[Monomial(std::size_t(vars_), 0)] += s;
    // 3. the sum
    return out;
}

Taylm Taylm::minus(const Taylm &S) const {
    // check inputs
    InputChecks checks;

    // 1. both models range over the same variables
    aux_same_vars(*this, S);
    // 2. the difference is the sum with the negation
    return plus(S.uminus());
}

Taylm Taylm::minus(double s) const {
    // check inputs
    InputChecks checks;

    // 1. a number joins as its negative
    return plus(-s);
}

Taylm Taylm::uminus() const {
    // check inputs
    InputChecks checks;

    // 1. the negation starts as this model
    Taylm out = *this;
    // 2. every coefficient changes sign
    for (auto &term : out.terms_) {
        term.second = -term.second;
    }
    // 3. the remainder swaps its ends and changes sign
    out.rem_lo_ = -rem_hi_;
    // 4. the upper end
    out.rem_hi_ = -rem_lo_;
    // 5. the negation
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
