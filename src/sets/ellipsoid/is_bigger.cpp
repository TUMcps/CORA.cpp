// is_bigger - whether one centered ellipsoid contains another
//
// Where the answers are checked (on the lean backend, or LinProgCheckScope("on")) true is
// CORALean's proof, bit for bit as Ellipsoid.isBigger: both shape matrices are exactly symmetric
// and a Cholesky check shows Q1 - Q2 positive semidefinite; false refutes nothing. Elsewhere the
// largest generalized eigenvalue of Q2 against Q1 is at most 1 up to the tolerance.
//
// Syntax:
//           res = E1.is_bigger(E2);
//
// Inputs:
//           E1 - ellipsoid of dimension n, single and not empty
//           E2 - ellipsoid of dimension n, single and not empty
//
// Outputs:
//           res - true if E2 - q2 lies in E1 - q1
//
// See also: is_bad_dir, ellipsoid_norm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/isBigger.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/cont_set/private/priv_certificates.h"
#include "sets/ellipsoid/private/priv.h"

namespace cora::sets {

// ===========================================  MAIN  =========================================== //

bool Ellipsoid::is_bigger(const Ellipsoid &E2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_pair(*this, E2);
    }

    // 1. checked: true only by CORALean's Cholesky check of Q1 - Q2
    if (linprog_checked()) {
        return priv_ellipsoid_bigger_certificate(Q_, E2.Q());
    }
    // 2. else the generalized eigenvalues up to the tolerance
    return priv_is_bigger_tolerance(*this, E2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
