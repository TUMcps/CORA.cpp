// reduce_under_approx - a zonotope inside a zonotope with fewer generators
//
// "yang": the closest pair of generators becomes their sum or difference, whichever is longer in
// the coordinates of the others, until at most order * n are left. "raghuraman": each of the
// shortest generators is added with a sign to the big one it is most aligned with; a small
// generator orthogonal to all big ones is dropped. "kochdumper": the shortest generators with their
// signs aligned to the first coordinate become one generator. Z without its zero generators is the
// result if it has few enough.
//
// Syntax:
//           Zred = Z.reduce_under_approx(method, order);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           method - how generators are combined:
//             "yang"          the closest pair becomes its sum or difference
//             "raghuraman"    each short generator joins the big one it is most aligned with
//             "kochdumper"    the shortest generators become one; "sum" is its old name
//             "sadraddini"    Error::not_supported
//             "scale"         Error::not_supported
//             "boxLP"         Error::not_supported
//             "boxCone"       Error::not_supported
//             "boxWetzlinger" Error::not_supported
//             "nlp"           Error::not_supported
//             "cluster"       Error::not_supported
//             "linProg"       Error::not_supported
//             "wetzlinger"    Error::not_supported
//           order - generators per dimension, at least 1 / n
//
// Outputs:
//           Zred - the zonotope with the same center and at most order * n generators, contained in
//             Z
//
// See also: reduce, compact
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [3] F. Alizadeh, D. Goldfarb. "Second-order cone programming", Mathematical Programming
//        95(1), 2003, pp. 3-51.
//    [4] L. Yang, N. Ozay. "Scalable zonotopic under-approximation of backward reachable sets for
//        uncertain linear systems", IEEE Control Systems Letters 6, 2022.
//    [5] V. Raghuraman, J. P. Koeln. "Set operations and order reductions for constrained
//        zonotopes", Automatica 139, 2022, 110204.
//    [6] N. Kochdumper, S. Bak. "Conformant synthesis for Koopman operator linearized control
//        systems", CDC 2022, pp. 7327-7332.
//    [7] L. Luetzow, N. Kochdumper, M. Althoff. "Underapproximative methods for the order
//        reduction of zonotopes", IEEE Control Systems Letters 9, 2025.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/reduceUnderApprox.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The methods -------------------------------------------------------------------------------------

/// The names of the methods that are not supported.
bool aux_unsupported(const std::string &method) {
    for (const char *name : {"sadraddini", "scale", "boxLP", "boxCone", "boxWetzlinger", "nlp",
                             "cluster", "linProg", "wetzlinger"}) {
        if (method == name) {
            return true;
        }
    }
    return false;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the method is unknown or unsupported, the order is not positive, or the set is a
/// batch.
void aux_check_inputs(const std::string &method, double order, const Tensor &c) {
    // a method of CORA, then one this port has; an order; a single zonotope
    if (aux_unsupported(method)) {
        CORA_FAIL(Error::not_supported, "the method '" + method + "' is not supported");
    }
    methods::zonotope_reduce_under_approx().require(method);
    if (!(!std::isnan(order) && order > 0)) {
        CORA_FAIL(Error::wrong_value, "the order must be positive, got " + format_number(order));
    }
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single zonotope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_under_approx(const std::string &method, double order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, order, c_);
    }

    // 1. only reduce when order * n generators would be fewer than there are
    const Zonotope Z = compact("zeros", machine_eps(c_.dtype()));
    // 2. few generators: nothing to reduce
    if (!(double(Z.dim()) * order < double(Z.nr_generators()))) {
        return Z;
    }
    // 3. the method of that name, of the library or an own one
    return priv_require_ids(methods::zonotope_reduce_under_approx().call(method, Z, order), Z);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
