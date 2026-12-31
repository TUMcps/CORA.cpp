// reduce - fewer generators for a constrained zonotope
//
// The result is the set without zero rows and generators. If it has more than order n + p
// generators (n the dimension, p the number of constraints), Girard's rule is applied to the
// zonotope [G; A] that the constraints lift it to: (order - 1) n generators stay and the others
// become one box generator per row of [G; A], so the constraint rows get new free factors. A batch
// reduces member by member. Any other method of Zonotope::reduce reduces the lifted zonotope
// [c; -b], [G; A] to the order (order n + p) / (n + p), rounded down: the points of the reduced one
// that are 0 in the lifted coordinates contain the set.
//
// Syntax:
//           cZred = cz.reduce();
//           cZred = cz.reduce(order);
//           cZred = cz.reduce(order, method);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           order - the generator budget per dimension, at least 1; optional, default 1; for the
//             method "adaptive" the share of the norm of the box of the lifted zonotope that the
//             distance may reach
//           method - how generators are reduced (optional), not a batch but with "girard":
//             "girard" (default)   Girard's rule on the lifted zonotope
//             "adaptive"           as many generators boxed as the share allows
//             any other method of Zonotope::reduce
//
// Outputs:
//           cZred - a constrained zonotope that contains cz
//
// Guarantee: outer
//
// See also: compact, Zonotope::reduce
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@conZonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::reduce are wrong.
void aux_check_inputs(double order, const std::string &method, const Tensor &c) {
    if (method != "adaptive" && !(order >= 1)) {
        CORA_FAIL(Error::wrong_value, "the order must be at least 1, got " + std::to_string(order));
    }
    if (method == "girard" && order != std::floor(order)) {
        CORA_FAIL(Error::wrong_value,
                  "the order must be a whole number, got " + std::to_string(order));
    }
    if (method != "girard" && c.ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  "the method '" + method + "' reduces a single set, not a batch; use 'girard'");
    }
}


// Methods -----------------------------------------------------------------------------------------

/// The set by the method on the lifted zonotope [c; -b], [G; A], its rows read back.
ConZonotope aux_reduced_by_name(const ConZonotope &cz, double order, const std::string &method) {
    const int64_t n = cz.dim(), p = cz.A().shape()[0];
    const Zonotope lifted(Tensor::concat({cz.c(), -cz.b()}, 0),
                          Tensor::concat({cz.generators(), cz.A().matrix_transpose()}, -1));
    // the budget of the lifted zonotope per dimension, a whole number
    const double budget =
        std::max(1.0, std::floor((order * double(n) + double(p)) / double(n + p)));
    const Zonotope Z = lifted.reduce(method, method == "adaptive" ? order : budget);
    const Tensor rows = Z.generators().slice(-1, n, n + p).matrix_transpose();
    return {Z.center().slice(0, 0, n), Z.generators().slice(-1, 0, n),
            Polytope::equalities(rows, -Z.center().slice(0, n, n + p))};
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::reduce(double order, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order, method, c_);
    }

    // 1. the compact set
    const ConZonotope cz = priv_compact(*this);
    // 2. another method, whose name the zonotope checks
    if (method != "girard") {
        checks.hand_over();
        return with_shape_of(aux_reduced_by_name(cz, order, method), *this);
    }
    // 3. dimension and number of constraints
    const int64_t n = cz.dim(), p = cz.A().shape()[cz.A().ndim() - 2], per_dim = int64_t(order);
    // 4. small enough: as it is
    if (cz.nr_generators() <= per_dim * n + p) {
        return with_shape_of(cz, *this);
    }

    // 5. the zonotope [G; A] with the center [c; -b] is reduced; its rows are read back
    const Tensor lifted = Tensor::concat({cz.generators().matrix_transpose(), cz.A()}, -2);
    // 6. the Girard reduction takes one generator per row
    const Tensor reduced =
        priv_girard_generators(lifted.matrix_transpose(), (per_dim - 1) * n).matrix_transpose();
    // 7. the reduced set
    return with_shape_of(ConZonotope(cz.c(), reduced.slice(-2, 0, n).matrix_transpose(),
                                     Polytope::equalities(reduced.slice(-2, n, n + p), cz.b())),
                         *this);
}

Set ConZonotope::reduce_impl(int order) const { return reduce(order); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
