// reduce - fewer generators for a constrained zonotope, as CORA's conZonotope.reduce
//
// The other methods are Error::not_supported. The result is the set without zero rows and
// generators, and if it has more than order n + p generators (n the dimension, p the
// constraints), Girard's rule applied to the zonotope [G; A] the constraints lift it to: (order -
// 1) n generators stay and the others become one box generator per row of [G; A], so the
// constraint rows get new free factors. CORA states the budget as the order (order n + p) / (n +
// p) of the lifted zonotope in floating point; here it is the integers, as CORALean's reduce. A
// batch reduces member by member.
//
// Syntax:
//           cZred = cz.reduce();
//           cZred = cz.reduce(order);
//           cZred = cz.reduce(order, "girard");
//
// Inputs:
//           order - the generator budget per dimension, at least 1
//           method - "girard", the one reduction of CORA that is ported
//
// Outputs:
//           cZred - a constrained zonotope that encloses cz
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

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/zonotope/private/priv.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::reduce are wrong.
void aux_check_inputs(int order, const std::string &method) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "reduce: the order must be at least 1, got " + std::to_string(order));
    }
    if (!(method == "girard")) {
        CORA_FAIL(Error::not_supported,
                  "reduce: the method '" + method + "' is not ported; use 'girard'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::reduce(int order, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order, method);
    }

    // 1. the compact set
    const ConZonotope cz = priv_compact(*this);
    // 2. dimension and number of constraints
    const int64_t n = cz.dim(), p = cz.A().shape()[cz.A().ndim() - 2];
    // 3. small enough: as it is
    if (cz.nr_generators() <= order * n + p) {
        return cz;
    }

    // 4. the zonotope [G; A] with the center [c; -b] is reduced; its rows are read back
    const Tensor lifted = Tensor::concat({cz.generators().matrix_transpose(), cz.A()}, -2);
    // 5. the Girard reduction takes one generator per row
    const Tensor reduced =
        priv_girard_generators(lifted.matrix_transpose(), (order - 1) * n).matrix_transpose();
    // 6. the reduced set
    return {cz.c(), reduced.slice(-2, 0, n).matrix_transpose(),
            Polytope::equalities(reduced.slice(-2, n, n + p), cz.b())};
}

Set ConZonotope::reduce_impl(int order) const { return reduce(order); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
