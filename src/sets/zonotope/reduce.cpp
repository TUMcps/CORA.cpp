// reduce - fewer generators for a zonotope, by Girard's method or a method by name
//
// The generators that cost the most to box stay, by the metric ||g||_1 - ||g||_inf (zero on an
// axis-aligned one); the others are replaced by the box that encloses them. The result contains the
// zonotope and has at most order * n generators (n the dimension). A batch reduces member by
// member. With a method, the reduction of that name (methods/ lists them; a prefix
// "approxdep_" is ignored): "adaptive" takes a share of the box instead of the order. The methods
// that take other arguments or give several zonotopes are functions: reduce_idx and reduce_meth_e.
// A method does not reduce a batch.
//
// Syntax:
//           Zred = Z.reduce();
//           Zred = Z.reduce(order);
//           Zred = Z.reduce(method);
//           Zred = Z.reduce(method, order);
//           Zred = Z.reduce(method, order, filter_length1);
//           Zred = Z.reduce(method, order, filter_length1, filter_length2);
//           Zred = Z.reduce(method, order, filter_length1, filter_length2, option);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default
//             1; for the method "adaptive" the share of the norm of the box that the Hausdorff
//             distance may reach (diag_percent of reduce_adaptive)
//           method - the reduction method; optional, default "girard"; any string that
//             cora::choices("Zonotope.reduce", "method") lists, with what each is good for: the
//             methods of the library and own ones (cora::help("register")); "approxdep_" is ignored
//           filter_length1 - the length of the first filter (methB, methC); optional
//           filter_length2 - the length of the second filter (methC); optional
//           option - the cluster method (cluster), only 1 is supported; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z; Z itself if it has few enough generators
//
// Guarantee: outer
//
// See also: interval, plus
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.
//    [2] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.
//    [3] C. Combastel. "A state bounding observer based on zonotopes", ECC 2003.
//    [4] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.
//    [5] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [6] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/reduce.m
// CORA: contSet/@zonotope/private/priv_reduceGirard.m
// CORA: matrixSet/@matZonotope/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/reduction_scope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce are wrong.
void aux_check_inputs(const Zonotope &self, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    // a matrix zonotope as its stacked matrices, back column by column
    const bool reduced = self.nr_generators() > order * self.dim();
    if (self.elem_rank() == 2 && reduced && self.center().ndim() != 2) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single set, not a batch"));
    }
}


// Names -------------------------------------------------------------------------------------------

/// The name without the prefix "approxdep_".
std::string aux_bare_name(const std::string &method) {
    const std::string prefix = "approxdep_";
    return method.compare(0, prefix.size(), prefix) == 0 ? method.substr(prefix.size()) : method;
}

/// Raises if the name is no reduction method, or one that a string cannot call, or if the order is
/// no whole number of generators per dimension.
void aux_check_method(const std::string &name, double order) {
    if (name == "idx" || name == "methE") {
        CORA_FAIL(Error::wrong_value, "the method '" + name + "' has other arguments: use " +
                                          (name == "idx" ? "reduce_idx" : "reduce_meth_e"));
    }
    if (name == "adaptive-penven") {
        CORA_FAIL(Error::not_supported,
                  "the reduction method 'adaptive-penven' has no algorithm; use 'adaptive'");
    }
    methods::zonotope_reduce().require(name);
    const bool whole = order >= 1 && order == std::floor(order) && order <= 1e9;
    if (!whole && !methods::reduce_takes_fraction(name)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be a whole number >= 1, got " + std::to_string(order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// NOLINT(length): a hot path, the result is built where it is returned
Zonotope Zonotope::reduce(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, order);
    }

    // 1. dimension, and number of generators
    const int64_t n = dim(), m = nr_generators();
    // 2. few generators: nothing to reduce
    if (m <= order * n) {
        return *this;
    }
    // 3. the longest generators stay and the rest becomes a box, or the reduction of a scope
    if (elem_rank_ == 1) {
        if (const ReductionScope *scope = current_reduction_scope()) {
            return with_shape_of(priv_require_ids(scope->run(*this, order), *this), *this);
        }
        const Tensor G = priv_girard_generators(G_, order * n - n);
        // with identifiers, the kept generators keep theirs and those of the box are new
        return with_shape_of(id_ ? priv_copied_ids({c_, G}, *this, order * n - n) : Zonotope(c_, G),
                             *this);
    }
    // 4. a matrix zonotope as its stacked matrices
    const Zonotope Z = stacked().reduce(order);
    // 5. sizes of the matrices
    const int64_t rows = c_.size(-2), cols = c_.size(-1), h = Z.nr_generators();
    // 6. back to matrices, column by column
    return priv_keep_ids(matrix(Z.center().reshape({cols, rows}).matrix_transpose(),
                                Z.generators().reshape({h, cols, rows}).matrix_transpose()),
                         Z);
}

Zonotope Zonotope::reduce(const std::string &method, double order,
                          std::optional<int> filter_length1, std::optional<int> filter_length2,
                          int option) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_method(aux_bare_name(method), order);
    }

    // 1. a matrix zonotope as its stacked matrices ("girard" does that itself, batches too)
    const std::string name = aux_bare_name(method);
    // 2. by the stacked matrices, back column by column
    if (elem_rank_ == 2 && name != "girard" && c_.ndim() == 2) {
        const Zonotope Z = stacked().reduce(method, order, filter_length1, filter_length2, option);
        const int64_t rows = c_.size(-2), cols = c_.size(-1), h = Z.nr_generators();
        const Tensor C = Z.center().reshape({cols, rows}).matrix_transpose();
        return priv_keep_ids(matrix(C, Z.generators().reshape({h, cols, rows}).matrix_transpose()),
                             Z);
    }
    // 3. the method of that name, of the library or an own one
    return with_shape_of(priv_require_ids(methods::zonotope_reduce().call(
                                              name, *this, int(std::fmin(std::fmax(order, 0), 1e9)),
                                              methods::ReductionArguments{order, filter_length1,
                                                                          filter_length2, option}),
                                          *this),
                         *this);
}

Set Zonotope::reduce_impl(int order) const { return reduce(order); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
