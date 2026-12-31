// reduce_meth_f - the parallelotope that results from merging the generators (Method F)
//
// The shortest nonzero generator is added, with the sign of their correlation, to the generator it
// correlates with most, until n generators P remain (fewer if there were fewer). The result is the
// parallelotope P box(P^+ Z), which contains the zonotope. Not a batch.
//
// Syntax:
//           Zred = Z.reduce_meth_f();
//
// Inputs:
//           Z - a zonotope of dimension n
//
// Outputs:
//           Zred - a zonotope with at most n generators that contains Z
//
// Guarantee: outer
//
// See also: reduce, reduce_meth_a, reduce_pca
//
// References:
//    [1] A.-K. Kopetzki, B. Schurmann, M. Althoff. "Methods for order reduction of zonotopes", CDC
//        2017.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceMethF.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The index of the first largest entry of the values.
std::size_t aux_argmax(const std::vector<double> &values) {
    std::size_t best = 0;
    for (std::size_t j = 1; j < values.size(); ++j) {
        if (values[j] > values[best]) {
            best = j;
        }
    }
    return best;
}

/// The generators G (m, n) without the shortest one, which is added to the generator that
/// correlates most with it.
Tensor aux_merge_shortest(const Tensor &G) {
    // 1. the shortest generator and the others
    const Tensor values = G.detach();
    const std::vector<double> length = values.vector_norm(Tensor::Norm::two, -1).data();
    const int64_t shortest = priv_smallest(length, 1)[0];
    const Tensor gen = G.slice(-2, shortest, shortest + 1);
    const Tensor rest = G.take(priv_complement(G.shape()[0], {shortest}), -2);
    // 2. the correlation with each of the others
    const Tensor rest_values = rest.detach();
    const Tensor corr = rest_values.matmul(gen.detach().matrix_transpose())
                            .divide(rest_values.vector_norm(Tensor::Norm::two, -1).expand_dims(-1))
                            .reshape({rest.shape()[0]});
    // 3. the generator of the largest correlation
    const std::vector<double> corr_values = corr.data();
    std::vector<double> magnitude;
    magnitude.reserve(corr_values.size());
    for (const double v : corr_values) {
        magnitude.push_back(std::abs(v));
    }
    const int64_t target = int64_t(aux_argmax(magnitude));
    const double sign = corr_values[std::size_t(target)] < 0
                            ? -1.0
                            : (corr_values[std::size_t(target)] > 0 ? 1.0 : 0.0);
    // 4. the shortest one is added to it
    const Tensor merged = rest.slice(-2, target, target + 1) + gen * sign;
    return priv_stack_rows(priv_stack_rows(rest.slice(-2, 0, target), merged),
                           rest.slice(-2, target + 1, rest.shape()[0]));
}


/// The parallelotope P box(P^+ Z), P the generators G (m <= n, n) as columns. With fewer generators
/// than dimensions Z itself, and flat ones give the box: P P^+ would move the center of Z.
Zonotope aux_parallelotope(const Zonotope &Z, const Tensor &G) {
    if (G.shape()[0] < Z.dim()) {
        return Z;
    }
    const Tensor P = G.matrix_transpose();
    if (P.detach().matrix_rank() < Z.dim()) {
        return Z.box();
    }
    return with_shape_of(with_tensor_shape(Z, {}).linear_map(P.pinv()).box().linear_map(P), Z);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_meth_f are wrong.
void aux_check_inputs(const Tensor &G) {
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_meth_f() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_);
    }

    // 1. the nonzero generators, for products that exist
    priv_check_products(G_);
    Tensor G = priv_nonzero_generators(G_);
    // 2. no generators: nothing to reduce
    if (G.shape()[0] == 0) {
        return *this;
    }
    // 3. merge the shortest into the most correlated until n are left
    while (G.shape()[0] > dim()) {
        G = aux_merge_shortest(G);
    }
    // 4. the parallelotope of the generators left
    return aux_parallelotope(*this, G);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
