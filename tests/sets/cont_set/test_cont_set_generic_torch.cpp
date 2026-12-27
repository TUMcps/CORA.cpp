// test_cont_set_generic_torch - the generic operations of ContSet on a zonotope: gradients through
//
// torch
//
// linear_map, enlarge, minus, project_high_dim, project_on_hyperplane and decompose are linear or
// smooth in the center and generators: differentiable. reduce keeps the longest generators and
// boxes the rest: piecewise, checked away from the ties.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@contSet/mtimes.m
// CORA: contSet/@contSet/enlarge.m
// CORA: contSet/@contSet/minus.m
// CORA: contSet/@contSet/projectHighDim_.m
// CORA: contSet/@contSet/projectOnHyperplane.m
// CORA: contSet/@contSet/decompose.m
// CORA: contSet/@contSet/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/zonotope_gradients.h"
#include "testing.h"

#include "cora/sets/set.h"

using namespace cora;
using namespace cora::sets;
using test::Inputs;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The center and generators of the Zonotope that a Set holds.
Inputs aux_parts(const Set &S) { return test::parts(S.as<Zonotope>()); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    torch::manual_seed(41);
    const Tensor M = Tensor::from_data({1.0, 2.0, -1.0, 0.5, 1.5, 3.0}, {2, 3});
    const Tensor p = Tensor::from_data({0.5, -1.0, 2.0}, {3});
    const Tensor c = Tensor::from_data({1.0, 2.0, 2.0}, {3});
    const Tensor d = Tensor::from_data({0.7}, {1}).squeeze(0);
    const auto zonotope = [](const Inputs &x) {
        return Zonotope(x[0].squeeze(-1), x[1].matrix_transpose());
    };
    const auto S = [&](const Zonotope &Z) -> const ContSet & { return Z; };
    test::gradcheck(
        "linear_map", [&](const Inputs &x) { return aux_parts(S(zonotope(x)).linear_map(M)); },
        test::random_zonotope(3, 4));
    test::gradcheck(
        "enlarge",
        [&](const Inputs &x) {
            return aux_parts(S(zonotope(x)).enlarge(Tensor::from_data({2.0, 0.5, 3.0}, {3})));
        },
        test::random_zonotope(3, 4));
    // gradients of minus and decompose
    test::gradcheck(
        "minus", [&](const Inputs &x) { return aux_parts(S(zonotope(x)).minus(p)); },
        test::random_zonotope(3, 4));
    test::gradcheck(
        "minus from the left",
        [&](const Inputs &x) { return aux_parts(ContSet::minus(p, S(zonotope(x)))); },
        test::random_zonotope(3, 4));
    test::gradcheck(
        "project_high_dim",
        [&](const Inputs &x) { return aux_parts(S(zonotope(x)).project_high_dim(5, {4, 0, 2})); },
        test::random_zonotope(3, 4));
    test::gradcheck(
        "project_on_hyperplane",
        [&](const Inputs &x) { return aux_parts(S(zonotope(x)).project_on_hyperplane(c, d)); },
        test::random_zonotope(3, 4));
    test::gradcheck(
        "decompose",
        [&](const Inputs &x) {
            Inputs out;
            // gradient of decompose
            for (const Set &part : S(zonotope(x)).decompose({{0, 1}, {2, 2}})) {
                for (const Tensor &t : aux_parts(part)) {
                    out.push_back(t);
                }
            }
            return out;
        },
        test::random_zonotope(3, 4));
    // the least value and the range of a linear function, for two directions
    test::gradcheck(
        "support_function lower",
        [&](const Inputs &x) {
            const Interval I = S(zonotope(x)).support_function_range(M);
            return Inputs{S(zonotope(x)).support_function(M, "lower"), I.inf(), I.sup()};
        },
        test::random_zonotope(3, 4));
    // the point of the largest value of three functions
    test::gradcheck(
        "support_vector",
        [&](const Inputs &x) { return Inputs{S(zonotope(x)).support_vector(M).x}; },
        test::random_zonotope(3, 4));
    test::gradcheck(
        "reduce", [&](const Inputs &x) { return aux_parts(S(zonotope(x)).reduce(1)); },
        test::random_zonotope(2, 5));
    return test::finish("cont_set generic (torch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
