// test_lean_nn_neuron_powers - the powers of one neuron against the CORALean oracle, bit for bit
//
// priv_eval_poly, which puts a neuron of a polynomial zonotope through its polynomial, against
// polyZonotope.evalPowers at orders 1 to 5.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: nn/layers/nonlinear/@nnActivationLayer/evaluatePolyZonotopeNeuron.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "nn/neural_network/private/priv_poly_power.h"
#include "nn_poly_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

namespace oracle = test::oracle;
using namespace test::oracle::nn_poly;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA.cpp's powers of every row of the set, as one set: priv_eval_poly row by row.
PolyZonotope aux_powers(const PolyZonotope &P, const std::vector<std::vector<double>> &coeffs) {
    const int64_t n = P.dim();
    const int k = int(coeffs[0].size()) - 1;
    const int64_t h = P.num_dependent(), q = P.independent_generators().shape()[0];
    const int64_t dep = priv_power_dep_size(h, k), ind = priv_power_ind_size(h, q, k);
    // CORA's columns: row i holds coordinate i of every generator
    const Tensor Gc = P.generators().matrix_transpose(),
                 GIc = P.independent_generators().matrix_transpose();
    // each row through its polynomial
    std::vector<double> c;
    std::vector<std::vector<double>> G, GI;
    for (int64_t i = 0; i < n; ++i) {
        const PrivNeuron y = priv_eval_poly(P.center().data()[std::size_t(i)], aux_row(Gc, i),
                                            aux_row(GIc, i), coeffs[std::size_t(i)]);
        c.push_back(y.c);
        G.push_back(y.G);
        GI.push_back(y.GI);
    }
    return {Tensor::from_data(c, {n}),
            aux_tensor(G, dep).matrix_transpose(),
            aux_tensor(GI, ind).matrix_transpose(),
            priv_power_exponents(P.exponents(), k),
            P.ids(),
            cora::sets::detail::Verbatim{}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // the powers of every row, orders 1 to 5
    oracle::run("polyZonotope.evalPowers", [](oracle::Random &rnd) {
        for (const Dims &s : kDims) {
            for (int k = 1; k <= 5; ++k) {
                const PolyZonotope P = aux_set(rnd, s);
                const std::vector<std::vector<double>> a = aux_coeffs(rnd, s.n, k);
                oracle::check("order " + std::to_string(k), aux_powers(P, a),
                              lean::PolyZonotope(P).eval_powers(aux_lowest_first(a, k)));
            }
        }
    });
    return test::finish("lean nn neuron powers");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
