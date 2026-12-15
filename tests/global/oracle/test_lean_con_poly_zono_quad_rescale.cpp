// test_lean_con_poly_zono_quad_rescale - ConPolyZono of a polynomial zonotope, quad_map and rescale
//
// against the CORALean oracle, bit for bit at nearest
//
// con_poly_zono of a polynomial zonotope keeps its columns and has no rows
// (`conPolyZono.ofPolyZonotope`). quad_map is the quadratic map of the polynomial part in
// CORA.cpp's order, the rows kept on the same factors (`conPolyZono.quadMap`,
// ConPolyZono.quadMapCora). rescale puts every factor on its part of the contracted domain, factor
// after factor, then compacts
// (`conPolyZono.rescale`, ConPolyZono.rescaleCora): the domain D is the contractor's result, which
// CORA.cpp's priv_contract_poly computes and the test sends, and a set without rows is sent without
// one. The rows of the random sets are satisfied by a point of the factor box, so that the domain
// is not empty; the cases whose contraction is empty (CORA.cpp raises) are not compared.

// Authors:       Claude Sonnet 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polyZonotope/conPolyZono.m
// ORACLE: contSet/@conPolyZono/quadMap.m
// ORACLE: contSet/@conPolyZono/rescale.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_oracle_testing.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "global/oracle/oracle_testing.h"
#include "poly_zonotope_oracle_testing.h"
#include "sets/con_poly_zono/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A set of n dimensions with h dependent generators over p factors, q independent ones and m
/// rows over r monomials (exponents 0..2) that the factor values x of [-0.7, 0.7] satisfy, so that
/// the constraints leave a part of the factor box.
ConPolyZono aux_constrained(oracle::Random &rnd, const oracle::ConPolyDims &s) {
    const ConPolyZono base = oracle::con_poly_zono(rnd, s);
    const Tensor x = rnd.point(s.p) * 0.4;
    const Exponents &EC = base.constraint_exponents();
    const Tensor A = rnd.matrix(s.m, s.r);
    // b = A x^EC: each monomial at the point x
    std::vector<double> mono(std::size_t(s.r), 1.0);
    for (std::size_t l = 0; l < mono.size(); ++l) {
        for (std::size_t k = 0; k < EC[l].size(); ++k) {
            mono[l] *= std::pow(x.data()[k], EC[l][k]);
        }
    }
    const Tensor b = A.matmul(Tensor::from_data(mono, {s.r, 1})).squeeze(-1);
    return {base.c(),  base.generators(), base.exponents(), A, b, EC, base.independent_generators(),
            base.ids()};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // a polynomial zonotope as a set without rows: its equal columns merged by its constructor
    oracle::run("conPolyZono.ofPolyZonotope", [](oracle::Random &rnd) {
        for (const oracle::PolyDims &s : std::vector<oracle::PolyDims>{
                 {2, 0, 2, 0}, {2, 3, 2, 0}, {1, 0, 1, 2}, {3, 6, 3, 2}, {4, 12, 4, 3}}) {
            for (int rep = 0; rep < 6; ++rep) {
                const PolyZonotope P = oracle::poly_of(oracle::poly_columns(rnd, s));
                oracle::check("con_poly_zono", P.con_poly_zono(),
                              lean::ConPolyZono::from_poly_zonotope(P));
            }
        }
    });

    // the quadratic forms: one and several, with and without independent generators and rows
    oracle::run("conPolyZono.quadMap", [](oracle::Random &rnd) {
        for (const oracle::ConPolyDims &s : std::vector<oracle::ConPolyDims>{
                 {2, 3, 2, 0, 0, 2}, {2, 3, 2, 1, 1, 2}, {3, 4, 3, 2, 2, 3}, {2, 0, 2, 2, 1, 2}}) {
            for (int rep = 0; rep < 6; ++rep) {
                const ConPolyZono S = oracle::con_poly_zono(rnd, s);
                std::vector<Tensor> Q;
                Q.reserve(3);
                for (int64_t k = 0; k < 1 + rep % 3; ++k) {
                    Q.push_back(rnd.matrix(s.n, s.n));
                }
                oracle::check(
                    "quad_map", S.quad_map(Q),
                    lean::ConPolyZono(S).quad_map(std::vector<lean::Tensor>(Q.begin(), Q.end())));
            }
        }
        // c = 1, g = 1, -1/2 at the exponents 1, 2: the exponent 2 sums to 0 and goes
        const ConPolyZono S(Tensor::from_data({1.0}, {1}), Tensor::from_data({1.0, -0.5}, {2, 1}),
                            {{1}, {2}}, Tensor::from_data({1.0}, {1, 1}),
                            Tensor::from_data({0.5}, {1}), {{1}}, Tensor::zeros({0, 1}), {1});
        const std::vector<Tensor> Q = {Tensor::from_data({1.0}, {1, 1}),
                                       Tensor::from_data({2.0}, {1, 1})};
        const ConPolyZono mine = S.quad_map(Q);
        test::check(mine.generators().shape()[0] == 3, "quadMap: the cancelled column is gone");
        oracle::check("cancelling column", mine,
                      lean::ConPolyZono(S).quad_map(std::vector<lean::Tensor>(Q.begin(), Q.end())));
    });

    // every factor on its part of the contracted domain, by each contractor of CORA.cpp's rescale
    oracle::run("conPolyZono.rescale", [](oracle::Random &rnd) {
        int shrunk = 0;
        for (const oracle::ConPolyDims &s : std::vector<oracle::ConPolyDims>{
                 {2, 3, 2, 1, 1, 2}, {2, 4, 3, 0, 1, 3}, {3, 4, 3, 2, 2, 3}, {2, 5, 4, 1, 1, 4}}) {
            for (const std::string method : {"forwardBackward", "linearize", "interval", "all"}) {
                for (int rep = 0; rep < 8; ++rep) {
                    const ConPolyZono S = aux_constrained(rnd, s);
                    const std::optional<Interval> D =
                        priv_contract_poly(S.A(), S.b(), S.constraint_exponents(), s.p, method);
                    if (!D) {
                        continue;
                    }
                    for (const double v : D->inf().data()) {
                        shrunk += v != -1.0 ? 1 : 0;
                    }
                    oracle::check("rescale " + method, S.rescale(method),
                                  lean::ConPolyZono(S).rescale(lean::Interval(*D)));
                }
            }
        }
        test::check(shrunk > 0, "rescale: some contraction shrinks a factor");
        // without rows nothing is contracted and D is left out
        const ConPolyZono F = oracle::con_poly_zono(rnd, {2, 3, 2, 1, 0, 1});
        oracle::check("no rows", F.rescale(), lean::ConPolyZono(F).rescale(std::nullopt));
    });

    return test::finish("lean con poly zono quad rescale");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
