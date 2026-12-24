// test_lean_con_zonotope_cut - ConZonotope::cut against CORALean, bit for bit
//
// The rows C x <= d that `cut` keeps on the factors (each halfspace, each equality and its
// negation carried onto the generators with the dot products summed from the last term, the offset
// less the dot product with the center) are CORALean's `cutFloat` at dtype nearest, for random sets
// and polytopes with and without equalities. The image of a cut under a matrix (`Cut::linear_map`)
// has the center and generators of the image of the zonotope, compared with the oracle's
// `zonotope.mtimes`. A result is the oracle's up to the sign of a zero and of a NaN.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/conZonotope/cut

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope_programs.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::oracle::check;
using test::oracle::Random;
using test::oracle::without_negative_zero;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows (each of `cols` numbers) of the row-major values.
std::vector<std::vector<double>> aux_rows(const std::vector<double> &values, int64_t cols) {
    std::vector<std::vector<double>> rows;
    for (std::size_t k = 0; cols > 0 && k + std::size_t(cols) <= values.size();
         k += std::size_t(cols)) {
        rows.emplace_back(values.begin() + std::ptrdiff_t(k),
                          values.begin() + std::ptrdiff_t(k) + cols);
    }
    return rows;
}

/// The cut of the set by the polytope against the oracle's.
void aux_agree(Random &rnd, const ConZonotope &cz, int64_t n, int64_t halfspaces,
               int64_t equalities) {
    // 1. the polytope
    const Tensor A = rnd.matrix(halfspaces, n), b = rnd.matrix(halfspaces, 1).squeeze(-1);
    const Tensor Ae = rnd.matrix(equalities, n), be = rnd.matrix(equalities, 1).squeeze(-1);
    const Polytope P = equalities == 0 ? Polytope(A, b) : Polytope(A, b, Ae, be);
    // 2. the cut of CORA.cpp and the oracle's rows
    const ConZonotope::Cut K = cz.cut(P);
    lean::ConZonotopeData Z;
    Z.n = n;
    Z.m = cz.nr_generators();
    Z.c = cz.c().data();
    Z.G = aux_rows(cz.generators().matrix_transpose().data(), Z.m);
    Z.A = aux_rows(cz.A().data(), Z.m);
    Z.b = cz.b().data();
    const lean::ConZonotopeCut theirs = lean::con_zonotope_cut(Z, aux_rows(A.data(), n), b.data(),
                                                               aux_rows(Ae.data(), n), be.data());
    // 3. the rows on the factors
    check(without_negative_zero(K.d.data()), without_negative_zero(theirs.d));
    const std::vector<std::vector<double>> C = aux_rows(K.C.data(), Z.m);
    test::check(C.size() == theirs.C.size(), "cut: the number of rows");
    for (std::size_t i = 0; i < C.size() && i < theirs.C.size(); ++i) {
        check(without_negative_zero(C[i]), without_negative_zero(theirs.C[i]));
    }
    // 4. the image under a matrix: the center and the generators of the zonotope's image
    const Tensor M = rnd.matrix(2, n);
    const ConZonotope::Cut image = K.linear_map(M);
    const Zonotope zono(cz.c(), cz.generators());
    check(Zonotope(image.c, image.G), lean::Zonotope(zono).linear_map(M));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("conZonotope.cut", [](Random &rnd) {
        for (const int64_t n : {1, 2, 3}) {
            for (const int64_t m : {2, 4}) {
                aux_agree(rnd, rnd.con_zonotope(n, m, 1), n, 3, 0);
                aux_agree(rnd, rnd.con_zonotope(n, m, 1), n, 2, 1);
                aux_agree(rnd, rnd.con_zonotope(n, m, 2), n, 1, 2);
            }
        }
    });
    // finite data whose products overflow: C is +-Inf and d no number, as the oracle's
    test::oracle::run("conZonotope.cut", [](Random &) {
        const ConZonotope cz(Tensor({0.0, 0.0}), Tensor({{0x1p600, 0.0}, {0.0, 1.0}}),
                             Tensor::zeros({0, 2}), Tensor::zeros({0}));
        const ConZonotope::Cut K = cz.cut(Polytope(Tensor({{0x1p600, 1.0}}), Tensor({1.0})));
        lean::ConZonotopeData Z;
        Z.n = 2;
        Z.m = 2;
        Z.c = {0.0, 0.0};
        Z.G = {{0x1p600, 0.0}, {0.0, 1.0}};
        const lean::ConZonotopeCut theirs =
            lean::con_zonotope_cut(Z, {{0x1p600, 1.0}}, {1.0}, {}, {});
        check(without_negative_zero(K.d.data()), without_negative_zero(theirs.d));
        check(without_negative_zero(K.C.data()), without_negative_zero(theirs.C.at(0)));
    });
    return test::finish("lean con_zonotope cut");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
