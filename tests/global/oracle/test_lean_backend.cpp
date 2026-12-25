// test_lean_backend - the lean Tensor backend, and with the oracles set its match with CORALean
//
// The backend rounds and orders its operations as CORALean does at dtype "nearest": a zonotope
// operation of CORA.cpp on it must give the oracle's numbers bit for bit.

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/mtimes.m
// ORACLE: contSet/@zonotope/plus.m
// ORACLE: contSet/@zonotope/reduce.m
// ORACLE: contSet/@zonotope/private/priv_reduceGirard.m
// ORACLE: contSet/@contSet/linComb.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

using namespace cora;
using namespace cora::sets;
using test::throws;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope lean_backend("lean");

    // sums nest to the right from zero, and the file is compiled without fused multiply-add
    const Tensor A({{1.0, 1e16, -1e16}});
    const Tensor x({{1.0}, {1.0}, {1.0}});
    test::check(A.matmul(x).data()[0] == 1.0, "1 + (1e16 + (-1e16 + 0)) keeps the one");
    test::check(test::close(Tensor({{1.0}}).expm(), Tensor({{std::exp(1.0)}}), 1e-12), "e^1");
    test::check(throws([] { const BackendScope s("lean:cuda"); }), "no devices");

    if (test::oracle::available()) {
        const lean::DTypeScope nearest("nearest");
        test::oracle::Random rnd(7);
        for (const auto &[n, m] : {std::pair{2, 3}, {5, 30}, {20, 200}}) {
            const std::string size = ", n=" + std::to_string(n) + ", m=" + std::to_string(m);
            const Tensor M = rnd.matrix(n, n);
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n, m);
            const lean::Zonotope L(Z), L2(Z2);

            // the same operation in CORA.cpp and in the oracle
            test::oracle::check("mtimes" + size, Z.linear_map(M), L.linear_map(M));
            test::oracle::check("plus" + size, Z.plus(Z2), L.plus(L2));
            test::oracle::check("reduce" + size, Z.reduce(2), L.reduce(2));
            test::oracle::check("linComb" + size, Z.linear_combination(Z2),
                                L.linear_combination(L2));
        }
        // one generator more than the order allows, and the reduction asked for by its name
        {
            const Zonotope over = rnd.zonotope(2, 5);
            test::oracle::check("reduce one over", over.reduce(2), lean::Zonotope(over).reduce(2));
            test::oracle::check("reduce girard", over.reduce("girard", 1),
                                lean::Zonotope(over).reduce(1));
        }
        // a matrix zonotope times a matrix from either side, a point set times one from the right
        {
            const Zonotope set =
                Zonotope::matrix(rnd.matrix(3, 3), rnd.matrix(6, 3).reshape({2, 3, 3}));
            const Tensor factor = rnd.matrix(3, 3);
            const lean::MatZonotope theirs(set),
                one(Zonotope::matrix(factor, Tensor::zeros({0, 3, 3})));
            test::oracle::check("K mZ", set.linear_map(factor), one.matmul(theirs));
            test::oracle::check("mZ K", set.matmul_right(factor), theirs.matmul(one));
            const Zonotope points = rnd.zonotope(3, 4);
            test::oracle::check("x K", points.matmul_right(factor),
                                lean::Zonotope(points).linear_map(factor.matrix_transpose()));
        }
        // the sum with an interval, with a point, and of a batch with one zonotope member by member
        const Zonotope Z = rnd.zonotope(3, 4), Z2 = rnd.zonotope(3, 2);
        // (its bounds in quarters: center and radius are exact, however they are formed)
        const Interval I(Tensor({-1.0, 0.25, 2.0}), Tensor({0.5, 1.25, 4.0}));
        test::oracle::check("plus interval", Z.plus(I),
                            lean::Zonotope(Z).plus(lean::Interval(I).zonotope()));
        const Tensor v = rnd.point(3);
        test::oracle::check("plus point", Z.plus(v), lean::Zonotope(Z).minus(-v));
        const Zonotope other = rnd.zonotope(3, 4);
        const Zonotope batch(
            Tensor::concat({Z.center().expand_dims(0), other.center().expand_dims(0)}, 0),
            Tensor::concat({Z.generators().expand_dims(0), other.generators().expand_dims(0)}, 0));
        const Zonotope sum = batch.plus(Z2);
        for (int64_t b = 0; b < 2; ++b) {
            const Zonotope member(sum.center().slice(0, b, b + 1).squeeze(0),
                                  sum.generators().slice(0, b, b + 1).squeeze(0));
            test::oracle::check("plus batch", member,
                                lean::Zonotope(b == 0 ? Z : other).plus(lean::Zonotope(Z2)));
        }
    }
    return test::finish("lean backend");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
