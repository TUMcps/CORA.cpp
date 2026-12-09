// test_lean_interval_quad_map_enclosure - Interval::quad_map inside the CORALean oracle's interval
//
// The oracle's `interval.quadMap` builds the interval through a polynomial zonotope, a different
// (wider) enclosure than CORA's zonotope map, so CORA.cpp's interval only lies inside it. The
// bit-exact test is against `interval.quadMapCora`, in test_lean_interval_quad_map.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.quadMap", [](test::oracle::Random &rnd) {
        for (const int n : {1, 2, 4}) {
            const Interval I = rnd.box(n);
            const std::vector<Tensor> Q{rnd.matrix(n, n), rnd.matrix(n, n)};
            std::vector<lean::Tensor> LQ;
            LQ.reserve(Q.size());
            for (const Tensor &M : Q) {
                LQ.push_back(lean::Tensor::from(M));
            }
            test::oracle::check_inside(I.quad_map(Q), lean::Interval(I).quad_map(LQ));
        }
    });
    return test::finish("lean interval quad_map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
