// test_lean_interval_kron - Interval::kron against the CORALean oracle (its `kron`)

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ORACLE: contSet/@interval/kron.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <tuple>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.kron", [](test::oracle::Random &rnd) {
        for (const auto &[m, n, p, q] : {std::tuple{2, 3, 3, 2}, {1, 4, 2, 2}, {4, 4, 3, 1}}) {
            const Tensor A = rnd.matrix(m, n), B = rnd.matrix(p, q);
            const Interval I = Interval::matrix(A - 0.25, A + 0.5),
                           J = Interval::matrix(B - 0.5, B + 0.25);
            test::oracle::check(I.kron(J), lean::Interval(I).kron(lean::Interval(J)));
        }
    });
    return test::finish("lean interval kron");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
