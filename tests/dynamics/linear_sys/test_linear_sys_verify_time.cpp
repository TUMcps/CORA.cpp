// test_linear_sys_verify_time - VerifyTime (the unverified times of the zonotope verification)
//
// Reference: MATLAB R2025b, CORA's verifyTime: T = verifyTime([0 10]); T = setdiff(T, op) for the
// operations below.

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@linearSys/verify.m
// CORA.cpp: coracpp/global/verify_time
// CORA.cpp: coracpp/global/verify_time_slivers

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "testing.h"

#include <cstddef>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

bool same(const VerifyTime &T, const VerifyTime::Bounds &expected) {
    if (T.bounds.size() != expected.size()) {
        return false;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (T.bounds[i] != expected[i]) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // setdiff: the pieces after each removal, as MATLAB returns them.
    VerifyTime T({{0, 10}});
    const double ops[13][2] = {{1, 2},   {3, 3.5}, {0, 0.5},   {2, 3}, {9, 12},
                               {5.5, 6}, {6, 7},   {7.5, 8},   {4, 4}, {3.5, 4.25},
                               {0.5, 1}, {12, 13}, {4.25, 5.5}};
    const VerifyTime::Bounds expected[13] = {{{0, 1}, {2, 10}},
                                             {{0, 1}, {2, 3}, {3.5, 10}},
                                             {{0.5, 1}, {2, 3}, {3.5, 10}},
                                             {{0.5, 1}, {3.5, 10}},
                                             {{0.5, 1}, {3.5, 9}},
                                             {{0.5, 1}, {3.5, 5.5}, {6, 9}},
                                             {{0.5, 1}, {3.5, 5.5}, {7, 9}},
                                             {{0.5, 1}, {3.5, 5.5}, {7, 7.5}, {8, 9}},
                                             {{0.5, 1}, {3.5, 4}, {4, 5.5}, {7, 7.5}, {8, 9}},
                                             {{0.5, 1}, {4.25, 5.5}, {7, 7.5}, {8, 9}},
                                             {{4.25, 5.5}, {7, 7.5}, {8, 9}},
                                             {{4.25, 5.5}, {7, 7.5}, {8, 9}},
                                             {{7, 7.5}, {8, 9}}};
    for (int i = 0; i < 13; ++i) {
        T.setdiff(ops[i][0], ops[i][1]);
        // after each difference the stored time intervals must equal the expected list
        check(same(T, expected[i]), "setdiff " + std::to_string(i + 1));
    }

    return test::finish("linear_sys verifyTime");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
