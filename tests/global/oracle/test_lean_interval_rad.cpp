// test_lean_interval_rad - Interval::rad and Interval::radius against the CORALean oracle
//
// The oracle answers radius with the squared norm of the half-widths: CORA.cpp's radius equals its
// square root bit for bit.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ORACLE: contSet/@interval/rad.m
// ORACLE: contSet/@interval/radius.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/oracle/interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.rad", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            test::oracle::check(I.half_width(), lean::Interval(I).rad());
        }
    });
    test::oracle::run("interval.radius", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            const Interval I = rnd.box(n);
            const double root = std::sqrt(lean::Interval(I).radius());
            test::oracle::check("interval.radius", I.ball_radius(), root);
        }
    });
    // the exit status is nonzero if any check failed
    return test::finish("lean interval rad");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
