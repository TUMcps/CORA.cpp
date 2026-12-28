// test_markov_chain_curve_profile - the velocities allowed along a road
//
//   HAND       values of each profile, the points where the pieces of a curve meet
//   PROPERTY   a curve profile is continuous and never above the limit, random curves
//   ERROR      velocities and lengths that are not positive

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the velocity profiles of CORA are functions outside its classes.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cmath>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    check(constant_profile(16)(3.0, 7.0) == 16, "constant");
    check(close(brake_profile(12)(10.0, -5.0), std::sqrt(144.0 - 100.0), 1e-12), "braking");
    check(brake_profile(12)(100.0, 5.0) == 0, "standstill");
    // profile3 of CORA with the lateral acceleration 4: the curve from 60 to 75 m
    const SpeedProfile curve = curve_profile(16, 9.5, 60, 75);
    check(curve(0.0, 4.0) == 16 && close(curve(70.0, 4.0), std::sqrt(38.0), 1e-12), "curve");
    check(close(curve(60.0, 4.0), std::sqrt(38.0), 1e-9), "continuous at the start");
    Rng rng(11);
    for (int run = 0; run < 10; ++run) {
        const double limit = rng.uniform(10.0, 20.0), a = rng.uniform(2.0, 6.0);
        const double radius = rng.uniform(5.0, 15.0), start = rng.uniform(40.0, 80.0);
        const SpeedProfile p = curve_profile(limit, radius, start, start + 10);
        double before = p(0.0, a);
        bool fine = true;
        for (double s = 0.05; s < 150.0; s += 0.05) {
            const double v = p(s, a);
            // braking and accelerating change v^2 by at most 2 a per meter
            fine = fine && v <= limit + 1e-12 && std::abs(v * v - before * before) <= 2 * a * 0.051;
            before = v;
        }
        check(fine, "no jump and never above the limit");
    }
    check(raises([] { constant_profile(0); }, Error::wrong_value) &&
              raises([] { curve_profile(16, -1, 0, 10); }, Error::wrong_value) &&
              raises([] { curve_profile(16, 9, 10, 10); }, Error::wrong_value) &&
              raises([] { brake_profile(-2); }, Error::wrong_value),
          "refused: not positive");
    ChecksScope off(false);
    check(constant_profile(1)(0, 0) == 1 && curve_profile(16, 9, 100, 110)(0, 4) == 16 &&
              brake_profile(2)(0, 1) == 2,
          "valid with checks off");
    return test::finish("markov_chain speed_profiles");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
