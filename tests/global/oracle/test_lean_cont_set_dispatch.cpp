// test_lean_cont_set_dispatch - lift and volume of the base class against CORALean
//
// The calls go through `const ContSet &`, the entry that every set class shares; the classes answer
// with the operations that CORALean proves (`Zonotope.reindex_exact` and the like for lift,
// `Interval.volume_le` and `Capsule.volume_le` for the volume).

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@contSet/lift.m
// ORACLE: contSet/@contSet/lift_.m
// ORACLE: contSet/@contSet/volume.m
// ORACLE: contSet/@contSet/volume_.m


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The volume of the base class against the oracle's number.
void aux_volume(const ContSet &S, double theirs) {
    oracle::check("volume", S.volume(), Tensor::from_data({theirs}, {}));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const std::vector<int64_t> dims{1, 2, 0};
    // lift through the base class
    oracle::run("zonotope.lift", [&](oracle::Random &rnd) {
        const Zonotope Z = rnd.zonotope(3, 4);
        const ContSet &S = Z;
        oracle::check(S.lift(3, dims).as<Zonotope>(), lean::Zonotope(Z).lift(3, dims));
    });
    oracle::run("conZonotope.lift", [&](oracle::Random &rnd) {
        const ConZonotope Z(rnd.zonotope(3, 4));
        const ContSet &S = Z;
        oracle::check(S.lift(3, dims).as<ConZonotope>(), lean::ConZonotope(Z).lift(3, dims));
    });
    oracle::run("capsule.lift", [&](oracle::Random &rnd) {
        const Capsule C = rnd.capsule(3);
        const ContSet &S = C;
        oracle::check(S.lift(3, dims).as<Capsule>(), lean::Capsule(C).lift(3, dims));
    });
    // volume through the base class
    oracle::run("capsule.volume", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 3}) {
            const Capsule C = rnd.capsule(n);
            aux_volume(C, lean::Capsule(C).volume());
        }
    });
    oracle::run("interval.volume", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2, 4}) {
            const Tensor a = rnd.point(n), b = rnd.point(n);
            const Interval I(a.minimum(b), a.maximum(b));
            const ContSet &S = I;
            oracle::check(S.volume(), lean::Interval(I).volume());
        }
    });
    return test::finish("lean cont set dispatch");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
