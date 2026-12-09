// test_lean_zono_bundle_quad_map_enclosure - ZonoBundle::quad_map inside the CORALean oracle's
//
// result, member by member
//
// The oracle's plain `zonoBundle.quadMap` maps each member through its own (wider) enclosure, so
// the interval of each member of CORA.cpp's result lies inside the interval enclosure of the
// oracle's member; the bit-exact comparison is test_lean_zono_bundle_quad_map, against
// `zonoBundle.quadMapCora`.

// Authors:       Claude Opus 5.5
// Written:       07-November-2026
// Last update:   21-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonoBundle.quadMap", [](oracle::Random &rnd) {
        const ZonoBundle a = rnd.zono_bundle(3, 2, 3);
        const std::vector<Tensor> Q{rnd.matrix(3, 3), rnd.matrix(3, 3)};
        const std::vector<lean::Tensor> theirs_Q{lean::Tensor(Q[0]), lean::Tensor(Q[1])};
        const ZonoBundle mine = a.quad_map(Q);
        const lean::ZonoBundle theirs = lean::ZonoBundle(a).quad_map(theirs_Q);
        test::check(mine.parallel_sets() == int64_t(theirs.zonotopes().size()),
                    "zonoBundle.quadMap: one member per member");
        // member by member, as the intervals they span
        for (std::size_t i = 0; i < theirs.zonotopes().size(); ++i) {
            oracle::check_inside(mine.zonotopes()[i].interval(), theirs.zonotopes()[i].interval());
        }
    });
    return test::finish("lean zono_bundle quad_map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
