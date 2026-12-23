// test_neur_net_contr_sys_split_pieces - the pieces of a box cover it, at every number of levels
//
// split_pieces cuts a box at the dimension that split_dimension picks, level by level: 2^levels
// pieces, and every point of the box lies in one of them, whatever the choice.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/neurNetContrSys/split_rule

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "neur_net_contr_sys_fixture.h"
#include "testing.h"

#include <cstddef>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace fixture;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const NeurNetContrSys sys(plant(), network(), 0.05);
    const Interval box = X0().interval();
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    Rng rng(38);
    for (const int levels : {0, 1, 3}) {
        // a. 2^levels pieces
        const std::vector<Interval> pieces = sys.split_pieces(box, levels);
        check(pieces.size() == std::size_t(1) << levels, "2^levels pieces");
        // b. random points of the box, each in a piece
        for (int trial = 0; trial < 50; ++trial) {
            std::vector<double> x(lo.size());
            for (std::size_t i = 0; i < x.size(); ++i) {
                x[i] = rng.uniform(lo[i], hi[i]);
            }
            bool covered = false;
            for (const Interval &p : pieces) {
                const std::vector<double> a = p.inf().data(), b = p.sup().data();
                bool inside = true;
                for (std::size_t i = 0; i < x.size(); ++i) {
                    inside = inside && x[i] >= a[i] && x[i] <= b[i];
                }
                covered = covered || inside;
            }
            check(covered, "a point of the box lies in a piece");
        }
    }
    // c. a box of another dimension is refused, unless the checks are off
    const Interval one(Tensor({0.0}), Tensor({1.0}));
    check(test::raises([&] { sys.split_pieces(one, 1); }, Error::dimension_mismatch),
          "a box of another dimension");
    ChecksScope off(false);
    check(sys.split_pieces(box, 1).size() == 2, "the checks off");
    return test::finish("neur_net_contr_sys split_pieces");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
