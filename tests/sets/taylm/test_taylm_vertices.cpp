// test_taylm_vertices - points around the set of the models

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const std::vector<Taylm> x = Taylm::from_interval(Interval(vec({1.0, 2.0}), vec({3.0, 4.0})));
    const Tensor V = Taylm::vertices(x);
    check(V.size(-1) == 2 && test::close(V.min(0), {1.0, 2.0}) && test::close(V.max(0), {3.0, 4.0}),
          "the corners of the box");
    check(test::raises([] { Taylm::vertices({}); }, Error::wrong_value), "no model");
    ChecksScope off(false);
    check(Taylm::vertices(x).size(-1) == 2, "with the checks off");
    return test::finish("taylm vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
