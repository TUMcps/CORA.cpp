// priv_is_empty_set - whether a set of any class has no point
//
// See also: priv_is_empty_set.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of representsa.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/empty_set/private/priv_is_empty_set.h"
#include "cora/sets/cont_set/cont_set.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool priv_is_empty_set(const ContSet &S) {
    // 1. a set with an empty mask says so, as does the empty set
    if (S.empty_mask().all() || S.class_id() == ClassId::empty_set) {
        return true;
    }
    // 2. the class of the set
    const ClassId id = S.class_id();
    // 3. only the classes that encode the empty set in their data have the center NaN then
    if (id != ClassId::capsule && id != ClassId::con_zonotope && id != ClassId::zono_bundle) {
        return false;
    }
    // 4. the center values
    const std::vector<double> c = S.center().data();
    // 5. the set is empty if its center is NaN throughout
    return std::all_of(c.begin(), c.end(), [](double x) { return std::isnan(x); });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
