// priv_represents_empty - whether a set is empty, for the classes that have an empty member
//
// See also: priv_represents_empty.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of representsa for classes with an empty member.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/fullspace/private/priv_represents_empty.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool priv_represents_empty(const ContSet &S) {
    // 1. the empty set, or an interval flagged as empty
    return S.class_id() == ClassId::empty_set ||
           (S.class_id() == ClassId::interval && static_cast<const Interval &>(S).is_empty());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
