// test_empty_set_compact - EmptySet::compact_impl: the empty set is returned as it is

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/compact.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const EmptySet S(3);
    // CORA returns before it reads the method and tol: any of them is accepted
    const Set R = static_cast<const ContSet &>(S).compact("anything", -1.0);
    check(R.is<EmptySet>() && R->dim() == S.dim(), "EmptySet: the same class and dimension");
    ChecksScope off(false);
    check(static_cast<const ContSet &>(S).compact().is<EmptySet>(), "the checks off");
    return test::finish("empty_set compact");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
