// test_empty_set_norm - the norm of the empty set: -Inf, as CORA's contSet.norm returns it

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/norm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The same -Inf for every type and mode, and for the empty interval; a batch-free (1, 1) tensor.
void the_norm_is_minus_infinity(const std::string &b) {
    const std::vector<double> minus_inf{-std::numeric_limits<double>::infinity()};
    const EmptySet E(2);
    const ContSet &S = E;
    for (const Tensor::Norm type :
         {Tensor::Norm::one, Tensor::Norm::two, Tensor::Norm::inf, Tensor::Norm::fro}) {
        check(S.norm(type).data() == minus_inf && S.norm(type, "exact").shape().empty(),
              b + ": the empty set");
    }
    check(static_cast<const ContSet &>(Interval::empty(2)).norm().data() == minus_inf,
          b + ": the empty interval");
}

/// A mode outside CORA's three is refused; with the checks off the call goes through.
void checks_and_their_switch() {
    const EmptySet E(2);
    check(test::raises([&] { static_cast<const ContSet &>(E).norm(Tensor::Norm::two, "bogus"); },
                       Error::wrong_value),
          "a wrong mode");
    ChecksScope off(false);
    check(static_cast<const ContSet &>(E).norm().shape().empty(), "the checks off: shape");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(the_norm_is_minus_infinity);
    checks_and_their_switch();
    return test::finish("empty_set norm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
