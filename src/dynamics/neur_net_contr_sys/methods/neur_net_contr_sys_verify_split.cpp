// neur_net_contr_sys_verify_split - the rules of the split of NeurNetContrSys::verify by name
//
// A rule is given the system, the box that is cut and the box of the initial set, and returns the
// dimension to cut. The two halves cover the box whatever it returns, so the verdict stays as
// proven as with the rules of the library.
//
// Syntax:
//           table = methods::neur_net_contr_sys_verify_split();
//
// Outputs:
//           table - the rules, the default first
//
// See also: NeurNetContrSys::verify, cora/global/methods.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its methods by fixed strings.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/methods.h"

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Split =
    Methods<int64_t(const NeurNetContrSys &, const sets::Interval &, const sets::Interval &)>;

/// The dimension whose radius is largest relative to that of the initial set.
int64_t aux_widest(const NeurNetContrSys & /*sys*/, const sets::Interval &box,
                   const sets::Interval &initial) {
    const std::vector<double> rad = box.half_width().data(), rad0 = initial.half_width().data();
    int64_t best = 0;
    double best_ratio = -1;
    for (std::size_t i = 0; i < rad.size(); ++i) {
        const double ratio = rad0[i] > 0 ? rad[i] / rad0[i] : 0.0;
        if (ratio > best_ratio) {
            best_ratio = ratio, best = int64_t(i);
        }
    }
    return best;
}

/// Raises if the own rule `name` returned no dimension of the box.
void aux_check(const std::string &name, const int64_t &d, const NeurNetContrSys & /*sys*/,
               const sets::Interval &box, const sets::Interval & /*initial*/) {
    priv_require_result(d >= 0 && d < box.dim(), name,
                        "the dimension " + std::to_string(d) + " of a box of dimension " +
                            std::to_string(box.dim()));
}

/// The table with the rules of the library, the default first.
Split &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Split(
        {typeid(NeurNetContrSys), "NeurNetContrSys", "verify"},
        {"a rule that picks the dimension in which verify cuts a box",
         "  @cora.register(NeurNetContrSys.verify, \"first\", argument=\"split\")\n"
         "  def first(sys, box, initial): return 0",
         "  cora::dynamics::methods::neur_net_contr_sys_verify_split().add(\"name\", f);"},
        {{"sensitivity", "the largest radius times network sensitivity; CORA's",
          [](const NeurNetContrSys &sys, const sets::Interval &box) {
              return sys.split_dimension(box);
          }},
         {"widest", "the radius largest relative to the initial set's; shrinks every dimension",
          aux_widest}},
        aux_check, "split");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Split &neur_net_contr_sys_verify_split() {
    // 1. made with the rules of the library on the first call
    static Split &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::dynamics::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
