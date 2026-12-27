// display - the fields of a partition: its state space, its segments and its dividers
//
// Syntax:
//           std::string text = C.display();
//           std::cout << C;
//           Record r = C.record();
//
// Inputs:
//           C - a partition
//
// Outputs:
//           text - the block of the partition
//           r - the class, the summary and the fields
//
// See also: cora/global/display.h

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/@partition/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The dividers of every dimension as records.
std::vector<Record> aux_dividers(const std::vector<std::vector<double>> &dividers,
                                 const Tensor &like) {
    std::vector<Record> records;
    records.reserve(dividers.size());
    for (const std::vector<double> &d : dividers) {
        records.push_back(Record{.type = "Dividers",
                                 .fields = {{"d", Tensor::like(like, d, {int64_t(d.size())})}},
                                 .printable = false});
    }
    return records;
}

/// The numbers of segments as a tensor.
Tensor aux_counts(const std::vector<int64_t> &segments, const Tensor &like) {
    std::vector<double> counts;
    counts.reserve(segments.size());
    for (const int64_t s : segments) {
        counts.push_back(static_cast<double>(s));
    }
    return Tensor::like(like, counts, {static_cast<int64_t>(counts.size())});
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record Partition::record() const {
    // check inputs
    InputChecks checks;

    // 1. the dividers and the segments as data
    std::vector<Record> dividers = aux_dividers(dividers_, like_);
    const Tensor counts = aux_counts(nr_of_segments(), like_);
    // 2. the state space
    const Interval box = intervals();
    // 3. result
    return Record{.type = "Partition",
                  .summary = "dimension " + std::to_string(dim()) + ", " +
                             std::to_string(nr_of_cells()) + " cells",
                  .fields = {{"inf", box.inf()},
                             {"sup", box.sup()},
                             {"nr_of_segments", counts, RecordField::integer},
                             {"dividers", std::move(dividers)}},
                  .printable = false};
}

std::string Partition::display() const {
    // check inputs
    InputChecks checks;

    // 1. the block of the record
    return cora::display(*this);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
