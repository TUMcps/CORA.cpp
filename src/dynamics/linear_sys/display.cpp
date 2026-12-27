// display - the fields of a linear system, its matrices, and of the result of its verify
//
// The system x' = A x + B u, y = C x has the fields A (n, n), B (n, m) and C (p, n), as
// LinearSys(A, B, C) takes them; B is absent for an autonomous system, C for the output y = x. One
// with another term has all eight, as LinearSys(A, B, c, C, D, k, E, F) takes them, an absent one
// without a value.
// The result of verify shows the verdict, the loop that decided it, the statistics and the time and
// initial state of a counterexample; the certificate of the certified loop holds on lean only.
//
// Syntax:
//           std::string text = sys.display();
//           std::cout << sys;
//           Record r = sys.record();
//           Record r = res.record();
//
// Inputs:
//           sys - a linear system
//           res - the result of verify
//
// Outputs:
//           text - the block "LinearSys (3 states, 1 input, 3 outputs):" and the matrices
//           r - the class, the summary and the fields (the terms of a system)
//
// See also: Dynamics::display, cora/global/display.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
// CORA: contDynamics/@linearSys/display.m
// CORA: contDynamics/@linearSys/getPrintSystemInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The loop that decided and what its verdict rests on; none if nothing was decided.
RecordValue aux_decided_by(const VerifyResult &res) {
    if (!res.decided_by) {
        return {};
    }
    return std::string("certified loop") + (res.verified
                                                ? " (a certificate on the lean backend only)"
                                                : " (falsified by the counterexample)");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Record LinearSys::record_impl() const {
    // 1. all eight terms, C also where it is absent: with three arguments the third is C, not c
    if (c_ || D_ || k_ || E_ || F_) {
        return Record{.type = "LinearSys",
                      .summary = dims_summary(),
                      .fields = {{"A", A()},
                                 {"B", optional_field(B_)},
                                 {"c", optional_field(c_)},
                                 {"C", optional_field(C_), RecordField::kept},
                                 {"D", optional_field(D_)},
                                 {"k", optional_field(k_)},
                                 {"E", optional_field(E_)},
                                 {"F", optional_field(F_)}},
                      .matlab = "linearSys",
                      .variable = "sys"};
    }
    // 2. result: else the matrices, B and C if the system has them
    return Record{.type = "LinearSys",
                  .summary = dims_summary(),
                  .fields = {{"A", A()}, {"B", optional_field(B_)}, {"C", optional_field(C_)}},
                  .matlab = "linearSys",
                  .matlab_order = {"A", "B", "c", "C"},
                  .variable = "sys"};
}

Record VerifyResult::record() const {
    // check inputs
    InputChecks checks;

    // 1. the verdict
    const std::string verdict = verified ? "verified" : falsification ? "falsified" : "unknown";
    // 2. result: the loop, the statistics and the counterexample
    return Record{
        .type = "VerifyResult",
        .summary = verdict,
        .fields = {{"verified", verified, RecordField::hidden},
                   {"decided_by", aux_decided_by(*this)},
                   {"iterations", std::int64_t(iterations)},
                   {"time_step", time_step},
                   {"num_steps", std::int64_t(num_steps)},
                   {"computation_time", computation_time, RecordField::duration},
                   {"violation_time",
                    falsification ? RecordValue(falsification->time) : RecordValue()},
                   {"x0", falsification ? RecordValue(falsification->x0) : RecordValue()}},
        .variable = "res",
        .printable = false};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
