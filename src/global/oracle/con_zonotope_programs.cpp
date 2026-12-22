// con_zonotope_programs - the linear programs of a constrained zonotope in CORALean
//
// See also: lean/con_zonotope_programs.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope_programs.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The answers for one direction: with certify the support has the factors "x" (empty where none
/// hold exactly), else its point.
ConZonotopeDirection aux_read_direction(const Json &per, bool certify) {
    ConZonotopeDirection d;
    const Json &range = per.at("range"), &support = per.at("support");
    if (!range.is_null()) {
        d.range = std::pair{read_scalar(range[0]), read_scalar(range[1])};
    }
    if (!support.is_null()) {
        const Json &at = support.at(certify ? "x" : "point");
        d.support = std::pair{read_scalar(support.at("value")),
                              at.is_null() ? std::vector<double>{} : read_scalars(at)};
    }
    return d;
}

/// The reply of `conZonotope.factorPrograms`; emptiness neither proved nor refuted (null) is not
/// empty.
ConZonotopePrograms aux_read_programs(const Reply &r, bool certify) {
    ConZonotopePrograms out;
    const Json empty = r.get<Json>("isEmpty");
    out.is_empty = !empty.is_null() && r.get<bool>("isEmpty");
    const Json ranges = r.get<Json>("factorRanges");
    out.factor_ranges = {read_scalars(ranges.at("lower")), read_scalars(ranges.at("upper"))};
    const Json per = r.get<Json>("directions");
    for (std::size_t i = 0; i < per.size(); ++i) {
        out.directions.push_back(aux_read_direction(per[i], certify));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotopePrograms con_zonotope_programs(const ConZonotopeData &Z,
                                          const std::vector<std::vector<double>> &directions,
                                          bool certify) {
    // 1. the set on the wire
    Json set = Json::object();
    set.set("n", Json(Z.n)).set("m", Json(Z.m)).set("c", wire_scalars(Z.c));
    set.set("G", wire_rows(Z.G)).set("A", wire_rows(Z.A)).set("b", wire_scalars(Z.b));
    // 2. the request
    std::vector<Operand> operands = {{"Z", Wire(set, "")},
                                     {"directions", Wire(wire_rows(directions), "")}};
    if (certify) {
        operands.push_back({"certify", Wire(true)});
    }
    const Reply r = ask("conZonotope.factorPrograms", operands);
    // 3. the answers
    return aux_read_programs(r, certify);
}

ConZonotopeCut con_zonotope_cut(const ConZonotopeData &Z, const std::vector<std::vector<double>> &A,
                                const std::vector<double> &b,
                                const std::vector<std::vector<double>> &Ae,
                                const std::vector<double> &be) {
    // 1. the set and the polytope on the wire
    Json set = Json::object();
    set.set("n", Json(Z.n)).set("m", Json(Z.m)).set("c", wire_scalars(Z.c));
    set.set("G", wire_rows(Z.G)).set("A", wire_rows(Z.A)).set("b", wire_scalars(Z.b));
    Json polytope = Json::object();
    polytope.set("A", wire_rows(A)).set("b", wire_scalars(b));
    polytope.set("Ae", wire_rows(Ae)).set("be", wire_scalars(be));
    // 2. the rows on the factors
    const Reply r = ask("conZonotope.cut", {{"Z", Wire(set, "")}, {"P", Wire(polytope, "")}});
    ConZonotopeCut out;
    const Json rows = r.get<Json>("C");
    for (std::size_t i = 0; i < rows.size(); ++i) {
        out.C.push_back(read_scalars(rows[i]));
    }
    out.d = read_scalars(r.get<Json>("d"));
    return out;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
