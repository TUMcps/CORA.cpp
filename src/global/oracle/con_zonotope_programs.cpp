// con_zonotope_programs - the linear programs of a constrained zonotope in CORALean
//
// See also: lean/con_zonotope_programs.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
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


// ===========================================  MAIN  =========================================== //

ConZonotopePrograms con_zonotope_programs(const ConZonotopeData &Z,
                                          const std::vector<std::vector<double>> &directions) {
    // 1. the set on the wire
    Json set = Json::object();
    set.set("n", Json(Z.n)).set("m", Json(Z.m)).set("c", wire_scalars(Z.c));
    set.set("G", wire_rows(Z.G)).set("A", wire_rows(Z.A)).set("b", wire_scalars(Z.b));
    // 2. the request
    const Reply r = ask("conZonotope.factorPrograms",
                        {{"Z", Wire(set, "")}, {"directions", Wire(wire_rows(directions), "")}});
    // 3. the answers
    ConZonotopePrograms out;
    out.is_empty = r.get<bool>("isEmpty");
    const Json ranges = r.get<Json>("factorRanges");
    out.factor_ranges = {read_scalars(ranges.at("lower")), read_scalars(ranges.at("upper"))};
    const Json per = r.get<Json>("directions");
    for (std::size_t i = 0; i < per.size(); ++i) {
        ConZonotopeDirection d;
        const Json &range = per[i].at("range"), &support = per[i].at("support");
        if (!range.is_null()) {
            d.range = std::pair{read_scalar(range[0]), read_scalar(range[1])};
        }
        if (!support.is_null()) {
            d.support =
                std::pair{read_scalar(support.at("value")), read_scalars(support.at("point"))};
        }
        out.directions.push_back(d);
    }
    return out;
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
