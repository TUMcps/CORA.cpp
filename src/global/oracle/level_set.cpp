// level_set - lean::level_set_intersect, CORA.cpp's intersection of a level set by CORALean
//
// See also: lean/request.h

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle's levelSet.intersect

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/level_set.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::lean {


// ===========================================  MAIN  =========================================== //

LevelSetIntersectOut level_set_intersect(const LevelSetIntersectIn &in) {
    // the set, the tolerance and the derivatives
    std::vector<Operand> args{{"n", in.c0.numel()},
                              {"point", in.point},
                              {"c0", Tensor(in.c0)},
                              {"gens", Tensor(in.gens)},
                              {"g", in.g},
                              {"tol", in.tol},
                              {"f", in.f},
                              {"grad", Tensor(in.grad)},
                              {"hess", Tensor(in.hess)},
                              {"third_lo", Tensor(in.third_lo)},
                              {"third_hi", Tensor(in.third_hi)}};
    // the box, if not empty
    if (in.box) {
        args.push_back({"lo", Tensor(in.box->first)});
        args.push_back({"hi", Tensor(in.box->second)});
    }
    const Reply r = ask("levelSet.intersect", args);
    // empty, the box or the set
    LevelSetIntersectOut out;
    out.empty = r.get<bool>("empty");
    out.is_box = r.get<bool>("box");
    if (out.is_box) {
        out.lo = r.get<Tensor>("lo").gather().squeeze(-1);
        out.hi = r.get<Tensor>("hi").gather().squeeze(-1);
    } else if (!out.empty) {
        out.c = r.get<Tensor>("c").gather().squeeze(-1);
        out.G = r.get<Tensor>("G").gather();
        out.GI = r.get<Tensor>("GI").gather();
        for (const std::vector<int64_t> &e : r.get<std::vector<std::vector<int64_t>>>("E")) {
            std::vector<int> row;
            row.reserve(e.size());
            for (const int64_t v : e) {
                row.push_back(static_cast<int>(v));
            }
            out.E.push_back(std::move(row));
        }
    }
    return out;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
