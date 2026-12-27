// test_spaceex_spaceex2cora_models - the converted test models against what CORA builds from them
//
// Every model of CORA's converter tests, as parallel automata and flat, is compared with the
// system that CORA v2026.1.0 returns (tests/data/spaceex/reference): names, matrices, nonlinear
// functions, sets, targets, labels and binds. Where CORA is wrong or fails, the test names the
// difference and checks our result by hand.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper, Maximilian Perschl
// CORA: converter/spaceex2cora/spaceex2cora.m
// CORA: converter/spaceex2cora/phase1/SX2structHA.m
// CORA: converter/spaceex2cora/phase1/step1/xml2struct.m
// CORA: converter/spaceex2cora/phase1/step2/ParseTemplates.m
// CORA: converter/spaceex2cora/phase1/step2/ComputeBaseComponent.m
// CORA: converter/spaceex2cora/phase1/step2/ComputeNetworkComponent.m
// CORA: converter/spaceex2cora/phase1/step2/CollectVariables.m
// CORA: converter/spaceex2cora/phase1/step2/AssignTemplate.m
// CORA: converter/spaceex2cora/phase1/step2/parseCondition.m
// CORA: converter/spaceex2cora/phase1/auxiliary/parseAssignment.m
// CORA: converter/spaceex2cora/phase1/auxiliary/splitByAmpersand.m
// CORA: converter/spaceex2cora/phase1/auxiliary/str2symbolic.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateComponents.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateBC.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateNC.m
// CORA: converter/spaceex2cora/phase1/step3/applyMappingToCondition.m
// CORA: converter/spaceex2cora/phase1/step3/applyMappingToEquation.m
// CORA: converter/spaceex2cora/phase1/step3/applyRenames.m
// CORA: converter/spaceex2cora/phase1/step3/resolveBinds.m
// CORA: converter/spaceex2cora/phase1/step4/createBClist.m
// CORA: converter/spaceex2cora/phase1/step4/ProductMerge.m
// CORA: converter/spaceex2cora/phase1/step4/automatonProduct.m
// CORA: converter/spaceex2cora/phase1/step5/classifyVariablesFlat.m
// CORA: converter/spaceex2cora/phase1/step5/classifyVariablesParallel.m
// CORA: converter/spaceex2cora/phase1/step5/applySymMapping.m
// CORA: converter/spaceex2cora/phase1/step5/eq2linSys.m
// CORA: converter/spaceex2cora/phase1/step5/eq2linSysFlat.m
// CORA: converter/spaceex2cora/phase1/step5/eq2set.m
// CORA: converter/spaceex2cora/phase1/step5/outputMatrices.m
// CORA: converter/spaceex2cora/phase1/step5/outputMatricesComp2Comp.m
// CORA: converter/spaceex2cora/phase1/step5/FormalizeBaseComponent.m
// CORA: converter/spaceex2cora/phase2/StructHA2file.m
// CORA: converter/spaceex2cora/phase2/data2NonLinSys.m
// CORA: converter/spaceex2cora/phase2/data2ParallelHA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "spaceex_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The models on which CORA and CORA.cpp agree in both modes.
const char *const kModels[] = {"test_linear1",
                               "test_linear2",
                               "test_nonlinear1",
                               "test_nonlinear2",
                               "test_hybrid_flat_oneloc1",
                               "test_hybrid_flat_oneloc2",
                               "test_hybrid_flat_oneloc3",
                               "test_hybrid_flat_oneloc4",
                               "test_hybrid_flat_twoloc1",
                               "test_hybrid_flat_twoloc2",
                               "test_hybrid_flat_twoloc3",
                               "test_hybrid_flat_twoloc4",
                               "test_hybrid_flat_fourloc",
                               "hybrid_bball"};

/// The networks, on which they agree as parallel automata.
const char *const kNetworks[] = {"test_hybrid_parallel_emptycomp", "test_hybrid_parallel_twocomp1",
                                 "test_hybrid_parallel_twocomp2", "test_hybrid_parallel_threecomp",
                                 "lowpass_parallel"};

/// Checks that a model shows no difference to CORA.
void agrees(const std::string &name, bool parallel) {
    const std::string what = name + (parallel ? " parallel" : " flat");
    for (const std::string &d :
         test::compare_with_cora(test::load(name, parallel), test::reference(name, parallel))) {
        check(false, what + ": " + d);
    }
}

/// The flat automaton of a network moves as the parallel one: in every location tuple the merged
/// flow of the parallel automaton is the flow of the product. CORA fails for more than one output.
void product_agrees(const std::string &name) {
    const SpaceExModel parallel = test::load(name), flat = test::load(name, false);
    const auto &PHA = std::get<ParallelHybridAutomaton>(parallel.system);
    const auto &HA = std::get<HybridAutomaton>(flat.system);
    check(PHA.number_of_locations() == int64_t(HA.locations().size()), name + ": locations");
    check(parallel.states == flat.states, name + ": the states have one order");
    for (int64_t l = 0; l < int64_t(HA.locations().size()); ++l) {
        // the last component counts fastest in the flat automaton
        std::vector<int64_t> tuple(PHA.components().size());
        int64_t rest = l;
        for (std::size_t i = tuple.size(); i-- > 0;) {
            const auto size = int64_t(PHA.components()[i].locations().size());
            tuple[i] = rest % size;
            rest /= size;
        }
        const Location joint = PHA.location_product(tuple), &mine = HA.locations()[std::size_t(l)];
        for (int64_t k = 1; k <= 3; ++k) {
            const std::vector<double> z = test::sample_point(k, PHA.dim(), PHA.input_dim());
            check(test::same_numbers(test::values_at(test::flow_of(joint), z),
                                     test::values_at(test::flow_of(mine), z)),
                  name + ": the flow of location " + mine.name());
        }
        check(joint.transitions().size() == mine.transitions().size(),
              name + ": the transitions of location " + mine.name());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // the notes about missing flows and ignored conditions belong to the models
    set_warning_handler([](const Message &) {});
    // 1. the models of one component, as CORA builds them
    for (const char *name : kModels) {
        agrees(name, true);
        agrees(name, false);
    }
    agrees("lowpass_parallel", false);
    // 2. the networks, as parallel automata and as their product
    for (const char *name : kNetworks) {
        agrees(name, true);
        product_agrees(name);
    }
    return test::finish("spaceex2cora: the models of CORA");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
