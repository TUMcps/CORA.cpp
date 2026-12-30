// register_algorithm - an algorithm of an operation registered by name, built-in or one's own
//
// Registering gives an algorithm a name under its operation, so that it is chosen by name (from
// Python, by choices() and help()) and listed with its description and options; passing the struct
// itself, sys.reach(problem, MyEuler{...}), needs none. The operation is named by the method,
// &LinearSys::reach: the overload is picked by what the struct fits (its run or start, or the
// variant of the operation), and a struct that fits no operation does not compile; one that fits
// several overloads of the method (Linearization in NonlinearSys::reach) is registered for all.
// The operations that take an algorithm are listed once, in Operations below. The library's own
// algorithms register with the same function, one line each, in one file per operation
// (src/dynamics/<class>/algorithms/), when the registry is first used; the first is the default.
// The description is the first sentence of the struct's comment unless `doc` is given.
//
// Syntax:
//           register_algorithm<MyEuler>(&LinearSys::reach, "my_euler");
//           register_algorithm<MyEuler>(&LinearSys::reach, "my_euler", doc);
//           register_algorithm<MyEuler>(&LinearSys::reach, "my_euler", doc, replace);
//           alg = algorithm_by_name<Op>(name, options);
//           Registry<AlgorithmEntry> &registry = algorithm_registry();
//
// Inputs:
//           MyEuler - the struct of the algorithm: its options with fields(), and run or start
//           name - the name it is chosen by, letters, digits, '_', '-' and '.'
//           doc - one line: what it does; optional, default: the first sentence of its comment
//           replace - whether a taken name is replaced; optional, default: false
//           Op - an entry of Operations
//           options - the options by name (options_by_name.h)
//
// Outputs:
//           alg - the algorithm of the name for the parameter of the operation, its options set
//           registry - the algorithms of every operation, the built-in ones included
//
// See also: algorithm.h, cora/global/registry.h, cora/global/help.h, cora/global/options_by_name.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/linear_identify.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_identify.h"
#include "cora/dynamics/dynamics/algorithms/nonlinear_simulate.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_identify.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys/algorithms/linear_simulate.h"
#include "cora/dynamics/linear_sys/algorithms/linear_verify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_isconform.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_reach.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options.h"
#include "cora/global/options_by_name.h"
#include "cora/global/registry.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/specification/specification.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <typeinfo>
#include <utility>
#include <vector>

namespace cora::dynamics {
// The operations that take an algorithm -----------------------------------------------------------

/// One operation that takes an algorithm: its class, the names in the texts, the type of its
/// algorithm parameter (an Algorithm, a variant of the built-in structs, or one struct) and the
/// type of the method, by which register_algorithm picks the overload.
template <class C, const char *ClassName, const char *Name, class A, class P>
struct Operation {
    /// The class of the operation.
    using Class = C;
    /// The type of the algorithm parameter.
    using Alg = A;
    /// The type of the method.
    using Pointer = P;
    /// The name of the class in the texts.
    static constexpr const char *class_name = ClassName;
    /// The name of the operation.
    static constexpr const char *operation = Name;
};

namespace detail {

/// A const member function of C.
template <class C, class R, class... P>
using Member = R (C::*)(P...) const;

/// A static member function.
template <class R, class... P>
using Static = R (*)(P...);

/// "LinearSys", as the texts write it.
inline constexpr char cls_linear_sys[] = "LinearSys";
/// "LinearSysDT", as the texts write it.
inline constexpr char cls_linear_sys_dt[] = "LinearSysDT";
/// "NonlinearSys", as the texts write it.
inline constexpr char cls_nonlinear_sys[] = "NonlinearSys";
/// "NonlinearSysDT", as the texts write it.
inline constexpr char cls_nonlinear_sys_dt[] = "NonlinearSysDT";
/// "LinParamSys", as the texts write it.
inline constexpr char cls_lin_param_sys[] = "LinParamSys";
/// "LinProbSys", as the texts write it.
inline constexpr char cls_lin_prob_sys[] = "LinProbSys";
/// "NonlinParamSys", as the texts write it.
inline constexpr char cls_nonlin_param_sys[] = "NonlinParamSys";
/// "NonlinearARX", as the texts write it.
inline constexpr char cls_nonlinear_arx[] = "NonlinearARX";
/// "LinearARX", as the texts write it.
inline constexpr char cls_linear_arx[] = "LinearARX";
/// "NonlinDASys", as the texts write it.
inline constexpr char cls_nonlin_das_sys[] = "NonlinDASys";
/// "HybridAutomaton", as the texts write it.
inline constexpr char cls_hybrid_automaton[] = "HybridAutomaton";
/// "reach", as the texts write it.
inline constexpr char op_reach[] = "reach";
/// "simulate", as the texts write it.
inline constexpr char op_simulate[] = "simulate";
/// "simulate_random", as the texts write it.
inline constexpr char op_simulate_random[] = "simulate_random";
/// "reach_backward", as the texts write it.
inline constexpr char op_reach_backward[] = "reach_backward";
/// "verify", as the texts write it.
inline constexpr char op_verify[] = "verify";
/// "identify", as the texts write it.
inline constexpr char op_identify[] = "identify";
/// "conform", as the texts write it.
inline constexpr char op_conform[] = "conform";
/// "observe", as the texts write it.
inline constexpr char op_observe[] = "observe";
/// "isconform", as the texts write it.
inline constexpr char op_isconform[] = "isconform";

/// The specifications of a verification.
using Specs = std::vector<specification::Specification>;
/// The specifications of a hybrid verification.
using HybridSpecs = std::vector<HybridSpecification>;
/// An optional time step.
using MaybeStep = std::optional<double>;
/// A polynomial zonotope.
using PolyZ = sets::PolyZonotope;

/// The algorithm of one's own for an operation with the result R and the arguments Args.
template <class R, class... Args>
using Own = alg::Algorithm<R(Args...)>;


// The operations of each class --------------------------------------------------------------------

/// LinearSys.reach.
using LinearSysReach = Operation<
    LinearSys, cls_linear_sys, op_reach, alg::ReachOf<LinearSys>,
    Member<LinearSys, ReachSet<>, const ReachProblem<> &, const alg::ReachOf<LinearSys> &>>;
/// LinearSys.reach, from a polynomial zonotope.
using LinearSysReachPoly =
    Operation<LinearSys, cls_linear_sys, op_reach, alg::ReachOf<LinearSys, PolyZ>,
              Member<LinearSys, ReachSet<PolyZ>, const ReachProblem<PolyZ> &,
                     const alg::ReachOf<LinearSys, PolyZ> &>>;
/// LinearSys.simulate.
using LinearSysSimulate = Operation<
    LinearSys, cls_linear_sys, op_simulate, alg::LinearSimulate,
    Member<LinearSys, Trajectory, const SimulationProblem &, const alg::LinearSimulate &>>;
/// LinearSys.simulate, with an algorithm of one's own.
using LinearSysSimulateOwn =
    Operation<LinearSys, cls_linear_sys, op_simulate,
              Own<Trajectory, const LinearSys &, const SimulationProblem &>,
              Member<LinearSys, Trajectory, const SimulationProblem &,
                     const Own<Trajectory, const LinearSys &, const SimulationProblem &> &>>;
/// LinearSys.simulate_random.
using LinearSysSimulateRandom =
    Operation<LinearSys, cls_linear_sys, op_simulate_random, alg::LinearSimulateRandom,
              Member<LinearSys, Trajectory, const ReachProblem<sets::Set> &,
                     const alg::LinearSimulateRandom &, int64_t, Rng &>>;
/// LinearSys.reach_backward.
using LinearSysReachBackward = Operation<
    LinearSys, cls_linear_sys, op_reach_backward, alg::BackwardOf,
    Member<LinearSys, ReachSet<sets::Set>, const BackwardProblem &, const alg::BackwardOf &>>;
/// LinearSys.verify.
using LinearSysVerify = Operation<LinearSys, cls_linear_sys, op_verify, alg::LinearVerify,
                                  Member<LinearSys, VerifyResult, const ReachProblem<> &,
                                         const Specs &, const alg::LinearVerify &>>;
/// LinearSys.verify, with an algorithm of one's own.
using LinearSysVerifyOwn = Operation<
    LinearSys, cls_linear_sys, op_verify,
    Own<VerifyResult, const LinearSys &, const ReachProblem<> &, const Specs &>,
    Member<LinearSys, VerifyResult, const ReachProblem<> &, const Specs &,
           const Own<VerifyResult, const LinearSys &, const ReachProblem<> &, const Specs &> &>>;
/// LinearSys.identify.
using LinearSysIdentify =
    Operation<LinearSys, cls_linear_sys, op_identify, alg::LinearIdentify,
              Static<LinearSys, const Trajectory &, const alg::LinearIdentify &>>;
/// LinearSys.identify, with an algorithm of one's own.
using LinearSysIdentifyOwn =
    Operation<LinearSys, cls_linear_sys, op_identify, Own<LinearSys, const Trajectory &>,
              Static<LinearSys, const Trajectory &, const Own<LinearSys, const Trajectory &> &>>;

/// LinearSysDT.reach.
using LinearSysDTReach = Operation<
    LinearSysDT, cls_linear_sys_dt, op_reach, alg::ReachOf<LinearSysDT>,
    Member<LinearSysDT, ReachSet<>, const ReachProblem<> &, const alg::ReachOf<LinearSysDT> &>>;
/// LinearSysDT.reach, from a polynomial zonotope.
using LinearSysDTReachPoly =
    Operation<LinearSysDT, cls_linear_sys_dt, op_reach, alg::ReachOf<LinearSysDT, PolyZ>,
              Member<LinearSysDT, ReachSet<PolyZ>, const ReachProblem<PolyZ> &,
                     const alg::ReachOf<LinearSysDT, PolyZ> &>>;
/// LinearSysDT.conform.
using LinearSysDTConform = Operation<LinearSysDT, cls_linear_sys_dt, op_conform, alg::Conform,
                                     Member<LinearSysDT, ConformResult, const Trajectory &,
                                            const ReachProblem<> &, const alg::Conform &>>;
/// LinearSysDT.observe.
using LinearSysDTObserve = Operation<
    LinearSysDT, cls_linear_sys_dt, op_observe, alg::LinearObserve,
    Member<LinearSysDT, ReachSet<sets::Set>, const ObserveProblem &, const alg::LinearObserve &>>;
/// LinearSysDT.isconform.
using LinearSysDTIsconform =
    Operation<LinearSysDT, cls_linear_sys_dt, op_isconform, alg::LinearIsconform,
              Member<LinearSysDT, ConformCheck, const Trajectory &, const ReachProblem<> &,
                     const alg::LinearIsconform &, Tol>>;
/// LinearSysDT.identify.
using LinearSysDTIdentify =
    Operation<LinearSysDT, cls_linear_sys_dt, op_identify, alg::LinearIdentify,
              Static<LinearSysDT, const Trajectory &, const alg::LinearIdentify &, MaybeStep>>;

/// NonlinearSys.reach.
using NonlinearSysReach = Operation<
    NonlinearSys, cls_nonlinear_sys, op_reach, alg::ReachOf<NonlinearSys>,
    Member<NonlinearSys, ReachSet<>, const ReachProblem<> &, const alg::ReachOf<NonlinearSys> &>>;
/// NonlinearSys.reach, from a polynomial zonotope.
using NonlinearSysReachPoly =
    Operation<NonlinearSys, cls_nonlinear_sys, op_reach, alg::ReachOf<NonlinearSys, PolyZ>,
              Member<NonlinearSys, ReachSet<PolyZ>, const ReachProblem<PolyZ> &,
                     const alg::ReachOf<NonlinearSys, PolyZ> &>>;
/// NonlinearSys.reach, an inner approximation from a polytope.
using NonlinearSysReachInner =
    Operation<NonlinearSys, cls_nonlinear_sys, op_reach, alg::InnerReachOf,
              Member<NonlinearSys, ReachSet<sets::Set>, const ReachProblem<sets::Polytope> &,
                     const alg::InnerReachOf &>>;
/// NonlinearSys.simulate.
using NonlinearSysSimulate = Operation<
    NonlinearSys, cls_nonlinear_sys, op_simulate, alg::NonlinearSimulate,
    Member<NonlinearSys, Trajectory, const SimulationProblem &, const alg::NonlinearSimulate &>>;
/// NonlinearSys.simulate, with an algorithm of one's own.
using NonlinearSysSimulateOwn =
    Operation<NonlinearSys, cls_nonlinear_sys, op_simulate,
              Own<Trajectory, const NonlinearSys &, const SimulationProblem &>,
              Member<NonlinearSys, Trajectory, const SimulationProblem &,
                     const Own<Trajectory, const NonlinearSys &, const SimulationProblem &> &>>;
/// NonlinearSys.simulate_random.
using NonlinearSysSimulateRandom =
    Operation<NonlinearSys, cls_nonlinear_sys, op_simulate_random, alg::NonlinearSimulateRandom,
              Member<NonlinearSys, Trajectory, const ReachProblem<sets::Set> &,
                     const alg::NonlinearSimulateRandom &, int64_t, Rng &>>;
/// NonlinearSys.identify.
using NonlinearSysIdentify =
    Operation<NonlinearSys, cls_nonlinear_sys, op_identify, alg::NonlinearIdentify,
              Static<NonlinearSys, const Trajectory &, const alg::NonlinearIdentify &,
                     const IdentifyBasis &>>;

/// NonlinearSysDT.reach.
using NonlinearSysDTReach =
    Operation<NonlinearSysDT, cls_nonlinear_sys_dt, op_reach, alg::ReachOf<NonlinearSysDT>,
              Member<NonlinearSysDT, ReachSet<>, const ReachProblem<> &,
                     const alg::ReachOf<NonlinearSysDT> &>>;
/// NonlinearSysDT.reach, from a polynomial zonotope.
using NonlinearSysDTReachPoly =
    Operation<NonlinearSysDT, cls_nonlinear_sys_dt, op_reach, alg::ReachOf<NonlinearSysDT, PolyZ>,
              Member<NonlinearSysDT, ReachSet<PolyZ>, const ReachProblem<PolyZ> &,
                     const alg::ReachOf<NonlinearSysDT, PolyZ> &>>;
/// NonlinearSysDT.conform.
using NonlinearSysDTConform =
    Operation<NonlinearSysDT, cls_nonlinear_sys_dt, op_conform, alg::Conform,
              Member<NonlinearSysDT, ConformResult, const Trajectory &, const ReachProblem<> &,
                     const alg::Conform &>>;
/// NonlinearSysDT.identify.
using NonlinearSysDTIdentify =
    Operation<NonlinearSysDT, cls_nonlinear_sys_dt, op_identify, alg::NonlinearIdentify,
              Static<NonlinearSysDT, const Trajectory &, const alg::NonlinearIdentify &,
                     const IdentifyBasis &, MaybeStep>>;

/// LinParamSys.reach.
using LinParamSysReach = Operation<
    LinParamSys, cls_lin_param_sys, op_reach, alg::ReachOf<LinParamSys>,
    Member<LinParamSys, ReachSet<>, const ReachProblem<> &, const alg::ReachOf<LinParamSys> &>>;

/// LinProbSys.reach.
using LinProbSysReach = Operation<
    LinProbSys, cls_lin_prob_sys, op_reach, alg::ReachOf<LinProbSys, sets::ProbZonotope>,
    Member<LinProbSys, ReachSet<sets::ProbZonotope>, const ReachProblem<sets::ProbZonotope> &,
           const alg::ReachOf<LinProbSys, sets::ProbZonotope> &>>;

/// NonlinParamSys.reach.
using NonlinParamSysReach =
    Operation<NonlinParamSys, cls_nonlin_param_sys, op_reach, alg::ReachOf<NonlinParamSys>,
              Member<NonlinParamSys, ReachSet<>, const ReachProblem<> &,
                     const alg::ReachOf<NonlinParamSys> &>>;

/// NonlinearARX.reach.
using NonlinearARXReach = Operation<
    NonlinearARX, cls_nonlinear_arx, op_reach, alg::ReachOf<NonlinearARX>,
    Member<NonlinearARX, ReachSet<>, const ReachProblem<> &, const alg::ReachOf<NonlinearARX> &>>;
/// NonlinearARX.conform.
using NonlinearARXConform = Operation<NonlinearARX, cls_nonlinear_arx, op_conform, alg::Conform,
                                      Member<NonlinearARX, ConformResult, const Trajectory &,
                                             const ReachProblem<> &, const alg::Conform &>>;
/// NonlinearARX.identify.
using NonlinearARXIdentify =
    Operation<NonlinearARX, cls_nonlinear_arx, op_identify, alg::NonlinearIdentify,
              Static<NonlinearARX, const Trajectory &, const alg::NonlinearIdentify &, int64_t,
                     const IdentifyBasis &, MaybeStep>>;

/// LinearARX.conform.
using LinearARXConform = Operation<LinearARX, cls_linear_arx, op_conform, alg::Conform,
                                   Member<LinearARX, ConformResult, const Trajectory &,
                                          const ReachProblem<> &, const alg::Conform &>>;
/// LinearARX.identify.
using LinearARXIdentify = Operation<
    LinearARX, cls_linear_arx, op_identify, alg::LinearIdentify,
    Static<LinearARX, const Trajectory &, const alg::LinearIdentify &, int64_t, MaybeStep>>;

/// NonlinDASys.reach.
using NonlinDASysReach = Operation<NonlinDASys, cls_nonlin_das_sys, op_reach, alg::DaeReachOf,
                                   Member<NonlinDASys, ReachSet<>, const ReachProblem<> &,
                                          const alg::DaeReachOf &, const DaeDecomposition *>>;
/// NonlinDASys.simulate.
using NonlinDASysSimulate =
    Operation<NonlinDASys, cls_nonlin_das_sys, op_simulate, alg::NonlinearSimulate,
              Member<NonlinDASys, Trajectory, const Tensor &, const Tensor &, const Tensor &,
                     double, const alg::NonlinearSimulate &>>;


// The operations of the hybrid automata -----------------------------------------------------------

/// HybridAutomaton.reach.
using HybridAutomatonReach =
    Operation<HybridAutomaton, cls_hybrid_automaton, op_reach, alg::HybridReach,
              Member<HybridAutomaton, HybridReachSet, const HybridReachProblem &,
                     const alg::HybridReach &, const HybridSpecs &>>;
/// HybridAutomaton.identify.
using HybridAutomatonIdentify =
    Operation<HybridAutomaton, cls_hybrid_automaton, op_identify, alg::HybridIdentify,
              Static<HybridAutomaton, const Trajectory &, const alg::HybridIdentify &>>;

} // namespace detail

/// The operations of the list by their names, op::LinearSysReach.
namespace op = detail;

/// Every operation that takes an algorithm; a new one is added here (a CI check compares the list
/// with the headers).
using Operations =
    std::tuple<op::LinearSysReach, op::LinearSysReachPoly, op::LinearSysSimulate,
               op::LinearSysSimulateOwn, op::LinearSysSimulateRandom, op::LinearSysReachBackward,
               op::LinearSysVerify, op::LinearSysVerifyOwn, op::LinearSysIdentify,
               op::LinearSysIdentifyOwn, op::LinearSysDTReach, op::LinearSysDTReachPoly,
               op::LinearSysDTConform, op::LinearSysDTIsconform, op::LinearSysDTObserve,
               op::LinearSysDTIdentify, op::NonlinearSysReach, op::NonlinearSysReachPoly,
               op::NonlinearSysReachInner, op::NonlinearSysSimulate, op::NonlinearSysSimulateOwn,
               op::NonlinearSysSimulateRandom, op::NonlinearSysIdentify, op::NonlinearSysDTReach,
               op::NonlinearSysDTReachPoly, op::NonlinearSysDTConform, op::NonlinearSysDTIdentify,
               op::LinParamSysReach, op::LinProbSysReach, op::NonlinParamSysReach,
               op::NonlinearARXReach, op::NonlinearARXConform, op::NonlinearARXIdentify,
               op::LinearARXConform, op::LinearARXIdentify, op::NonlinDASysReach,
               op::NonlinDASysSimulate, op::HybridAutomatonReach, op::HybridAutomatonIdentify>;


// The registry ------------------------------------------------------------------------------------

/// The factory of an algorithm parameter of type Alg from options given by name.
template <class Alg>
using AlgorithmFactory = std::function<Alg(const Options &)>;

/// One registered algorithm: a factory for each overload of the operation it fits, by the type of
/// the algorithm parameter.
struct AlgorithmEntry {
    /// The factories, each an AlgorithmFactory<Alg> without its type, with the type of Alg.
    std::vector<std::pair<std::type_index, std::shared_ptr<const void>>> factories;
    /// An algorithm written in another language (Python): its function, null for one of C++.
    std::shared_ptr<const void> script;

    /// The factory for the parameter type Alg; null if the algorithm does not fit that overload.
    template <class Alg>
    const AlgorithmFactory<Alg> *factory() const {
        for (const auto &[type, f] : factories) {
            if (type == std::type_index(typeid(Alg))) {
                return static_cast<const AlgorithmFactory<Alg> *>(f.get());
            }
        }
        return nullptr;
    }
};

/// The algorithms of every operation, the built-in ones registered on the first call.
Registry<AlgorithmEntry> &algorithm_registry();

/// The owner of an operation of the list, LinearSys.reach.
template <class Op>
Owner owner_of() {
    return Owner{typeid(typename Op::Class), Op::class_name, Op::operation};
}


// How a struct is registered ----------------------------------------------------------------------

namespace detail {

/// Adds an entry: built in while the library registers its own (see the file's description).
void register_entry(const Owner &owner, const std::string &name, AlgorithmEntry entry,
                    const MethodDoc &doc, bool replace);

/// The name of a type as a text shows it, without namespaces: "Standard".
std::string type_label(const std::type_info &type);

/// The first sentence of the comment of a declaration, by its qualified name; "" if none.
std::string first_sentence(const std::string &qualified);

/// "file.cpp:12": where a registration stands, without the folders of the build machine.
std::string source_of(const std::source_location &where);

/// How a C++ call writes the struct A: its call constant if it has one, else its type name.
template <class A>
std::string call_of_struct() {
    if constexpr (requires { A::call; }) {
        return A::call;
    } else {
        return type_label(typeid(A));
    }
}

/// Raises Error::wrong_value: the algorithm of the name does not fit this overload.
[[noreturn]] void refuse_overload(const Owner &owner, const std::string &name);

/// Whether X and Y are the same method (the same class and operation).
template <class X, class Y>
constexpr bool same_method() {
    if constexpr (!std::is_same_v<typename X::Class, typename Y::Class>) {
        return false;
    } else {
        return std::string_view(X::operation) == std::string_view(Y::operation);
    }
}

/// Whether the struct A fits the operation Op.
template <class A, class Op>
inline constexpr bool fits = std::is_constructible_v<typename Op::Alg, A>;

/// The I-th operation of the list.
template <std::size_t I>
using OperationAt = std::tuple_element_t<I, Operations>;

/// Whether the I-th operation is the first that A fits among the overloads of its method.
template <class A, std::size_t I, std::size_t... J>
constexpr bool first_fit(std::index_sequence<J...>) {
    return fits<A, OperationAt<I>> &&
           !((J < I && fits<A, OperationAt<J>> && same_method<OperationAt<J>, OperationAt<I>>()) ||
             ...);
}

/// The entry of A: a factory for each overload of the method of Op that A fits.
template <class A, class Op, std::size_t... J>
AlgorithmEntry entry_of(const std::string &label, std::index_sequence<J...>) {
    AlgorithmEntry entry;
    (([&] {
         using Other = OperationAt<J>;
         if constexpr (same_method<Other, Op>() && fits<A, Other>) {
             using Alg = typename Other::Alg;
             const AlgorithmFactory<Alg> make = [label](const Options &options) {
                 return Alg(from_options<A>(options, label));
             };
             entry.factories.emplace_back(typeid(Alg),
                                          std::make_shared<const AlgorithmFactory<Alg>>(make));
         }
     }()),
     ...);
    return entry;
}

/// The call of register_algorithm for the overloads of one method: on for the first operation of
/// a method that A fits, off (a call nothing converts to) for the others.
template <class A, class Op, bool On>
struct Caller {
    /// Registers A under `name` for the method of Op (every overload it fits).
    void operator()(typename Op::Pointer /*method*/, const std::string &name,
                    const std::string &doc = "", bool replace = false,
                    std::source_location where = std::source_location::current()) const {
        const Owner owner = owner_of<Op>();
        const std::string label = "alg '" + name + "'";
        const std::string description = doc.empty() ? first_sentence(type_label(typeid(A))) : doc;
        register_entry(
            owner, name,
            entry_of<A, Op>(label, std::make_index_sequence<std::tuple_size_v<Operations>>()),
            MethodDoc{description, describe_fields<A>(), source_of(where), "C++",
                      call_of_struct<A>(), ""},
            replace);
    }
};

/// A call that no argument converts to.
template <class A, class Op>
struct Caller<A, Op, false> {
    /// The argument no call has.
    struct Never {};
    /// Never chosen.
    void operator()(Never) const {}
};

/// The calls of register_algorithm<A>, one per method that A fits.
template <class A, class Indices>
struct Registrar;

/// The calls for the operations of the list.
template <class A, std::size_t... I>
struct Registrar<A, std::index_sequence<I...>>
    : Caller<A, OperationAt<I>,
             first_fit<A, I>(std::make_index_sequence<std::tuple_size_v<Operations>>())>... {
    static_assert((fits<A, OperationAt<I>> || ...),
                  "register_algorithm: the struct is no algorithm of any operation: it needs "
                  "fields() and run or start for the arguments of the operation");
    using Caller<
        A, OperationAt<I>,
        first_fit<A, I>(std::make_index_sequence<std::tuple_size_v<Operations>>())>::operator()...;
};

/// Calls `call` with the algorithm of the entry, made by the factory of the first of Op, Rest that
/// it has; refuses the name if it has none (an algorithm of Python, or of other arguments).
template <class Op, class... Rest, class Call>
decltype(auto) call_first(const Owner &owner, const std::string &name, const AlgorithmEntry &entry,
                          const Options &options, const Call &call) {
    if (const AlgorithmFactory<typename Op::Alg> *make = entry.factory<typename Op::Alg>()) {
        return call((*make)(options));
    }
    if constexpr (sizeof...(Rest) > 0) {
        return call_first<Rest...>(owner, name, entry, options, call);
    } else {
        refuse_overload(owner, name);
    }
}

} // namespace detail


// The registration and the lookup by name ---------------------------------------------------------

/// Registers the struct A as an algorithm of a method: register_algorithm<A>(&LinearSys::reach,
/// "name"), optionally with a one-line description and replace.
template <class A>
inline constexpr detail::Registrar<A, std::make_index_sequence<std::tuple_size_v<Operations>>>
    register_algorithm{};

/// The algorithm of `name` for the parameter of the operation Op, with the options set; an
/// unknown name or option raises Error::wrong_value with the names there are.
template <class Op>
typename Op::Alg algorithm_by_name(const std::string &name, const Options &options = {}) {
    // 1. the entry of the name, for this class or one of its bases; the messages name the call
    const Owner owner = owner_of<Op>();
    const std::string called = owner.name();
    const cora::detail::NamedCall named(called.c_str());
    const AlgorithmEntry entry = algorithm_registry().find(owner, name);
    // 2. its factory for this overload
    const AlgorithmFactory<typename Op::Alg> *make = entry.factory<typename Op::Alg>();
    if (make == nullptr) {
        detail::refuse_overload(owner, name);
    }
    // 3. result: the algorithm with the options
    return (*make)(options);
}

/// Calls `call` with the algorithm of `name` and its options, made for the first of the operations
/// Ops that it fits (the built-in variant, then one's own): the overloads that take an algorithm by
/// name. An unknown name or option raises Error::wrong_value with the names there are.
template <class... Ops, class Call>
decltype(auto) call_by_name(std::string_view name, const Options &options, const Call &call) {
    // 1. the entry of the name, for this class or one of its bases; the messages name the call
    using First = std::tuple_element_t<0, std::tuple<Ops...>>;
    const Owner owner = owner_of<First>();
    const std::string called = owner.name();
    const cora::detail::NamedCall named(called.c_str());
    const AlgorithmEntry entry = algorithm_registry().find(owner, std::string(name));
    // 2. result: the operation with the algorithm of the first operation that has a factory
    return detail::call_first<Ops...>(owner, std::string(name), entry, options, call);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
