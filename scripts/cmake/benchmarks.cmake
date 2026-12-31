# benchmarks - the ARCH-COMP AFF benchmarks (examples/cpp/benchmarks), one program per family
#
# Included by CMakeLists.txt; the variables and functions are its.

# Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
# Written:       30-September-2026
# Last update:   22-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

# ------------------------------------------ benchmarks --------------------------------------------
# Each program reaches or verifies the instances of its family and prints the line of MATLAB CORA's
# benchmark_*.m; its exit code counts the verdicts that differ from MATLAB CORA's. Every instance is a
# test of the label `benchmark` (nightly only, generous timeout); every instance of at most about 5 s
# is also an `example` test, which the merge queue runs, so that no such verdict is lost unnoticed.

file(GLOB benchmark_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/examples/cpp/benchmarks/benchmark_*.cpp")
foreach(source IN LISTS benchmark_sources)
  get_filename_component(name "${source}" NAME_WE)
  cora_executable(${name} "${source}" "benchmarks")
  target_include_directories(${name} PRIVATE "${CMAKE_SOURCE_DIR}/examples/cpp/benchmarks")
  target_compile_definitions(${name} PRIVATE
    "CORACPP_BENCHMARK_DATA=\"${CMAKE_SOURCE_DIR}/examples/data/benchmarks\"")
endforeach()

# the instances of each program
set(benchmark_instances_benchmark_linear_verify_arch23_rand RAND01 RAND02)
set(benchmark_instances_benchmark_linear_verify_arch26_rnd RND01 RND02 RND03 RND04 RND05 RND06)
# the instances of each benchmark program (the label `benchmark` has one test per instance)
set(benchmark_instances_benchmark_linear_verify_fast_arch23_beam CBC01 CBC02 CBC03 CBF01 CBF02 CBF03)
set(benchmark_instances_benchmark_linear_verify_fast_arch23_heat3d HEAT01 HEAT02)
set(benchmark_instances_benchmark_linear_verify_fast_arch23_iss
    ISSF01_ISU01 ISSC01_ISS02 ISSC01_ISU02 ISSF01_ISS01)
set(benchmark_instances_benchmark_hybrid_reach_arch23_rendezvous
    SRA01 SRA02 SRA03 SRA04 SRA05 SRA06 SRA07 SRA08 SRNA01 SRU01 SRU02)
set(benchmark_instances_benchmark_hybrid_reach_arch23_gearbox GRBX01 GRBX02)
set(benchmark_instances_benchmark_hybrid_reach_arch23_powertrain DTN01 DTN02 DTN03 DTN04 DTN05 DTN06)
set(benchmark_instances_benchmark_hybrid_reach_arch23_brake BRKDC01 BRKNC01 BRKNP01 BRKNC01-sampled
    BRKNP01-sampled)
set(benchmark_instances_benchmark_linear_param_reach_arch23_platoon
    PLAD01_BND42 PLAA01_BND42 PLAA01_BND50 PLAD01_BND30 PLAN01)
set(benchmark_instances_benchmark_linear_reach_arch23_heat3d HEAT03 HEAT04)
# the nonlinear and neural-network benchmarks
set(benchmark_instances_benchmark_nonlinear_reach_arch23_trafficscenario TRAF22)
set(benchmark_instances_benchmark_hybrid_reach_arch23_spacecraft SPRE22)
set(benchmark_instances_benchmark_nonlinear_reach_arch23_robertson ROBE25_1 ROBE25_2 ROBE25_3)
set(benchmark_instances_benchmark_hybrid_reach_arch23_vanderpol CVDP23)
set(benchmark_instances_benchmark_hybrid_reach_arch23_lotkavolterra LOVO25 LOVO25-script)
set(benchmark_instances_benchmark_nonlinear_reach_arch23_laubloomis LALO20_W001 LALO20_W005 LALO20_W01)
set(benchmark_instances_benchmark_nonlinear_das_reach_arch23_powersystem TSPS25)
set(benchmark_instances_benchmark_neur_net_contr_reach_unicycle Unicycle-reach Unicycle-reach-disturbance)
set(benchmark_instances_benchmark_neur_net_contr_reach_acc ACC-safe-distance)
set(benchmark_instances_benchmark_neur_net_contr_reach_tora TORA-remain)
set(benchmark_instances_benchmark_neur_net_contr_reach_tora_heterogeneous_tanh TORA-reach-tanh)
set(benchmark_instances_benchmark_neur_net_contr_reach_tora_heterogeneous_sigmoid TORA-reach-sigmoid)
set(benchmark_instances_benchmark_neur_net_contr_reach_single_pendulum Single_Pendulum-reach)
# the controllers of the pendulums, the aircraft, the quadrotor and the spacecraft
set(benchmark_instances_benchmark_neur_net_contr_reach_double_pendulum_less_robust
    Double_Pendulum-less-robust-script Double_Pendulum-less-robust)
set(benchmark_instances_benchmark_neur_net_contr_reach_double_pendulum_more_robust Double_Pendulum-more-robust)
set(benchmark_instances_benchmark_neur_net_contr_reach_airplane Airplane-continuous)
set(benchmark_instances_benchmark_neur_net_contr_reach_vcas
    VCAS-middle-19.5 VCAS-middle-22.5 VCAS-middle-25.5 VCAS-middle-28.5
    VCAS-worst-19.5 VCAS-worst-22.5 VCAS-worst-25.5 VCAS-worst-28.5)
set(benchmark_instances_benchmark_neur_net_contr_reach_attitude_control Attitude_Control-avoid)
set(benchmark_instances_benchmark_neur_net_contr_reach_quad QUAD-reach)
set(benchmark_instances_benchmark_neur_net_contr_reach_spacecraft_docking
    Docking-constraint Docking-constraint-polygon)
set(benchmark_instances_benchmark_neur_net_contr_reach_nav NAV-robust NAV-standard)
set(benchmark_instances_benchmark_neur_net_contr_reach_cart_pole CartPole-reach CartPole-reach-report)
# the instances that take more than about 5 s: every other one is a smoke test as well
set(benchmark_slow_instances
    BRKNP01-sampled DTN04 DTN05 DTN06 SRA07 SRA08 SRU02 CVDP23 PLAA01_BND42 PLAA01_BND50 PLAN01
    HEAT04 RND03 RND05 RND06 CBC03 CBF03 CartPole-reach-report Double_Pendulum-less-robust TSPS25
    LALO20_W005 LALO20_W01 ROBE25_1 ROBE25_2 ROBE25_3 Docking-constraint-polygon)
# seconds per instance; the preset `coverage` (-O0, counters) is far slower
set(benchmark_timeout 3600)
if(CMAKE_CXX_FLAGS_RELEASE MATCHES "-O0")
  set(benchmark_timeout 86400)
endif()
foreach(source IN LISTS benchmark_sources)
  get_filename_component(name "${source}" NAME_WE)
  foreach(instance IN LISTS benchmark_instances_${name})
    cora_add_test(benchmark/${instance} benchmark COMMAND ${name} ${instance})
    # exit 77: the instance keeps every set and needs more memory than the machine has (benchmark_run.h)
    set_tests_properties(benchmark/${instance} PROPERTIES TIMEOUT ${benchmark_timeout} SKIP_RETURN_CODE 77)
    if(NOT instance IN_LIST benchmark_slow_instances)
      cora_add_test(examples/benchmark_${instance} example COMMAND ${name} ${instance})
    endif()
  endforeach()
endforeach()

# One verdict per family asked of the CORALean oracle at a sound dtype (benchmark_sound_verdict_arch23): a
# family the oracle cannot serve exits 77, which ctest reports as skipped. The label is `benchmark` (nightly).
foreach(family IN ITEMS linear hybrid nonlinear)
  cora_add_test(sound_verdict/${family} benchmark COMMAND benchmark_sound_verdict_arch23 ${family})
  set_tests_properties(sound_verdict/${family} PROPERTIES TIMEOUT 3600 SKIP_RETURN_CODE 77)
  cora_run_environment(sound_verdict/${family})
endforeach()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
