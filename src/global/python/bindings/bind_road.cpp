// bind_road - the Python binding of roads and of the probabilistic occupancy on them
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/car_model.h"
#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/dynamics/road/scenario.h"
#include "cora/global/tensor/tensor.h"
#include "global/python/bindings/bindings.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A tensor member of a result as an array; None if there is none.
template <class T, Tensor T::*Member>
py::object aux_member(const T &result) {
    const Tensor &t = result.*Member;
    return t.defined() ? values(t) : py::object(py::none());
}

/// A road from arrays.
Road aux_road(double width, double segment_length, int64_t nr_of_deviations,
              const py::object &points, const py::object &angles) {
    if (points.is_none() != angles.is_none()) {
        CORA_FAIL(Error::wrong_value, "give the points and the angles together");
    }
    if (points.is_none()) {
        return {width, segment_length, nr_of_deviations};
    }
    return {width, segment_length, nr_of_deviations, tensor_of(points, "the points"),
            tensor_of(angles, "the angles")};
}

py::object aux_points(const Road &R) { return values(R.points()); }

py::object aux_angles(const Road &R) { return values(R.angles()); }

Road aux_create_path(const Road &R, const py::object &start,
                     const std::vector<double> &delta_angles, const std::vector<int64_t> &steps,
                     std::optional<double> segment_length) {
    return R.create_path(tensor_of(start, "start"), delta_angles, steps, segment_length);
}

Road aux_create_path_along(const Road &R, const py::object &x, const py::object &y) {
    return R.create_path_along(tensor_of(x, "x"), tensor_of(y, "y"));
}

/// deviation_probability: a number of runs, else the lane change probabilities.
DeviationProbability aux_deviation_probability(const Road &R, const py::object &lane_change) {
    if (py::isinstance<py::int_>(lane_change)) {
        return R.deviation_probability(py::cast<int64_t>(lane_change));
    }
    return R.deviation_probability(tensor_of(lane_change, "lane_change"));
}

double aux_intersection_probability(const Road &R, const Road &other, const py::object &p1,
                                    const py::object &p2, const py::object &dev1,
                                    const py::object &dev2, const IntersectionDatabase &database,
                                    const std::string &type) {
    return R.intersection_probability(other, tensor_of(p1, "p1"), tensor_of(p2, "p2"),
                                      tensor_of(dev1, "dev1"), tensor_of(dev2, "dev2"), database,
                                      type);
}

py::object aux_segment_centers(const Road &R, const std::vector<int64_t> &segments,
                               const std::optional<std::vector<int64_t>> &deviations) {
    return values(deviations ? R.segment_centers(segments, *deviations)
                             : R.segment_centers(segments));
}

py::tuple aux_segment_pose(const Road &R, int64_t segment, int64_t deviation) {
    const auto [center, angle] = R.segment_pose(segment, deviation);
    return py::make_tuple(values(center), angle);
}

double aux_probability(const IntersectionDatabase &D, const py::object &pos1, double angle1,
                       const py::object &pos2, double angle2, bool bicycle) {
    return D.probability(tensor_of(pos1, "pos1"), angle1, tensor_of(pos2, "pos2"), angle2, bicycle);
}

/// The sizes of a database from keywords of the same names.
IntersectionDatabase aux_intersection_database(const py::kwargs &kwargs) {
    IntersectionParameters p;
    const py::object record = py::cast(p);
    for (const auto &[key, value] : kwargs) {
        if (!py::hasattr(record, key)) {
            CORA_FAIL(Error::wrong_value, "unknown size " + py::cast<std::string>(key));
        }
        py::setattr(record, key, value);
    }
    return intersection_database(py::cast<IntersectionParameters>(record));
}

Car aux_car(const Road &road, const py::object &position, const py::object &deviation) {
    return {road, tensor_of(position, "the position probabilities"),
            tensor_of(deviation, "the deviation probabilities")};
}

py::object aux_crash_probability(const Car &car1, const Car &car2,
                                 const IntersectionDatabase &database, const std::string &type) {
    return values(crash_probability(car1, car2, database, type));
}

Rectangle aux_rectangle(double width, double height, double orientation,
                        const std::array<double, 2> &position) {
    return {width, height, orientation, position};
}

py::object aux_vertices(const Rectangle &body) { return values(body.vertices()); }

py::object aux_rot2d(double theta, const py::object &points) {
    return values(rot2d(theta, tensor_of(points, "the points")));
}

bool aux_crash_check(const py::object &follower, const py::object &leader, double follower_input,
                     double leader_input, double horizon) {
    return crash_check(tensor_of(follower, "the follower"), tensor_of(leader, "the leader"),
                       follower_input, leader_input, horizon);
}

py::object aux_interaction(const Partition &states, const Partition &inputs, double horizon) {
    return values(interaction(states, inputs, horizon));
}

py::object aux_convert(const py::object &blocks) {
    return values(convert_interaction_matrix(tensor_of(blocks, "the blocks")));
}

py::object aux_vehicle_body(const Partition &old_cells, const Partition &new_cells, double stretch,
                            const py::object &probabilities) {
    return values(vehicle_body_distribution(old_cells, new_cells, stretch,
                                            tensor_of(probabilities, "the probabilities")));
}

/// The sizes of a database, which intersection_database sets by name.
void aux_bind_parameters(py::module_ &m) {
    using P = IntersectionParameters;
    py::class_<P>(m, "IntersectionParameters", docs::IntersectionParameters)
        .def(py::init<>())
        .def_readwrite("segment_length", &P::segment_length,
                       docs::IntersectionParameters_segment_length)
        .def_readwrite("center_width", &P::center_width, docs::IntersectionParameters_center_width)
        .def_readwrite("deviation_segments", &P::deviation_segments,
                       docs::IntersectionParameters_deviation_segments)
        .def_readwrite("ego_segment_length", &P::ego_segment_length,
                       docs::IntersectionParameters_ego_segment_length)
        .def_readwrite("ego_segment_width", &P::ego_segment_width,
                       docs::IntersectionParameters_ego_segment_width)
        .def_readwrite("car_length", &P::car_length, docs::IntersectionParameters_car_length)
        .def_readwrite("car_width", &P::car_width, docs::IntersectionParameters_car_width)
        .def_readwrite("bicycle_length", &P::bicycle_length,
                       docs::IntersectionParameters_bicycle_length)
        .def_readwrite("bicycle_width", &P::bicycle_width,
                       docs::IntersectionParameters_bicycle_width)
        .def_readwrite("nr_of_x_segments", &P::nr_of_x_segments,
                       docs::IntersectionParameters_nr_of_x_segments)
        .def_readwrite("nr_of_y_segments", &P::nr_of_y_segments,
                       docs::IntersectionParameters_nr_of_y_segments)
        .def_readwrite("nr_of_angle_segments", &P::nr_of_angle_segments,
                       docs::IntersectionParameters_nr_of_angle_segments);
}

/// The tables of the database.
void aux_bind_database(py::module_ &m) {
    using D = IntersectionDatabase;
    py::class_<D>(m, "IntersectionDatabase", docs::IntersectionDatabase)
        .def_property_readonly("car", &aux_member<D, &D::car>, docs::IntersectionDatabase_car)
        .def_property_readonly("bicycle", &aux_member<D, &D::bicycle>,
                               docs::IntersectionDatabase_bicycle)
        .def_readonly("angle_step", &D::angle_step, docs::IntersectionDatabase_angle_step)
        .def_readonly("x_step", &D::x_step, docs::IntersectionDatabase_x_step)
        .def_readonly("y_step", &D::y_step, docs::IntersectionDatabase_y_step)
        .def_readonly("r_car", &D::r_car, docs::IntersectionDatabase_r_car)
        .def_readonly("r_bicycle", &D::r_bicycle, docs::IntersectionDatabase_r_bicycle)
        .def_readonly("r_ego", &D::r_ego, docs::IntersectionDatabase_r_ego)
        .def_readonly("r_comb_car", &D::r_comb_car, docs::IntersectionDatabase_r_comb_car)
        .def_readonly("r_comb_bicycle", &D::r_comb_bicycle,
                      docs::IntersectionDatabase_r_comb_bicycle)
        .def("probability", &aux_probability, py::arg("pos1"), py::arg("angle1"), py::arg("pos2"),
             py::arg("angle2"), py::arg("bicycle") = false, docs::IntersectionDatabase_probability);
    m.def("intersection_database", &aux_intersection_database, docs::intersection_database);
}

/// The road and the deviation probabilities.
void aux_bind_road(py::module_ &m) {
    using Q = DeviationProbability;
    py::class_<Q>(m, "DeviationProbability", docs::DeviationProbability)
        .def_property_readonly("left", &aux_member<Q, &Q::left>, docs::DeviationProbability_left)
        .def_property_readonly("displayed_left", &aux_member<Q, &Q::displayed_left>,
                               docs::DeviationProbability_displayed_left)
        .def_property_readonly("right", &aux_member<Q, &Q::right>, docs::DeviationProbability_right)
        .def_property_readonly("displayed_right", &aux_member<Q, &Q::displayed_right>,
                               docs::DeviationProbability_displayed_right);
    py::class_<Road> cls(m, "Road", docs::Road);
    cls.def(py::init(&aux_road), py::arg("width"), py::arg("segment_length"),
            py::arg("nr_of_deviations"), py::arg("points") = py::none(),
            py::arg("angles") = py::none(), docs::Road_Road_double_double_int64t)
        .def_property_readonly("width", &Road::width, docs::Road_width)
        .def_property_readonly("segment_length", &Road::segment_length, docs::Road_segment_length)
        .def_property_readonly("nr_of_deviations", &Road::nr_of_deviations,
                               docs::Road_nr_of_deviations)
        .def_property_readonly("nr_of_segments", &Road::nr_of_segments, docs::Road_nr_of_segments)
        .def_property_readonly("points", &aux_points, docs::Road_points)
        .def_property_readonly("angles", &aux_angles, docs::Road_angles)
        .def("create_path", &aux_create_path, py::arg("start"), py::arg("delta_angles"),
             py::arg("steps"), py::arg("segment_length") = py::none(), docs::Road_create_path)
        .def("create_path_along", &aux_create_path_along, py::arg("x"), py::arg("y"),
             docs::Road_create_path_along)
        .def("deviation_probability", &aux_deviation_probability, py::arg("lane_change"),
             docs::Road_deviation_probability_int64t)
        .def("intersection_probability", &aux_intersection_probability, py::arg("other"),
             py::arg("p1"), py::arg("p2"), py::arg("dev1"), py::arg("dev2"), py::arg("database"),
             py::arg("type") = "car", docs::Road_intersection_probability)
        .def("segment_centers", &aux_segment_centers, py::arg("segments"),
             py::arg("deviations") = py::none(), docs::Road_segment_centers_vectorint64t)
        .def("segment_pose", &aux_segment_pose, py::arg("segment"), py::arg("deviation"),
             docs::Road_segment_pose)
        .def("segment_polytope", &Road::segment_polytope, py::arg("segment"), py::arg("deviation"),
             docs::Road_segment_polytope)
        .def("display", &Road::display, docs::Road_display);
    def_display(cls);
}

/// The vehicles and their interaction.
void aux_bind_occupancy(py::module_ &m) {
    py::class_<Car>(m, "Car", docs::Car)
        .def(py::init(&aux_car), py::arg("road"), py::arg("position_probability"),
             py::arg("deviation_probability"), docs::Car)
        .def_readonly("road", &Car::road, docs::Car_road)
        .def_property_readonly("position_probability", &aux_member<Car, &Car::position_probability>,
                               docs::Car_position_probability)
        .def_property_readonly("deviation_probability",
                               &aux_member<Car, &Car::deviation_probability>,
                               docs::Car_deviation_probability);
    py::class_<Rectangle>(m, "Rectangle", docs::Rectangle)
        .def(py::init(&aux_rectangle), py::arg("width"), py::arg("height"),
             py::arg("orientation") = 0.0, py::arg("position") = std::array<double, 2>{0.0, 0.0},
             docs::Rectangle)
        .def_readonly("width", &Rectangle::width, docs::Rectangle_width)
        .def_readonly("height", &Rectangle::height, docs::Rectangle_height)
        .def_readonly("orientation", &Rectangle::orientation, docs::Rectangle_orientation)
        .def_readonly("position", &Rectangle::position, docs::Rectangle_position)
        .def("vertices", &aux_vertices, docs::Rectangle_vertices)
        .def("radius", &Rectangle::radius, docs::Rectangle_radius)
        .def("is_intersecting", &Rectangle::is_intersecting, py::arg("other"),
             docs::Rectangle_is_intersecting);
    m.def("crash_probability", &aux_crash_probability, py::arg("car1"), py::arg("car2"),
          py::arg("database"), py::arg("type") = "car", docs::crash_probability);
    m.def("rot2d", &aux_rot2d, py::arg("theta"), py::arg("points"), docs::rot2d);
    m.def("crash_check", &aux_crash_check, py::arg("follower"), py::arg("leader"),
          py::arg("follower_input"), py::arg("leader_input"), py::arg("horizon"),
          docs::crash_check);
    m.def("interaction", &aux_interaction, py::arg("states"), py::arg("inputs"), py::arg("horizon"),
          docs::interaction);
    m.def("convert_interaction_matrix", &aux_convert, py::arg("blocks"),
          docs::convert_interaction_matrix);
    m.def("vehicle_body_distribution", &aux_vehicle_body, py::arg("old_cells"),
          py::arg("new_cells"), py::arg("stretch"), py::arg("probabilities"),
          docs::vehicle_body_distribution);
}

/// car_reach_reach for Python: the step of the reachable sets, default: that of the model.
MarkovChain aux_car_reach_reach(const CarModel &model, std::optional<double> time_step) {
    if (!time_step) {
        return car_reach_reach(model);
    }
    return car_reach_reach(model, alg::HybridReach(alg::HybridStandard{.time_step = {*time_step}}));
}

/// The models of a car and the chains that abstract them.
void aux_bind_car_model(py::module_ &m) {
    using P = CarParameters;
    py::class_<P>(m, "CarParameters", docs::CarParameters)
        .def(py::init<>(), docs::CarParameters)
        .def_static("bicycle", &P::bicycle, docs::CarParameters_bicycle)
        .def_static("bicycle", &P::bicycle, docs::CarParameters_bicycle)
        .def_readwrite("segment_length", &P::segment_length, docs::CarParameters_segment_length)
        .def_readwrite("position_segments", &P::position_segments,
                       docs::CarParameters_position_segments)
        .def_readwrite("velocity_segments", &P::velocity_segments,
                       docs::CarParameters_velocity_segments)
        .def_readwrite("input_segments", &P::input_segments, docs::CarParameters_input_segments)
        .def_readwrite("max_speed", &P::max_speed, docs::CarParameters_max_speed)
        .def_readwrite("acceleration", &P::acceleration, docs::CarParameters_acceleration)
        .def_readwrite("deceleration", &P::deceleration, docs::CarParameters_deceleration)
        .def_readwrite("fast_acceleration", &P::fast_acceleration,
                       docs::CarParameters_fast_acceleration)
        .def_readwrite("fast_speed", &P::fast_speed, docs::CarParameters_fast_speed)
        .def_readwrite("change_speed", &P::change_speed, docs::CarParameters_change_speed)
        .def_readwrite("limit_speed", &P::limit_speed, docs::CarParameters_limit_speed)
        .def_readwrite("stop_speed", &P::stop_speed, docs::CarParameters_stop_speed)
        .def_readwrite("distance", &P::distance, docs::CarParameters_distance)
        .def_readwrite("t_final", &P::t_final, docs::CarParameters_t_final)
        .def_readwrite("time_step", &P::time_step, docs::CarParameters_time_step);
    py::class_<CarModel>(m, "CarModel", docs::CarModel)
        .def_readonly("automaton", &CarModel::automaton, docs::CarModel_automaton)
        .def_readonly("states", &CarModel::states, docs::CarModel_states)
        .def_readonly("inputs", &CarModel::inputs, docs::CarModel_inputs)
        .def_readonly("parameters", &CarModel::parameters, docs::CarModel_parameters);
    py::class_<CarAbstraction>(m, "CarAbstraction", docs::CarAbstraction)
        .def_readonly("chain", &CarAbstraction::chain, docs::CarAbstraction_chain)
        .def_property_readonly("interaction",
                               &aux_member<CarAbstraction, &CarAbstraction::interaction>,
                               docs::CarAbstraction_interaction);
    m.def("init_car", &init_car, py::arg("parameters") = P{}, docs::init_car);
    m.def("car_reach", &car_reach, py::arg("model"), py::arg("points") = 5,
          py::arg("time_steps") = 5, docs::car_reach);
    m.def("car_reach_reach", &aux_car_reach_reach, py::arg("model"),
          py::arg("time_step") = py::none(), docs::car_reach_reach);
    m.def("start_car_reach", &start_car_reach, py::arg("parameters") = P{}, docs::start_car_reach);
    m.def("start_car_reach_reach", &start_car_reach_reach, py::arg("parameters") = P{},
          docs::start_car_reach_reach);
}

/// The parts of a scenario.
void aux_bind_parts(py::module_ &m) {
    py::class_<DynamicObstacle>(m, "DynamicObstacle", docs::DynamicObstacle)
        .def_readonly("set", &DynamicObstacle::set, docs::DynamicObstacle_set)
        .def_readonly("time", &DynamicObstacle::time, docs::DynamicObstacle_time);
    py::class_<InitialState>(m, "InitialState", docs::InitialState)
        .def_readonly("x", &InitialState::x, docs::InitialState_x)
        .def_readonly("y", &InitialState::y, docs::InitialState_y)
        .def_readonly("time", &InitialState::time, docs::InitialState_time)
        .def_readonly("velocity", &InitialState::velocity, docs::InitialState_velocity)
        .def_readonly("orientation", &InitialState::orientation, docs::InitialState_orientation);
    py::class_<GoalState>(m, "GoalState", docs::GoalState)
        .def_readonly("set", &GoalState::set, docs::GoalState_set)
        .def_readonly("time", &GoalState::time, docs::GoalState_time)
        .def_readonly("velocity", &GoalState::velocity, docs::GoalState_velocity)
        .def_readonly("orientation", &GoalState::orientation, docs::GoalState_orientation);
    py::class_<GeoLocation>(m, "GeoLocation", docs::GeoLocation)
        .def_readonly("geo_name_id", &GeoLocation::geo_name_id, docs::GeoLocation_geo_name_id)
        .def_readonly("latitude", &GeoLocation::latitude, docs::GeoLocation_latitude)
        .def_readonly("longitude", &GeoLocation::longitude, docs::GeoLocation_longitude);
}

/// The scenario and its readers.
void aux_bind_scenario(py::module_ &m) {
    py::class_<Scenario> cls(m, "Scenario", docs::Scenario);
    cls.def_readonly("static_obstacles", &Scenario::static_obstacles,
                     docs::Scenario_static_obstacles)
        .def_readonly("dynamic_obstacles", &Scenario::dynamic_obstacles,
                      docs::Scenario_dynamic_obstacles)
        .def_readonly("initial_state", &Scenario::initial_state, docs::Scenario_initial_state)
        .def_readonly("goals", &Scenario::goals, docs::Scenario_goals)
        .def_readonly("lanes", &Scenario::lanes, docs::Scenario_lanes)
        .def_readonly("shallows", &Scenario::shallows, docs::Scenario_shallows)
        .def_readonly("tags", &Scenario::tags, docs::Scenario_tags)
        .def_readonly("location", &Scenario::location, docs::Scenario_location)
        .def_readonly("time_step", &Scenario::time_step, docs::Scenario_time_step)
        .def("display", &Scenario::display, docs::Scenario_display);
    def_display(cls);
    m.def("commonroad2cora", &commonroad2cora, py::arg("file"), py::arg("road_boundary") = true,
          docs::commonroad2cora);
    m.def("commonocean2cora", &commonocean2cora, py::arg("file"), docs::commonocean2cora);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_road(py::module_ &m) {
    aux_bind_parameters(m);
    aux_bind_database(m);
    aux_bind_road(m);
    aux_bind_occupancy(m);
    aux_bind_car_model(m);
    aux_bind_parts(m);
    aux_bind_scenario(m);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
