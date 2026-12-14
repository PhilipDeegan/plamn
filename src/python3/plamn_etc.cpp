// plamn_etc: the C++ side pyphare needs before a simulator exists
//
//   Dict:  the simulation input, owned by a python object. pyphare's DictPopulator calls
//          its add_* methods (plamn makes dict_populator.dictator() return it)
//   enums: the integer values pyphare writes with add_enum_int
//   MaxwellianProfiles, MaxwellianSpec: what a simulator module's MaxwellianInitializer takes

#include "plamn/initializer/data_provider.hpp"

#include "plamn/core/boundary/boundary_defs.hpp"
#include "plamn/core/data/particles/particles_def.hpp"
#include "plamn/core/models/external_field_def.hpp"
#include "plamn/core/models/options/mhd_options_def.hpp"
#include "plamn/core/numerics/ohm/ohm.hpp"
#include "plamn_amr.hpp"
#include "plamn_dict.hpp"
#include "plamn_maxwellian.hpp"

#include "plamn/simulator/restart_paths.hpp"
#include "plamn/simulator/simulator_def.hpp"

#include "damn/core/def/damn_config.hpp"
#include "damn/core/memory/span.hpp"
#include "damn/hdf5/damn_hdf5.hpp"
#include "damn/mpi/damn_mpi.hpp"
#include "damn/session.hpp"

#include "plamn/reset.hpp"
#if DAMN_HAS_HIGHFIVE
#include "damn/hdf5/h5_file.hpp"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nb = nanobind;

namespace
{
// this module's damn (RTLD_LOCAL: its own threads): joined before the statics they use go
auto const session = damn::make_session();

bool mpi_on()
{
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    return initialized and !finalized;
}

// every loaded simulator module's plamn::reset: python loads each apart (RTLD_LOCAL), each has
//  its own damn (its threads, its pools), so each resets its own. Each adds its own on import
std::vector<void (*)()>& module_resets()
{
    static std::vector<void (*)()> resets;
    return resets;
}

// this module's and every simulator module's
void reset_all()
{
    plamn::reset();
    for (auto* const reset : module_resets())
        reset();
}

// MPI for python: pyphare's startMPI() makes one (as SamraiLifeCycle), it finalizes at the end
// if it initialized. MPI_THREAD_FUNNELED: one thread calls MPI
struct MpiLifeCycle
{
    MpiLifeCycle()
    {
        int initialized = 0;
        MPI_Initialized(&initialized);
        if (!initialized)
        {
            // MPI_THREAD_MULTIPLE only for HDF5's subfiling (its concentrator threads call MPI):
            //  it costs every message elsewhere (locks, transports).
            //  PHARE_H5_SUB_FILES sets damn's DAMN_H5_SUB_FILES, unless that is set
            if (auto const* n = std::getenv("PHARE_H5_SUB_FILES");
                n and !std::getenv("DAMN_H5_SUB_FILES"))
                setenv("DAMN_H5_SUB_FILES", n, 1);
            bool multiple = false;
#if DAMN_HAS_HIGHFIVE
            multiple = damn::hdf5::h5::mpi_thread_multiple_required();
#endif
            int provided = 0;
            MPI_Init_thread(nullptr, nullptr, multiple ? MPI_THREAD_MULTIPLE : MPI_THREAD_FUNNELED,
                            &provided);
            if (multiple and provided < MPI_THREAD_MULTIPLE)
                throw std::runtime_error("plamn: subfiling (DAMN_H5_SUB_FILES) needs "
                                         "MPI_THREAD_MULTIPLE, MPI provides "
                                         + std::to_string(provided));
            owns = true;
        }
    }
    ~MpiLifeCycle() { finalize(); }

    void finalize()
    {
        reset_all(); // no thread outlives MPI
        if (owns and mpi_on())
            MPI_Finalize();
        owns = false;
    }

    bool owns = false;
};
} // namespace



NB_MODULE(plamn_etc, m)
{
    using namespace plamn::python3;

    // ---------------------------------------------------------------- mpi
    nb::class_<MpiLifeCycle>(m, "MpiLifeCycle")
        .def(nb::init<>())
        .def("finalize", &MpiLifeCycle::finalize)
        .def_static("reset", [] { reset_all(); });             // between simulations
    m.def("add_module_reset", [](std::uintptr_t const reset) { // a simulator module's, on import
        module_resets().push_back(reinterpret_cast<void (*)()>(reset));
    });
    // pyphare's restarts: where a time's restart is, and what it was run with
    m.def("restart_path_for_time", [](std::string const& dir, double const time) {
        return plamn::simulator::restart_dir_for_time(dir, time);
    });
    m.def("serialized_simulation_string", [](std::string const& dir) {
        DAMN_WITH_HIGHFIVE({
            damn::hdf5::h5::HighFiveFile file{plamn::simulator::restart_file_in(dir),
                                              damn::hdf5::h5::HiFile::ReadOnly, false};
            return file.read_attribute<std::string>("/restart", "serialized_simulation");
        })
        throw std::runtime_error("plamn: restarts need HDF5 (damn_hdf5): " + dir);
    });
    m.def("patch_data_ids", [](std::string const&) { return std::vector<int>{}; }); // SAMRAI's

    m.def("mpi_initialized", &mpi_on);
    m.def("mpi_size", [] {
        int size = 1;
        if (mpi_on())
            MPI_Comm_size(MPI_COMM_WORLD, &size);
        return size;
    });
    m.def("mpi_rank", [] {
        int rank = 0;
        if (mpi_on())
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        return rank;
    });
    m.def("mpi_barrier", [] {
        if (mpi_on())
            MPI_Barrier(MPI_COMM_WORLD);
    });
    // the max of value over the ranks, on every rank (collective)
    m.def("mpi_max", [](double value) {
        if (mpi_on())
            MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        return value;
    });
    // the lowest rank of each node
    m.def("mpi_is_root_rank_for_host", [] {
        if (!mpi_on())
            return true;
        MPI_Comm shared;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shared);
        int rank = 0;
        MPI_Comm_rank(shared, &rank);
        MPI_Comm_free(&shared);
        return rank == 0;
    });
    using V = std::vector<double>;

    nb::class_<Dict>(m, "Dict")
        .def(nb::init<>())
        // the C++ Dict's address: for C++ tests embedding python (tst/plamn/simulator), built
        //  from the same headers, to use it in place
        .def("address", [](Dict& self) { return reinterpret_cast<std::uintptr_t>(&self.dict); })
        .def("add_size_t", &Dict::add<std::size_t>)
        .def("add_optional_size_t", &Dict::add<std::optional<std::size_t>>)
        .def("add_bool", &Dict::add<bool>)
        .def("add_int", &Dict::add<int>)
        .def("add_vector_int", &Dict::add<std::vector<int>>)
        .def("add_double", &Dict::add<double>)
        .def("add_string", &Dict::add<std::string>)
        // pyphare's serialized simulation: hex as bytes (pybind11 takes bytes as a string)
        .def("add_string",
             [](Dict& self, std::string const& path, nb::bytes const& value) {
                 self.add<std::string>(path, std::string{value.c_str(), value.size()});
             })
        .def("add_vector_string", &Dict::add<std::vector<std::string>>)
        .def("add_array_as_vector",
             [](Dict& self, std::string const& path, InArray const& array) {
                 self.add(path, V(array.data(), array.data() + array.shape(0)));
             })
        // a python list (pyphare's elapsed_timestamps): pybind11 takes it as an array
        .def("add_array_as_vector",
             [](Dict& self, std::string const& path, std::vector<double> const& values) {
                 self.add<std::vector<double>>(path, values);
             })
        // pyphare's names (one per dimension), the same function: called with the
        //  simulation's coordinates
        .def("addInitFunction1D", &Dict::add_init_function)
        .def("addInitFunction2D", &Dict::add_init_function)
        .def("addInitFunction3D", &Dict::add_init_function)
        .def("add_space_time_function_1d", &Dict::add_space_time_function)
        .def("add_space_time_function_2d", &Dict::add_space_time_function)
        .def("add_space_time_function_3d", &Dict::add_space_time_function)
        .def("stop", &Dict::clear)
        .def("clear", &Dict::clear)
        // read back, for tests
        .def("has", &Dict::has)
        .def("paths", &Dict::paths)
        .def("get_int", &Dict::get<int>)
        .def("get_size_t", &Dict::get<std::size_t>)
        .def("get_bool", &Dict::get<bool>)
        .def("get_double", &Dict::get<double>)
        .def("get_string", &Dict::get<std::string>)
        .def("get_vector_int", &Dict::get<std::vector<int>>)
        .def("get_vector_double", &Dict::get<std::vector<double>>)
        .def("get_vector_string", &Dict::get<std::vector<std::string>>)
        .def("eval_init_function", &Dict::eval)
        .def("eval_space_time_function", &Dict::eval_space_time);

    nb::enum_<plamn::core::LayoutMode>(m, "LayoutMode", nb::is_arithmetic())
        .value("AoS", plamn::core::LayoutMode::AoS)
        .value("AoSMapped", plamn::core::LayoutMode::AoSMapped)
        .value("AoSCMTS", plamn::core::LayoutMode::AoSCMTS)
        .value("AoSTS", plamn::core::LayoutMode::AoSTS)
        .value("AoSPC", plamn::core::LayoutMode::AoSPC)
        .value("SoA", plamn::core::LayoutMode::SoA)
        .value("SoATS", plamn::core::LayoutMode::SoATS)
        .value("AoSPCTS", plamn::core::LayoutMode::AoSPCTS)
        .value("SoAChunked", plamn::core::LayoutMode::SoAChunked)
        .value("AoS4SoAChunked", plamn::core::LayoutMode::AoS4SoAChunked)
        .value("SoAChunkedWinTS", plamn::core::LayoutMode::SoAChunkedWinTS);

    nb::enum_<damn::AllocatorMode>(m, "AllocatorMode", nb::is_arithmetic())
        .value("CPU", damn::AllocatorMode::CPU)
        .value("GPU_UNIFIED", damn::AllocatorMode::GPU_UNIFIED);

    nb::enum_<plamn::core::HyperMode>(m, "HyperMode", nb::is_arithmetic())
        .value("constant", plamn::core::HyperMode::constant)
        .value("spatial", plamn::core::HyperMode::spatial);

    nb::enum_<plamn::core::ExternalFieldType>(m, "ExternalFieldUpdaterType", nb::is_arithmetic())
        .value("dipole", plamn::core::ExternalFieldType::Dipole)
        .value("user-defined", plamn::core::ExternalFieldType::UserDefined);

    nb::enum_<plamn::core::BoundaryType>(m, "BoundaryType", nb::is_arithmetic())
        .value("none", plamn::core::BoundaryType::None)
        .value("reflective", plamn::core::BoundaryType::Reflective)
        .value("super_magnetofast_inflow", plamn::core::BoundaryType::SuperMagnetofastInflow)
        .value("open", plamn::core::BoundaryType::Open);

    // the MHD choices, by pyphare's names (pharein/initialize/mhd.py writes their values)
    {
        using namespace plamn::MHDOpts;
        nb::enum_<TimeIntegratorType>(m, "TimeIntegratorType", nb::is_arithmetic())
            .value("MHDOff", TimeIntegratorType::MHDOff)
            .value("Euler", TimeIntegratorType::Euler)
            .value("TVDRK2", TimeIntegratorType::TVDRK2)
            .value("TVDRK3", TimeIntegratorType::TVDRK3)
            .value("SSPRK4_5", TimeIntegratorType::SSPRK4_5);
        nb::enum_<ReconstructionType>(m, "ReconstructionType", nb::is_arithmetic())
            .value("MHDOff", ReconstructionType::MHDOff)
            .value("Constant", ReconstructionType::Constant)
            .value("Linear", ReconstructionType::Linear)
            .value("WENO3", ReconstructionType::WENO3)
            .value("WENOZ", ReconstructionType::WENOZ)
            .value("MP5", ReconstructionType::MP5);
        nb::enum_<SlopeLimiterType>(m, "SlopeLimiterType", nb::is_arithmetic())
            .value("MHDOff", SlopeLimiterType::MHDOff)
            .value("None", SlopeLimiterType::None)
            .value("VanLeer", SlopeLimiterType::VanLeer)
            .value("MinMod", SlopeLimiterType::MinMod);
        nb::enum_<RiemannSolverType>(m, "RiemannSolverType", nb::is_arithmetic())
            .value("MHDOff", RiemannSolverType::MHDOff)
            .value("Rusanov", RiemannSolverType::Rusanov)
            .value("HLL", RiemannSolverType::HLL)
            .value("HLLD", RiemannSolverType::HLLD);
    }

    nb::enum_<plamn::TimeStepType>(m, "TimeStepType", nb::is_arithmetic())
        .value("constant", plamn::TimeStepType::constant)
        .value("adaptive", plamn::TimeStepType::adaptive);

    plamn::python3::declare_amr(m);
    plamn::python3::declare_maxwellian(m);
}
