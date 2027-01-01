#ifndef PLAMN_ETC_EXEC_LEVEL_FIELDS_JSON_HPP
#define PLAMN_ETC_EXEC_LEVEL_FIELDS_JSON_HPP

// a running simulator's level fields (Simulator::level_field) written to a JSON file, for plots
//  (etc/showcase): the time, level 0's cell width, then per quantity and level its disjoint
//  boxes (lower, upper), dual directions and values (each box's in C order, box after box).
//  Collective: every rank gathers, rank 0 writes. Read by plamn/finest_mesh.py's
//  levels_from_json

#include "damn/comm/comm.hpp"

#include <cstddef>
#include <fstream>
#include <ios>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace plamn::exec
{

// names' fields over every level at the simulator's current time, into path
void write_level_fields(auto& simulator, std::span<std::string const> names,
                        std::string const& path);

} // namespace plamn::exec


namespace plamn::exec::detail
{

void write_array(std::ostream& out, auto const& values)
{
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i)
        out << (i ? "," : "") << values[i];
    out << ']';
}

} // namespace plamn::exec::detail


namespace plamn::exec
{

void write_level_fields(auto& simulator, std::span<std::string const> const names,
                        std::string const& path)
{
    using Field = decltype(simulator.level_field(names[0], 0));
    std::vector<std::vector<Field>> fields(names.size());
    for (std::size_t q = 0; q < names.size(); ++q)
        for (std::size_t ln = 0; ln < simulator.n_levels(); ++ln) // collective
            fields[q].push_back(simulator.level_field(names[q], ln));
    if (damn::comm::rank() != 0)
        return;

    std::ofstream out{path};
    if (!out)
        throw std::runtime_error("write_level_fields: cannot write " + path);
    out.precision(std::numeric_limits<double>::max_digits10);
    out << "{\"time\":" << simulator.currentTime() << ",\"cell_width\":";
    detail::write_array(out, simulator.cellWidth());
    out << ",\"fields\":{";
    for (std::size_t q = 0; q < names.size(); ++q)
    {
        out << (q ? "," : "") << '"' << names[q] << "\":[";
        for (std::size_t ln = 0; ln < fields[q].size(); ++ln)
        {
            auto const& field = fields[q][ln];
            out << (ln ? "," : "") << "{\"boxes\":[";
            for (std::size_t b = 0; b < field.boxes.size(); ++b)
            {
                out << (b ? "," : "") << '[';
                detail::write_array(out, field.boxes[b].lower);
                out << ',';
                detail::write_array(out, field.boxes[b].upper);
                out << ']';
            }
            out << "],\"dual\":";
            detail::write_array(out, field.dual);
            out << ",\"values\":";
            detail::write_array(out, field.values);
            out << '}';
        }
        out << ']';
    }
    out << "}}\n";
}

} // namespace plamn::exec

#endif // PLAMN_ETC_EXEC_LEVEL_FIELDS_JSON_HPP
