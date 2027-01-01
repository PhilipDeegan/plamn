#ifndef PLAMN_ETC_EXEC_LEVEL_FIELDS_JSON_HPP
#define PLAMN_ETC_EXEC_LEVEL_FIELDS_JSON_HPP

// a running simulator's level fields (Simulator::level_field) written to a JSON file, for plots
//  (etc/showcase): the time, level 0's cell width, per level its patches' cells (lower, upper:
//  every rank's), then per quantity and level its disjoint boxes (lower, upper), dual
//  directions and values (each box's in C order, box after box). The disjoint boxes are the
//  points, each once, not the patches: a patch sharing nodes with its neighbours is left in
//  pieces
//  Collective: every rank gathers, rank 0 writes. Read by plamn/finest_mesh.py's
//  levels_from_json

#include "damn/comm/broadcast.hpp"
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

void write_array(std::ostream& out, auto const& values);

// the JSON file: whether it was written whole
bool write_level_fields(auto& simulator, std::span<std::string const> names, auto const& fields,
                        std::string const& path);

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
    // rank 0 writes; every rank learns whether it could, so all throw together (none left waiting
    //  in a later collective)
    int written
        = damn::comm::rank() == 0 ? detail::write_level_fields(simulator, names, fields, path) : 0;
    damn::comm::broadcast(written);
    if (!written)
        throw std::runtime_error("write_level_fields: cannot write " + path);
}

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

bool write_level_fields(auto& simulator, std::span<std::string const> const names,
                        auto const& fields, std::string const& path)
{
    std::ofstream out{path};
    if (!out)
        return false;
    out.precision(std::numeric_limits<double>::max_digits10);
    out << "{\"time\":" << simulator.currentTime() << ",\"cell_width\":";
    write_array(out, simulator.cellWidth());
    out << ",\"patches\":[";
    auto const& levels = simulator.hierarchy().levels;
    for (std::size_t ln = 0; ln < simulator.n_levels(); ++ln)
    {
        out << (ln ? "," : "") << '[';
        auto const& patches = levels[ln].patches;
        for (std::size_t p = 0; p < patches.size(); ++p)
        {
            out << (p ? "," : "") << '[';
            write_array(out, patches[p].box.lower);
            out << ',';
            write_array(out, patches[p].box.upper);
            out << ']';
        }
        out << ']';
    }
    out << "],\"fields\":{";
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
                write_array(out, field.boxes[b].lower);
                out << ',';
                write_array(out, field.boxes[b].upper);
                out << ']';
            }
            out << "],\"dual\":";
            write_array(out, field.dual);
            out << ",\"values\":";
            write_array(out, field.values);
            out << '}';
        }
        out << ']';
    }
    out << "}}\n";
    out.flush();
    return out.good();
}

} // namespace plamn::exec::detail

#endif // PLAMN_ETC_EXEC_LEVEL_FIELDS_JSON_HPP
