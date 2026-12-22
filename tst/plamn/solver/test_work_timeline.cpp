#include "plamn/solver/work_timeline.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>

namespace plamn::solver
{
namespace
{
    // a call of two patches at ln 1
    void record_one(WorkTimeline& t)
    {
        auto const now = WorkTimeline::Clock::now();
        std::array<WorkTimeline::Span, 2> const spans{WorkTimeline::Span{now, now, 0},
                                                      WorkTimeline::Span{now, now, 1}};
        std::array<std::size_t, 2> const cells{16, 32};
        t.record(1, "push", "work", now, now, now, spans, cells);
    }

    std::size_t lines_in(std::filesystem::path const& file)
    {
        std::ifstream in{file};
        std::size_t n = 0;
        for (std::string line; std::getline(in, line);)
            n += !line.empty();
        return n;
    }
} // namespace

TEST(WorkTimeline, aLineACallInTheRanksFile)
{
    auto const dir = std::filesystem::temp_directory_path() / "plamn_test_work_timeline";
    std::filesystem::remove_all(dir);
    {
        WorkTimeline t;
        t.dir  = dir.string();
        t.rank = 3;
        record_one(t);
        record_one(t);
        t.flush();
        EXPECT_TRUE(t.on());
        record_one(t); // written by the destructor
    }
    EXPECT_EQ(lines_in(dir / "rank.3.jsonl"), 3u);
    std::filesystem::remove_all(dir);
}

// a file that cannot be made stops the recording, nothing thrown: the run goes on
TEST(WorkTimeline, anUnwritableDirectoryStopsTheRecording)
{
    auto const file = std::filesystem::temp_directory_path() / "plamn_test_work_timeline_file";
    std::ofstream{file} << "a file, not a directory\n";
    WorkTimeline t;
    t.dir = (file / "timeline").string();
    record_one(t);
    EXPECT_NO_THROW(t.flush());
    EXPECT_FALSE(t.on());
    EXPECT_NO_THROW(record_one(t));
    EXPECT_NO_THROW(t.flush());
    std::filesystem::remove(file);
}

} // namespace plamn::solver

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
