// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// EXPERIMENT (MOE_STAGE_PROFILE=1, needs the GPU property PERF_COUNT=YES): GPU execution time of every OpenCL stage a MoE layer runs, summed per token count.
// MOE_STAGE_PROFILE_AT=<n>: print the table once the n-th network execution starts (default 100) and stop recording.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/profiling.hpp"

namespace ov::intel_gpu::ocl::stage_profile {

inline bool enabled() {
    static const bool value = std::getenv("MOE_STAGE_PROFILE") != nullptr;
    return value;
}

struct Record {
    std::string name;
    size_t tokens;
    size_t call;
    cldnn::event::ptr event;
};

struct State {
    std::mutex mutex;
    std::vector<Record> records;
    size_t tokens = 0;  // token count of the MoE call being executed, 0 = not recording
    size_t call = 0;
    bool reported = false;
};

inline State& state() {
    static State s;
    return s;
}

inline bool active() {
    return enabled() && state().tokens != 0;
}

inline void record(const std::string& name, const cldnn::event::ptr& event) {
    auto& s = state();
    if (!event) {
        return;
    }
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.tokens != 0) {
        s.records.push_back({name, s.tokens, s.call, event});
    }
}

inline void report() {
    auto& s = state();
    struct Acc {
        size_t n = 0;
        double ns = 0;
    };
    std::map<size_t, std::map<std::string, Acc>> per_stage;
    std::map<size_t, std::map<size_t, double>> per_call;
    for (auto& rec : s.records) {
        rec.event->wait();
        double ns = 0;
        for (const auto& interval : rec.event->get_profiling_info()) {
            if (interval.stage == cldnn::instrumentation::profiling_stage::executing && interval.value) {
                ns += static_cast<double>(interval.value->value().count());
            }
        }
        auto& acc = per_stage[rec.tokens][rec.name];
        acc.n++;
        acc.ns += ns;
        per_call[rec.tokens][rec.call] += ns;
    }
    std::fprintf(stderr, "[STAGE_PROFILE] GPU execution time of the OpenCL stages of one MoE layer call, by token count (mean over calls)\n");
    for (const auto& [tokens, stages] : per_stage) {
        double total = 0;
        for (const auto& [call, ns] : per_call[tokens]) {
            total += ns;
        }
        const size_t calls = per_call[tokens].size();
        std::fprintf(stderr, "[STAGE_PROFILE] tokens=%zu calls=%zu  all stages together %.1f us per layer call\n", tokens, calls, calls ? total / calls / 1000.0 : 0.0);
        for (const auto& [name, acc] : stages) {
            std::fprintf(stderr, "[STAGE_PROFILE]     %-60s runs/call %.2f  %.1f us per run\n", name.c_str(), static_cast<double>(acc.n) / calls, acc.n ? acc.ns / acc.n / 1000.0 : 0.0);
        }
    }
    std::fflush(stderr);
    s.records.clear();
}

// Called at the start of every MoE layer execution with its token count
inline void begin(size_t tokens, uint64_t executions_so_far) {
    auto& s = state();
    static const uint64_t report_at = [] {
        const char* v = std::getenv("MOE_STAGE_PROFILE_AT");
        return (v && *v) ? static_cast<uint64_t>(std::atoll(v)) : uint64_t{100};
    }();
    if (s.reported) {
        s.tokens = 0;
        return;
    }
    if (executions_so_far >= report_at) {
        s.reported = true;
        s.tokens = 0;
        report();
        return;
    }
    s.tokens = tokens;
    ++s.call;
}

inline void end() {
    state().tokens = 0;
}

struct Scope {
    explicit Scope(size_t tokens, uint64_t executions_so_far) {
        if (enabled()) {
            begin(tokens, executions_so_far);
        }
    }
    ~Scope() {
        if (enabled()) {
            end();
        }
    }
};

}  // namespace ov::intel_gpu::ocl::stage_profile
