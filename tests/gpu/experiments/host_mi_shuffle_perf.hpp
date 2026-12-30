#pragma once

// Optional Linux diagnostic for L34. Never linked into the ordinary timer.
#include <array>
#include <cerrno>
#include <cstdint>
#include <iostream>
#include <linux/perf_event.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <system_error>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace l34_perf {
using U64 = std::uint64_t;

struct Event {
    const char* name;
    U64 config;
    std::uint32_t type = PERF_TYPE_HARDWARE;
};
struct Counts {
    U64 enabled{}, running{};
    std::array<U64,4> values{};
};

inline bool amd_1a_24() {
#if defined(__x86_64__) || defined(__i386__)
    unsigned a, b, c, d;
    if (!__get_cpuid(0, &a, &b, &c, &d) || b != 0x68747541u ||
        d != 0x69746e65u || c != 0x444d4163u) return false; // AuthenticAMD
    if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
    const unsigned family = ((a >> 8) & 15) + ((a >> 20) & 255);
    const unsigned model = ((a >> 4) & 15) | ((a >> 12) & 240);
    return ((a >> 8) & 15) == 15 && family == 0x1a && model == 0x24;
#else
    return false;
#endif
}

class Group {
    std::array<Event,4> events{{
        {"cycles", PERF_COUNT_HW_CPU_CYCLES}, {"instructions", PERF_COUNT_HW_INSTRUCTIONS},
        {}, {}
    }};
    std::array<int,4> fds{-1,-1,-1,-1};
    std::array<U64,4> ids{};
    unsigned n = 2;
    std::string mode;
    int cpu = -1;
    Counts last{};

    void select() {
        if (mode == "portable") return;
        if (mode == "freq") {
            events[n++] = {"ref_cycles", PERF_COUNT_HW_REF_CPU_CYCLES};
            return;
        }
        if (mode == "branch") {
            events[n++] = {"branches", PERF_COUNT_HW_BRANCH_INSTRUCTIONS};
            events[n++] = {"branch_misses", PERF_COUNT_HW_BRANCH_MISSES};
            return;
        }
        if (mode != "div" && mode != "l2" && mode != "tlb" && mode != "fill")
            throw std::invalid_argument("unknown event group");
        // HX 370 core PMU. Each raw event number fits in the low byte.
        if (!amd_1a_24()) throw std::runtime_error("raw groups require AMD family 1Ah model 24h");
        if (mode == "div") {
            events[n++] = {"ex_div_count", 0xd4, PERF_TYPE_RAW};
            events[n++] = {"ex_div_busy", 0xd3, PERF_TYPE_RAW};
        } else if (mode == "l2") {
            events[n++] = {"l2_cache_req_stat.dc_access_in_l2", 0xf864, PERF_TYPE_RAW};
            events[n++] = {"l2_cache_req_stat.ls_rd_blk_c", 0x0864, PERF_TYPE_RAW};
        } else if (mode == "tlb") {
            events[n++] = {"ls_l1_d_tlb_miss.all", 0xff45, PERF_TYPE_RAW};
            events[n++] = {"ls_l1_d_tlb_miss.all_l2_miss", 0xf045, PERF_TYPE_RAW};
        } else {
            events[n++] = {"ls_dmnd_fills_from_sys.all", 0xff43, PERF_TYPE_RAW};
            events[n++] = {"ls_dmnd_fills_from_sys.local_l2", 0x0143, PERF_TYPE_RAW};
        }
    }

    Counts snapshot() const {
        // PERF_FORMAT_GROUP. Match IDs instead of assuming kernel order.
        U64 words[3 + 2*4]{};
        const auto bytes = (3 + 2*n) * sizeof(U64);
        const auto got = ::read(fds[0], words, bytes);
        if (got < 0) throw std::system_error(errno, std::generic_category(), "group read");
        if (static_cast<std::size_t>(got) != bytes || words[0] != n)
            throw std::runtime_error("PMU EOF, short read or event count");
        Counts now{words[1], words[2], {}};
        unsigned seen = 0;
        for (unsigned i = 0; i < n; ++i) {
            unsigned j = 0;
            while (j < n && ids[j] != words[4+2*i]) ++j;
            if (j == n || (seen & (1u << j))) throw std::runtime_error("PMU ID mismatch");
            seen |= 1u << j;
            now.values[j] = words[3+2*i];
        }
        return now;
    }

public:
    Group() = default;
    Group(const Group&) = delete;
    Group& operator=(const Group&) = delete;
    ~Group() {
        for (auto i = fds.rbegin(); i != fds.rend(); ++i)
            if (*i >= 0) ::close(*i);
    }

    void open(const std::string& name) {
        cpu_set_t set{};
        cpu = sched_getcpu();
        if (cpu < 0 || cpu >= CPU_SETSIZE || sched_getaffinity(0, sizeof(set), &set) ||
            CPU_COUNT(&set) != 1 || !CPU_ISSET(cpu, &set))
            throw std::runtime_error("pin worker to one CPU before counting");
        mode = name;
        select();
        for (unsigned i = 0; i < n; ++i) {
            perf_event_attr attr{};
            attr.type = events[i].type;
            attr.size = sizeof(attr);
            attr.config = events[i].config;
            attr.disabled = attr.pinned = (i == 0);
            attr.exclude_kernel = attr.exclude_hv = 1;
            attr.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_ID |
                               PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
            fds[i] = static_cast<int>(::syscall(SYS_perf_event_open, &attr, 0, -1, fds[0],
                                                PERF_FLAG_FD_CLOEXEC));
            if (fds[i] < 0) throw std::system_error(errno, std::generic_category(), events[i].name);
            if (::ioctl(fds[i], PERF_EVENT_IOC_ID, &ids[i]) != 0)
                throw std::system_error(errno, std::generic_category(), "event ID");
        }
        last = snapshot();
    }

    // In the separate 'check' process all descriptors stay closed.
    void begin() const {
        if (fds[0] >= 0 && ::ioctl(fds[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) != 0)
            throw std::system_error(errno, std::generic_category(), "group enable");
    }
    void end() const {
        if (fds[0] >= 0 && ::ioctl(fds[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP) != 0)
            throw std::system_error(errno, std::generic_category(), "group disable");
    }
    Counts delta() {
        if (fds[0] < 0) return {};
        if (sched_getcpu() != cpu) throw std::runtime_error("CPU changed");
        const Counts now = snapshot();
        if (now.enabled <= last.enabled || now.running <= last.running ||
            now.enabled - last.enabled != now.running - last.running)
            throw std::runtime_error("PMU not running for whole interval");
        Counts out{now.enabled - last.enabled, now.running - last.running, {}};
        for (unsigned i = 0; i < n; ++i) {
            if (now.values[i] < last.values[i]) throw std::runtime_error("PMU count regressed");
            out.values[i] = now.values[i] - last.values[i];
        }
        if (!out.values[0] || !out.values[1]) throw std::runtime_error("zero cycles/instructions");
        last = now;
        return out;
    }
    void header() const {
        std::cout << "{\"study\":\"L34-pmu-1\",\"group\":\"" << mode << "\",\"events\":[";
        for (unsigned i = 0; i < n; ++i)
            std::cout << (i ? ",[\"" : "[\"") << events[i].name << "\","
                      << events[i].type << ',' << events[i].config << ']';
        std::cout << "],\"launch\":";
    }
    void print(const Counts& c) const {
        std::cout << ',' << c.enabled << ',' << c.running;
        for (unsigned i = 0; i < n; ++i) std::cout << ',' << c.values[i];
    }
};
inline Group group;
}  // namespace l34_perf
