// cold_ipv4.h -- IPv4 parsing when the parser's tables are not resident.
//
// The regular benchmark parses addresses back to back, so any lookup table
// stays in the first-level cache and is never charged for. A URL parser or a
// log processor instead reaches its IPv4 routine only now and then, with
// unrelated work in between. Here every parse is preceded by a sweep that
// reads one byte per cache line of a buffer of `sweep` bytes, which evicts
// tables from L1 (64 kB) or from L1 and much of L2's MRU state (256 kB).
//
// Two regimes:
//  - sweep: every parse is preceded by a read of one byte per cache line of a
//    buffer of `sweep` bytes. The buffer fits in L2, so this evicts the
//    parser's data (tables *and* vector constants) from L1 only: a cold parse
//    pays L2 hits. This models a parser called now and then from a busy loop.
//  - delay: every parse is preceded by a spin of `spin` iterations that
//    touches no memory, either scalar only or with one 512-bit vector
//    instruction per iteration. Nothing is evicted, so any cost left is not a
//    cache effect: on a processor that powers its vector units down when they
//    are idle, the scalar spin shows a wake-up cost and the vector spin does
//    not.
//  - flush: every parse is preceded by clflushopt of exactly the cache lines
//    of a chosen set of the parser's data (its tables, its vector constants, or
//    both), then mfence. A cold parse then fetches those lines from memory, and
//    the cost can be attributed: tables versus constants. Only parsers whose
//    every data reference has been accounted for (checked in the disassembly)
//    take part. The code itself is not flushed.
//
// We report the *total* cost of one iteration (sweep + parse) per address, and
// that total minus the cost of the same loop with a do-nothing "parser" that
// only touches the input. Both are minima over the repetitions of
// counters::bench; the parsers are run round-robin for several trials so a
// transient load on the machine affects them alike. As in corpus_bench.h, every
// pass visits the addresses in a new random order (--fixed-order to disable),
// so the branch predictor cannot learn the sequence.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <print>
#include <random>
#include <string>
#include <vector>

#include <immintrin.h>

#include "counters/bench.h"
#include "corpora.h"

namespace cold {

using parse_fn = int (*)(const char *, size_t, uint32_t *);

struct workload {
  std::vector<std::string> strings;
  std::vector<std::vector<uint32_t>> orders;  // orders[0] is the identity
  bool fixed_order = false;
  mutable size_t pass = 0;
  std::vector<uint8_t> buffer;  // swept between parses
  size_t sweep = 0;             // bytes swept per address
  size_t spin = 0;              // iterations of the delay loop per address
  bool vector_spin = false;     // the delay loop also runs a 512-bit add
  std::vector<const void *> flush;  // cache lines flushed before each parse
  const uint32_t *order() const {
    return fixed_order ? orders[0].data() : orders[1 + pass++ % (orders.size() - 1)].data();
  }
};

// Baseline: touches the input like a parser must, does nothing else.
inline int touch_only(const char *s, size_t len, uint32_t *out) {
  *out = uint32_t(uint8_t(s[0])) + uint32_t(len);
  return 1;
}

inline void flush_line(const void *p) {
#ifdef __CLFLUSHOPT__
  _mm_clflushopt(const_cast<void *>(p));
#else
  _mm_clflush(p);
#endif
}

// A region of a parser's data, flushed line by line.
struct region {
  const void *p;
  size_t n;
};

inline void add_lines(std::vector<const void *> &out, const std::vector<region> &rs) {
  for (const region &r : rs) {
    uintptr_t a = uintptr_t(r.p) & ~uintptr_t(63);
    for (; a < uintptr_t(r.p) + r.n; a += 64)
      if (std::find(out.begin(), out.end(), (const void *)a) == out.end()) out.push_back((const void *)a);
  }
}

template <parse_fn F>
__attribute__((noinline)) uint64_t run(const workload &w) {
  uint64_t acc = 0;
  const volatile uint8_t *buf = w.buffer.data();
  const size_t sweep = w.sweep;
  const uint32_t *ord = w.order();
  for (size_t i = 0; i < w.strings.size(); i++) {
    const std::string &s = w.strings[ord[i]];
    for (size_t j = 0; j < sweep; j += 64) acc += buf[j];
    if (w.vector_spin) {
      for (size_t j = 0; j < w.spin; j++) __asm__ volatile("vpaddq %%zmm16, %%zmm16, %%zmm16" : "+r"(acc) : : "xmm16");
    } else {
      for (size_t j = 0; j < w.spin; j++) __asm__ volatile("" : "+r"(acc));
    }
    if (!w.flush.empty()) {
      for (const void *line : w.flush) flush_line(line);
      _mm_mfence();
    }
    uint32_t addr = 0;
    if (F(s.data(), s.size(), &addr)) acc += addr & 0xFF;
  }
  return acc;
}

struct parser {
  const char *name;
  uint64_t (*fn)(const workload &);
  // For the flush regime; parsers with neither are left out of it.
  std::vector<region> tables = {}, constants = {};
};

inline std::vector<std::string> random_ipv4(size_t n, uint64_t seed) {
  std::mt19937_64 g(seed);
  std::vector<std::string> v;
  v.reserve(n);
  char buf[16];
  for (size_t i = 0; i < n; i++) {
    uint32_t x = uint32_t(g());
    std::snprintf(buf, sizeof buf, "%u.%u.%u.%u", x >> 24, x >> 16 & 255, x >> 8 & 255, x & 255);
    v.emplace_back(buf);
  }
  return v;
}

// parsers[0] must be the baseline (touch_only).
inline int main(int argc, char **argv, const std::vector<parser> &parsers) {
  std::vector<size_t> sweeps = {0, 64 * 1024, 256 * 1024};
  std::vector<size_t> spins = {1500, 6000};
  size_t trials = 5, count = 10000;
  bool realistic = false, fixed = false, flush = true;
  for (int i = 1; i < argc; i++) {
    if (!std::strncmp(argv[i], "--trials=", 9)) trials = std::strtoul(argv[i] + 9, nullptr, 10);
    else if (!std::strncmp(argv[i], "--count=", 8)) count = std::strtoul(argv[i] + 8, nullptr, 10);
    else if (!std::strcmp(argv[i], "--realistic")) realistic = true;
    else if (!std::strcmp(argv[i], "--fixed-order")) fixed = true;
    else if (!std::strcmp(argv[i], "--no-flush")) flush = false;
    else if (!std::strncmp(argv[i], "--spins=", 8)) {
      spins.clear();
      for (char *p = argv[i] + 8; *p;) {
        spins.push_back(std::strtoul(p, &p, 10));
        if (*p == ',') p++;
      }
    } else if (!std::strncmp(argv[i], "--sweeps=", 9)) {
      sweeps.clear();
      for (char *p = argv[i] + 9; *p;) {
        sweeps.push_back(std::strtoul(p, &p, 10) * 1024);
        if (*p == ',') p++;
      }
    } else {
      std::print("usage: {} [--trials=N] [--count=N] [--sweeps=0,64,256 (kB)] [--spins=1500,6000] [--realistic] [--fixed-order] [--no-flush]\n", argv[0]);
      return 1;
    }
  }
  if (!counters::has_performance_counters())
    std::print("warning: no performance counters; cycles unavailable\n");
  workload w;
  w.strings = realistic ? generate_realistic_ipv4_addresses(count) : random_ipv4(count, 1234);
  w.fixed_order = fixed;
  w.orders.assign(65, std::vector<uint32_t>(w.strings.size()));
  std::mt19937_64 shuffle_rng(7);
  for (auto &o : w.orders) std::iota(o.begin(), o.end(), 0u);
  for (size_t i = 1; i < w.orders.size(); i++) std::shuffle(w.orders[i].begin(), w.orders[i].end(), shuffle_rng);
  size_t maxsweep = *std::max_element(sweeps.begin(), sweeps.end());
  w.buffer.assign(std::max<size_t>(maxsweep, 64), 1);
  volatile uint64_t sink = 0;
  std::print("{} {} IPv4 addresses, {} order, {} trials, cycles per address\n", count,
             realistic ? "realistic" : "uniform random", fixed ? "fixed" : "new random per pass", trials);
  for (size_t sweep : sweeps) {
    w.sweep = sweep;
    // cyc[p][t], ins[p][t]
    std::vector<std::vector<double>> cyc(parsers.size()), ins(parsers.size());
    for (size_t t = 0; t < trials; t++)
      for (size_t p = 0; p < parsers.size(); p++) {
        auto agg = counters::bench([&] { sink = sink + parsers[p].fn(w); }, 10, 200'000'000);
        cyc[p].push_back(agg.fastest_cycles() / double(count));
        ins[p].push_back(agg.fastest_instructions() / double(count));
      }
    std::print("\nsweep {} kB between parses\n", sweep / 1024);
    std::print("{:<44} {:>9} {:>9} {:>9} {:>14} {:>9}\n", "", "total min", "total med", "max",
               "minus baseline", "instr");
    auto med = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    double base = med(cyc[0]);
    for (size_t p = 0; p < parsers.size(); p++) {
      double mn = *std::min_element(cyc[p].begin(), cyc[p].end());
      double mx = *std::max_element(cyc[p].begin(), cyc[p].end());
      std::print("{:<44} {:9.2f} {:9.2f} {:9.2f} {:14.2f} {:9.1f}\n", parsers[p].name, mn,
                 med(cyc[p]), mx, med(cyc[p]) - base, med(ins[p]));
    }
  }
  // Delay regimes: the same comparison, after a spin instead of a sweep.
  w.sweep = 0;
  for (const bool vec : {false, true})
    for (size_t spin : spins) {
      if (spin == 0) continue;
      w.spin = spin;
      w.vector_spin = vec;
      std::vector<std::vector<double>> cyc(parsers.size());
      for (size_t t = 0; t < trials; t++)
        for (size_t p = 0; p < parsers.size(); p++) {
          auto agg = counters::bench([&] { sink = sink + parsers[p].fn(w); }, 10, 200'000'000);
          cyc[p].push_back(agg.fastest_cycles() / double(count));
        }
      auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      std::print("\n{} spin of {} iterations between parses (no memory traffic)\n",
                 vec ? "vector (512-bit add)" : "scalar", spin);
      std::print("{:<44} {:>9} {:>14}\n", "", "total med", "minus baseline");
      const double base = med(cyc[0]);
      for (size_t p = 0; p < parsers.size(); p++)
        std::print("{:<44} {:9.2f} {:14.2f}\n", parsers[p].name, med(cyc[p]), med(cyc[p]) - base);
    }
  w.spin = 0;
  w.vector_spin = false;
  if (!flush) return 0;
  // Flush regime: each parser against the baseline flushing the same lines,
  // alternated trial by trial.
  auto med = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  w.sweep = 0;
  std::print("\nlines flushed (clflushopt + mfence) before every parse\n");
  std::print("{:<44} {:>9} {:>6} {:>9} {:>9} {:>14} {:>9}\n", "", "flushed", "lines", "total med", "base med",
             "minus baseline", "instr");
  for (size_t p = 1; p < parsers.size(); p++) {
    const parser &P = parsers[p];
    if (P.tables.empty() && P.constants.empty()) continue;
    struct choice {
      const char *what;
      std::vector<region> rs;
    };
    std::vector<region> both = P.tables;
    both.insert(both.end(), P.constants.begin(), P.constants.end());
    for (const choice &c : {choice{"tables", P.tables}, choice{"constants", P.constants}, choice{"both", both}}) {
      if (c.rs.empty()) continue;
      w.flush.clear();
      add_lines(w.flush, c.rs);
      std::vector<double> cp, cb, ip;
      for (size_t t = 0; t < trials; t++) {
        auto b = counters::bench([&] { sink = sink + parsers[0].fn(w); }, 10, 200'000'000);
        auto a = counters::bench([&] { sink = sink + P.fn(w); }, 10, 200'000'000);
        cb.push_back(b.fastest_cycles() / double(count));
        cp.push_back(a.fastest_cycles() / double(count));
        ip.push_back(a.fastest_instructions() / double(count));
      }
      std::print("{:<44} {:>9} {:6} {:9.2f} {:9.2f} {:14.2f} {:9.1f}\n", P.name, c.what, w.flush.size(), med(cp),
                 med(cb), med(cp) - med(cb), med(ip));
    }
  }
  w.flush.clear();
  return 0;
}

}  // namespace cold
