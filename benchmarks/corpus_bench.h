// corpus_bench.h -- time a parser over a corpus visited in a new random order
// on every pass.
//
// A benchmark that parses the same few thousand addresses in the same order
// pass after pass lets the branch predictor learn the sequence: a parser that
// branches on the shape of the address then looks branch-free. With 20,000
// realistic IPv4 addresses in a fixed order, a parser with one data-dependent
// branch missed 0.011 (Intel Emerald Rapids) and 0.000 (AMD Zen 5) times per
// address, against 0.098 on both when the order changes on every pass; Zen 5
// memorized fixed sequences of up to about 100,000 addresses.
//
// So before every timed pass, an untimed setup (counters::bench_with_setup)
// shuffles the order and copies the strings, in that order, into one arena
// that the timed pass then reads sequentially: the order changes what the
// branch predictor sees, not the memory access pattern. With `fixed_order`,
// the setup does the same copy in the original order, so the caches are in the
// same state in both modes.
#pragma once
#include <arpa/inet.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "counters/bench.h"

namespace corpus_bench {

inline bool fixed_order = false;

struct corpus {
  std::vector<std::string> strings;
  std::vector<uint32_t> order;
  uint64_t seed;
  std::mt19937_64 rng;
  // the strings in visiting order, each followed by a NUL, then 64 zero bytes
  std::vector<char> arena;
  std::vector<uint32_t> off;  // start of the i-th visited string in arena
  std::vector<uint8_t> len;
  size_t size() const { return strings.size(); }
  // Every parser starts from the same seed, but bench_with_setup runs a
  // number of warm-up passes that depends on the parser's speed, so the timed
  // passes of two parsers do not see identical permutations: each sees a
  // fresh, uniformly random order on every pass.
  void restart() {
    std::iota(order.begin(), order.end(), 0u);
    rng.seed(seed);
  }
  void next_pass() {  // never timed
    if (!fixed_order) std::shuffle(order.begin(), order.end(), rng);
    size_t pos = 0;
    for (size_t i = 0; i < order.size(); i++) {
      const std::string &s = strings[order[i]];
      off[i] = uint32_t(pos);
      len[i] = uint8_t(s.size());
      std::memcpy(arena.data() + pos, s.data(), s.size());
      arena[pos + s.size()] = '\0';
      pos += s.size() + 1;
    }
  }
};

inline corpus make(const std::vector<std::string> &strings, uint64_t seed = 7) {
  corpus c;
  c.strings = strings;
  c.order.resize(strings.size());
  std::iota(c.order.begin(), c.order.end(), 0u);
  c.seed = seed;
  size_t bytes = 64;  // parsers that read 16 bytes stay in bounds
  for (const std::string &s : strings) bytes += s.size() + 1;
  c.arena.assign(bytes, '\0');
  c.off.resize(strings.size());
  c.len.resize(strings.size());
  return c;
}

// We consume one byte of each result: enough to keep the parse alive without
// adding work unrelated to parsing. The corpus pointers are copied to locals
// before the loop: the parser's byte stores may alias anything, so otherwise
// the compiler reloads them on every iteration, and how much of that it does
// depends on register allocation in the surrounding program. The output buffer
// is not initialized: a parser writes it in full when it returns 1, and it is
// read only then.
template <int (*F)(const char *, size_t, uint32_t *)>
counters::event_aggregate time_ipv4(corpus &c) {
  volatile uint64_t counter = 0;
  const size_t n = c.size();
  auto body = [&]() {
    const char *const base = c.arena.data();
    const uint32_t *const off = c.off.data();
    const uint8_t *const len = c.len.data();
    uint64_t s = 0;
    for (size_t i = 0; i < n; i++) {
      uint32_t addr;
      if (F(base + off[i], len[i], &addr)) s += addr & 0xFF;
    }
    counter = s;
  };
  c.restart();
  return counters::bench_with_setup([&] { c.next_pass(); }, body);
}

template <int (*F)(const char *, size_t, uint8_t *)>
counters::event_aggregate time_ipv6(corpus &c) {
  volatile uint64_t counter = 0;
  const size_t n = c.size();
  auto body = [&]() {
    const char *const base = c.arena.data();
    const uint32_t *const off = c.off.data();
    const uint8_t *const len = c.len.data();
    uint64_t s = 0;
    for (size_t i = 0; i < n; i++) {
      alignas(16) uint8_t addr[16];
      if (F(base + off[i], len[i], addr)) s += addr[0];
    }
    counter = s;
  };
  c.restart();
  return counters::bench_with_setup([&] { c.next_pass(); }, body);
}

}  // namespace corpus_bench
