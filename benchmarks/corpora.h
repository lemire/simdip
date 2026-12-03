// corpora.h -- the address corpora of the benchmark.
#pragma once
#include <arpa/inet.h>

#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <vector>

inline std::vector<std::string> generate_random_ipv6_addresses(size_t count) {
    std::vector<std::string> strings;
    strings.reserve(count);

    // High-quality random number generator
    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_int_distribution<uint64_t> dist(0, UINT64_MAX);

    char buf[INET6_ADDRSTRLEN];

    for (size_t i = 0; i < count; ++i) {
        // Generate two 64-bit parts → 128-bit IPv6 address
        uint64_t high = dist(gen);
        uint64_t low  = dist(gen);

        struct in6_addr addr{};

        // Fill the 16 bytes in network byte order (big-endian)
        for (int j = 0; j < 8; ++j) {
            addr.s6_addr[j]     = static_cast<uint8_t>(high >> (56 - j * 8));
            addr.s6_addr[j + 8] = static_cast<uint8_t>(low  >> (56 - j * 8));
        }

        // Convert binary to IPv6 string (compressed form)
        if (inet_ntop(AF_INET6, &addr, buf, sizeof(buf)) != nullptr) {
            strings.emplace_back(buf);
        }
    }

    return strings;
}

// Builds a corpus whose *textual shapes* match real-world IPv6, which is what a
// parser actually sees. inet_ntop of uniform random bytes -- what
// generate_random_ipv6_addresses does -- produces eight four-digit hextets and
// essentially never a "::" or an embedded IPv4 literal, so it exercises only
// the cheapest path a SIMD parser has. Measured on this machine, that one path
// is 20 cycles/address while the "::" path is 40 and an IPv4-mapped address
// costs 203, so the random corpus hides a 10x spread.
//
// Rather than assert ownership of specific allocations, the table below fixes
// the two things that determine the rendered string: the prefix length (how
// many leading hextets are pinned, hence where "::" can fall) and the interface
// identifier's entropy. Blocks are drawn from the ranges the RIRs actually
// allocate global unicast from, plus the special-purpose prefixes any real
// capture contains.
//
// For genuinely observed addresses, pass a file instead -- see the TUM IPv6
// Hitlist note in main(). This generator is the zero-setup approximation.
inline std::vector<std::string> generate_realistic_ipv6_addresses(size_t count) {
    struct Prefix { const char* net; int bits; int weight; };
    // weights are rough shares of a typical capture, not measurements
    static const Prefix prefixes[] = {
        // global unicast, /32 allocations (the common RIR assignment size)
        {"2001:0470::", 32, 6}, {"2001:4860::", 32, 8}, {"2001:19f0::", 32, 4},
        {"2400:cb00::", 32, 6}, {"2600:1f00::", 32, 8}, {"2606:4700::", 32, 8},
        {"2a00:1450::", 32, 8}, {"2a01:4f8::",  32, 5}, {"2a03:2880::", 32, 5},
        {"2604:a880::", 32, 4},
        // longer assignments: more pinned hextets, so shorter rendered strings
        {"2620:00fe::",  48, 4}, {"2001:0db8:85a3::", 48, 3},
        {"2600:1f18:6000::", 40, 3}, {"2a02:26f0:1700::", 44, 3},
        // special purpose
        {"fe80::",       10, 8},   // link-local
        {"fd00::",        8, 4},   // unique local
        {"::ffff:0:0",   96, 5},   // IPv4-mapped -- renders with dots
        {"2001:0db8::",  32, 3},   // documentation
        {"64:ff9b::",    96, 1},   // NAT64 -- also renders with dots
    };
    static const int kTotalWeight = [] {
        int t = 0;
        for (const auto& p : prefixes) { t += p.weight; }
        return t;
    }();

    std::mt19937_64 gen(0x9E3779B97F4A7C15ULL);  // fixed seed: reproducible corpus
    std::uniform_int_distribution<int> pick(0, kTotalWeight - 1);

    std::vector<std::string> strings;
    strings.reserve(count);
    char buf[INET6_ADDRSTRLEN];

    while (strings.size() < count) {
        int r = pick(gen);
        const Prefix* pfx = &prefixes[0];
        for (const auto& p : prefixes) {
            if (r < p.weight) { pfx = &p; break; }
            r -= p.weight;
        }

        struct in6_addr addr{};
        if (inet_pton(AF_INET6, pfx->net, &addr) != 1) { continue; }
        uint8_t* b = addr.s6_addr;

        // Interface identifier. Real captures are a mix: privacy-extension
        // clients carry full-entropy IIDs (long hextets, no "::"), while
        // infrastructure is overwhelmingly low-numbered (short hextets, a long
        // "::" run). Both shapes matter -- they take different code paths.
        const int style = (int)(gen() % 100);
        const int host_bits = 128 - pfx->bits;
        auto set_bit_range = [&](int from_bit, uint64_t value, int nbits) {
            for (int i = 0; i < nbits; i++) {
                const int bit = from_bit + nbits - 1 - i;
                if (bit < 0 || bit >= 128) { continue; }
                const uint8_t mask = (uint8_t)(1u << (7 - (bit & 7)));
                if ((value >> i) & 1) { b[bit >> 3] |= mask; }
                else                  { b[bit >> 3] &= (uint8_t)~mask; }
            }
        };

        if (pfx->bits >= 96) {
            // IPv4-mapped / NAT64: the low 32 bits are a v4 address
            set_bit_range(96, gen() & 0xffffffffu, 32);
        } else if (style < 40) {
            // full-entropy IID (privacy extensions)
            set_bit_range(128 - host_bits, gen(), host_bits > 64 ? 64 : host_bits);
            if (host_bits > 64) { set_bit_range(pfx->bits, gen(), host_bits - 64); }
        } else if (style < 80) {
            // low / sequential host (servers, gateways, DNS resolvers)
            set_bit_range(112, (uint64_t)(gen() % 4096), 16);
        } else {
            // EUI-64 from a MAC: ff:fe in the middle, universal/local bit set
            set_bit_range(64, gen() & 0xffffffull, 24);
            set_bit_range(88, 0xfffeu, 16);
            set_bit_range(104, gen() & 0xffffffull, 24);
            b[8] ^= 0x02;
        }

        if (inet_ntop(AF_INET6, &addr, buf, sizeof(buf)) == nullptr) { continue; }
        const size_t n = std::strlen(buf);
        if (n > 45) { continue; }  // outside the SIMD fast-path bound for every parser
        strings.emplace_back(buf, n);
    }
    return strings;
}

inline std::vector<std::string> generate_random_ipv4_addresses(size_t count) {
    std::vector<std::string> strings;
    strings.reserve(count);

    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_int_distribution<uint32_t> dist(0, UINT32_MAX);

    char buf[INET_ADDRSTRLEN];

    for (size_t i = 0; i < count; ++i) {
        struct in_addr addr{};
        addr.s_addr = htonl(dist(gen));
        if (inet_ntop(AF_INET, &addr, buf, sizeof(buf)) != nullptr) {
            strings.emplace_back(buf);
        }
    }

    return strings;
}

// A model of the IPv4 literals found in real URLs. Uniformly random addresses
// (the Decimal workload) are almost all 11 to 15 characters long and rarely
// repeat. Real IP-literal hosts are dominated by a few short, repeated
// addresses (loopback, home routers, "all interfaces", public resolvers, the
// cloud metadata endpoint) and by private networks, with public unicast
// addresses making up the rest. The weights are a model, not a measurement.
// Only the raw output of std::mt19937_64 is used (no distributions, no
// unsequenced calls), so every standard library generates the same list.
inline std::string make_realistic_ipv4(std::mt19937_64& rng) {
  auto below = [&rng](uint64_t n) { return rng() % n; };
  auto between = [&below](uint64_t lo, uint64_t hi) {
    return lo + below(hi - lo + 1);
  };
  auto quad = [](uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    return std::to_string(a) + "." + std::to_string(b) + "." +
           std::to_string(c) + "." + std::to_string(d);
  };
  static constexpr std::string_view kWellKnown[] = {
      "8.8.8.8", "8.8.4.4",        "1.1.1.1",        "1.0.0.1",
      "9.9.9.9", "208.67.222.222", "169.254.169.254"};
  const uint64_t r = below(100);
  if (r < 20) return "127.0.0.1";
  if (r < 23) {
    if (below(2)) return "127.0.1.1";
    const uint64_t d = between(2, 9);
    return quad(127, 0, 0, d);
  }
  if (r < 29) return "0.0.0.0";
  if (r < 37) return "192.168.1.1";
  if (r < 41) return "192.168.0.1";
  if (r < 42) return "192.168.1.254";
  if (r < 54) {  // other hosts on a home network
    const uint64_t t = below(5);
    const uint64_t c = t < 2 ? 0 : t < 4 ? 1 : between(2, 255);
    const uint64_t d = between(2, 254);
    return quad(192, 168, c, d);
  }
  if (r < 57) return "10.0.0.1";
  if (r < 66) {
    const uint64_t b = below(2) ? 0 : below(256);
    const uint64_t c = below(256);
    const uint64_t d = between(1, 254);
    return quad(10, b, c, d);
  }
  if (r < 70) {
    if (below(2)) {  // Docker's default bridge network
      const uint64_t d = between(2, 20);
      return quad(172, 17, 0, d);
    }
    const uint64_t b = between(16, 31);
    const uint64_t c = below(256);
    const uint64_t d = between(1, 254);
    return quad(172, b, c, d);
  }
  if (r < 75) return std::string(kWellKnown[below(std::size(kWellKnown))]);
  // Public unicast, approximately: skip the first octets used above.
  uint64_t a;
  do {
    a = between(1, 223);
  } while (a == 10 || a == 127 || a == 172 || a == 192);
  const uint64_t b = below(256);
  const uint64_t c = below(256);
  const uint64_t d = between(1, 254);
  return quad(a, b, c, d);
}

// The realistic IPv4 corpus, as in ada's bench_ipv4 (ada-url/ada pull request
// #1378): fixed seed, reproducible on every standard library.
inline std::vector<std::string> generate_realistic_ipv4_addresses(size_t count, uint64_t seed = 42) {
  std::mt19937_64 rng(seed);
  std::vector<std::string> v;
  v.reserve(count);
  for (size_t i = 0; i < count; i++) v.push_back(make_realistic_ipv4(rng));
  return v;
}
