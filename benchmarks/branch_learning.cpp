// branch_learning.cpp -- does the branch predictor learn the benchmark?
//
// A benchmark that parses the same N addresses in the same order on every pass
// lets the branch predictor memorize the sequence of branch outcomes, and a
// parser that branches on the shape of each address then looks nearly
// branch-free. This program measures it: for one parser and one corpus, and
// for N from 1,000 to 1,000,000, it reports branch misses and cycles per
// address when the order is fixed and when it changes on every pass (the
// setting of the other benchmarks; see corpus_bench.h). Both modes copy the
// strings into the same contiguous arena before every pass, untimed, so they
// differ only in the order.
//
//   branch_learning <family> <parser> [N...]
//     family: ipv4 | ipv6 (the realistic corpora of corpora.h)
//     parser: see the tables below
//
// Output, one line per N and mode:
//   family parser mode N branch_misses_per_address cycles_per_address
#include <arpa/inet.h>

#include <cstdlib>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include "ada_ip.h"
#include "avx512ip_notab11.h"
#include "avx512ip_pext.h"
#include "corpora.h"
#include "corpus_bench.h"
#include "ipv6_direct.h"
#include "mula_sse_ipv4.h"

static int ipv6_inet_pton(const char *s, size_t, uint8_t *o) { return inet_pton(AF_INET6, s, o) == 1; }
static int ipv4_inet_pton(const char *s, size_t, uint32_t *o) { return inet_pton(AF_INET, s, o) == 1; }

struct entry {
  const char *name;
  counters::event_aggregate (*run)(corpus_bench::corpus &);
};

static const entry ipv4_parsers[] = {
    {"avx512-table", corpus_bench::time_ipv4<parse_ipv4_avx512_pext>},
    {"avx512-tablefree", corpus_bench::time_ipv4<parse_ipv4_avx512_notab11>},
    {"mula-sse", corpus_bench::time_ipv4<parse_ipv4_mula_sse>},
    {"ada", corpus_bench::time_ipv4<parse_ipv4_ada>},
    {"inet_pton", corpus_bench::time_ipv4<ipv4_inet_pton>},
};
static const entry ipv6_parsers[] = {
    {"avx512", corpus_bench::time_ipv6<parse_ipv6_avx512_direct>},
    {"ada", corpus_bench::time_ipv6<parse_ipv6_ada>},
    {"inet_pton", corpus_bench::time_ipv6<ipv6_inet_pton>},
};

int main(int argc, char **argv) {
  if (argc < 3) {
    std::print(stderr, "usage: {} ipv4|ipv6 <parser> [N...]\n", argv[0]);
    return EXIT_FAILURE;
  }
  std::string_view family = argv[1], parser = argv[2];
  std::vector<size_t> sizes;
  for (int i = 3; i < argc; i++) sizes.push_back(std::strtoull(argv[i], nullptr, 10));
  if (sizes.empty())
    sizes = {1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000};

  counters::event_aggregate (*run)(corpus_bench::corpus &) = nullptr;
  if (family == "ipv4") {
    for (const entry &e : ipv4_parsers)
      if (parser == e.name) run = e.run;
  } else if (family == "ipv6") {
    for (const entry &e : ipv6_parsers)
      if (parser == e.name) run = e.run;
  }
  if (run == nullptr) {
    std::print(stderr, "unknown family or parser: {} {}\n", family, parser);
    return EXIT_FAILURE;
  }

  for (size_t n : sizes) {
    std::vector<std::string> strings = family == "ipv4" ? generate_realistic_ipv4_addresses(n)
                                                        : generate_realistic_ipv6_addresses(n);
    for (bool fixed : {true, false}) {
      corpus_bench::fixed_order = fixed;
      corpus_bench::corpus c = corpus_bench::make(strings);
      counters::event_aggregate agg = run(c);
      std::print("{} {} {} {} {:.4f} {:.2f}\n", family, parser, fixed ? "fixed" : "shuffled", n,
                 agg.fastest_branch_misses() / double(n), agg.fastest_cycles() / double(n));
      std::fflush(stdout);
    }
  }
  return EXIT_SUCCESS;
}
