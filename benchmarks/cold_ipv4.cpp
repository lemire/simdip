// cold_ipv4.cpp -- table-driven vs table-free AVX-512 IPv4 parsing when the
// parser's data is evicted between parses. See cold_ipv4.h.
#include "avx512ip.h"
#include "avx512ip_notab11.h"
#include "avx512ip_pext.h"
#include "cold_ipv4.h"

int main(int argc, char **argv) {
  return cold::main(argc, argv,
                    {
                        {"baseline (sweep + touch input)", cold::run<cold::touch_only>},
                        {"AVX-512 (5 kB table)", cold::run<parse_ipv4_avx512vl>},
                        {"AVX-512 (no table 5)", cold::run<parse_ipv4_avx512vl_notab5>},
                        // Every data reference of these two loops is listed
                        // (objdump of cold::run<...>), so they also take part
                        // in the flush regime.
                        {"AVX-512 (pext table)", cold::run<parse_ipv4_avx512_pext>,
                         {{&avx512ip_pext::tables, sizeof avx512ip_pext::tables}},
                         {{avx512ip_pext::k_minus_zero, 16},
                          {avx512ip_pext::k_weights, 16},
                          {avx512ip_pext::k_high24, 16},
                          {avx512ip_pext::k_upper, 16},
                          {avx512ip_pext::k_pack, 16},
                          {&avx512ip_pext::k_matrix, 8}}},
                        {"AVX-512 (no table 11)", cold::run<parse_ipv4_avx512_notab11>,
                         {},
                         {{avx512ip_notab11::k, sizeof avx512ip_notab11::k}}},
                    });
}
