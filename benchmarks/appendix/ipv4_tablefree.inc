uint8_t k[12][16] = {
  {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},     // compress source
  {3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 4},             // av pattern
  {0xFC, 0xFD, 0xFE, 0, 0xFC, 0xFD, 0xFE, 0,                     // av offsets
   0xFC, 0xFD, 0xFE, 0, 0xFC, 0xFD, 0xFE, 0},                    //   -4 -3 -2 0
  {3, 3, 3, 0, 7, 7, 7, 4, 11, 11, 11, 8, 15, 15, 15, 12},       // bv from av
  {0, 0, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF,                           // fill
   0, 0, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF},
  {'.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.', '.'},
  {0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0,               // -'0'
   0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0},
  {100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1, 0},  // weights
  {1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0},              // lead-digit bound
  {9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9},              // upper bound
  {0, 0xF0, 0xFF, 0xFF, 0, 0xF0, 0xFF, 0xFF,                     // bytes of sums << 4
   0, 0xF0, 0xFF, 0xFF, 0, 0xF0, 0xFF, 0xFF},                    //   that must be 0
  {12, 8, 4, 0, 0x80, 0x80, 0x80, 0x80,                          // pack
   0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80}};

__m128i load(const void *p) { return _mm_loadu_si128((const __m128i *)p); }

int parse_ipv4_avx512_notab11(const char *data, size_t len, uint32_t *out) {
  if (len < 7 || len > 15) return parse_ipv4_ada(data, len, out);
  uint32_t live = _bzhi_u32(0xFFFF, len);                         // lanes 0..len-1
  __m128i raw = _mm_mask_loadu_epi8(load(k[5]), live, data);      // '.' past the end
  __mmask16 m = _mm_mask_cmpeq_epi8_mask(2 * live + 1, raw, load(k[5]));
  __m128i c = _mm_maskz_compress_epi8(m, load(k[0]));             // where octets start
  __m128i av = _mm_add_epi8(_mm_shuffle_epi8(c, load(k[1])), load(k[2]));
  __m128i bv = _mm_shuffle_epi8(av, load(k[3]));
  __mmask16 inside = _mm_cmpge_epi8_mask(av, bv);
  __m128i digits = _mm_add_epi8(raw, load(k[6]));
  __m128i lanes = _mm_mask_shuffle_epi8(load(k[4]), inside, digits, av);
  __m128i sums = _mm_dpbusd_epi32(_mm_setzero_si128(), lanes, load(k[7]));
  __m128i lower = _mm_and_si128(_mm_cmpeq_epi8(av, bv), load(k[8]));
  __m128i check = _mm_ternarylogic_epi32(lanes, _mm_slli_epi16(sums, 4), load(k[10]), 0xF8);
  __mmask16 good = _mm_cmpge_epu8_mask(lanes, lower);
  good = _mm_mask_cmple_epu8_mask(good, check, load(k[9]));
  if (good != 0xFFFF) return parse_ipv4_ada(data, len, out);
  _mm_storeu_si32(out, _mm_shuffle_epi8(sums, load(k[11])));
  return 1;
}
