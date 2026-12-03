uint8_t k_minus_zero[16] = {0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0,
                            0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0, 0xD0};
uint8_t k_weights[16] = {100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1, 0};
uint8_t k_upper[16] = {9, 9, 9, 9, 9, 9, 9, 0xFE, 9, 9, 9, 0xFE, 9, 9, 9, 0xFE};
uint8_t k_high24[16] = {0, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF,
                        0, 0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF};
uint8_t k_pack[16] = {12, 8, 4, 0, 0x80, 0x80, 0x80, 0x80,
                      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
uint64_t k_matrix = 0x1020202020202020;
uint64_t bit4 = 0x0010101010001000;        // bit 4 of chars 1, 3, 4, 5, 6

__m128i load(const void *p) { return _mm_loadu_si128((const __m128i *)p); }

// Strict dotted quad: returns 0 for anything else.
int parse_ipv4_avx512_pext_strict(const char *data, size_t len, uint32_t *out) {
  if (len < 7 || len > 15) return 0;
  uint32_t a0, a1, b;
  memcpy(&a0, data, 4);
  memcpy(&a1, data + 3, 4);
  memcpy(&b, data + len - 5, 4);
  uint64_t head = _pext_u64(a0 | (uint64_t)a1 << 24, bit4);  // a and b
  uint64_t tail = _pext_u64(b, bit4);                         // d
  uint8_t g = tables.select[head * 36 + (len - 7) * 4 + tail] / 2;
  __m128i pattern = load(tables.pattern[g]);
  __m128i raw = _mm_maskz_loadu_epi8(tables.load_mask[len], data);
  __m128i lanes = _mm_shuffle_epi8(_mm_add_epi8(raw, load(k_minus_zero)), pattern);
  __m128i sums = _mm_dpbusd_epi32(_mm_setzero_si128(), lanes, load(k_weights));
  __m128i lower = _mm_gf2p8affine_epi64_epi8(pattern, _mm_set1_epi64x(k_matrix), 0);
  __mmask16 good = _mm_cmpge_epu8_mask(lanes, lower);
  good = _mm_mask_cmple_epu8_mask(good, lanes, load(k_upper));
  good = _mm_mask_testn_epi8_mask(good, sums, load(k_high24));  // octets <= 255
  if (good != 0xFFFF) return 0;
  _mm_storeu_si32(out, _mm_shuffle_epi8(sums, load(k_pack)));
  return 1;
}

// The permissive WHATWG grammar: the scalar parser takes what the kernel declines.
int parse_ipv4_avx512_pext(const char *data, size_t len, uint32_t *out) {
  return parse_ipv4_avx512_pext_strict(data, len, out) || parse_ipv4_ada(data, len, out);
}
