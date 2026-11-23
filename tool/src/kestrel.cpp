// Kestrel: High-Sensitivity, High-Throughput CPU Protein Homology Search Engine
// Original C++20 implementation with AVX2 striped Smith-Waterman, reduced-alphabet
// BLOSUM-similar k-mer query indexing, diagonal double-hit prefiltering, and
// local compositional bias correction.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace kestrel {

// ---------------------------------------------------------------------------
// 1. Amino acid alphabet & BLOSUM62 (24x24: 20 AA + X, B, Z, J)
// ---------------------------------------------------------------------------
// 0:A 1:R 2:N 3:D 4:C 5:Q 6:E 7:G 8:H 9:I 10:L 11:K 12:M 13:F 14:P 15:S 16:T 17:W 18:Y 19:V
// 20:X (unknown/mask) 21:B (D/N) 22:Z (E/Q) 23:J (I/L)
static constexpr int NUM_AA = 20;
static constexpr int NUM_AA_EXT = 24;
static constexpr uint8_t AA_X = 20;

static constexpr int8_t BLOSUM62[NUM_AA_EXT][NUM_AA_EXT] = {
//  A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V   X   B   Z   J
 {  4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0, -1, -2, -1, -1 }, // A
 { -1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3, -1, -1,  0, -2 }, // R
 { -2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3, -1,  3,  0, -3 }, // N
 { -2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3, -1,  4,  1, -4 }, // D
 {  0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1, -2, -3, -3, -1 }, // C
 { -1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2, -1,  0,  3, -2 }, // Q
 { -1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2, -1,  1,  4, -3 }, // E
 {  0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3, -1, -1, -2, -4 }, // G
 { -2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3, -1,  0,  0, -3 }, // H
 { -1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3, -1, -3, -3,  3 }, // I
 { -1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1, -1, -4, -3,  3 }, // L
 { -1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2, -1,  0,  1, -2 }, // K
 { -1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1, -1, -3, -1,  2 }, // M
 { -2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1, -1, -3, -3,  0 }, // F
 { -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2, -2, -2, -1, -3 }, // P
 {  1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2,  0,  0,  0, -2 }, // S
 {  0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0,  0, -1, -1, -1 }, // T
 { -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3, -2, -4, -3, -2 }, // W
 { -2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1, -1, -3, -2, -1 }, // Y
 {  0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4, -1, -3, -2,  2 }, // V
 { -1, -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2,  0,  0, -2, -1, -1, -1, -1, -1, -1 }, // X
 { -2, -1,  3,  4, -3,  0,  1, -1,  0, -3, -4,  0, -3, -3, -2,  0, -1, -4, -3, -3, -1,  4,  1, -3 }, // B
 { -1,  0,  0,  1, -3,  3,  4, -2,  0, -3, -3,  1, -1, -3, -1,  0, -1, -3, -2, -2, -1,  1,  4, -3 }, // Z
 { -1, -2, -3, -4, -1, -2, -3, -4, -3,  3,  3, -2,  2,  0, -3, -2, -1, -2, -1,  2, -1, -3, -3,  3 }, // J
};

// Robinson & Robinson background amino acid frequencies (standard NCBI BLASTP)
static constexpr double BG_FREQ[NUM_AA] = {
    0.078047, // A
    0.051295, // R
    0.044873, // N
    0.053640, // D
    0.019246, // C
    0.042644, // Q
    0.062949, // E
    0.073772, // G
    0.021992, // H
    0.051425, // I
    0.090191, // L
    0.057438, // K
    0.022425, // M
    0.038556, // F
    0.052028, // P
    0.071198, // S
    0.058413, // T
    0.013298, // W
    0.032165, // Y
    0.064405  // V
};

// Standard Karlin-Altschul parameters for BLOSUM62 (gap open 11, extend 1)
static constexpr double KA_LAMBDA = 0.267;
static constexpr double KA_K = 0.041;
static constexpr int GAP_OPEN = 11;
static constexpr int GAP_EXT = 1;
static constexpr int GAP_FIRST = GAP_OPEN + GAP_EXT; // 12

// 13-letter reduced alphabet for k=6 indexing:
// 0:A, 1:C, 2:DN, 3:EQ, 4:FY, 5:G, 6:H, 7:IV, 8:KR, 9:LM, 10:P, 11:ST, 12:W
static constexpr int RED_ALPHA = 13;
static constexpr int KMER_K = 6;
static constexpr uint32_t NUM_BUCKETS = 4826809; // 13^6
static constexpr uint32_t POW13[KMER_K] = {1, 13, 169, 2197, 28561, 371293};

static constexpr uint8_t AA_TO_RED[NUM_AA_EXT] = {
    0,  // A -> 0
    8,  // R -> 8 (KR)
    2,  // N -> 2 (DN)
    2,  // D -> 2 (DN)
    1,  // C -> 1
    3,  // Q -> 3 (EQ)
    3,  // E -> 3 (EQ)
    5,  // G -> 5
    6,  // H -> 6
    7,  // I -> 7 (IV)
    9,  // L -> 9 (LM)
    8,  // K -> 8 (KR)
    9,  // M -> 9 (LM)
    4,  // F -> 4 (FY)
    10, // P -> 10
    11, // S -> 11 (ST)
    11, // T -> 11 (ST)
    12, // W -> 12
    4,  // Y -> 4 (FY)
    7,  // V -> 7 (IV)
    255,// X -> invalid
    2,  // B -> 2 (DN)
    3,  // Z -> 3 (EQ)
    9   // J -> 9 (LM)
};

// Precomputed lookup tables initialized at startup
static uint8_t CHAR_TO_AA[256];
static double EXPECTED_SCORE[NUM_AA_EXT];
// Scaled by 4 for fine-grained k-mer scoring (int16)
static int16_t SCORE_20x13_X4[NUM_AA_EXT][RED_ALPHA];
static int16_t MAX_SCORE_20_X4[NUM_AA_EXT];

static void init_tables() {
    std::memset(CHAR_TO_AA, AA_X, sizeof(CHAR_TO_AA));
    const char* aa_str = "ARNDCQEGHILKMFPSTWYV";
    for (int i = 0; i < NUM_AA; ++i) {
        CHAR_TO_AA[(unsigned char)aa_str[i]] = (uint8_t)i;
        CHAR_TO_AA[(unsigned char)(aa_str[i] + 32)] = (uint8_t)i;
    }
    CHAR_TO_AA[(unsigned char)'U'] = CHAR_TO_AA[(unsigned char)'u'] = 4;  // C
    CHAR_TO_AA[(unsigned char)'O'] = CHAR_TO_AA[(unsigned char)'o'] = 11; // K
    CHAR_TO_AA[(unsigned char)'B'] = CHAR_TO_AA[(unsigned char)'b'] = 21;
    CHAR_TO_AA[(unsigned char)'Z'] = CHAR_TO_AA[(unsigned char)'z'] = 22;
    CHAR_TO_AA[(unsigned char)'J'] = CHAR_TO_AA[(unsigned char)'j'] = 23;
    CHAR_TO_AA[(unsigned char)'X'] = CHAR_TO_AA[(unsigned char)'x'] = AA_X;
    CHAR_TO_AA[(unsigned char)'*'] = AA_X;

    for (int a = 0; a < NUM_AA_EXT; ++a) {
        double exp_s = 0.0;
        for (int b = 0; b < NUM_AA; ++b) {
            exp_s += BG_FREQ[b] * BLOSUM62[a][b];
        }
        EXPECTED_SCORE[a] = exp_s;
    }

    // Frequency-weighted score of query amino acid `a` against reduced target letter `g`
    for (int a = 0; a < NUM_AA_EXT; ++a) {
        int16_t best = -1000;
        for (int g = 0; g < RED_ALPHA; ++g) {
            double num = 0.0, den = 0.0;
            for (int b = 0; b < NUM_AA; ++b) {
                if (AA_TO_RED[b] == g) {
                    num += BG_FREQ[b] * BLOSUM62[a][b];
                    den += BG_FREQ[b];
                }
            }
            int16_t sc = (den > 0.0) ? (int16_t)std::lround(4.0 * (num / den)) : -4;
            SCORE_20x13_X4[a][g] = sc;
            if (sc > best) best = sc;
        }
        MAX_SCORE_20_X4[a] = best;
    }
}

// ---------------------------------------------------------------------------
// 2. Query Data Structures & Local Compositional Bias
// ---------------------------------------------------------------------------
struct Query {
    std::string id;
    std::vector<uint8_t> seq;
    std::vector<float> comp_bias; // Hauser-Steinegger-Soding local bias per position
    // Striped profile for AVX2 SW: [aa][seg * 16 + lane] stored as int8_t
    int seg_len = 0;
    std::vector<int8_t> sw_profile; // size NUM_AA_EXT * seg_len * 16
};

static void compute_query_bias_and_profile(Query& q, float bias_weight) {
    const int m = (int)q.seq.size();
    q.comp_bias.assign(m, 0.0f);

    // Local window +/- 20 residues (Hauser, Steinegger, Soding 2016)
    constexpr int WIN = 20;
    for (int i = 0; i < m; ++i) {
        uint8_t qi = q.seq[i];
        if (qi == AA_X) {
            q.comp_bias[i] = 0.0f;
            continue;
        }
        int lo = std::max(0, i - WIN);
        int hi = std::min(m - 1, i + WIN);
        double sum = 0.0;
        int cnt = 0;
        for (int j = lo; j <= hi; ++j) {
            if (j == i) continue;
            uint8_t qj = q.seq[j];
            if (qj < NUM_AA) {
                sum += BLOSUM62[qi][qj];
                ++cnt;
            }
        }
        if (cnt > 0) {
            double delta = -(sum / cnt) + EXPECTED_SCORE[qi];
            // Clamp to avoid extreme distortion on tiny windows
            delta = std::clamp(delta, -4.0, 2.0);
            q.comp_bias[i] = (float)(bias_weight * delta);
        }
    }

    // Build striped 16-lane int8_t query profile for AVX2 SW
    q.seg_len = (m + 15) / 16;
    if (q.seg_len == 0) q.seg_len = 1;
    q.sw_profile.assign((size_t)NUM_AA_EXT * q.seg_len * 16, 0);
    for (int a = 0; a < NUM_AA_EXT; ++a) {
        int8_t* prof_a = q.sw_profile.data() + (size_t)a * q.seg_len * 16;
        for (int lane = 0; lane < 16; ++lane) {
            for (int seg = 0; seg < q.seg_len; ++seg) {
                int pos = lane * q.seg_len + seg;
                int8_t val = 0;
                if (pos < m) {
                    int s = (int)std::lround((double)BLOSUM62[q.seq[pos]][a] + q.comp_bias[pos]);
                    s = std::clamp(s, -120, 120);
                    val = (int8_t)s;
                }
                prof_a[seg * 16 + lane] = val;
            }
        }
    }
}

static std::vector<Query> read_queries(const std::string& path, float bias_weight) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "Error: cannot open queries file " << path << "\n";
        std::exit(1);
    }
    std::vector<Query> queries;
    std::string line;
    Query cur;
    bool have = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '>') {
            if (have) {
                compute_query_bias_and_profile(cur, bias_weight);
                queries.push_back(std::move(cur));
                cur = Query{};
            }
            size_t start = 1;
            while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
            size_t end = start;
            while (end < line.size() && line[end] != ' ' && line[end] != '\t') ++end;
            cur.id = line.substr(start, end - start);
            have = true;
        } else {
            for (unsigned char c : line) {
                if (c > ' ') {
                    cur.seq.push_back(CHAR_TO_AA[c]);
                }
            }
        }
    }
    if (have) {
        compute_query_bias_and_profile(cur, bias_weight);
        queries.push_back(std::move(cur));
    }
    return queries;
}

// ---------------------------------------------------------------------------
// 3. Query-Side Reduced-Alphabet BLOSUM-Similar 6-mer Index
// ---------------------------------------------------------------------------
struct QueryIndex {
    // Entry packs (qid, qpos). Supports up to 1M queries and 16M length via uint64 or compact uint32.
    // Compact mode: qid < 65536 && max_qlen < 65536 -> uint32_t ((qid << 16) | qpos)
    bool compact = true;
    std::vector<uint32_t> offsets;   // size NUM_BUCKETS + 1
    std::vector<uint32_t> entries32; // used if compact
    std::vector<uint64_t> entries64; // used if !compact
};

struct KmerGenItem {
    uint32_t code;
    uint32_t entry32;
    uint64_t entry64;
};

static void gen_kmers_rec(
    int pos,
    uint32_t cur_code,
    int cur_score,
    int thresh,
    const int16_t pos_scores[KMER_K][RED_ALPHA],
    const int16_t suffix_max[KMER_K + 1],
    std::vector<uint32_t>& out_codes)
{
    if (cur_score + suffix_max[pos] < thresh) return;
    if (pos == KMER_K) {
        out_codes.push_back(cur_code);
        return;
    }
    const uint32_t next_base = cur_code * RED_ALPHA;
    const int16_t* row = pos_scores[pos];
    const int rem_max = suffix_max[pos + 1];
    for (int g = 0; g < RED_ALPHA; ++g) {
        int ns = cur_score + row[g];
        if (ns + rem_max >= thresh) {
            gen_kmers_rec(pos + 1, next_base + (uint32_t)g, ns, thresh, pos_scores, suffix_max, out_codes);
        }
    }
}

static QueryIndex build_query_index(
    const std::vector<Query>& queries,
    int kmer_thresh_x4,
    int num_threads)
{
    QueryIndex idx;
    size_t max_len = 0;
    for (const auto& q : queries) {
        if (q.seq.size() > max_len) max_len = q.seq.size();
    }
    idx.compact = (queries.size() <= 65535 && max_len <= 65535);

    const size_t Q = queries.size();
    // Phase 1: generate per-thread (bucket, entry) lists and bucket counts
    std::vector<std::vector<uint32_t>> thread_codes(num_threads);
    std::vector<std::vector<uint32_t>> thread_e32(num_threads);
    std::vector<std::vector<uint64_t>> thread_e64(num_threads);
    std::atomic<size_t> next_q{0};

    auto worker = [&](int tid) {
        auto& codes = thread_codes[tid];
        auto& e32 = thread_e32[tid];
        auto& e64 = thread_e64[tid];
        std::vector<uint32_t> tmp;
        tmp.reserve(512);

        while (true) {
            size_t qid = next_q.fetch_add(1, std::memory_order_relaxed);
            if (qid >= Q) break;
            const auto& q = queries[qid];
            const int m = (int)q.seq.size();
            if (m < KMER_K) continue;

            for (int i = 0; i <= m - KMER_K; ++i) {
                bool valid = true;
                int16_t pos_scores[KMER_K][RED_ALPHA];
                int16_t pos_max[KMER_K];
                for (int p = 0; p < KMER_K; ++p) {
                    uint8_t a = q.seq[i + p];
                    if (a == AA_X) { valid = false; break; }
                    int16_t bias_x4 = (int16_t)std::lround(4.0f * q.comp_bias[i + p]);
                    int16_t mx = -10000;
                    for (int g = 0; g < RED_ALPHA; ++g) {
                        int16_t s = SCORE_20x13_X4[a][g] + bias_x4;
                        pos_scores[p][g] = s;
                        if (s > mx) mx = s;
                    }
                    pos_max[p] = mx;
                }
                if (!valid) continue;

                int16_t suffix_max[KMER_K + 1];
                suffix_max[KMER_K] = 0;
                for (int p = KMER_K - 1; p >= 0; --p) {
                    suffix_max[p] = suffix_max[p + 1] + pos_max[p];
                }
                if (suffix_max[0] < kmer_thresh_x4) continue;

                tmp.clear();
                gen_kmers_rec(0, 0, 0, kmer_thresh_x4, pos_scores, suffix_max, tmp);

                // Safety cap against degenerate hyper-rich windows (e.g. WWWWWW)
                if (tmp.size() > 2048) {
                    // Raise local threshold slightly
                    int raised = kmer_thresh_x4 + 8;
                    while (tmp.size() > 2048 && raised < suffix_max[0]) {
                        tmp.clear();
                        gen_kmers_rec(0, 0, 0, raised, pos_scores, suffix_max, tmp);
                        raised += 4;
                    }
                }

                if (idx.compact) {
                    uint32_t packed = (uint32_t)((qid << 16) | (uint32_t)i);
                    for (uint32_t c : tmp) {
                        codes.push_back(c);
                        e32.push_back(packed);
                    }
                } else {
                    uint64_t packed = ((uint64_t)qid << 24) | (uint64_t)i;
                    for (uint32_t c : tmp) {
                        codes.push_back(c);
                        e64.push_back(packed);
                    }
                }
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (int t = 0; t < num_threads; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();

    // Count bucket sizes
    idx.offsets.assign(NUM_BUCKETS + 1, 0);
    for (int t = 0; t < num_threads; ++t) {
        for (uint32_t c : thread_codes[t]) {
            idx.offsets[c + 1]++;
        }
    }
    // Prefix sum
    for (uint32_t b = 1; b <= NUM_BUCKETS; ++b) {
        idx.offsets[b] += idx.offsets[b - 1];
    }
    const uint32_t total = idx.offsets[NUM_BUCKETS];
    std::vector<uint32_t> write_pos(idx.offsets.begin(), idx.offsets.begin() + NUM_BUCKETS);

    if (idx.compact) {
        idx.entries32.resize(total);
        for (int t = 0; t < num_threads; ++t) {
            const auto& codes = thread_codes[t];
            const auto& e32 = thread_e32[t];
            for (size_t i = 0; i < codes.size(); ++i) {
                idx.entries32[write_pos[codes[i]]++] = e32[i];
            }
        }
    } else {
        idx.entries64.resize(total);
        for (int t = 0; t < num_threads; ++t) {
            const auto& codes = thread_codes[t];
            const auto& e64 = thread_e64[t];
            for (size_t i = 0; i < codes.size(); ++i) {
                idx.entries64[write_pos[codes[i]]++] = e64[i];
            }
        }
    }

    return idx;
}

// ---------------------------------------------------------------------------
// 4. Ungapped X-drop Extension
// ---------------------------------------------------------------------------
struct UngappedResult {
    int score;
    int q_mid;
    int t_mid;
};

static inline UngappedResult ungapped_extend(
    const Query& q,
    const uint8_t* t_seq,
    int t_len,
    int q_pos,
    int t_pos,
    int xdrop)
{
    const uint8_t* q_seq = q.seq.data();
    const float* bias = q.comp_bias.data();
    const int q_len = (int)q.seq.size();

    // Score the seed region and find best anchor, or extend both ways from (q_pos, t_pos)
    // Extend left from (q_pos, t_pos)
    float cur = 0.0f;
    float best_left = 0.0f;
    int best_ql = q_pos;
    int qi = q_pos - 1;
    int ti = t_pos - 1;
    while (qi >= 0 && ti >= 0) {
        cur += (float)BLOSUM62[q_seq[qi]][t_seq[ti]] + bias[qi];
        if (cur > best_left) {
            best_left = cur;
            best_ql = qi;
        } else if (best_left - cur > (float)xdrop) {
            break;
        }
        --qi;
        --ti;
    }

    // Extend right from (q_pos, t_pos)
    cur = 0.0f;
    float best_right = 0.0f;
    int best_qr = q_pos - 1;
    qi = q_pos;
    ti = t_pos;
    while (qi < q_len && ti < t_len) {
        cur += (float)BLOSUM62[q_seq[qi]][t_seq[ti]] + bias[qi];
        if (cur > best_right) {
            best_right = cur;
            best_qr = qi;
        } else if (best_right - cur > (float)xdrop) {
            break;
        }
        ++qi;
        ++ti;
    }

    int q_mid = (best_ql + std::max(best_ql, best_qr)) / 2;
    int t_mid = q_mid - (q_pos - t_pos);
    t_mid = std::clamp(t_mid, 0, std::max(0, t_len - 1));
    int total_sc = (int)std::lround(best_left + best_right);
    return {total_sc, q_mid, t_mid};
}

// ---------------------------------------------------------------------------
// 5. Exact Striped AVX2 Smith-Waterman (Farrar 2007) + Scalar Reference
// ---------------------------------------------------------------------------
struct SWWorkspace {
#if defined(__AVX2__)
    std::vector<__m256i> vHStore;
    std::vector<__m256i> vHLoad;
    std::vector<__m256i> vE;
#endif
    std::vector<int16_t> sH;
    std::vector<int16_t> sE;
};

static int sw_scalar_ref(
    const Query& q,
    const uint8_t* t_seq,
    int t_len,
    SWWorkspace& ws)
{
    const int m = (int)q.seq.size();
    if (m == 0 || t_len == 0) return 0;
    ws.sH.assign(m + 1, 0);
    ws.sE.assign(m + 1, 0);
    int best = 0;

    // Use exact same rounded int8 scores as sw_profile for bit-exact verification
    for (int j = 0; j < t_len; ++j) {
        uint8_t ta = t_seq[j];
        int prev_diag = 0;
        int f = 0;
        for (int i = 0; i < m; ++i) {
            int sc = (int)std::lround((double)BLOSUM62[q.seq[i]][ta] + q.comp_bias[i]);
            sc = std::clamp(sc, -120, 120);
            int h_up_left = prev_diag;
            prev_diag = ws.sH[i + 1];

            int e = std::max((int)ws.sH[i + 1] - GAP_FIRST, (int)ws.sE[i + 1] - GAP_EXT);
            if (e < 0) e = 0;
            ws.sE[i + 1] = (int16_t)e;

            int h = h_up_left + sc;
            if (e > h) h = e;
            if (f > h) h = f;
            if (h < 0) h = 0;
            if (h > 32767) h = 32767;
            ws.sH[i + 1] = (int16_t)h;
            if (h > best) best = h;

            f = std::max(h - GAP_FIRST, f - GAP_EXT);
            if (f < 0) f = 0;
        }
    }
    return best;
}

#if defined(__AVX2__)
static inline __m256i avx2_slli_epi16_by1(__m256i v) {
    // Shift entire 256-bit register left by 2 bytes (1 int16_t lane)
    __m256i carry = _mm256_permute2x128_si256(v, v, 0x08); // low=0, high=v_low
    return _mm256_alignr_epi8(v, carry, 14);
}

static int sw_striped_avx2(
    const Query& q,
    const uint8_t* t_seq,
    int t_len,
    SWWorkspace& ws)
{
    const int seg_len = q.seg_len;
    if (q.seq.empty() || t_len == 0) return 0;

    if ((int)ws.vHStore.size() < seg_len) {
        ws.vHStore.resize(seg_len);
        ws.vHLoad.resize(seg_len);
        ws.vE.resize(seg_len);
    }

    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vGapFirst = _mm256_set1_epi16((int16_t)GAP_FIRST);
    const __m256i vGapExt = _mm256_set1_epi16((int16_t)GAP_EXT);
    __m256i vMaxScore = vZero;

    for (int i = 0; i < seg_len; ++i) {
        ws.vHStore[i] = vZero;
        ws.vE[i] = vZero;
    }

    const int8_t* prof_base = q.sw_profile.data();
    const size_t prof_stride = (size_t)seg_len * 16;

    for (int j = 0; j < t_len; ++j) {
        const int8_t* prof = prof_base + (size_t)t_seq[j] * prof_stride;
        __m256i vF = vZero;

        // Swap HLoad and HStore
        ws.vHLoad.swap(ws.vHStore);

        // Initial H for segment 0 comes from previous column's last segment shifted left by 1 lane
        __m256i vH = avx2_slli_epi16_by1(ws.vHLoad[seg_len - 1]);

        for (int i = 0; i < seg_len; ++i) {
            // Load 16 int8_t scores and sign-extend to 16 int16_t
            __m128i p8 = _mm_loadu_si128((const __m128i*)(prof + i * 16));
            __m256i vP = _mm256_cvtepi8_epi16(p8);

            // H = max(0, H_diag + score)
            vH = _mm256_adds_epi16(vH, vP);
            vH = _mm256_max_epi16(vH, vZero);

            // Load E and compare
            __m256i vE = ws.vE[i];
            vH = _mm256_max_epi16(vH, vE);
            vH = _mm256_max_epi16(vH, vF);

            // Track global maximum
            vMaxScore = _mm256_max_epi16(vMaxScore, vH);

            // Store H
            ws.vHStore[i] = vH;

            // Update E for next column: max(H - GAP_FIRST, E - GAP_EXT)
            __m256i vH_open = _mm256_subs_epi16(vH, vGapFirst);
            vE = _mm256_subs_epi16(vE, vGapExt);
            ws.vE[i] = _mm256_max_epi16(vE, vH_open);

            // Update F for next segment: max(H - GAP_FIRST, F - GAP_EXT)
            vF = _mm256_subs_epi16(vF, vGapExt);
            vF = _mm256_max_epi16(vF, vH_open);

            // Load next H_diag
            vH = ws.vHLoad[i];
        }

        // Lazy-F loop to propagate vertical gaps across segment boundaries
        vF = avx2_slli_epi16_by1(vF);
        int i = 0;
        while (true) {
            __m256i vH_cur = ws.vHStore[i];
            __m256i vH_open = _mm256_subs_epi16(vH_cur, vGapFirst);
            __m256i vCmp = _mm256_cmpgt_epi16(vF, vH_open);
            if (_mm256_testz_si256(vCmp, vCmp)) break;

            vH_cur = _mm256_max_epi16(vH_cur, vF);
            ws.vHStore[i] = vH_cur;
            vMaxScore = _mm256_max_epi16(vMaxScore, vH_cur);

            // Also update E if new H opens a better horizontal gap
            __m256i vH_new_open = _mm256_subs_epi16(vH_cur, vGapFirst);
            ws.vE[i] = _mm256_max_epi16(ws.vE[i], vH_new_open);

            vF = _mm256_subs_epi16(vF, vGapExt);
            if (++i >= seg_len) {
                vF = avx2_slli_epi16_by1(vF);
                i = 0;
            }
        }
    }

    // Horizontal max across 16 int16_t lanes
    __m128i hi = _mm256_extracti128_si256(vMaxScore, 1);
    __m128i lo = _mm256_castsi256_si128(vMaxScore);
    __m128i m128 = _mm_max_epi16(lo, hi);
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 8));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 4));
    m128 = _mm_max_epi16(m128, _mm_srli_si128(m128, 2));
    return (int)(int16_t)_mm_extract_epi16(m128, 0);
}
#endif

static inline int run_sw(const Query& q, const uint8_t* t_seq, int t_len, SWWorkspace& ws) {
#if defined(__AVX2__)
    return sw_striped_avx2(q, t_seq, t_len, ws);
#else
    return sw_scalar_ref(q, t_seq, t_len, ws);
#endif
}

// ---------------------------------------------------------------------------
// 6. Streaming Target FASTA Chunk Reader
// ---------------------------------------------------------------------------
struct TargetSeq {
    std::string id;
    std::vector<uint8_t> seq;
};

class FastaStreamReader {
public:
    explicit FastaStreamReader(const std::string& path) : file_(std::fopen(path.c_str(), "rb")) {
        if (!file_) {
            std::cerr << "Error: cannot open database file " << path << "\n";
            std::exit(1);
        }
        buf_.resize(1 << 22); // 4 MB read buffer
    }
    ~FastaStreamReader() {
        if (file_) std::fclose(file_);
    }

    bool read_chunk(std::vector<TargetSeq>& out, size_t max_seqs, size_t max_res) {
        out.clear();
        size_t res_count = 0;

        while (out.size() < max_seqs && res_count < max_res) {
            if (!next_line()) break;
            if (line_.empty()) continue;
            if (line_[0] == '>') {
                if (have_cur_) {
                    res_count += cur_.seq.size();
                    out.push_back(std::move(cur_));
                    cur_ = TargetSeq{};
                }
                size_t start = 1;
                while (start < line_.size() && (line_[start] == ' ' || line_[start] == '\t')) ++start;
                size_t end = start;
                while (end < line_.size() && line_[end] != ' ' && line_[end] != '\t') ++end;
                cur_.id.assign(line_.data() + start, end - start);
                have_cur_ = true;
            } else if (have_cur_) {
                for (unsigned char c : line_) {
                    if (c > ' ') cur_.seq.push_back(CHAR_TO_AA[c]);
                }
            }
        }
        if (eof_ && have_cur_) {
            out.push_back(std::move(cur_));
            cur_ = TargetSeq{};
            have_cur_ = false;
        }
        return !out.empty();
    }

private:
    bool next_line() {
        line_.clear();
        while (true) {
            if (pos_ >= len_) {
                len_ = std::fread(buf_.data(), 1, buf_.size(), file_);
                pos_ = 0;
                if (len_ == 0) {
                    eof_ = true;
                    return !line_.empty();
                }
            }
            const char* start = buf_.data() + pos_;
            const char* nl = (const char*)std::memchr(start, '\n', len_ - pos_);
            if (nl) {
                size_t chunk_len = (size_t)(nl - start);
                if (chunk_len > 0 && start[chunk_len - 1] == '\r') --chunk_len;
                line_.append(start, chunk_len);
                pos_ = (size_t)(nl - buf_.data()) + 1;
                return true;
            } else {
                size_t rem = len_ - pos_;
                if (rem > 0 && start[rem - 1] == '\r') --rem;
                line_.append(start, rem);
                pos_ = len_;
            }
        }
    }

    FILE* file_ = nullptr;
    std::vector<char> buf_;
    size_t pos_ = 0;
    size_t len_ = 0;
    bool eof_ = false;
    std::string line_;
    TargetSeq cur_;
    bool have_cur_ = false;
};

// ---------------------------------------------------------------------------
// 7. Hit Storage & Top-K Min-Heap
// ---------------------------------------------------------------------------
struct Hit {
    uint32_t qid;
    float bitscore;
    uint32_t tlen;
    std::string target_id;
};

struct HeapHit {
    float bitscore;
    uint32_t tlen;
    std::string target_id;
};

// Min-heap comparator (smallest bitscore on top for eviction)
struct HeapHitGreater {
    bool operator()(const HeapHit& a, const HeapHit& b) const {
        if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
        return a.target_id < b.target_id;
    }
};

// ---------------------------------------------------------------------------
// 8. Per-Thread Search State (Diagonal Double-Hit Prefilter + Ungapped + SW)
// ---------------------------------------------------------------------------
struct DiagSlot {
    uint32_t stamp;
    int32_t d0;
    int32_t d1;
    uint16_t j0;
    uint16_t j1;
};

struct Candidate {
    uint32_t qid;
    int32_t diag;
    int32_t qpos;
    int32_t tpos;
};

static inline double raw_to_bitscore(int raw_score) {
    return (KA_LAMBDA * (double)raw_score - std::log(KA_K)) / std::log(2.0);
}

static inline double bitscore_to_evalue(double bitscore, size_t qlen, size_t db_res) {
    // E = m * N * 2^(-B)
    double log2_e = std::log2((double)std::max<size_t>(1, qlen)) +
                    std::log2((double)std::max<size_t>(1, db_res)) - bitscore;
    if (log2_e < -1000.0) return 0.0;
    return std::pow(2.0, log2_e);
}

// ---------------------------------------------------------------------------
// 9. Unit Self-Test for AVX2 SW Exactness
// ---------------------------------------------------------------------------
static int run_selftest() {
    std::srand(42);
    SWWorkspace ws;
    for (int trial = 0; trial < 300; ++trial) {
        int qlen = 1 + (std::rand() % 400);
        int tlen = 1 + (std::rand() % 400);
        Query q;
        q.id = "q";
        q.seq.resize(qlen);
        for (int i = 0; i < qlen; ++i) q.seq[i] = (uint8_t)(std::rand() % 21);
        compute_query_bias_and_profile(q, 1.0f);

        std::vector<uint8_t> t(tlen);
        for (int i = 0; i < tlen; ++i) t[i] = (uint8_t)(std::rand() % 21);
        // Inject a homologous block half the time
        if (trial % 2 == 0 && qlen > 20 && tlen > 20) {
            int blk = std::min(std::min(qlen, tlen) / 2, 60);
            int qs = std::rand() % (qlen - blk);
            int ts = std::rand() % (tlen - blk);
            for (int k = 0; k < blk; ++k) {
                if (std::rand() % 3 != 0) t[ts + k] = q.seq[qs + k];
            }
        }

        int ref = sw_scalar_ref(q, t.data(), tlen, ws);
        int fast = run_sw(q, t.data(), tlen, ws);
        if (ref != fast) {
            std::cerr << "SW MISMATCH on trial " << trial << " qlen=" << qlen
                      << " tlen=" << tlen << " ref=" << ref << " fast=" << fast << "\n";
            return 1;
        }
    }
    std::cerr << "Self-test PASSED (300/300 bit-exact AVX2 SW matches).\n";
    return 0;
}

} // namespace kestrel

int main(int argc, char** argv) {
    using namespace kestrel;
    init_tables();

    if (argc == 2 && std::string(argv[1]) == "--selftest") {
        return run_selftest();
    }
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] << " <queries.faa> <db.faa> <out.tsv> <threads>\n";
        return 1;
    }

    const std::string queries_path = argv[1];
    const std::string db_path = argv[2];
    const std::string out_path = argv[3];
    int num_threads = std::max(1, std::atoi(argv[4]));

    // Inspect DB file size to adapt prefilter thresholds smoothly to search space
    struct stat st{};
    size_t db_bytes = 0;
    if (stat(db_path.c_str(), &st) == 0 && st.st_size > 0) {
        db_bytes = (size_t)st.st_size;
    }
    double est_db_res = std::max(1e5, 0.80 * (double)db_bytes);

    // Tunable parameters (v0.1.0 baseline)
    constexpr float COMP_BIAS_WEIGHT = 1.0f;
    constexpr double EVALUE_CUTOFF = 10.0;
    constexpr size_t MAX_HITS_PER_QUERY = 4000;

    // Adaptive k-mer threshold & ungapped threshold based on log10(est_db_res)
    // Mini/All-vs-all (~3M res): kmer_thresh = 20*4=80, ungapped = 26
    // Large DB (~2B res):        kmer_thresh = 23*4=92, ungapped = 36
    // Huge DB (~10B res):        kmer_thresh = 24*4=96, ungapped = 39
    int kmer_thresh_x4 = 84;
    int ungapped_thresh = 28;
    int min_raw_sw_floor = 38;
    if (est_db_res < 3e7) {
        kmer_thresh_x4 = 80;    // T=20.0 (very sensitive for SCOPe-scale)
        ungapped_thresh = 26;
        min_raw_sw_floor = 38;
    } else if (est_db_res < 5e8) {
        kmer_thresh_x4 = 88;    // T=22.0
        ungapped_thresh = 32;
        min_raw_sw_floor = 48;
    } else if (est_db_res < 4e9) {
        kmer_thresh_x4 = 92;    // T=23.0 (6.7M targets)
        ungapped_thresh = 35;
        min_raw_sw_floor = 54;
    } else {
        kmer_thresh_x4 = 96;    // T=24.0 (30.4M targets)
        ungapped_thresh = 38;
        min_raw_sw_floor = 58;
    }

    auto queries = read_queries(queries_path, COMP_BIAS_WEIGHT);
    const size_t Q = queries.size();
    if (Q == 0) {
        std::cerr << "Error: no queries found\n";
        return 1;
    }

    // Precompute per-query minimum bitscore floor corresponding to generous E=50 on estimated DB
    std::vector<float> q_min_bitscore(Q);
    for (size_t q = 0; q < Q; ++q) {
        double m = std::max(1.0, (double)queries[q].seq.size());
        double b_floor = std::log2(m * est_db_res / 50.0);
        q_min_bitscore[q] = (float)std::max(18.0, b_floor);
    }

    // Build query-side 13-letter 6-mer index
    QueryIndex qidx = build_query_index(queries, kmer_thresh_x4, num_threads);

    // Per-query top-K min-heaps
    std::vector<std::vector<HeapHit>> heaps(Q);
    for (size_t q = 0; q < Q; ++q) heaps[q].reserve(256);

    // Stream database in chunks
    FastaStreamReader reader(db_path);
    std::vector<TargetSeq> chunk;
    size_t total_db_seqs = 0;
    size_t total_db_res = 0;

    // Chunk sizing: ~50,000 seqs or ~16M residues per chunk (~16-32 MB)
    constexpr size_t CHUNK_MAX_SEQS = 50000;
    constexpr size_t CHUNK_MAX_RES = 16000000;

    // Reusable per-thread buffers across chunks
    std::vector<std::vector<DiagSlot>> t_diags(num_threads);
    std::vector<std::vector<uint32_t>> t_hit_stamp(num_threads);
    std::vector<SWWorkspace> t_sw(num_threads);
    std::vector<std::vector<Hit>> t_hits(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        t_diags[t].assign(Q, DiagSlot{0, 0, 0, 0, 0});
        t_hit_stamp[t].assign(Q, 0);
    }

    uint32_t global_stamp_base = 1;

    while (reader.read_chunk(chunk, CHUNK_MAX_SEQS, CHUNK_MAX_RES)) {
        const size_t n_targets = chunk.size();
        for (const auto& t : chunk) {
            total_db_seqs++;
            total_db_res += t.seq.size();
        }

        for (int t = 0; t < num_threads; ++t) t_hits[t].clear();

        std::atomic<size_t> next_t{0};
        auto search_worker = [&](int tid) {
            auto& diags = t_diags[tid];
            auto& hit_stamp = t_hit_stamp[tid];
            auto& sw = t_sw[tid];
            auto& out_hits = t_hits[tid];
            std::vector<Candidate> cands;
            cands.reserve(256);

            const uint32_t* offsets = qidx.offsets.data();
            const uint32_t* e32 = qidx.entries32.data();
            const uint64_t* e64 = qidx.entries64.data();
            const bool compact = qidx.compact;

            while (true) {
                size_t start = next_t.fetch_add(32, std::memory_order_relaxed);
                if (start >= n_targets) break;
                size_t end = std::min(start + 32, n_targets);

                for (size_t ti = start; ti < end; ++ti) {
                    const TargetSeq& target = chunk[ti];
                    const int tlen = (int)target.seq.size();
                    if (tlen < KMER_K) continue;
                    const uint8_t* tseq = target.seq.data();
                    const uint32_t stamp = global_stamp_base + (uint32_t)ti;

                    cands.clear();

                    // Rolling base-13 6-mer scan over target
                    uint32_t code = 0;
                    int valid_run = 0;
                    for (int j = 0; j < tlen; ++j) {
                        uint8_t r = AA_TO_RED[tseq[j]];
                        if (r >= RED_ALPHA) {
                            code = 0;
                            valid_run = 0;
                            continue;
                        }
                        if (valid_run < KMER_K) {
                            code = code * RED_ALPHA + r;
                            ++valid_run;
                            if (valid_run < KMER_K) continue;
                        } else {
                            uint8_t old_r = AA_TO_RED[tseq[j - KMER_K]];
                            code = (code - old_r * POW13[KMER_K - 1]) * RED_ALPHA + r;
                        }

                        const int pos_j = j - (KMER_K - 1);
                        const uint32_t beg = offsets[code];
                        const uint32_t fin = offsets[code + 1];
                        if (beg == fin) continue;

                        for (uint32_t p = beg; p < fin; ++p) {
                            uint32_t qid;
                            int32_t qpos;
                            if (compact) {
                                uint32_t v = e32[p];
                                qid = v >> 16;
                                qpos = (int32_t)(v & 0xFFFFu);
                            } else {
                                uint64_t v = e64[p];
                                qid = (uint32_t)(v >> 24);
                                qpos = (int32_t)(v & 0xFFFFFFu);
                            }

                            const int32_t diag = qpos - pos_j;
                            DiagSlot& ds = diags[qid];
                            if (ds.stamp != stamp) {
                                ds.stamp = stamp;
                                ds.d0 = diag;
                                ds.j0 = (uint16_t)pos_j;
                                ds.d1 = std::numeric_limits<int32_t>::min();
                                ds.j1 = 0;
                            } else {
                                bool dbl = false;
                                if (ds.d0 == diag) {
                                    int dist = pos_j - (int)ds.j0;
                                    if (dist >= 1 && dist <= 64) dbl = true;
                                    ds.j0 = (uint16_t)pos_j;
                                } else if (ds.d1 == diag) {
                                    int dist = pos_j - (int)ds.j1;
                                    if (dist >= 1 && dist <= 64) dbl = true;
                                    ds.j1 = (uint16_t)pos_j;
                                } else {
                                    ds.d1 = ds.d0;
                                    ds.j1 = ds.j0;
                                    ds.d0 = diag;
                                    ds.j0 = (uint16_t)pos_j;
                                }
                                if (dbl && hit_stamp[qid] != stamp) {
                                    hit_stamp[qid] = stamp;
                                    cands.push_back({qid, diag, qpos, pos_j});
                                }
                            }
                        }
                    }

                    // Stage 2 & Stage 3 on candidates for this target
                    for (const auto& cand : cands) {
                        const Query& q = queries[cand.qid];
                        UngappedResult ures = ungapped_extend(q, tseq, tlen, cand.qpos, cand.tpos, 20);
                        if (ures.score < ungapped_thresh) continue;

                        // Window target for very long targets to keep SW O(qlen^2)
                        const int qlen = (int)q.seq.size();
                        int win_lo = 0, win_hi = tlen;
                        if (tlen > qlen + 256) {
                            int pad = qlen + 96;
                            win_lo = std::max(0, ures.t_mid - pad);
                            win_hi = std::min(tlen, ures.t_mid + pad);
                        }
                        int raw_sw = run_sw(q, tseq + win_lo, win_hi - win_lo, sw);
                        if (raw_sw < min_raw_sw_floor) continue;

                        float bs = (float)raw_to_bitscore(raw_sw);
                        if (bs >= q_min_bitscore[cand.qid]) {
                            out_hits.push_back({cand.qid, bs, (uint32_t)tlen, target.id});
                        }
                    }
                }
            }
        };

        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (int t = 0; t < num_threads; ++t) workers.emplace_back(search_worker, t);
        for (auto& w : workers) w.join();

        global_stamp_base += (uint32_t)n_targets + 1;
        // Handle stamp wraparound safely (only happens after 4 billion targets)
        if (global_stamp_base > 0xF0000000u) {
            for (int t = 0; t < num_threads; ++t) {
                std::fill(t_diags[t].begin(), t_diags[t].end(), DiagSlot{0, 0, 0, 0, 0});
                std::fill(t_hit_stamp[t].begin(), t_hit_stamp[t].end(), 0);
            }
            global_stamp_base = 1;
        }

        // Merge thread hits into per-query top-K heaps
        for (int t = 0; t < num_threads; ++t) {
            for (auto& h : t_hits[t]) {
                auto& heap = heaps[h.qid];
                if (heap.size() < MAX_HITS_PER_QUERY) {
                    heap.push_back({h.bitscore, h.tlen, std::move(h.target_id)});
                    std::push_heap(heap.begin(), heap.end(), HeapHitGreater{});
                } else if (h.bitscore > heap.front().bitscore) {
                    std::pop_heap(heap.begin(), heap.end(), HeapHitGreater{});
                    heap.back() = {h.bitscore, h.tlen, std::move(h.target_id)};
                    std::push_heap(heap.begin(), heap.end(), HeapHitGreater{});
                }
            }
        }
    }

    // Final sorting, exact E-value calculation, and buffered output
    FILE* out = std::fopen(out_path.c_str(), "wb");
    if (!out) {
        std::cerr << "Error: cannot open output file " << out_path << "\n";
        return 1;
    }
    static char out_buf[1 << 20];
    std::setvbuf(out, out_buf, _IOFBF, sizeof(out_buf));

    for (size_t qid = 0; qid < Q; ++qid) {
        auto& heap = heaps[qid];
        if (heap.empty()) continue;

        // Sort descending by bitscore, ascending by target_id on ties
        std::sort(heap.begin(), heap.end(), [](const HeapHit& a, const HeapHit& b) {
            if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
            return a.target_id < b.target_id;
        });

        const std::string& qid_str = queries[qid].id;
        const size_t qlen = queries[qid].seq.size();
        size_t written = 0;
        std::string prev_tid;
        for (const auto& h : heap) {
            if (written >= MAX_HITS_PER_QUERY) break;
            if (!prev_tid.empty() && h.target_id == prev_tid) continue; // safety dedup
            double ev = bitscore_to_evalue((double)h.bitscore, qlen, total_db_res);
            if (ev > EVALUE_CUTOFF) break; // sorted by bitscore desc => ev monotone non-decreasing!
            std::fprintf(out, "%s\t%s\t%.3e\t%.2f\n",
                         qid_str.c_str(), h.target_id.c_str(), ev, (double)h.bitscore);
            prev_tid = h.target_id;
            ++written;
        }
    }
    std::fclose(out);
    return 0;
}
