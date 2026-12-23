#!/usr/bin/env python3
"""Check the KV copies of strata-glimmer's HIP engine (save_kv, load_kv, copy_kv) without a GPU.

The code is taken as it is from glimmer_hip_engine.cu and compiled against a stand-in for the card: a queue that does its
work as late as it may. Checked: every byte comes back and no other byte changes, also when a copy uses the memory of an
earlier one; no pinned memory, no host memory or too little free host RAM means "no copy" and not an error, and then
nothing unused stays reserved; after a failed call the next copy is right again. Not checked: the driver, speed.
The code is found by the texts given to section(). When they move, change them here.
Run with Python 3 and a C++20 compiler (CXX, default c++), or with pytest.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

GLIMMER = Path(__file__).resolve().parents[1] / 'engine/src/glimmer'


def section(text, first, end):
    start = text.index(first)
    return text[start:text.index(end, start)]


CARD = r'''
#include <sys/mman.h>
bool no_host_memory = false;
size_t new_blocks = 0, mapped = 0;        // blocks asked of the system so far, bytes that are out now
void* host_mmap(void* at, size_t n, int prot, int flags, int fd, off_t off) {
    if (no_host_memory) return MAP_FAILED;
    void* p = ::mmap(at, n, prot, flags, fd, off);
    if (p != MAP_FAILED) { ++new_blocks; mapped += n; }
    return p;
}
int host_munmap(void* p, size_t n) { mapped -= n; return ::munmap(p, n); }
#define mmap host_mmap
#define munmap host_munmap
#include "glimmer_kv_keep.hpp"
#undef mmap
#undef munmap
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
using namespace strata::glimmer;
#define REQUIRE(x) do { if (!(x)) { std::printf("FAILED: %s (line %d)\n", #x, __LINE__); std::exit(1); } } while (0)

using cudaError_t = int;
using cudaStream_t = int;
using cudaEvent_t = size_t*;
constexpr int cudaSuccess = 0, cudaErrorMemoryAllocation = 2, kBroken = 3, kStream = 17;
constexpr int cudaHostAllocPortable = 1, cudaEventDefault = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2;
std::vector<std::function<void()>> work;  // the card's queue; nothing in it runs before somebody waits for it
size_t done = 0;
bool no_memory = false;                   // no pinned memory
int calls = 0, fail_at = 0;               // the call with this number fails
int rows_wanted = 0, rows_mapped = 0;

bool broken() { return ++calls == fail_at; }
int finish(size_t n) { while (done < n) work[done++](); return cudaSuccess; }
const char* cudaGetErrorString(int e) { return e == cudaErrorMemoryAllocation ? "out of memory" : "broken"; }
int cudaGetLastError() { return cudaSuccess; }
int cudaSetDevice(int) { return cudaSuccess; }
int cudaHostAlloc(uint8_t** p, size_t n, unsigned) {
    if (no_memory) return cudaErrorMemoryAllocation;
    *p = new uint8_t[n]{};
    return cudaSuccess;
}
void cudaFreeHost(uint8_t* p) { delete[] p; }
int cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = new size_t(0); return cudaSuccess; }
void cudaEventDestroy(cudaEvent_t e) { delete e; }
int cudaEventRecord(cudaEvent_t e, int stream) {
    REQUIRE(stream == kStream);
    if (broken()) return kBroken;
    *e = work.size();
    return cudaSuccess;
}
int cudaEventSynchronize(cudaEvent_t e) { return broken() ? kBroken : finish(*e); }
int cudaStreamSynchronize(int stream) {
    REQUIRE(stream == kStream);
    return broken() ? kBroken : finish(work.size());
}
int cudaMemcpyAsync(void* to, const void* from, size_t n, int kind, int stream) {
    REQUIRE(stream == kStream);
    if (kind == cudaMemcpyHostToDevice) REQUIRE(rows_mapped >= rows_wanted);
    if (broken()) return kBroken;
    work.push_back([=] { std::memcpy(to, from, n); });
    return cudaSuccess;
}
'''

ENGINE = r'''
struct Engine {
    using __half = uint16_t;
    enum class KvMode { Fp16, Q8 };
    struct Config { int n_layers = 2, n_kv = 1, head_dim = 1, sw_pattern[2] = {0, 1}; bool enabled = true; };
    struct { Config cfg, df_cfg; int num_gpus = 1; } model;
    struct Workspace {
        int stream = kStream;
        uint8_t *cache_k[2], *cache_v[2], *cache_k8[2], *cache_v8[2], *df_cache_k[2], *df_cache_v[2];
    } ws[1]{};
    struct Budget { size_t usable_budget_bytes; };
    size_t host_ram = 1ull << 35;                  // free if there were no copies
    KvMode global_kv_mode = KvMode::Fp16, swa_kv_mode = KvMode::Q8;
    bool keep_kv = true, paged_batch_active = false;
    int parallel_slots = 1, target_swa_ring_cap = 19, draft_kv_ring_cap = 27;
    size_t kv_row_bytes_for_mode(KvMode m, int, int) { return m == KvMode::Fp16 ? 2 : 1; }
    Budget probe_host_ram_budget() { return {host_ram - mapped}; }
    void ensure_kv_mapped(int rows) { rows_mapped = rows; }
'''

CASES = r'''
};

// One global layer (2 bytes per row, no limit), one ring layer (1 byte, 19 rows), one draft layer (2 bytes, 27 rows), K and V each,
// and bytes behind them that nobody may touch.
constexpr size_t H = 4u << 20;            // half of the pinned buffer
constexpr size_t kGlobal = 3 * H, kRing = 19, kDraft = 54, kEnd = 2 * (kGlobal + kRing + kDraft);
bool copied(size_t i, size_t rows, bool global, bool draft) {
    if (i < 2 * kGlobal) return global && i % kGlobal < 2 * rows;
    i -= 2 * kGlobal;
    if (i < 2 * kRing) return i % kRing < rows;
    i -= 2 * kRing;
    return i < 2 * kDraft && draft && i % kDraft < 2 * rows;
}

int main() {
    Engine e;
    e.model.df_cfg.n_layers = 1;
    std::vector<uint8_t> card(kEnd + 100), before(card.size());
    for (size_t i = 0; i < before.size(); ++i) before[i] = static_cast<uint8_t>((i * 73 + i / 251) % 253);  // never 255
    uint8_t* p = card.data();
    auto& w = e.ws[0];
    w.cache_k[0] = p;
    w.cache_v[0] = p + kGlobal;
    w.cache_k8[1] = p + 2 * kGlobal;
    w.cache_v8[1] = p + 2 * kGlobal + kRing;
    w.df_cache_k[0] = p + 2 * (kGlobal + kRing);
    w.df_cache_v[0] = p + 2 * (kGlobal + kRing) + kDraft;

    no_memory = true;
    REQUIRE(!e.save_kv(10, true, true) && work.empty() && e.kv_host_blocks.total() == 0);
    no_memory = false;

    int layouts = 0;
    for (size_t rows : {size_t(1), size_t(19), size_t(27), H / 2 - 1, H / 2, H / 2 + 1, H, H + 1, 3 * H / 2})
        for (bool global : {false, true})
            for (bool draft : {false, true}) {
                card = before;
                auto h = e.save_kv(static_cast<int64_t>(rows), global, draft);
                REQUIRE(h && done == work.size());
                std::fill(card.begin(), card.end(), uint8_t(255));
                rows_wanted = static_cast<int>(rows);
                rows_mapped = 0;
                e.load_kv(h.get());
                REQUIRE(done == work.size());
                for (size_t i = 0; i < card.size(); ++i) {
                    if (card[i] == (copied(i, rows, global, draft) ? before[i] : 255)) continue;
                    std::printf("FAILED: byte %zu after %zu rows, global %d, draft %d\n", i, rows, global, draft);
                    return 1;
                }
                ++layouts;
            }

    // The largest layout takes 6 * H and a few bytes: 7 blocks, and all copies before it used the same ones.
    const size_t rows = 3 * H / 2, blocks = 7;
    const auto held = [&](size_t n) { return e.kv_host_blocks.total() == n && mapped == n * Engine::kKvBlock; };
    REQUIRE(held(blocks) && new_blocks == blocks);

    // Two copies at the same time do not share a block.
    rows_wanted = static_cast<int>(rows);
    card = before;
    auto first = e.save_kv(rows, true, true);
    std::vector<uint8_t> other(before);
    for (size_t i = 0; i < kEnd; ++i) other[i] = static_cast<uint8_t>(before[i] ^ 0x5a);
    card = other;
    auto second = e.save_kv(rows, true, true);
    REQUIRE(held(2 * blocks));
    e.load_kv(first.get());
    REQUIRE(std::equal(card.begin(), card.begin() + kEnd, before.begin()));
    e.load_kv(second.get());
    REQUIRE(std::equal(card.begin(), card.begin() + kEnd, other.begin()));

    // Host RAM for so many blocks next to what has to stay free: spare blocks count as already there. When that is not enough, they are given back.
    second.reset();                                // 7 blocks in use, 7 spare
    const auto room = [&](size_t n) { e.host_ram = Engine::kKvHostFree + n * Engine::kKvBlock; };
    const auto copy_of = [&](size_t n) { return e.save_kv(static_cast<int64_t>(n), true, true); };  // 7 blocks for `rows`, 5 for H
    room(2 * blocks);
    second = copy_of(rows);
    REQUIRE(second && held(2 * blocks) && new_blocks == 2 * blocks);
    second.reset();
    room(2 * blocks - 1);                          // others took a little: not enough for a copy of the same size
    REQUIRE(!copy_of(rows) && held(blocks));
    room(2 * blocks);
    second = copy_of(rows);                        // new memory, exactly enough
    REQUIRE(second && held(2 * blocks) && new_blocks == 3 * blocks);
    second.reset();
    room(2 * blocks - 1);
    second = copy_of(H);                           // a smaller one: 5 blocks fit when the 7 spare ones are given back
    REQUIRE(second && held(blocks + 5));
    second.reset();
    e.host_ram = 1ull << 35;
    no_host_memory = true;
    REQUIRE(copy_of(H) && held(blocks + 5));   // needs no new memory
    REQUIRE(!copy_of(rows) && held(blocks));   // needs 2 more
    no_host_memory = false;
    std::fill(card.begin(), card.end(), uint8_t(255));
    e.load_kv(first.get());                        // all that did not touch the first copy
    REQUIRE(std::equal(card.begin(), card.begin() + kEnd, before.begin()));
    first.reset();

    // Every call to the card fails once. The failed copy may leave work in the queue; the next one must still be right.
    card = before;
    const auto good = e.save_kv(rows, true, true);
    int failures = 0;
    for (bool load : {false, true}) {
        const auto copy = [&] { load ? e.load_kv(good.get()) : void(e.save_kv(rows, true, true)); };
        calls = 0;
        copy();
        const int n = calls;
        for (int k = 1; k <= n; ++k) {
            if (!load) std::fill(card.begin(), card.end(), uint8_t(255));
            bool thrown = false;
            calls = 0;
            fail_at = k;
            try { copy(); } catch (const CudaError&) { thrown = true; }
            fail_at = 0;
            REQUIRE(thrown);
            e.load_kv(good.get());
            REQUIRE(done == work.size() && std::equal(card.begin(), card.begin() + kEnd, before.begin()));
            REQUIRE(held(2 * blocks));  // those of the failed copy came back
            ++failures;
        }
    }
    std::printf("no memory: no copy; %d layouts and %d failed calls: all bytes right, no block lost\n", layouts, failures);
}
'''


def check(source=GLIMMER / 'hip/glimmer_hip_engine.cu'):
    hip = Path(source).read_text(encoding='utf-8')
    model = (GLIMMER / 'glimmer_model.hpp').read_text(encoding='utf-8')
    code = '\n'.join([
        CARD, 'namespace strata::glimmer {',
        section(model, 'struct CudaError', 'inline size_t row_byte_size'),
        section(hip, 'template <typename T>\nstruct PinnedBuf', '// ---- Cleanroom Type'), '}', ENGINE,
        section(hip, '    static constexpr size_t kKvHostFree', '    // match_prefix_ids()'), CASES])
    with tempfile.TemporaryDirectory(prefix='strata-glimmer-kv-copy-') as folder:
        cpp, binary = Path(folder) / 'copy.cpp', Path(folder) / 'copy'
        cpp.write_text(code, encoding='utf-8')
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++20', '-O2', '-Wall', '-Wextra', '-I', str(GLIMMER), '-I', str(GLIMMER.parents[1] / 'include'),
                        str(cpp), '-o', str(binary)], check=True)
        return subprocess.run([str(binary)]).returncode


def test_kv_copies():
    import pytest
    if not shutil.which(os.environ.get('CXX', 'c++')):
        pytest.skip('no C++ compiler')
    assert check() == 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, default=GLIMMER / 'hip/glimmer_hip_engine.cu')
    sys.exit(check(parser.parse_args().source))
