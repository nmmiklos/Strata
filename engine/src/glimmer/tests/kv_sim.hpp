#pragma once
// kv_sim.hpp - a ring-exact model of the engine's KV caches for KvKeeper (glimmer_kv_keep.hpp), which it drives like the engine does.
//
// Every cache row carries (position, hash of all tokens up to it).  Before a pass the model checks every row that pass
// would read, so a wrong reuse decision, a stale checkpoint or a ring overwrite is an error, not a silent difference.
// Host only.  It mirrors GlimmerEngine::generate() and the multimodal path in glimmer_main.cpp: match, prefill in chunks
// (image spans as passes of their own), tap window, drafting rounds of block_size rows, rejected drafts left in the rings,
// cached_prompt = prompt + generated[:-1].

#include "../glimmer_kv_keep.hpp"

#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <utility>

namespace kvsim {

using namespace strata::glimmer;

struct Shape {
    int window = 2048, chunk = 1024, cap = 3072;   // target sliding-window layers
    int dwindow = 2048, dcap = 2080, block = 16;   // drafter
    int max_ctx = 131072;
    bool dflash = true;
    int32_t start_id = 200022, user_id = -7, eot_id = 200008;
    size_t target_row_bytes = 39936, draft_row_bytes = 20480, global_row_bytes = 4160;
    size_t block_bytes = 4u << 20;                 // copies take whole blocks of host RAM
};

struct Policy {
    bool a = false;    // keep the target's cache when only the drafter's ring is short
    bool a2 = false;   // keep the finished chunks when a prefill is cancelled
    bool b = false;    // ring checkpoints
    bool c = false;    // parked conversations
    KvKeeper keep;                                 // its settings; the engine's by default
    bool verify_best = false;                      // compare every plan with an exhaustive search by row contents
    // deliberate mistakes, to prove that the checks can fail
    bool bug_no_trim = false, bug_slack = false, bug_clamp_after = false, bug_floor = false;
    int no_ram_every = 0;                          // every n-th copy finds no room
};

struct Request {
    std::vector<int32_t> prompt, gen;
    int cancel_at = -1;                            // hang up once this many prompt tokens are read
    int max_new = 0;                               // 0: gen.size()
    std::vector<std::pair<int, int>> images;       // [first, last) spans that must not be split
};

struct Outcome {
    int prompt = 0, held = 0, matched = 0, cached = 0, read = 0;
    int source = kResumeCold;
    bool refused = false, cancelled = false, parked_in = false, parked_out = false;
    int draft_missing = 0;                         // drafter rows missing at the first draft
    int checkpoints = 0, parked = 0;
    size_t copied_in = 0, copied_out = 0, ram = 0;
};

struct Cell { int64_t pos = -1; uint64_t hash = 0; };
constexpr uint64_t kJunk = 0xBADull;               // a row of a rejected draft, or of the drafter's own guess

struct HeapBlocks {                                 // blocks of a few bytes, too small for pages of their own
    static void* map(size_t bytes) noexcept { return std::malloc(bytes); }
    static void unmap(void* p, size_t) noexcept { std::free(p); }
};

struct Copy {
    std::vector<Cell> target, draft;                // draft or global empty: not copied
    std::vector<uint64_t> global;
    size_t bytes = 0;
    std::shared_ptr<size_t> all;                    // host RAM of all copies that exist
    BlockPool<HeapBlocks>* pool = nullptr;          // eight bytes stand for a block; each holds the number of the copy it belongs to
    BlockPool<HeapBlocks>::Blocks blocks;
    uint64_t number = 0;
    ~Copy() {
        if (all) *all -= bytes;
        if (pool) pool->give(blocks);
    }
};

class Engine {
public:
    Shape s;
    Policy p;
    int errors = 0;
    std::string first_error;

    // the engine's fields
    std::vector<int32_t> cached_prompt;
    int kv_valid_end = 0;
    bool kv_corrupted = false;
    int target_sw_win = 0, target_swa_ring_cap = 0;
    int64_t target_swa_oldest = 0, draft_kv_oldest = 0, draft_kv_valid_from = 0;
    BlockPool<HeapBlocks> pool_{sizeof(uint64_t)};
    KvKeeper keeper;

    Engine(Shape shape, Policy policy, uint32_t seed = 1)
        : s(shape), p(policy), target_sw_win(shape.window), target_swa_ring_cap(shape.cap), keeper(policy.keep),
          global_(static_cast<size_t>(shape.max_ctx), 0), target_(static_cast<size_t>(shape.cap)), draft_(static_cast<size_t>(shape.dcap)), rng_(seed) {
        keeper.start_id = s.start_id;
        keeper.user_id = s.user_id;
        keeper.end_id = s.eot_id;
        if (!p.c) keeper.min_loss = INT32_MAX;     // nothing is worth parking
    }

    // ---- what KvKeeper needs of an engine
    size_t kv_range_bytes(int64_t rows, bool global, bool draft) const {
        auto part = [rows](int64_t cap, size_t row_bytes) { return static_cast<size_t>(std::min(rows, cap)) * row_bytes; };
        const size_t n = part(s.cap, s.target_row_bytes) + (draft && s.dflash ? part(s.dcap, s.draft_row_bytes) : 0) + (global ? part(rows, s.global_row_bytes) : 0);
        return (n + s.block_bytes - 1) / s.block_bytes * s.block_bytes;
    }
    std::shared_ptr<void> save_kv(int64_t rows, bool global, bool draft) {
        ++saves_;
        if (p.no_ram_every > 0 && saves_ % static_cast<uint64_t>(p.no_ram_every) == 0) {
            pool_.release();
            return nullptr;
        }
        auto c = std::make_shared<Copy>();
        c->bytes = kv_range_bytes(rows, global, draft);
        c->all = all_copies_;
        c->pool = &pool_;
        c->number = saves_;
        const size_t n = c->bytes / s.block_bytes, fresh = pool_.missing(n), blocks = pool_.total();
        if (!pool_.take(n, c->blocks) || c->blocks.size() != n || pool_.total() != blocks + fresh) fail("wrong number of blocks for a copy");
        for (auto& b : c->blocks) std::memcpy(b.get(), &c->number, sizeof c->number);
        if (pool_.total() * s.block_bytes > keeper.budget) fail("more blocks than the budget allows");
        *all_copies_ += c->bytes;
        if (*all_copies_ > keeper.budget) fail("more host RAM than the budget while a copy is made");
        copied_out_ += c->bytes;
        c->target = target_;
        if (draft && s.dflash) c->draft = draft_;
        if (global) c->global.assign(global_.begin(), global_.begin() + static_cast<std::ptrdiff_t>(rows));
        return c;
    }
    void load_kv(const void* copy) {
        const Copy& c = *static_cast<const Copy*>(copy);
        for (const auto& b : c.blocks) {
            if (std::memcmp(b.get(), &c.number, sizeof c.number) != 0) fail("a block of a copy was given to another one");
        }
        target_ = c.target;
        if (!c.draft.empty()) draft_ = c.draft;
        std::copy(c.global.begin(), c.global.end(), global_.begin());
        copied_in_ += c.bytes;
    }

    Outcome run(const Request& q) {
        Outcome o;
        const int n = static_cast<int>(q.prompt.size());
        o.prompt = n;
        o.held = kv_corrupted ? 0 : static_cast<int>(cached_prompt.size());
        const int max_new = q.max_new > 0 ? q.max_new : static_cast<int>(q.gen.size());
        if (n <= 0 || static_cast<int64_t>(n) + max_new > s.max_ctx) {      // refused before anything is touched
            o.refused = true;
            return finish(o);
        }
        const std::vector<uint64_t> h = prefix_hashes(q);
        const MultimodalPlan mm = segments(q);
        std::function<int(int)> clamp;
        if (!q.images.empty()) clamp = [&mm](int m) { return clamp_multimodal_prefix_reuse(mm, m); };

        const int best = p.a && p.verify_best ? best_by_content(q, h, clamp) : -1;
        std::string before;                                                  // for the message below
        if (best >= 0) {
            before = "; live 0.." + std::to_string(o.held) + " from row " + std::to_string(target_swa_oldest) + ", copies";
            for (const auto& c : keeper.checkpoints) before += " " + std::to_string(c.pos) + "(" + std::to_string(c.target_oldest) + ")";
            for (const auto& im : q.images) before += " image " + std::to_string(im.first) + ".." + std::to_string(im.second);
            before += ", shared " + std::to_string(kv_corrupted ? 0 : shared_prefix(cached_prompt, q.prompt)) + " of " + std::to_string(n);
        }
        const ResumePlan plan = p.a ? prepare_retained(q, clamp, o) : prepare_today(q, clamp, o);
        if (best >= 0 && plan.cached != best)
            fail("resumed at " + std::to_string(plan.cached) + ", possible was " + std::to_string(best) + before);
        o.source = plan.source;
        o.cached = plan.cached;
        o.read = n - plan.cached;
        if (plan.cached == 0) kv_corrupted = false;                          // as in generate(): nothing old is read
        for (const auto& c : keeper.checkpoints)
            if (c.pos > plan.cached) fail("a copy reaches to row " + std::to_string(c.pos) + ", the caches only to " + std::to_string(plan.cached));
        if (kv_corrupted || kv_valid_end != plan.cached) fail("the caches are not marked as valid up to row " + std::to_string(plan.cached));
        if (o.parked_out && !o.parked_in && plan.cached >= o.held) fail("a conversation that goes on was copied to host RAM");
        for (int i = 0; i < plan.cached; ++i)
            if (global_[static_cast<size_t>(i)] != h[static_cast<size_t>(i)]) {
                fail("global row " + std::to_string(i) + " is not the prompt's");
                break;
            }

        // ---- read the rest of the prompt
        const int tap_start = s.dflash && s.dwindow > 0 ? std::max(0, n - s.dwindow) : 0;
        int pos = plan.cached;
        for (const MultimodalSegment& seg : mm.segments) {
            if (seg.end_pos <= pos) continue;
            const bool tail = seg.end_pos == n;
            const char* why = validate_explicit_continuation(
                pos, seg.end_pos, kv_corrupted, kv_valid_end, s.window, s.cap, target_swa_oldest, s.dflash, s.dwindow, s.block,
                draft_kv_oldest, draft_kv_valid_from, tail, p.a);
            if (why) fail("position " + std::to_string(pos) + ": " + why);
            while (pos < seg.end_pos) {
                const int m = std::min(s.chunk, seg.end_pos - pos);
                const bool taps = s.dflash && pos + m > tap_start;
                if (s.dflash && !taps) draft_kv_valid_from = std::max<int64_t>(draft_kv_valid_from, pos + m);
                target_pass(pos, m, h, m);
                if (taps) draft_write(pos, m, &h);
                if (p.b) keeper.rows_done(*this, pos, pos + m);
                pos += m;
                kv_valid_end = pos;
                if (q.cancel_at >= 0 && pos >= q.cancel_at) {
                    o.cancelled = true;
                    if (p.a2) cached_prompt.assign(q.prompt.begin(), q.prompt.begin() + pos);
                    else invalidate();
                    return finish(o);
                }
            }
        }

        // ---- decode: token gen[i] is fed at position n + i
        const int g = static_cast<int>(q.gen.size());
        int fed = 0;
        while (fed + 1 < g) {
            const int at = n + fed;
            const int w = s.dflash ? std::min(s.block, s.max_ctx - at) : 1;
            if (s.dflash) propose(at, h, fed == 0 ? &o.draft_missing : nullptr);
            int accepted = 0;
            while (accepted + 1 < w && rng_() % 5 < 3) ++accepted;
            const int commit = std::min(accepted + 1, g - 1 - fed);
            target_pass(at, w, h, commit);
            if (s.dflash) draft_write(at, commit, &h);
            fed += commit;
        }
        cached_prompt = q.prompt;
        if (g > 1) cached_prompt.insert(cached_prompt.end(), q.gen.begin(), q.gen.end() - 1);
        kv_valid_end = static_cast<int>(cached_prompt.size());
        return finish(o);
    }

    // prefill_tokens() and ingest_embeddings() on their own (PREFILL, IMG): rows [pos, pos + n) of tokens nobody knows.
    void explicit_rows(int pos, int n) {
        cached_prompt.clear();
        if (!keeper.tracking()) keeper.forget_live();
        if (pos == 0) target_swa_oldest = draft_kv_oldest = draft_kv_valid_from = kv_valid_end = 0;
        for (int i = pos; i < pos + n; ++i) {
            global_[static_cast<size_t>(i)] = kJunk;
            target_[static_cast<size_t>(i % s.cap)] = {i, kJunk};
        }
        target_swa_oldest = std::max<int64_t>(target_swa_oldest, static_cast<int64_t>(pos) + n - s.cap);
        keeper.rows_done(*this, pos, pos + n);
        if (pos == 0) kv_corrupted = false;
        kv_valid_end = pos + n;
    }

    void invalidate() {
        cached_prompt.clear();
        keeper.forget_live();
        if (!keeper.checkpoints.empty()) fail("copies of a conversation that is gone still take host RAM");
        target_swa_oldest = draft_kv_oldest = draft_kv_valid_from = 0;
        kv_valid_end = 0;
        kv_corrupted = true;
    }

private:
    std::vector<uint64_t> global_;
    std::vector<Cell> target_, draft_;
    std::mt19937 rng_;
    size_t copied_in_ = 0, copied_out_ = 0;
    std::shared_ptr<size_t> all_copies_ = std::make_shared<size_t>(0);
    uint64_t saves_ = 0;

    void fail(const std::string& why) {
        ++errors;
        if (first_error.empty()) first_error = why;
    }

    static std::vector<uint64_t> prefix_hashes(const Request& q) {
        std::vector<uint64_t> h(q.prompt.size() + q.gen.size());
        uint64_t x = 1469598103934665603ull;
        for (size_t i = 0; i < h.size(); ++i) {
            x = (x ^ static_cast<uint32_t>(i < q.prompt.size() ? q.prompt[i] : q.gen[i - q.prompt.size()])) * 1099511628211ull;
            x ^= x >> 29;
            h[i] = x == kJunk ? x + 1 : x;
        }
        for (const auto& im : q.images)              // a picture's rows come from the whole picture: two that begin with the same ids share none
            for (int i = im.first; i < im.second; ++i) h[static_cast<size_t>(i)] = (h[static_cast<size_t>(im.second) - 1] ^ static_cast<uint32_t>(i)) * 1099511628211ull | 4096;
        return h;
    }

    static MultimodalPlan segments(const Request& q) {
        MultimodalPlan mm;
        mm.total_tokens = static_cast<int>(q.prompt.size());
        auto add = [&mm](bool image, int from, int to) {
            MultimodalSegment seg;
            seg.is_image = image;
            seg.start_pos = from;
            seg.end_pos = to;
            mm.segments.push_back(seg);
        };
        int at = 0;
        for (const auto& im : q.images) {
            if (im.first > at) add(false, at, im.first);
            add(true, im.first, im.second);
            at = im.second;
        }
        if (at < mm.total_tokens) add(false, at, mm.total_tokens);
        return mm;
    }

    // ---- which rows stay
    ResumePlan prepare_today(const Request& q, const std::function<int(int)>& clamp, Outcome& o) {
        ResumePlan r;
        o.matched = kv_corrupted ? 0 : std::min(shared_prefix(cached_prompt, q.prompt), static_cast<int>(q.prompt.size()) - 1);
        r.cached = match_prefix_ids(cached_prompt, q.prompt, !kv_corrupted, clamp, s.window, s.cap, target_swa_oldest,
                                    s.dflash, s.dwindow, s.block, draft_kv_oldest, draft_kv_valid_from);
        r.source = r.cached > 0 ? kResumeLive : kResumeCold;
        if (r.cached == 0) target_swa_oldest = draft_kv_oldest = draft_kv_valid_from = 0;
        r.target_oldest = target_swa_oldest;
        kv_valid_end = r.cached;
        return r;
    }

    ResumePlan prepare_retained(const Request& q, const std::function<int(int)>& clamp, Outcome& o) {
        const auto before = p.bug_no_trim ? keeper.checkpoints : std::vector<KvCheckpoint>{};   // held here, a copy would keep its host RAM
        const KvPrepared r = keeper.prepare(*this, q.prompt, true, p.bug_clamp_after ? std::function<int(int)>{} : clamp);
        if (p.bug_no_trim) keeper.checkpoints = before;
        o.matched = r.matched;
        o.parked_out = r.parked > 0;
        o.parked_in = r.fetched > 0;
        ResumePlan plan = r.plan;
        if (p.bug_clamp_after && clamp && plan.cached > 0) {
            plan.cached = clamp(plan.cached);
            draft_kv_oldest = draft_kv_valid_from = std::min<int64_t>(draft_kv_oldest, plan.cached);
            kv_valid_end = plan.cached;
        }
        return plan;
    }

    // The highest position from which every needed row is somewhere, found by looking at the rows themselves.  A copy counts
    // up to its own position: rows beyond it are leftovers of another branch, right only by accident.
    int best_by_content(const Request& q, const std::vector<uint64_t>& h, const std::function<int(int)>& clamp) const {
        int best = 0;
        auto look = [&](const std::vector<int32_t>& ids, const std::vector<Cell>& ring, int64_t limit) {
            const int m = std::min(shared_prefix(ids, q.prompt), static_cast<int>(q.prompt.size()) - 1);
            for (int r = static_cast<int>(std::min<int64_t>(m, limit)); r > best; --r) {
                if (clamp && clamp(r) != r) continue;
                bool ok = true;
                for (int64_t row = std::max(0, r + 1 - s.window); ok && row < r; ++row) {
                    const Cell& c = ring[static_cast<size_t>(row % s.cap)];
                    ok = c.pos == row && c.hash == h[static_cast<size_t>(row)];
                }
                if (ok) { best = r; return; }
            }
        };
        if (!kv_corrupted) {
            look(cached_prompt, target_, INT32_MAX);
            for (const auto& c : keeper.checkpoints) look(cached_prompt, std::static_pointer_cast<Copy>(c.rings)->target, c.pos);
        }
        for (const auto& e : keeper.parked) {
            look(e.ids, std::static_pointer_cast<Copy>(e.rows)->target, INT32_MAX);
            for (const auto& c : e.checkpoints) look(e.ids, std::static_pointer_cast<Copy>(c.rings)->target, c.pos);
        }
        return best;
    }

    // ---- passes
    void check_ring(const std::vector<Cell>& ring, int cap, int64_t from, int64_t to, const std::vector<uint64_t>& h, const char* who) {
        for (int64_t r = from; r < to; ++r) {
            const Cell& c = ring[static_cast<size_t>(r % cap)];
            if (c.pos != r || c.hash != h[static_cast<size_t>(r)]) {
                fail(std::string(who) + " row " + std::to_string(r) + ": the slot holds row " + std::to_string(c.pos) +
                     (c.pos == r ? " of another branch" : ""));
                return;
            }
        }
    }

    // One target pass over rows [pos, pos + w); the first `good` rows carry tokens that stay.  All rows are written before
    // the first is read, as in the engine, so this also checks that a pass does not overwrite its own window.
    void target_pass(int pos, int w, const std::vector<uint64_t>& h, int good) {
        for (int i = 0; i < w; ++i) {
            const uint64_t v = i < good ? h[static_cast<size_t>(pos + i)] : kJunk;
            global_[static_cast<size_t>(pos + i)] = v;
            target_[static_cast<size_t>((pos + i) % s.cap)] = {pos + i, v};
        }
        target_swa_oldest = std::max<int64_t>(target_swa_oldest, static_cast<int64_t>(pos) + w - s.cap - (p.bug_slack ? 1 : 0));
        check_ring(target_, s.cap, std::max(0, pos + 1 - s.window), pos + good, h, "target");
    }

    void draft_write(int pos, int w, const std::vector<uint64_t>* h) {
        for (int i = 0; i < w; ++i)
            draft_[static_cast<size_t>((pos + i) % s.dcap)] = {pos + i, h ? (*h)[static_cast<size_t>(pos + i)] : kJunk};
        draft_kv_oldest = std::max<int64_t>(draft_kv_oldest, static_cast<int64_t>(pos) + w - s.dcap - (p.bug_floor ? 1 : 0));
    }

    // One draft: block rows are written at pos, then the window that ends at pos + block is read, from the floor on.
    void propose(int pos, const std::vector<uint64_t>& h, int* missing) {
        draft_write(pos, s.block, nullptr);
        const int64_t from = std::max<int64_t>(0, static_cast<int64_t>(pos) + s.block - s.dwindow);
        const int64_t floor = p.a ? std::max(draft_kv_oldest, draft_kv_valid_from) : 0;
        if (missing) *missing = static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(pos, floor) - from));
        check_ring(draft_, s.dcap, std::max(from, floor), pos, h, "drafter");
    }

    Outcome finish(Outcome o) {
        keeper.end_prompt();
        o.checkpoints = static_cast<int>(keeper.checkpoints.size());
        o.parked = static_cast<int>(keeper.parked.size());
        o.ram = keeper.bytes();
        o.copied_in = std::exchange(copied_in_, 0);
        o.copied_out = std::exchange(copied_out_, 0);
        if (keeper.tracking()) fail("the request is over, but its prompt is not");
        check_checkpoints(keeper.checkpoints);
        std::set<const Copy*> held;                    // counted here, not by the class under test
        auto add = [&held](const std::shared_ptr<void>& copy) { held.insert(static_cast<const Copy*>(copy.get())); };
        for (const auto& c : keeper.checkpoints) add(c.rings);
        for (const auto& e : keeper.parked) {
            check_checkpoints(e.checkpoints);
            add(e.rows);
            for (const auto& c : e.checkpoints) add(c.rings);
        }
        size_t bytes = 0;
        for (const Copy* c : held) bytes += c->bytes;
        if (bytes != o.ram) fail("the copies take " + std::to_string(bytes) + " bytes, KvKeeper counts " + std::to_string(o.ram));
        if (bytes > keeper.budget) fail("the copies take " + std::to_string(bytes) + " bytes, more than the budget");
        return o;
    }

    void check_checkpoints(const std::vector<KvCheckpoint>& list) {
        int heads = 0;
        for (size_t i = 0; i < list.size(); ++i) {
            if (i > 0 && list[i].pos <= list[i - 1].pos) fail("two copies at row " + std::to_string(list[i].pos));
            heads += list[i].kind == CheckpointKind::Head;
        }
        if (heads > 1) fail("a conversation has two heads");
        if (static_cast<int>(list.size()) > keeper.max_checkpoints) fail("more copies than allowed");
    }
};

} // namespace kvsim
