// Modern Static PTX Profiler (C++17, zero external dependencies)
// Compiles cleanly on Windows, Linux, and macOS with g++, clang++, or MSVC cl.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct KernelStats {
    std::string name;
    bool is_entry = true;
    std::string launch_bounds;

    // Instruction counts
    uint64_t total_insts = 0;
    uint64_t predicated_insts = 0;
    uint64_t loop_count = 0;
    uint64_t insts_in_loops = 0;

    // Floating-point ops (FMA/MAD = 2x, packed x2 = 2x)
    uint64_t fp64_flops = 0;
    uint64_t fp32_flops = 0;
    uint64_t fp16_bf16_flops = 0;
    uint64_t fp8_flops = 0;
    uint64_t sfu_ops = 0; // sin, cos, ex2, lg2, rcp, rsqrt, sqrt, tanh

    // Tensor Core / Matrix ops
    uint64_t tensor_insts = 0;
    uint64_t tensor_flops_per_thread = 0; // (2*M*N*K) / group_size (32 for mma/wmma, 128 for wgmma)
    uint64_t tensor_flops_group_total = 0;

    // Integer, Bitwise/Compare, Copy/Convert
    uint64_t int_ops = 0;
    uint64_t bit_cmp_ops = 0;
    uint64_t copy_cvt_ops = 0;

    // Control flow, Sync, Atomics, Tex/Surf, Async
    uint64_t branch_insts = 0;
    uint64_t call_insts = 0;
    uint64_t sync_warp_insts = 0;
    uint64_t atomic_insts = 0;
    uint64_t tex_surf_insts = 0;
    uint64_t async_mem_insts = 0;

    // Memory traffic (bytes per thread, static 1-iteration estimate)
    uint64_t global_load_bytes = 0;
    uint64_t global_load_cached_bytes = 0; // ld.global.nc, ldu.global, ld.const
    uint64_t global_store_bytes = 0;
    uint64_t shared_load_bytes = 0;
    uint64_t shared_store_bytes = 0;
    uint64_t local_load_bytes = 0;  // register spills / stack
    uint64_t local_store_bytes = 0; // register spills / stack
    uint64_t generic_load_bytes = 0;
    uint64_t generic_store_bytes = 0;

    // Static resource declarations
    uint64_t vreg_32bit_equiv = 0;
    uint64_t vreg_pred = 0;
    uint64_t static_shared_bytes = 0;
    uint64_t static_local_bytes = 0;

    // Any unrecognized opcodes (never silently dropped)
    std::map<std::string, uint64_t> unknown_ops;

    uint64_t total_flops() const {
        return fp64_flops + fp32_flops + fp16_bf16_flops + fp8_flops + sfu_ops + tensor_flops_per_thread;
    }
    uint64_t total_alu_ops() const {
        return total_flops() + int_ops + bit_cmp_ops;
    }
    uint64_t total_global_bytes() const {
        return global_load_bytes + global_load_cached_bytes + global_store_bytes;
    }
    uint64_t total_shared_bytes() const {
        return shared_load_bytes + shared_store_bytes;
    }
    uint64_t total_local_bytes() const {
        return local_load_bytes + local_store_bytes;
    }
    uint64_t total_generic_bytes() const {
        return generic_load_bytes + generic_store_bytes;
    }
    double arithmetic_intensity() const {
        uint64_t mem = total_global_bytes() + total_generic_bytes();
        return mem > 0 ? static_cast<double>(total_flops()) / static_cast<double>(mem) : 0.0;
    }
};

struct PtxFileMeta {
    std::string ptx_version = "unknown";
    std::string target = "unknown";
    std::string address_size = "unknown";
};

// -------------------- String Utilities --------------------

static std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

static std::vector<std::string> split_char(const std::string& s, char delim) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= s.size()) {
        size_t pos = s.find(delim, start);
        if (pos == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

static std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream iss(s);
    std::string tok;
    while (iss >> tok) out.push_back(tok);
    return out;
}

static bool has_mod(const std::vector<std::string>& parts, const std::string& m) {
    for (size_t i = 1; i < parts.size(); ++i) {
        if (parts[i] == m) return true;
    }
    return false;
}

static bool has_mod_prefix(const std::vector<std::string>& parts, const std::string& prefix) {
    for (size_t i = 1; i < parts.size(); ++i) {
        if (parts[i].rfind(prefix, 0) == 0) return true;
    }
    return false;
}

static bool is_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$' || c == '%';
}

static bool is_line_directive(const std::string& trimmed, const char* dir) {
    size_t len = std::char_traits<char>::length(dir);
    return trimmed.rfind(dir, 0) == 0 &&
           (trimmed.size() == len || std::isspace(static_cast<unsigned char>(trimmed[len])));
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

// -------------------- Comment Stripping --------------------

static std::string strip_comments(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool in_str = false;
    for (size_t i = 0; i < src.size(); ++i) {
        char c = src[i];
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1 < src.size()) {
                out.push_back(src[++i]);
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
            out.push_back(c);
        } else if (c == '/' && i + 1 < src.size() && src[i + 1] == '/') {
            i += 2;
            while (i < src.size() && src[i] != '\n') ++i;
            if (i < src.size()) out.push_back('\n');
        } else if (c == '/' && i + 1 < src.size() && src[i + 1] == '*') {
            i += 2;
            while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) ++i;
            if (i + 1 < src.size()) ++i;
            out.push_back(' ');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

// -------------------- Type & Shape Helpers --------------------

static uint64_t type_bytes(const std::string& t) {
    if (t == "b8" || t == "s8" || t == "u8" || t == "e4m3" || t == "e5m2") return 1;
    if (t == "b16" || t == "s16" || t == "u16" || t == "f16" || t == "bf16" || t == "e4m3x2" || t == "e5m2x2") return 2;
    if (t == "b32" || t == "s32" || t == "u32" || t == "f32" || t == "f16x2" || t == "bf16x2" || t == "tf32" || t == "s16x2" || t == "u16x2") return 4;
    if (t == "b64" || t == "s64" || t == "u64" || t == "f64" || t == "f32x2") return 8;
    if (t == "b128") return 16;
    return 0;
}

static uint64_t extract_mem_bytes(const std::vector<std::string>& parts) {
    uint64_t vec_mult = 1;
    uint64_t elem = 0;
    for (size_t i = 1; i < parts.size(); ++i) {
        if (parts[i] == "v2") vec_mult = 2;
        else if (parts[i] == "v4") vec_mult = 4;
        else if (parts[i] == "v8") vec_mult = 8;
        else {
            uint64_t b = type_bytes(parts[i]);
            if (b > 0) elem = b;
        }
    }
    return vec_mult * elem;
}

static bool parse_mma_shape(const std::vector<std::string>& parts, uint64_t& M, uint64_t& N, uint64_t& K) {
    for (size_t i = 1; i < parts.size(); ++i) {
        const std::string& p = parts[i];
        if (p.size() >= 6 && p[0] == 'm') {
            size_t npos = p.find('n', 1);
            size_t kpos = (npos != std::string::npos) ? p.find('k', npos + 1) : std::string::npos;
            if (npos != std::string::npos && kpos != std::string::npos && kpos + 1 < p.size()) {
                std::string sm = p.substr(1, npos - 1);
                std::string sn = p.substr(npos + 1, kpos - npos - 1);
                std::string sk = p.substr(kpos + 1);
                auto all_digits = [](const std::string& x) {
                    return !x.empty() && std::all_of(x.begin(), x.end(), [](unsigned char c) { return std::isdigit(c); });
                };
                if (all_digits(sm) && all_digits(sn) && all_digits(sk)) {
                    M = std::stoull(sm);
                    N = std::stoull(sn);
                    K = std::stoull(sk);
                    return true;
                }
            }
        }
    }
    return false;
}

// -------------------- Directive Parsers --------------------

static void parse_reg_directive(const std::string& stmt, KernelStats& stats) {
    std::string cleaned = stmt;
    for (char& c : cleaned) {
        if (c == ',' || c == ';') c = ' ';
    }
    auto toks = split_ws(cleaned);
    bool is_pred = false;
    uint64_t vec_mult = 1;
    uint64_t bytes = 4;

    for (size_t i = 1; i < toks.size(); ++i) {
        const std::string& t = toks[i];
        if (t[0] == '.') {
            std::string sub = t.substr(1);
            if (sub == "pred") is_pred = true;
            else if (sub == "v2") vec_mult = 2;
            else if (sub == "v4") vec_mult = 4;
            else if (sub == "v8") vec_mult = 8;
            else {
                uint64_t b = type_bytes(sub);
                if (b > 0) bytes = b;
            }
        } else {
            uint64_t count = 1;
            size_t lt = t.find('<');
            size_t gt = t.find('>');
            if (lt != std::string::npos && gt != std::string::npos && gt > lt + 1) {
                std::string num = t.substr(lt + 1, gt - lt - 1);
                if (std::all_of(num.begin(), num.end(), [](unsigned char c) { return std::isdigit(c); })) {
                    count = std::stoull(num);
                }
            }
            if (is_pred) {
                stats.vreg_pred += count * vec_mult;
            } else {
                uint64_t slots_32 = (bytes <= 4) ? 1 : (bytes / 4);
                stats.vreg_32bit_equiv += count * vec_mult * slots_32;
            }
        }
    }
}

static uint64_t parse_static_mem_decl(const std::string& stmt) {
    auto toks = split_ws(stmt);
    uint64_t elem_bytes = 1;
    for (const auto& t : toks) {
        if (t.size() > 1 && t[0] == '.') {
            uint64_t b = type_bytes(t.substr(1));
            if (b > 0) elem_bytes = b;
        }
    }
    uint64_t array_elems = 1;
    size_t pos = 0;
    while ((pos = stmt.find('[', pos)) != std::string::npos) {
        size_t end = stmt.find(']', pos + 1);
        if (end == std::string::npos) break;
        std::string inner = trim(stmt.substr(pos + 1, end - pos - 1));
        if (!inner.empty() && std::all_of(inner.begin(), inner.end(), [](unsigned char c) { return std::isdigit(c); })) {
            array_elems *= std::stoull(inner);
        }
        pos = end + 1;
    }
    return elem_bytes * array_elems;
}

// -------------------- Instruction Classifier --------------------

static void classify_instruction(const std::string& raw_stmt, KernelStats& stats,
                                 bool& is_branch, std::string& branch_target) {
    is_branch = false;
    branch_target.clear();

    std::string s = trim(raw_stmt);
    if (s.empty()) return;

    // Strip optional predicate prefix: @%p1 or @!%p1
    if (s[0] == '@') {
        stats.predicated_insts++;
        size_t sp = 0;
        while (sp < s.size() && !std::isspace(static_cast<unsigned char>(s[sp]))) ++sp;
        s = trim(s.substr(sp));
        if (s.empty()) return;
    }

    // Separate opcode from operands
    size_t sp = 0;
    while (sp < s.size() && !std::isspace(static_cast<unsigned char>(s[sp]))) ++sp;
    std::string full_op = s.substr(0, sp);
    std::string operands = (sp < s.size()) ? trim(s.substr(sp)) : "";

    auto parts = split_char(full_op, '.');
    if (parts.empty()) return;
    const std::string& base = parts[0];

    stats.total_insts++;

    // 1. Matrix / Tensor Core instructions
    if (base == "mma" || base == "wgmma" || base == "wmma" || base == "tcgen05") {
        if (base == "wmma" && (has_mod(parts, "load") || has_mod(parts, "store"))) {
            bool is_load = has_mod(parts, "load");
            uint64_t bytes = 16;
            if (has_mod_prefix(parts, "shared")) {
                if (is_load) stats.shared_load_bytes += bytes; else stats.shared_store_bytes += bytes;
            } else if (has_mod_prefix(parts, "global")) {
                if (is_load) stats.global_load_bytes += bytes; else stats.global_store_bytes += bytes;
            } else {
                if (is_load) stats.generic_load_bytes += bytes; else stats.generic_store_bytes += bytes;
            }
            return;
        }
        if (base == "wgmma" && (has_mod(parts, "fence") || has_mod(parts, "commit_group") || has_mod(parts, "wait_group"))) {
            stats.sync_warp_insts++;
            return;
        }
        stats.tensor_insts++;
        uint64_t M = 0, N = 0, K = 0;
        if (parse_mma_shape(parts, M, N, K)) {
            uint64_t group_ops = 2ULL * M * N * K;
            uint64_t group_threads = (base == "wgmma") ? 128ULL : 32ULL;
            stats.tensor_flops_group_total += group_ops;
            stats.tensor_flops_per_thread += group_ops / group_threads;
        }
        return;
    }
    if (base == "ldmatrix" || base == "stmatrix") {
        uint64_t mult = 1;
        if (has_mod(parts, "x2")) mult = 2;
        else if (has_mod(parts, "x4")) mult = 4;
        if (base == "ldmatrix") stats.shared_load_bytes += 4ULL * mult;
        else stats.shared_store_bytes += 4ULL * mult;
        return;
    }
    if (base == "movmatrix") {
        stats.copy_cvt_ops++;
        return;
    }

    // 2. Async copy / TMA
    if (base == "cp") {
        if (has_mod(parts, "commit_group") || has_mod(parts, "wait_group") ||
            has_mod(parts, "wait_all") || has_mod(parts, "mbarrier")) {
            stats.sync_warp_insts++;
            return;
        }
        stats.async_mem_insts++;
        if (has_mod(parts, "async") && !has_mod(parts, "bulk")) {
            auto ops = split_char(operands, ',');
            if (ops.size() >= 3) {
                std::string sz = trim(ops[2]);
                if (!sz.empty() && std::all_of(sz.begin(), sz.end(), [](unsigned char c) { return std::isdigit(c); })) {
                    uint64_t b = std::stoull(sz);
                    stats.global_load_bytes += b;
                    stats.shared_store_bytes += b;
                }
            }
        }
        return;
    }

    // 3. Loads & Stores
    if (base == "ld" || base == "ldu" || base == "st") {
        if (has_mod(parts, "param")) {
            stats.copy_cvt_ops++;
            return;
        }
        uint64_t bytes = extract_mem_bytes(parts);
        bool is_load = (base == "ld" || base == "ldu");
        if (has_mod_prefix(parts, "shared")) {
            if (is_load) stats.shared_load_bytes += bytes; else stats.shared_store_bytes += bytes;
        } else if (has_mod(parts, "local")) {
            if (is_load) stats.local_load_bytes += bytes; else stats.local_store_bytes += bytes;
        } else if (has_mod(parts, "const")) {
            stats.global_load_cached_bytes += bytes;
        } else if (has_mod(parts, "global")) {
            if (is_load) {
                if (base == "ldu" || has_mod(parts, "nc")) stats.global_load_cached_bytes += bytes;
                else stats.global_load_bytes += bytes;
            } else {
                stats.global_store_bytes += bytes;
            }
        } else {
            if (is_load) stats.generic_load_bytes += bytes; else stats.generic_store_bytes += bytes;
        }
        return;
    }
    if (base == "prefetch" || base == "prefetchu" || base == "discard" ||
        base == "createpolicy" || base == "applypriority" || base == "tensormap") {
        stats.async_mem_insts++;
        return;
    }

    // 4. Atomics & Reductions
    if (base == "atom" || base == "red") {
        stats.atomic_insts++;
        return;
    }

    // 5. Texture & Surface
    if (base == "tex" || base == "tld4" || base == "txq" ||
        base == "suld" || base == "sust" || base == "sured" || base == "suq" || base == "istypep") {
        stats.tex_surf_insts++;
        return;
    }

    // 6. Sync, Barriers & Warp Communication
    if (base == "bar" || base == "barrier" || base == "mbarrier" || base == "membar" ||
        base == "fence" || base == "shfl" || base == "vote" || base == "match" ||
        base == "redux" || base == "elect" || base == "activemask" ||
        base == "griddepcontrol" || base == "nanosleep" || base == "setmaxnreg" || base == "pmevent") {
        stats.sync_warp_insts++;
        return;
    }

    // 7. Control Flow
    if (base == "bra" || base == "brx") {
        stats.branch_insts++;
        is_branch = true;
        auto ops = split_ws(operands);
        if (!ops.empty()) {
            branch_target = ops[0];
            while (!branch_target.empty() && (branch_target.back() == ',' || branch_target.back() == ';')) {
                branch_target.pop_back();
            }
        }
        return;
    }
    if (base == "call") {
        stats.call_insts++;
        return;
    }
    if (base == "ret" || base == "exit" || base == "trap" || base == "brkpt") {
        stats.branch_insts++;
        return;
    }

    // 8. Data Movement / Conversion / Address
    if (base == "mov" || base == "cvt" || base == "cvta" || base == "mapa" ||
        base == "isspacep" || base == "getctarank" || base == "alloca" ||
        base == "stacksave" || base == "stackrestore") {
        stats.copy_cvt_ops++;
        return;
    }

    // 9. Bitwise & Comparison / Predicate ops
    if (base == "and" || base == "or" || base == "xor" || base == "not" || base == "cnot" ||
        base == "lop3" || base == "shl" || base == "shr" || base == "shf" || base == "bmsk" ||
        base == "prmt" || base == "set" || base == "setp" || base == "selp" || base == "slct" ||
        base == "testp") {
        stats.bit_cmp_ops++;
        return;
    }

    // 10. Floating-Point ALU & SFU
    bool is_f64 = has_mod(parts, "f64");
    bool is_f32 = has_mod(parts, "f32") || has_mod(parts, "tf32");
    bool is_f32x2 = has_mod(parts, "f32x2");
    bool is_f16 = has_mod(parts, "f16") || has_mod(parts, "bf16");
    bool is_f16x2 = has_mod(parts, "f16x2") || has_mod(parts, "bf16x2");
    bool is_fp8 = has_mod(parts, "e4m3") || has_mod(parts, "e5m2");
    bool is_fp8x2 = has_mod(parts, "e4m3x2") || has_mod(parts, "e5m2x2");

    const bool is_sfu_op =
        (base == "sin" || base == "cos" || base == "ex2" || base == "lg2" ||
         base == "rcp" || base == "rsqrt" || base == "sqrt" || base == "tanh");
    const bool is_fp_alu_op =
        (base == "add" || base == "sub" || base == "mul" || base == "fma" ||
         base == "mad" || base == "div" || base == "abs" || base == "neg" ||
         base == "min" || base == "max" || base == "copysign");

    if ((is_f64 || is_f32 || is_f32x2 || is_f16 || is_f16x2 || is_fp8 || is_fp8x2) &&
        (is_sfu_op || is_fp_alu_op)) {
        uint64_t lanes = (is_f32x2 || is_f16x2 || is_fp8x2) ? 2ULL : 1ULL;
        if (is_sfu_op) {
            stats.sfu_ops += lanes;
            return;
        }
        uint64_t mult = (base == "fma" || base == "mad") ? 2ULL : 1ULL;
        uint64_t ops = mult * lanes;
        if (is_f64) stats.fp64_flops += ops;
        else if (is_f32 || is_f32x2) stats.fp32_flops += ops;
        else if (is_f16 || is_f16x2) stats.fp16_bf16_flops += ops;
        else stats.fp8_flops += ops;
        return;
    }

    // 11. Integer & Video SIMD ALU
    if (base == "dp4a") { stats.int_ops += 8; return; }
    if (base == "dp2a") { stats.int_ops += 4; return; }
    if (base == "mad" || base == "mad24" || base == "madc" || base == "vmad") {
        uint64_t lanes = (has_mod(parts, "s16x2") || has_mod(parts, "u16x2")) ? 2ULL : 1ULL;
        stats.int_ops += 2ULL * lanes;
        return;
    }
    if (base == "add" || base == "addc" || base == "sub" || base == "subc" ||
        base == "mul" || base == "mul24" || base == "div" || base == "rem" ||
        base == "abs" || base == "neg" || base == "min" || base == "max" ||
        base == "sad" || base == "clz" || base == "popc" || base == "bfind" ||
        base == "brev" || base == "bfe" || base == "bfi" || base == "fns" || base == "szext" ||
        base == "vadd" || base == "vsub" || base == "vabsdiff" || base == "vmin" || base == "vmax" ||
        base == "vset" || base == "vshl" || base == "vshr") {
        uint64_t lanes = (has_mod(parts, "s16x2") || has_mod(parts, "u16x2")) ? 2ULL : 1ULL;
        stats.int_ops += lanes;
        return;
    }
    if (base == "vadd2" || base == "vsub2" || base == "vabsdiff2" || base == "vavrg2" ||
        base == "vmin2" || base == "vmax2" || base == "vset2") {
        stats.int_ops += 2;
        return;
    }
    if (base == "vadd4" || base == "vsub4" || base == "vabsdiff4" || base == "vavrg4" ||
        base == "vmin4" || base == "vmax4" || base == "vset4") {
        stats.int_ops += 4;
        return;
    }

    // 12. Unrecognized opcode -> record explicitly
    stats.unknown_ops[full_op]++;
}

// -------------------- Function Body Analyzer --------------------

struct ParsedInst {
    std::string text;
};

static void analyze_body(const std::string& body, KernelStats& stats) {
    std::vector<ParsedInst> insts;
    std::map<std::string, size_t> label_pos;

    std::string cur;
    int vec_brace_depth = 0;
    bool in_str = false;

    auto flush_directive_or_inst = [&](const std::string& stmt_raw) {
        std::string stmt = trim(stmt_raw);
        if (stmt.empty()) return;
        if (stmt[0] == '.') {
            if (is_line_directive(stmt, ".reg")) {
                parse_reg_directive(stmt, stats);
            } else if (is_line_directive(stmt, ".shared")) {
                stats.static_shared_bytes += parse_static_mem_decl(stmt);
            } else if (is_line_directive(stmt, ".local")) {
                stats.static_local_bytes += parse_static_mem_decl(stmt);
            }
            return;
        }
        insts.push_back({stmt});
    };

    for (size_t i = 0; i < body.size(); ++i) {
        char c = body[i];
        if (in_str) {
            cur.push_back(c);
            if (c == '\\' && i + 1 < body.size()) cur.push_back(body[++i]);
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') {
            in_str = true;
            cur.push_back(c);
            continue;
        }
        // Handle newline-terminated debug directives (.loc, .file) that lack semicolons
        if (c == '\n' && vec_brace_depth == 0) {
            std::string trimmed = trim(cur);
            if (is_line_directive(trimmed, ".loc") || is_line_directive(trimmed, ".file")) {
                cur.clear();
                continue;
            }
        }
        if (c == '{') {
            if (trim(cur).empty()) {
                continue; // scope open brace
            } else {
                vec_brace_depth++;
                cur.push_back(c);
                continue;
            }
        }
        if (c == '}') {
            if (vec_brace_depth > 0) {
                vec_brace_depth--;
                cur.push_back(c);
            }
            continue;
        }
        if (c == ';' && vec_brace_depth == 0) {
            flush_directive_or_inst(cur);
            cur.clear();
            continue;
        }
        // Detect label: single identifier followed by single ':' (not part of '::')
        if (c == ':' && vec_brace_depth == 0) {
            bool part_of_double_colon = (i + 1 < body.size() && body[i + 1] == ':') ||
                                        (i > 0 && body[i - 1] == ':');
            if (!part_of_double_colon) {
                std::string cand = trim(cur);
                bool valid_label = !cand.empty() && cand[0] != '.' && cand[0] != '@' &&
                    std::all_of(cand.begin(), cand.end(), is_ident_char);
                if (valid_label) {
                    label_pos[cand] = insts.size();
                    cur.clear();
                    continue;
                }
            }
        }
        cur.push_back(c);
    }

    // Classify all instructions and detect backward branches (loops)
    std::vector<bool> in_loop(insts.size(), false);
    for (size_t idx = 0; idx < insts.size(); ++idx) {
        bool is_branch = false;
        std::string target;
        classify_instruction(insts[idx].text, stats, is_branch, target);
        if (is_branch && !target.empty()) {
            auto it = label_pos.find(target);
            if (it != label_pos.end() && it->second <= idx) {
                stats.loop_count++;
                for (size_t j = it->second; j <= idx; ++j) in_loop[j] = true;
            }
        }
    }
    for (bool f : in_loop) {
        if (f) stats.insts_in_loops++;
    }
}

// -------------------- Top-Level PTX Parser --------------------

static size_t skip_balanced(const std::string& s, size_t pos, char open_c, char close_c) {
    if (pos >= s.size() || s[pos] != open_c) return pos;
    int depth = 0;
    bool in_str = false;
    while (pos < s.size()) {
        char c = s[pos];
        if (in_str) {
            if (c == '\\' && pos + 1 < s.size()) pos++;
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == open_c) depth++;
            else if (c == close_c) {
                depth--;
                if (depth == 0) return pos + 1;
            }
        }
        pos++;
    }
    return pos;
}

static void parse_ptx_file(const std::string& raw, PtxFileMeta& meta, std::vector<KernelStats>& results) {
    std::string src = strip_comments(raw);

    // Extract top-level metadata (.version, .target, .address_size)
    {
        std::istringstream iss(src);
        std::string line;
        int lines_checked = 0;
        while (std::getline(iss, line) && lines_checked < 120) {
            lines_checked++;
            auto toks = split_ws(line);
            if (toks.size() >= 2) {
                std::string val = toks[1];
                if (!val.empty() && val.back() == ',') val.pop_back();
                if (toks[0] == ".version") meta.ptx_version = val;
                else if (toks[0] == ".target") meta.target = val;
                else if (toks[0] == ".address_size") meta.address_size = val;
            }
        }
    }

    size_t pos = 0;
    while (pos < src.size()) {
        size_t p_entry = src.find(".entry", pos);
        size_t p_func = src.find(".func", pos);
        size_t next = std::min(p_entry, p_func);
        if (next == std::string::npos) break;

        bool is_entry = (next == p_entry);
        size_t kw_len = is_entry ? 6 : 5;

        bool left_ok = (next == 0) || std::isspace(static_cast<unsigned char>(src[next - 1])) || src[next - 1] == ';';
        bool right_ok = (next + kw_len < src.size()) &&
                        (std::isspace(static_cast<unsigned char>(src[next + kw_len])) || src[next + kw_len] == '(');

        if (!left_ok || !right_ok) {
            pos = next + kw_len;
            continue;
        }

        size_t cur = next + kw_len;
        auto skip_ws = [&]() {
            while (cur < src.size() && std::isspace(static_cast<unsigned char>(src[cur]))) cur++;
        };

        skip_ws();
        if (!is_entry && cur < src.size() && src[cur] == '(') {
            cur = skip_balanced(src, cur, '(', ')');
            skip_ws();
        }

        size_t name_start = cur;
        while (cur < src.size() && is_ident_char(src[cur])) cur++;
        std::string name = src.substr(name_start, cur - name_start);
        if (name.empty()) {
            pos = cur + 1;
            continue;
        }

        skip_ws();
        if (cur < src.size() && src[cur] == '(') {
            cur = skip_balanced(src, cur, '(', ')');
        }

        size_t header_tail_start = cur;
        while (cur < src.size() && src[cur] != '{' && src[cur] != ';') cur++;
        if (cur >= src.size() || src[cur] == ';') {
            pos = cur + 1;
            continue;
        }

        std::string header_tail = trim(src.substr(header_tail_start, cur - header_tail_start));
        size_t body_open = cur;
        size_t body_end = skip_balanced(src, body_open, '{', '}');
        std::string body = src.substr(body_open + 1, (body_end > body_open + 1) ? (body_end - body_open - 2) : 0);

        KernelStats ks;
        ks.name = name;
        ks.is_entry = is_entry;
        for (char c : header_tail) {
            if (c == '\n' || c == '\r' || c == '\t') ks.launch_bounds += ' ';
            else ks.launch_bounds += c;
        }

        analyze_body(body, ks);
        results.push_back(std::move(ks));
        pos = body_end;
    }
}

// -------------------- Output Formatters --------------------

static std::string trunc_pad(const std::string& s, size_t w) {
    if (s.size() <= w) return s + std::string(w - s.size(), ' ');
    return s.substr(0, w - 3) + "...";
}

#ifndef PTX_PROFILER_NO_MAIN
static void print_table(const PtxFileMeta& meta, const std::vector<KernelStats>& list, bool detailed) {
    std::cout << "PTX Target: " << meta.target
              << " | ISA: " << meta.ptx_version
              << " | Addr: " << meta.address_size << "-bit"
              << " | Functions: " << list.size() << "\n\n";

    std::cout << "Kernel Name                     |  Insts |   FLOPs (Tensor  SFU) |    Int |    Bit |   Sync |  GMem B |  SMem B | Spill B |   AI (F/B) | Loops\n";
    std::cout << "--------------------------------|--------|-----------------------|--------|--------|--------|---------|---------|---------|------------|------\n";

    for (const auto& k : list) {
        std::string label = k.is_entry ? k.name : ("[fn] " + k.name);
        std::cout << trunc_pad(label, 32) << "|"
                  << std::setw(7) << k.total_insts << " |"
                  << std::setw(8) << k.total_flops() << " ("
                  << std::setw(6) << k.tensor_flops_per_thread << " "
                  << std::setw(4) << k.sfu_ops << ") |"
                  << std::setw(7) << k.int_ops << " |"
                  << std::setw(7) << k.bit_cmp_ops << " |"
                  << std::setw(7) << k.sync_warp_insts << " |"
                  << std::setw(8) << (k.total_global_bytes() + k.total_generic_bytes()) << " |"
                  << std::setw(8) << k.total_shared_bytes() << " |"
                  << std::setw(8) << k.total_local_bytes() << " |"
                  << std::setw(11) << std::fixed << std::setprecision(2) << k.arithmetic_intensity() << " |"
                  << std::setw(6) << k.loop_count << "\n";
    }

    if (detailed) {
        for (const auto& k : list) {
            std::cout << "\n========================================================================\n";
            std::cout << (k.is_entry ? "KERNEL: " : "FUNC:   ") << k.name << "\n";
            if (!k.launch_bounds.empty()) std::cout << "Bounds: " << k.launch_bounds << "\n";
            std::cout << "  Instructions : " << k.total_insts
                      << " (Predicated: " << k.predicated_insts
                      << ", Branches: " << k.branch_insts
                      << ", Calls: " << k.call_insts << ")\n";
            std::cout << "  Loops        : " << k.loop_count
                      << " back-edges (" << k.insts_in_loops << " insts inside loop bodies)\n";
            std::cout << "  Virtual Regs : ~" << k.vreg_32bit_equiv << " (32-bit equiv), "
                      << k.vreg_pred << " pred | Static Smem: " << k.static_shared_bytes
                      << " B | Static Local: " << k.static_local_bytes << " B\n";
            std::cout << "  FLOPs        : " << k.total_flops()
                      << " [FP64: " << k.fp64_flops
                      << ", FP32/TF32: " << k.fp32_flops
                      << ", FP16/BF16: " << k.fp16_bf16_flops
                      << ", FP8: " << k.fp8_flops
                      << ", SFU: " << k.sfu_ops << "]\n";
            if (k.tensor_insts > 0) {
                std::cout << "  Tensor Core  : " << k.tensor_insts << " insts ("
                          << k.tensor_flops_per_thread << " FLOPs/thread, "
                          << k.tensor_flops_group_total << " FLOPs/warp-or-warpgroup)\n";
            }
            std::cout << "  Other Compute: Int=" << k.int_ops
                      << ", Bit/Cmp=" << k.bit_cmp_ops
                      << ", Copy/Cvt=" << k.copy_cvt_ops
                      << ", Sync/Warp=" << k.sync_warp_insts
                      << ", Atomic=" << k.atomic_insts
                      << ", Tex/Surf=" << k.tex_surf_insts
                      << ", Async=" << k.async_mem_insts << "\n";
            std::cout << "  Memory (B/th): Global(Ld=" << k.global_load_bytes
                      << ", Cached=" << k.global_load_cached_bytes
                      << ", St=" << k.global_store_bytes << ")"
                      << " | Shared(Ld=" << k.shared_load_bytes << ", St=" << k.shared_store_bytes << ")"
                      << " | Local/Spill(Ld=" << k.local_load_bytes << ", St=" << k.local_store_bytes << ")"
                      << " | Generic(Ld=" << k.generic_load_bytes << ", St=" << k.generic_store_bytes << ")\n";
            std::cout << "  Roofline AI  : " << std::fixed << std::setprecision(3) << k.arithmetic_intensity()
                      << " FLOP/Byte (static 1-iter)\n";
            if (!k.unknown_ops.empty()) {
                std::cout << "  Unknown Ops  :";
                for (const auto& kv : k.unknown_ops) {
                    std::cout << " " << kv.first << "(" << kv.second << ")";
                }
                std::cout << "\n";
            }
        }
    }
}

static void print_csv(const std::vector<KernelStats>& list) {
    std::cout << "name,kind,insts,predicated,loops,insts_in_loops,total_flops,fp64,fp32,fp16_bf16,fp8,sfu,"
                 "tensor_insts,tensor_flops_per_thread,int_ops,bit_cmp_ops,copy_cvt_ops,branches,calls,"
                 "sync_warp,atomics,tex_surf,async_mem,global_ld_b,global_cached_b,global_st_b,"
                 "shared_ld_b,shared_st_b,local_ld_b,local_st_b,generic_ld_b,generic_st_b,"
                 "vreg_32_equiv,vreg_pred,static_smem_b,static_local_b,arithmetic_intensity\n";
    for (const auto& k : list) {
        std::cout << "\"" << k.name << "\"," << (k.is_entry ? "entry" : "func") << ","
                  << k.total_insts << "," << k.predicated_insts << "," << k.loop_count << "," << k.insts_in_loops << ","
                  << k.total_flops() << "," << k.fp64_flops << "," << k.fp32_flops << "," << k.fp16_bf16_flops << ","
                  << k.fp8_flops << "," << k.sfu_ops << "," << k.tensor_insts << "," << k.tensor_flops_per_thread << ","
                  << k.int_ops << "," << k.bit_cmp_ops << "," << k.copy_cvt_ops << "," << k.branch_insts << ","
                  << k.call_insts << "," << k.sync_warp_insts << "," << k.atomic_insts << "," << k.tex_surf_insts << ","
                  << k.async_mem_insts << "," << k.global_load_bytes << "," << k.global_load_cached_bytes << ","
                  << k.global_store_bytes << "," << k.shared_load_bytes << "," << k.shared_store_bytes << ","
                  << k.local_load_bytes << "," << k.local_store_bytes << "," << k.generic_load_bytes << ","
                  << k.generic_store_bytes << "," << k.vreg_32bit_equiv << "," << k.vreg_pred << ","
                  << k.static_shared_bytes << "," << k.static_local_bytes << ","
                  << std::fixed << std::setprecision(4) << k.arithmetic_intensity() << "\n";
    }
}

static void print_json(const PtxFileMeta& meta, const std::vector<KernelStats>& list) {
    std::cout << "{\n"
              << "  \"ptx_version\": \"" << json_escape(meta.ptx_version) << "\",\n"
              << "  \"target\": \"" << json_escape(meta.target) << "\",\n"
              << "  \"address_size\": \"" << json_escape(meta.address_size) << "\",\n"
              << "  \"kernels\": [\n";
    for (size_t i = 0; i < list.size(); ++i) {
        const auto& k = list[i];
        std::cout << "    {\n"
                  << "      \"name\": \"" << json_escape(k.name) << "\",\n"
                  << "      \"kind\": \"" << (k.is_entry ? "entry" : "func") << "\",\n"
                  << "      \"instructions\": " << k.total_insts << ",\n"
                  << "      \"predicated\": " << k.predicated_insts << ",\n"
                  << "      \"loops\": " << k.loop_count << ",\n"
                  << "      \"insts_in_loops\": " << k.insts_in_loops << ",\n"
                  << "      \"flops\": { \"total\": " << k.total_flops()
                  << ", \"fp64\": " << k.fp64_flops
                  << ", \"fp32\": " << k.fp32_flops
                  << ", \"fp16_bf16\": " << k.fp16_bf16_flops
                  << ", \"fp8\": " << k.fp8_flops
                  << ", \"sfu\": " << k.sfu_ops
                  << ", \"tensor_per_thread\": " << k.tensor_flops_per_thread
                  << ", \"tensor_insts\": " << k.tensor_insts << " },\n"
                  << "      \"ops\": { \"int\": " << k.int_ops
                  << ", \"bit_cmp\": " << k.bit_cmp_ops
                  << ", \"copy_cvt\": " << k.copy_cvt_ops
                  << ", \"branch\": " << k.branch_insts
                  << ", \"call\": " << k.call_insts
                  << ", \"sync_warp\": " << k.sync_warp_insts
                  << ", \"atomic\": " << k.atomic_insts
                  << ", \"tex_surf\": " << k.tex_surf_insts
                  << ", \"async_mem\": " << k.async_mem_insts << " },\n"
                  << "      \"memory_bytes\": { \"global_ld\": " << k.global_load_bytes
                  << ", \"global_cached\": " << k.global_load_cached_bytes
                  << ", \"global_st\": " << k.global_store_bytes
                  << ", \"shared_ld\": " << k.shared_load_bytes
                  << ", \"shared_st\": " << k.shared_store_bytes
                  << ", \"local_ld\": " << k.local_load_bytes
                  << ", \"local_st\": " << k.local_store_bytes
                  << ", \"generic_ld\": " << k.generic_load_bytes
                  << ", \"generic_st\": " << k.generic_store_bytes << " },\n"
                  << "      \"resources\": { \"vreg_32_equiv\": " << k.vreg_32bit_equiv
                  << ", \"vreg_pred\": " << k.vreg_pred
                  << ", \"static_shared_bytes\": " << k.static_shared_bytes
                  << ", \"static_local_bytes\": " << k.static_local_bytes << " },\n"
                  << "      \"arithmetic_intensity\": " << std::fixed << std::setprecision(4) << k.arithmetic_intensity() << ",\n"
                  << "      \"unknown_ops\": {";
        bool first_u = true;
        for (const auto& kv : k.unknown_ops) {
            if (!first_u) std::cout << ",";
            first_u = false;
            std::cout << " \"" << json_escape(kv.first) << "\": " << kv.second;
        }
        std::cout << " }\n    }" << (i + 1 < list.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
}

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " <file.ptx> [options]\n"
              << "Options:\n"
              << "  -d, --detailed       Show per-kernel precision, register, spill, and loop breakdowns\n"
              << "  -f, --include-funcs  Include device .func routines (default: .entry kernels only)\n"
              << "  --csv                Output results as CSV\n"
              << "  --json               Output results as JSON\n"
              << "  --sort <key>         Sort by: flops | insts | mem | ai | spills\n"
              << "  --pause              Wait for Enter before exiting (useful if double-clicked on Windows)\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string filepath;
    bool detailed = false;
    bool include_funcs = false;
    bool as_csv = false;
    bool as_json = false;
    bool pause_end = false;
    std::string sort_key;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return 0; }
        else if (arg == "-d" || arg == "--detailed") detailed = true;
        else if (arg == "-f" || arg == "--include-funcs") include_funcs = true;
        else if (arg == "--csv") as_csv = true;
        else if (arg == "--json") as_json = true;
        else if (arg == "--pause") pause_end = true;
        else if (arg == "--sort" && i + 1 < argc) sort_key = argv[++i];
        else if (!arg.empty() && arg[0] != '-') filepath = arg;
        else {
            std::cerr << "Unknown option: " << arg << "\n";
            return 1;
        }
    }

    if (filepath.empty()) {
        std::cerr << "Error: No PTX file specified.\n";
        return 1;
    }

    std::ifstream file(filepath);
    if (!file) {
        std::cerr << "Error: Could not open file \"" << filepath << "\"\n";
        return 1;
    }
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    PtxFileMeta meta;
    std::vector<KernelStats> all_funcs;
    parse_ptx_file(content, meta, all_funcs);

    std::vector<KernelStats> filtered;
    for (auto& k : all_funcs) {
        if (include_funcs || k.is_entry) filtered.push_back(std::move(k));
    }

    if (!sort_key.empty()) {
        std::sort(filtered.begin(), filtered.end(), [&](const KernelStats& a, const KernelStats& b) {
            if (sort_key == "flops") return a.total_flops() > b.total_flops();
            if (sort_key == "insts") return a.total_insts > b.total_insts;
            if (sort_key == "mem") return (a.total_global_bytes() + a.total_generic_bytes()) > (b.total_global_bytes() + b.total_generic_bytes());
            if (sort_key == "ai") return a.arithmetic_intensity() > b.arithmetic_intensity();
            if (sort_key == "spills") return a.total_local_bytes() > b.total_local_bytes();
            return false;
        });
    }

    if (as_json) print_json(meta, filtered);
    else if (as_csv) print_csv(filtered);
    else print_table(meta, filtered, detailed);

    if (pause_end) std::cin.get();
    return 0;
}
#endif
