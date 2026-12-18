#pragma once
/**
 * apple_ocr.hpp — Zero-OpenCV, Header-Only Cross-Platform C++17 Mobile OCR Engine
 *
 * Runs the extracted Apple Vision / TextRecognition ONNX models (FP16 / INT8 / FP32)
 * on Android NDK (JNI), iOS (ObjC++), HarmonyOS (NAPI), Flutter FFI, Linux, and macOS.
 * Dynamically binds `OrtGetApiBase` via `dlopen` — no external SDK headers required.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace apple_ocr {

namespace ort_abi {
struct OrtEnv;
struct OrtStatus;
struct OrtMemoryInfo;
struct OrtSession;
struct OrtValue;
struct OrtRunOptions;
struct OrtSessionOptions;
struct OrtTensorTypeAndShapeInfo;

enum ONNXTensorElementDataType { ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT = 1 };
enum OrtAllocatorType { OrtArenaAllocator = 0 };
enum OrtMemType { OrtMemTypeDefault = 0 };
enum GraphOptimizationLevel { ORT_ENABLE_ALL = 99 };
enum OrtLoggingLevel { ORT_LOGGING_LEVEL_WARNING = 2 };

struct OrtApiTable {
    void* slots[105];
};

struct OrtApiBase {
    const OrtApiTable* (*GetApi)(uint32_t version);
    const char* (*GetVersionString)(void);
};

// ABI-frozen ONNX Runtime C vtable indices (ORT 1.1+ through 1.32+)
using FnGetErrorMessage = const char* (*)(const OrtStatus*);
using FnCreateEnv = OrtStatus* (*)(OrtLoggingLevel, const char*, OrtEnv**);
using FnCreateSession = OrtStatus* (*)(const OrtEnv*, const char*, const OrtSessionOptions*, OrtSession**);
using FnRun = OrtStatus* (*)(OrtSession*, const OrtRunOptions*, const char* const*, const OrtValue* const*, size_t, const char* const*, size_t, OrtValue**);
using FnCreateSessionOptions = OrtStatus* (*)(OrtSessionOptions**);
using FnSetSessionGraphOptimizationLevel = OrtStatus* (*)(OrtSessionOptions*, GraphOptimizationLevel);
using FnSetIntraOpNumThreads = OrtStatus* (*)(OrtSessionOptions*, int);
using FnCreateTensorWithDataAsOrtValue = OrtStatus* (*)(const OrtMemoryInfo*, void*, size_t, const int64_t*, size_t, ONNXTensorElementDataType, OrtValue**);
using FnGetTensorMutableData = OrtStatus* (*)(OrtValue*, void**);
using FnGetDimensionsCount = OrtStatus* (*)(const OrtTensorTypeAndShapeInfo*, size_t*);
using FnGetDimensions = OrtStatus* (*)(const OrtTensorTypeAndShapeInfo*, int64_t*, size_t);
using FnGetTensorTypeAndShape = OrtStatus* (*)(const OrtValue*, OrtTensorTypeAndShapeInfo**);
using FnCreateCpuMemoryInfo = OrtStatus* (*)(OrtAllocatorType, OrtMemType, OrtMemoryInfo**);
using FnReleaseEnv = void (*)(OrtEnv*);
using FnReleaseStatus = void (*)(OrtStatus*);
using FnReleaseMemoryInfo = void (*)(OrtMemoryInfo*);
using FnReleaseSession = void (*)(OrtSession*);
using FnReleaseValue = void (*)(OrtValue*);
using FnReleaseTensorTypeAndShapeInfo = void (*)(OrtTensorTypeAndShapeInfo*);
using FnReleaseSessionOptions = void (*)(OrtSessionOptions*);
} // namespace ort_abi

struct OcrLine {
    std::string text;
    float confidence = 0.0f;
    float det_score = 0.0f;
    std::string script;
    int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

struct OcrResult {
    std::string text;
    std::vector<OcrLine> lines;
    double detect_ms = 0.0;
    double recognize_ms = 0.0;
    double total_ms = 0.0;
};

class Engine {
public:
    Engine(
        const std::string& onnx_dir,
        const std::string& vocabs_dir,
        const std::string& ort_dylib_path = "",
        int max_det_side = 960
    ) : max_det_side_(max_det_side) {
        loadOrtLibrary(ort_dylib_path);
        check(fn_create_env_(ort_abi::ORT_LOGGING_LEVEL_WARNING, "apple_ocr_cpp", &env_));
        check(fn_create_cpu_mem_(ort_abi::OrtArenaAllocator, ort_abi::OrtMemTypeDefault, &mem_info_));

        ort_abi::OrtSessionOptions* opts = nullptr;
        check(fn_create_sess_opts_(&opts));
        check(fn_set_opt_level_(opts, ort_abi::ORT_ENABLE_ALL));
        check(fn_set_intra_threads_(opts, 4));

        check(fn_create_session_(env_, (onnx_dir + "/detector.onnx").c_str(), opts, &det_sess_));
        check(fn_create_session_(env_, (onnx_dir + "/rec_cj.onnx").c_str(), opts, &cj_sess_));
        cj_vocab_ = loadVocabTxt(vocabs_dir + "/vocab_cj.txt");

        // Optional `rec_latin.onnx`: if omitted (10.1MB Slim Mode), `rec_cj.onnx` handles both CJK and ASCII!
        std::string lat_onnx = onnx_dir + "/rec_latin.onnx";
        std::string lat_voc = vocabs_dir + "/vocab_latin.txt";
        if (std::ifstream(lat_onnx).good() && std::ifstream(lat_voc).good()) {
            check(fn_create_session_(env_, lat_onnx.c_str(), opts, &lat_sess_));
            lat_vocab_ = loadVocabTxt(lat_voc);
        }
        fn_release_sess_opts_(opts);
    }

    ~Engine() {
        if (lat_sess_) fn_release_session_(lat_sess_);
        if (cj_sess_) fn_release_session_(cj_sess_);
        if (det_sess_) fn_release_session_(det_sess_);
        if (mem_info_) fn_release_mem_info_(mem_info_);
        if (env_) fn_release_env_(env_);
        if (lib_handle_) dlclose(lib_handle_);
    }

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Recognize from interleaved RGB888 buffer `[height, width, 3]`
    OcrResult recognizeRGB(const uint8_t* rgb, int width, int height) {
        auto t0 = std::chrono::steady_clock::now();

        int longest = std::max(width, height);
        float scale = (longest > max_det_side_) ? (float(max_det_side_) / float(longest)) : 1.0f;
        int det_w = std::max(64, int(std::round((width * scale) / 32.0f)) * 32);
        int det_h = std::max(64, int(std::round((height * scale) / 32.0f)) * 32);

        std::vector<uint8_t> resized = resizeRGBBilinear(rgb, width, height, det_w, det_h);
        size_t plane = size_t(det_w) * size_t(det_h);
        std::vector<float> chw(3 * plane);
        for (size_t i = 0; i < plane; ++i) {
            chw[i] = float(resized[3 * i]);
            chw[plane + i] = float(resized[3 * i + 1]);
            chw[2 * plane + i] = float(resized[3 * i + 2]);
        }

        int64_t det_shape[4] = {1, 3, det_h, det_w};
        ort_abi::OrtValue* in_val = nullptr;
        check(fn_create_tensor_(mem_info_, chw.data(), chw.size() * sizeof(float), det_shape, 4,
                                ort_abi::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_val));

        const char* in_names[1] = {"img_input"};
        const char* out_names[3] = {"region_score", "link_score_horizontal", "script_feature"};
        ort_abi::OrtValue* out_vals[3] = {nullptr, nullptr, nullptr};
        check(fn_run_(det_sess_, nullptr, in_names, &in_val, 1, out_names, 3, out_vals));
        fn_release_value_(in_val);

        float* reg_ptr = nullptr;
        float* lh_ptr = nullptr;
        float* sf_ptr = nullptr;
        check(fn_get_data_(out_vals[0], reinterpret_cast<void**>(&reg_ptr)));
        check(fn_get_data_(out_vals[1], reinterpret_cast<void**>(&lh_ptr)));
        check(fn_get_data_(out_vals[2], reinterpret_cast<void**>(&sf_ptr)));

        int h2 = det_h / 2, w2 = det_w / 2;
        int h4 = det_h / 4, w4 = det_w / 4;
        float sx = float(width) / float(det_w);
        float sy = float(height) / float(det_h);

        struct Cand {
            int x1, y1, x2, y2;
            float det_score;
            bool use_cj;
        };
        std::vector<Cand> cands;
        std::vector<uint8_t> visited(size_t(h2) * size_t(w2), 0);
        std::vector<int> queue(size_t(h2) * size_t(w2));

        for (int idx = 0; idx < h2 * w2; ++idx) {
            if (visited[idx] || !(reg_ptr[idx] >= 0.72f || lh_ptr[idx] >= 0.35f)) continue;
            int head = 0, tail = 0;
            queue[tail++] = idx;
            visited[idx] = 1;

            int min_x = w2, max_x = 0, min_y = h2, max_y = 0;
            float peak = 0.0f;
            while (head < tail) {
                int cur = queue[head++];
                int cy = cur / w2, cx = cur - cy * w2;
                min_x = std::min(min_x, cx); max_x = std::max(max_x, cx);
                min_y = std::min(min_y, cy); max_y = std::max(max_y, cy);
                peak = std::max(peak, reg_ptr[cur]);

                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = cy + dy;
                    if (ny < 0 || ny >= h2) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = cx + dx;
                        if (nx < 0 || nx >= w2) continue;
                        int ni = ny * w2 + nx;
                        if (!visited[ni] && (reg_ptr[ni] >= 0.72f || lh_ptr[ni] >= 0.35f)) {
                            visited[ni] = 1;
                            queue[tail++] = ni;
                        }
                    }
                }
            }
            if (tail < 6 || peak < 1.10f) continue;

            float core_h = float(max_y - min_y + 1) * 2.0f * sy;
            float pad_x = std::max(3.0f, core_h * 0.52f);
            float pad_y = std::max(3.0f, core_h * 0.40f);

            int bx1 = std::max(0, int(std::floor(min_x * 2.0f * sx - pad_x)));
            int by1 = std::max(0, int(std::floor(min_y * 2.0f * sy - pad_y)));
            int bx2 = std::min(width, int(std::ceil((max_x + 1) * 2.0f * sx + pad_x)));
            int by2 = std::min(height, int(std::ceil((max_y + 1) * 2.0f * sy + pad_y)));
            if (bx2 - bx1 < 6 || by2 - by1 < 6) continue;

            float cjk_sum = 0.0f, fg_sum = 1e-6f;
            size_t plane4 = size_t(h4) * size_t(w4);
            for (int yy = std::max(0, min_y / 2); yy < std::min(h4, (max_y + 2) / 2); ++yy) {
                for (int xx = std::max(0, min_x / 2); xx < std::min(w4, (max_x + 2) / 2); ++xx) {
                    size_t off = size_t(yy) * size_t(w4) + size_t(xx);
                    cjk_sum += sf_ptr[3 * plane4 + off] + sf_ptr[4 * plane4 + off];
                    for (int c = 1; c < 9; ++c) fg_sum += sf_ptr[c * plane4 + off];
                }
            }
            cands.push_back({bx1, by1, bx2, by2, std::min(1.0f, peak / 3.5f), (cjk_sum / fg_sum) >= 0.04f});
        }

        for (auto* v : out_vals) fn_release_value_(v);
        auto t_det = std::chrono::steady_clock::now();

        std::vector<OcrLine> lines;
        lines.reserve(cands.size());
        for (const auto& c : cands) {
            int cw = c.x2 - c.x1;
            int ch = c.y2 - c.y1;
            std::vector<uint8_t> crop(size_t(cw) * size_t(ch) * 3);
            for (int y = 0; y < ch; ++y) {
                std::memcpy(&crop[size_t(y) * cw * 3], &rgb[(size_t(c.y1 + y) * width + c.x1) * 3], size_t(cw) * 3);
            }
            bool run_cj = c.use_cj || (lat_sess_ == nullptr);
            auto [txt, conf] = recognizeCrop(
                crop.data(), cw, ch, run_cj ? cj_sess_ : lat_sess_, run_cj ? cj_vocab_ : lat_vocab_
            );
            if (!txt.empty() && conf >= 0.20f) {
                lines.push_back({txt, conf, c.det_score, run_cj ? "cj" : "latin", c.x1, c.y1, c.x2, c.y2});
            }
        }

        std::sort(lines.begin(), lines.end(), [](const OcrLine& a, const OcrLine& b) {
            float cy_a = 0.5f * (a.y1 + a.y2);
            float cy_b = 0.5f * (b.y1 + b.y2);
            float min_h = float(std::min(a.y2 - a.y1, b.y2 - b.y1));
            if (std::abs(cy_a - cy_b) <= 0.48f * min_h) return a.x1 < b.x1;
            return cy_a < cy_b;
        });

        auto t_end = std::chrono::steady_clock::now();
        OcrResult res;
        res.lines = std::move(lines);
        for (size_t i = 0; i < res.lines.size(); ++i) {
            if (i > 0) res.text += "\n";
            res.text += res.lines[i].text;
        }
        res.detect_ms = std::chrono::duration<double, std::milli>(t_det - t0).count();
        res.recognize_ms = std::chrono::duration<double, std::milli>(t_end - t_det).count();
        res.total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
        return res;
    }

private:
    struct Vocab {
        int blank_index = 0;
        std::vector<std::string> chars;
    };

    void* lib_handle_ = nullptr;
    const ort_abi::OrtApiTable* api_ = nullptr;
    ort_abi::OrtEnv* env_ = nullptr;
    ort_abi::OrtMemoryInfo* mem_info_ = nullptr;
    ort_abi::OrtSession* det_sess_ = nullptr;
    ort_abi::OrtSession* cj_sess_ = nullptr;
    ort_abi::OrtSession* lat_sess_ = nullptr;
    Vocab cj_vocab_;
    Vocab lat_vocab_;
    int max_det_side_ = 960;

    ort_abi::FnGetErrorMessage fn_get_err_ = nullptr;
    ort_abi::FnCreateEnv fn_create_env_ = nullptr;
    ort_abi::FnCreateSession fn_create_session_ = nullptr;
    ort_abi::FnRun fn_run_ = nullptr;
    ort_abi::FnCreateSessionOptions fn_create_sess_opts_ = nullptr;
    ort_abi::FnSetSessionGraphOptimizationLevel fn_set_opt_level_ = nullptr;
    ort_abi::FnSetIntraOpNumThreads fn_set_intra_threads_ = nullptr;
    ort_abi::FnCreateTensorWithDataAsOrtValue fn_create_tensor_ = nullptr;
    ort_abi::FnGetTensorMutableData fn_get_data_ = nullptr;
    ort_abi::FnGetDimensionsCount fn_get_dim_cnt_ = nullptr;
    ort_abi::FnGetDimensions fn_get_dims_ = nullptr;
    ort_abi::FnGetTensorTypeAndShape fn_get_shape_ = nullptr;
    ort_abi::FnCreateCpuMemoryInfo fn_create_cpu_mem_ = nullptr;
    ort_abi::FnReleaseEnv fn_release_env_ = nullptr;
    ort_abi::FnReleaseStatus fn_release_status_ = nullptr;
    ort_abi::FnReleaseMemoryInfo fn_release_mem_info_ = nullptr;
    ort_abi::FnReleaseSession fn_release_session_ = nullptr;
    ort_abi::FnReleaseValue fn_release_value_ = nullptr;
    ort_abi::FnReleaseTensorTypeAndShapeInfo fn_release_shape_ = nullptr;
    ort_abi::FnReleaseSessionOptions fn_release_sess_opts_ = nullptr;

    void loadOrtLibrary(const std::string& hint) {
        std::vector<std::string> candidates;
        if (!hint.empty()) candidates.push_back(hint);
        candidates.push_back("libonnxruntime.dylib");
        candidates.push_back("libonnxruntime.so");
        for (const auto& c : candidates) {
            lib_handle_ = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (lib_handle_) break;
        }
        if (!lib_handle_) {
            throw std::runtime_error(std::string("Failed to dlopen libonnxruntime: ") + dlerror());
        }
        using FnGetBase = const ort_abi::OrtApiBase* (*)(void);
        auto get_base = reinterpret_cast<FnGetBase>(dlsym(lib_handle_, "OrtGetApiBase"));
        if (!get_base) throw std::runtime_error("OrtGetApiBase symbol not found");
        api_ = get_base()->GetApi(17);
        if (!api_) throw std::runtime_error("OrtGetApiBase()->GetApi(17) returned null");

        fn_get_err_ = reinterpret_cast<ort_abi::FnGetErrorMessage>(api_->slots[2]);
        fn_create_env_ = reinterpret_cast<ort_abi::FnCreateEnv>(api_->slots[3]);
        fn_create_session_ = reinterpret_cast<ort_abi::FnCreateSession>(api_->slots[7]);
        fn_run_ = reinterpret_cast<ort_abi::FnRun>(api_->slots[9]);
        fn_create_sess_opts_ = reinterpret_cast<ort_abi::FnCreateSessionOptions>(api_->slots[10]);
        fn_set_opt_level_ = reinterpret_cast<ort_abi::FnSetSessionGraphOptimizationLevel>(api_->slots[23]);
        fn_set_intra_threads_ = reinterpret_cast<ort_abi::FnSetIntraOpNumThreads>(api_->slots[24]);
        fn_create_tensor_ = reinterpret_cast<ort_abi::FnCreateTensorWithDataAsOrtValue>(api_->slots[49]);
        fn_get_data_ = reinterpret_cast<ort_abi::FnGetTensorMutableData>(api_->slots[51]);
        fn_get_dim_cnt_ = reinterpret_cast<ort_abi::FnGetDimensionsCount>(api_->slots[61]);
        fn_get_dims_ = reinterpret_cast<ort_abi::FnGetDimensions>(api_->slots[62]);
        fn_get_shape_ = reinterpret_cast<ort_abi::FnGetTensorTypeAndShape>(api_->slots[65]);
        fn_create_cpu_mem_ = reinterpret_cast<ort_abi::FnCreateCpuMemoryInfo>(api_->slots[69]);
        fn_release_env_ = reinterpret_cast<ort_abi::FnReleaseEnv>(api_->slots[92]);
        fn_release_status_ = reinterpret_cast<ort_abi::FnReleaseStatus>(api_->slots[93]);
        fn_release_mem_info_ = reinterpret_cast<ort_abi::FnReleaseMemoryInfo>(api_->slots[94]);
        fn_release_session_ = reinterpret_cast<ort_abi::FnReleaseSession>(api_->slots[95]);
        fn_release_value_ = reinterpret_cast<ort_abi::FnReleaseValue>(api_->slots[96]);
        fn_release_shape_ = reinterpret_cast<ort_abi::FnReleaseTensorTypeAndShapeInfo>(api_->slots[99]);
        fn_release_sess_opts_ = reinterpret_cast<ort_abi::FnReleaseSessionOptions>(api_->slots[100]);
    }

    void check(ort_abi::OrtStatus* st) const {
        if (st) {
            std::string msg = fn_get_err_(st);
            fn_release_status_(st);
            throw std::runtime_error("ONNX Runtime Error: " + msg);
        }
    }

    static Vocab loadVocabTxt(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Cannot open vocab file: " + path);
        Vocab v;
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            auto tab = line.find('\t');
            std::string ch = (tab == std::string::npos) ? "" : line.substr(tab + 1);
            if (!ch.empty() && ch.back() == '\r') ch.pop_back();
            v.chars.push_back(ch);
        }
        v.blank_index = int(v.chars.size()) - 1;
        return v;
    }

    static std::vector<uint8_t> resizeRGBBilinear(const uint8_t* src, int sw, int sh, int dw, int dh) {
        std::vector<uint8_t> dst(size_t(dw) * size_t(dh) * 3);
        float x_ratio = float(sw) / float(dw);
        float y_ratio = float(sh) / float(dh);
        for (int y = 0; y < dh; ++y) {
            float fy = (y + 0.5f) * y_ratio - 0.5f;
            int y0 = std::clamp(int(std::floor(fy)), 0, sh - 1);
            int y1 = std::clamp(y0 + 1, 0, sh - 1);
            float wy = fy - std::floor(fy);
            if (fy < 0.0f) wy = 0.0f;
            for (int x = 0; x < dw; ++x) {
                float fx = (x + 0.5f) * x_ratio - 0.5f;
                int x0 = std::clamp(int(std::floor(fx)), 0, sw - 1);
                int x1 = std::clamp(x0 + 1, 0, sw - 1);
                float wx = fx - std::floor(fx);
                if (fx < 0.0f) wx = 0.0f;

                const uint8_t* p00 = &src[(size_t(y0) * sw + x0) * 3];
                const uint8_t* p01 = &src[(size_t(y0) * sw + x1) * 3];
                const uint8_t* p10 = &src[(size_t(y1) * sw + x0) * 3];
                const uint8_t* p11 = &src[(size_t(y1) * sw + x1) * 3];
                uint8_t* out = &dst[(size_t(y) * dw + x) * 3];
                for (int c = 0; c < 3; ++c) {
                    float top = p00[c] * (1.0f - wx) + p01[c] * wx;
                    float bot = p10[c] * (1.0f - wx) + p11[c] * wx;
                    out[c] = uint8_t(std::clamp(std::round(top * (1.0f - wy) + bot * wy), 0.0f, 255.0f));
                }
            }
        }
        return dst;
    }

    std::pair<std::string, float> recognizeCrop(
        const uint8_t* rgb, int cw, int ch, ort_abi::OrtSession* sess, const Vocab& vocab
    ) {
        const int target_h = 32;
        int new_w = std::clamp(int(std::round(float(cw) * 32.0f / float(std::max(1, ch)))), 16, 3072);
        std::vector<uint8_t> scaled = resizeRGBBilinear(rgb, cw, ch, new_w, target_h);

        std::vector<float> gray(size_t(new_w) * target_h);
        for (size_t i = 0; i < gray.size(); ++i) {
            gray[i] = (0.299f * scaled[3 * i] + 0.587f * scaled[3 * i + 1] + 0.114f * scaled[3 * i + 2]) / 255.0f;
        }

        std::vector<float> border;
        border.reserve(2 * new_w + 2 * target_h);
        for (int x = 0; x < new_w; ++x) {
            border.push_back(gray[x]);
            border.push_back(gray[(target_h - 1) * new_w + x]);
        }
        for (int y = 0; y < target_h; ++y) {
            border.push_back(gray[y * new_w]);
            border.push_back(gray[y * new_w + new_w - 1]);
        }
        std::nth_element(border.begin(), border.begin() + border.size() / 2, border.end());
        float bg = border[border.size() / 2];
        if (bg > 0.5f) {
            for (float& v : gray) v = 1.0f - v;
            bg = 1.0f - bg;
        }

        float peak = 0.0f;
        for (float& v : gray) {
            v = std::clamp(v - bg * 0.92f, 0.0f, 1.0f);
            peak = std::max(peak, v);
        }
        if (peak > 0.12f) {
            float denom = std::max(0.32f, peak);
            for (float& v : gray) v = std::clamp(v / denom, 0.0f, 1.0f);
        }

        int total_w = new_w + 8;
        if (total_w % 16 != 0) total_w += 16 - (total_w % 16);
        std::vector<float> padded(size_t(target_h) * total_w, 0.0f);
        for (int y = 0; y < target_h; ++y) {
            std::memcpy(&padded[size_t(y) * total_w + 4], &gray[size_t(y) * new_w], size_t(new_w) * sizeof(float));
        }

        int64_t shape[4] = {1, 1, target_h, total_w};
        ort_abi::OrtValue* in_val = nullptr;
        check(fn_create_tensor_(mem_info_, padded.data(), padded.size() * sizeof(float), shape, 4,
                                ort_abi::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_val));
        const char* in_names[1] = {"img_input"};
        const char* out_names[1] = {"probs"};
        ort_abi::OrtValue* out_val = nullptr;
        check(fn_run_(sess, nullptr, in_names, &in_val, 1, out_names, 1, &out_val));
        fn_release_value_(in_val);

        ort_abi::OrtTensorTypeAndShapeInfo* sinfo = nullptr;
        check(fn_get_shape_(out_val, &sinfo));
        int64_t out_dims[3] = {0, 0, 0};
        check(fn_get_dims_(sinfo, out_dims, 3));
        fn_release_shape_(sinfo);

        float* probs = nullptr;
        check(fn_get_data_(out_val, reinterpret_cast<void**>(&probs)));

        int t_steps = int(out_dims[1]);
        int n_classes = int(out_dims[2]);
        std::string text;
        float conf_sum = 0.0f;
        int conf_cnt = 0;
        int prev = -1;
        for (int t = 0; t < t_steps; ++t) {
            const float* row = &probs[size_t(t) * n_classes];
            int best_c = int(std::max_element(row, row + n_classes) - row);
            float best_p = row[best_c];
            if (best_c != vocab.blank_index && best_c != prev) {
                const auto& ch_str = vocab.chars[best_c];
                if (!ch_str.empty()) {
                    text += ch_str;
                    conf_sum += best_p;
                    conf_cnt++;
                }
            }
            prev = best_c;
        }
        fn_release_value_(out_val);

        // Trim leading/trailing ASCII spaces
        while (!text.empty() && text.front() == ' ') text.erase(text.begin());
        while (!text.empty() && text.back() == ' ') text.pop_back();
        return {text, conf_cnt > 0 ? (conf_sum / conf_cnt) : 0.0f};
    }
};

} // namespace apple_ocr
