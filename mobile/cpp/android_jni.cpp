/**
 * android_jni.cpp — Optional Android NDK JNI wrapper around `apple_ocr::Engine`.
 * Drop into `app/src/main/cpp/` alongside `apple_ocr.hpp` and `libonnxruntime.so`.
 */

#ifdef __ANDROID__
#include "apple_ocr.hpp"
#include <android/bitmap.h>
#include <jni.h>
#include <memory>

static std::unique_ptr<apple_ocr::Engine> g_engine;

extern "C" JNIEXPORT jboolean JNICALL
Java_com_appleocr_mobile_NativeOcrBridge_init(
    JNIEnv* env, jobject /*thiz*/, jstring jOnnxDir, jstring jVocabsDir, jint maxDetSide
) {
    const char* onnx_dir = env->GetStringUTFChars(jOnnxDir, nullptr);
    const char* vocabs_dir = env->GetStringUTFChars(jVocabsDir, nullptr);
    bool ok = true;
    try {
        g_engine = std::make_unique<apple_ocr::Engine>(onnx_dir, vocabs_dir, "libonnxruntime.so", maxDetSide);
    } catch (...) {
        ok = false;
    }
    env->ReleaseStringUTFChars(jOnnxDir, onnx_dir);
    env->ReleaseStringUTFChars(jVocabsDir, vocabs_dir);
    return ok ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_appleocr_mobile_NativeOcrBridge_recognizeBitmap(
    JNIEnv* env, jobject /*thiz*/, jobject bitmap
) {
    if (!g_engine) return env->NewStringUTF("");
    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return env->NewStringUTF("");
    }
    if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        return env->NewStringUTF("");
    }
    void* pixels = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS) {
        return env->NewStringUTF("");
    }

    int w = int(info.width);
    int h = int(info.height);
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3);
    const auto* src_bytes = static_cast<const uint8_t*>(pixels);
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = src_bytes + size_t(y) * info.stride;
        for (int x = 0; x < w; ++x) {
            size_t dst_idx = (size_t(y) * w + x) * 3;
            rgb[dst_idx] = row[4 * x];
            rgb[dst_idx + 1] = row[4 * x + 1];
            rgb[dst_idx + 2] = row[4 * x + 2];
        }
    }
    AndroidBitmap_unlockPixels(env, bitmap);

    auto res = g_engine->recognizeRGB(rgb.data(), w, h);
    return env->NewStringUTF(res.text.c_str());
}
#endif
