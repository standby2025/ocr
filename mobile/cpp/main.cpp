#include "apple_ocr.hpp"
#include <iostream>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

static bool loadImageRGB_Apple(const std::string& path, std::vector<uint8_t>& rgb, int& w, int& h) {
    CFStringRef cfPath = CFStringCreateWithCString(nullptr, path.c_str(), kCFStringEncodingUTF8);
    CFURLRef url = CFURLCreateWithFileSystemPath(nullptr, cfPath, kCFURLPOSIXPathStyle, false);
    CFRelease(cfPath);
    if (!url) return false;

    CGImageSourceRef src = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    if (!src) return false;

    CGImageRef cgImg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!cgImg) return false;

    w = int(CGImageGetWidth(cgImg));
    h = int(CGImageGetHeight(cgImg));
    std::vector<uint8_t> rgba(size_t(w) * size_t(h) * 4, 255);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba.data(), w, h, 8, size_t(w) * 4, cs, kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big
    );
    CGColorSpaceRelease(cs);
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), cgImg);
    CGContextRelease(ctx);
    CGImageRelease(cgImg);

    rgb.resize(size_t(w) * size_t(h) * 3);
    for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
        rgb[3 * i] = rgba[4 * i];
        rgb[3 * i + 1] = rgba[4 * i + 1];
        rgb[3 * i + 2] = rgba[4 * i + 2];
    }
    return true;
}
#endif

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <image_path> <onnx_dir> <vocabs_dir> [libonnxruntime_path]\n";
        return 1;
    }
    std::string img_path = argv[1];
    std::string onnx_dir = argv[2];
    std::string vocabs_dir = argv[3];
    std::string ort_lib = (argc >= 5) ? argv[4] : "";

    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
#ifdef __APPLE__
    if (!loadImageRGB_Apple(img_path, rgb, w, h)) {
        std::cerr << "Failed to load image: " << img_path << "\n";
        return 1;
    }
#else
    std::cerr << "Provide RGB888 buffer directly to Engine::recognizeRGB() on non-Apple CLI.\n";
    return 1;
#endif

    try {
        apple_ocr::Engine engine(onnx_dir, vocabs_dir, ort_lib, 960);
        // Warmup + timed pass
        (void)engine.recognizeRGB(rgb.data(), w, h);
        auto res = engine.recognizeRGB(rgb.data(), w, h);
        std::cout << res.text << "\n";
        std::cerr << "[C++17 Native Mobile Engine | " << res.lines.size() << " lines | "
                  << "det=" << res.detect_ms << "ms, rec=" << res.recognize_ms
                  << "ms, total=" << res.total_ms << "ms]\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
