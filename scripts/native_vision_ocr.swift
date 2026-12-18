import Foundation
import Vision
import AppKit

struct NativeLine: Codable {
    let text: String
    let confidence: Float
    let bbox: [Int]
}

struct NativeOCRResult: Codable {
    let available: Bool
    let error: String?
    let text: String
    let latency_ms: Double
    let lines: [NativeLine]
}

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: native_vision_ocr <image_path> [--no-lm] [--warmup]\n", stderr)
    exit(1)
}

let imagePath = CommandLine.arguments[1]
let useLM = !CommandLine.arguments.contains("--no-lm")

guard let nsImage = NSImage(contentsOfFile: imagePath),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Failed to load image: \(imagePath)\n", stderr)
    exit(1)
}

let imgW = Double(cgImage.width)
let imgH = Double(cgImage.height)

func runOnce() -> NativeOCRResult {
    let t0 = CFAbsoluteTimeGetCurrent()
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.automaticallyDetectsLanguage = true
    req.usesLanguageCorrection = useLM

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([req])
    } catch {
        return NativeOCRResult(
            available: false,
            error: "\(error)",
            text: "",
            latency_ms: 0.0,
            lines: []
        )
    }
    let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

    var outLines: [NativeLine] = []
    for obs in req.results ?? [] {
        guard let top = obs.topCandidates(1).first else { continue }
        let bb = obs.boundingBox
        let x1 = Int((bb.minX * imgW).rounded(.down))
        let x2 = Int((bb.maxX * imgW).rounded(.up))
        let y1 = Int(((1.0 - bb.maxY) * imgH).rounded(.down))
        let y2 = Int(((1.0 - bb.minY) * imgH).rounded(.up))
        outLines.append(NativeLine(text: top.string, confidence: top.confidence, bbox: [x1, y1, x2, y2]))
    }

    let fullText = outLines.map { $0.text }.joined(separator: "\n")
    return NativeOCRResult(available: true, error: nil, text: fullText, latency_ms: dt, lines: outLines)
}

if CommandLine.arguments.contains("--warmup") {
    let w = runOnce()
    if !w.available {
        let data = try! JSONEncoder().encode(w)
        print(String(data: data, encoding: .utf8)!)
        exit(0)
    }
}

let result = runOnce()
let encoder = JSONEncoder()
encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
let data = try! encoder.encode(result)
print(String(data: data, encoding: .utf8)!)
