import Foundation
import CoreGraphics
import ImageIO
// Requires pod 'onnxruntime-objc' or SwiftPM package 'onnxruntime-swift-package-manager'
import onnxruntime_objc

/// Cross-platform deterministic iOS OCR Engine running the extracted Apple ONNX models.
/// Ensures 100% identical outputs between Android and iOS builds.
public final class AppleMobileOcr {

    public struct OcrLine {
        public let text: String
        public let confidence: Float
        public let detScore: Float
        public let script: String
        public let bbox: CGRect
        public let polygon: [CGPoint]
    }

    public struct OcrResult {
        public let text: String
        public let lines: [OcrLine]
        public let totalMs: Double
    }

    private struct Vocab: Decodable {
        let blank_index: Int
        let chars: [String]
    }

    private let env: ORTEnv
    private let detSession: ORTSession
    private let cjSession: ORTSession
    private let latSession: ORTSession
    private let cjVocab: Vocab
    private let latVocab: Vocab
    private let maxDetSide: Int

    public init(bundleResourceDir: URL, maxDetSide: Int = 960) throws {
        self.maxDetSide = maxDetSide
        self.env = try ORTEnv(loggingLevel: .warning)

        let opts = try ORTSessionOptions()
        try opts.setGraphOptimizationLevel(.all)
        try opts.setIntraOpNumThreads(4)

        self.detSession = try ORTSession(
            env: env,
            modelPath: bundleResourceDir.appendingPathComponent("detector.onnx").path,
            sessionOptions: opts
        )
        self.cjSession = try ORTSession(
            env: env,
            modelPath: bundleResourceDir.appendingPathComponent("rec_cj.onnx").path,
            sessionOptions: opts
        )
        self.latSession = try ORTSession(
            env: env,
            modelPath: bundleResourceDir.appendingPathComponent("rec_latin.onnx").path,
            sessionOptions: opts
        )

        let cjData = try Data(contentsOf: bundleResourceDir.appendingPathComponent("vocab_cj.json"))
        let latData = try Data(contentsOf: bundleResourceDir.appendingPathComponent("vocab_latin.json"))
        self.cjVocab = try JSONDecoder().decode(Vocab.self, from: cjData)
        self.latVocab = try JSONDecoder().decode(Vocab.self, from: latData)
    }

    public func recognize(cgImage: CGImage) throws -> OcrResult {
        let t0 = CFAbsoluteTimeGetCurrent()
        let w = cgImage.width
        let h = cgImage.height
        let longest = max(w, h)
        let scale = longest > maxDetSide ? Double(maxDetSide) / Double(longest) : 1.0
        let detW = max(64, Int((Double(w) * scale / 32.0).rounded()) * 32)
        let detH = max(64, Int((Double(h) * scale / 32.0).rounded()) * 32)

        let rgba = Self.renderRGBA(cgImage: cgImage, width: detW, height: detH)
        let plane = detW * detH
        var chw = [Float](repeating: 0, count: 3 * plane)
        for i in 0..<plane {
            chw[i] = Float(rgba[4 * i])
            chw[plane + i] = Float(rgba[4 * i + 1])
            chw[2 * plane + i] = Float(rgba[4 * i + 2])
        }

        let detData = NSMutableData(bytes: &chw, length: chw.count * MemoryLayout<Float>.size)
        let detInput = try ORTValue(
            tensorData: detData,
            elementType: .float,
            shape: [1, 3, NSNumber(value: detH), NSNumber(value: detW)]
        )
        let detOutputs = try detSession.run(
            withInputs: ["img_input": detInput],
            outputNames: Set(["region_score", "link_score_horizontal", "script_feature"]),
            runOptions: nil
        )

        let regVal = detOutputs["region_score"]!
        let lhVal = detOutputs["link_score_horizontal"]!
        let sfVal = detOutputs["script_feature"]!

        let reg = Self.floatArray(from: try regVal.tensorData() as Data)
        let lh = Self.floatArray(from: try lhVal.tensorData() as Data)
        let sf = Self.floatArray(from: try sfVal.tensorData() as Data)

        let h2 = detH / 2, w2 = detW / 2
        let h4 = detH / 4, w4 = detW / 4
        let sx = Double(w) / Double(detW)
        let sy = Double(h) / Double(detH)

        var visited = [Bool](repeating: false, count: h2 * w2)
        var queue = [Int](repeating: 0, count: h2 * w2)
        var lines: [OcrLine] = []

        for idx in 0..<(h2 * w2) {
            if visited[idx] || !(reg[idx] >= 0.72 || lh[idx] >= 0.35) { continue }
            var head = 0, tail = 0
            queue[tail] = idx; tail += 1
            visited[idx] = true

            var minX = w2, maxX = 0, minY = h2, maxY = 0
            var peak: Float = 0
            while head < tail {
                let cur = queue[head]; head += 1
                let cy = cur / w2, cx = cur - cy * w2
                minX = min(minX, cx); maxX = max(maxX, cx)
                minY = min(minY, cy); maxY = max(maxY, cy)
                peak = max(peak, reg[cur])
                for dy in -1...1 {
                    let ny = cy + dy
                    if ny < 0 || ny >= h2 { continue }
                    for dx in -1...1 {
                        let nx = cx + dx
                        if nx < 0 || nx >= w2 { continue }
                        let ni = ny * w2 + nx
                        if !visited[ni] && (reg[ni] >= 0.72 || lh[ni] >= 0.35) {
                            visited[ni] = true
                            queue[tail] = ni; tail += 1
                        }
                    }
                }
            }
            if tail < 6 || peak < 1.10 { continue }

            let coreH = Double(maxY - minY + 1) * 2.0 * sy
            let padX = max(2.0, coreH * 0.44)
            let padY = max(2.0, coreH * 0.35)
            let x1 = max(0, Int((Double(minX) * 2.0 * sx - padX).rounded(.down)))
            let y1 = max(0, Int((Double(minY) * 2.0 * sy - padY).rounded(.down)))
            let x2 = min(w, Int((Double(maxX + 1) * 2.0 * sx + padX).rounded(.up)))
            let y2 = min(h, Int((Double(maxY + 1) * 2.0 * sy + padY).rounded(.up)))
            if x2 - x1 < 6 || y2 - y1 < 6 { continue }

            let rect = CGRect(x: x1, y: y1, width: x2 - x1, height: y2 - y1)
            guard let cropCG = cgImage.cropping(to: rect) else { continue }

            // Contrast-invariant foreground-normalized script routing via channels 3 + 4 (CJK)
            var cjkSum: Float = 0, fgSum: Float = 1e-6
            let plane4 = h4 * w4
            for yy in max(0, minY / 2)..<min(h4, (maxY + 2) / 2) {
                for xx in max(0, minX / 2)..<min(w4, (maxX + 2) / 2) {
                    let off = yy * w4 + xx
                    cjkSum += sf[3 * plane4 + off] + sf[4 * plane4 + off]
                    for ch in 1..<9 {
                        fgSum += sf[ch * plane4 + off]
                    }
                }
            }
            let useCJ = (cjkSum / fgSum) >= 0.04
            let (txt, conf) = try recognizeCrop(
                crop: cropCG,
                session: useCJ ? cjSession : latSession,
                vocab: useCJ ? cjVocab : latVocab
            )
            if !txt.isEmpty && conf >= 0.20 {
                let poly = [
                    CGPoint(x: rect.minX, y: rect.minY),
                    CGPoint(x: rect.maxX, y: rect.minY),
                    CGPoint(x: rect.maxX, y: rect.maxY),
                    CGPoint(x: rect.minX, y: rect.maxY),
                ]
                lines.append(OcrLine(
                    text: txt,
                    confidence: conf,
                    detScore: min(1.0, peak / 3.5),
                    script: useCJ ? "cj" : "latin",
                    bbox: rect,
                    polygon: poly
                ))
            }
        }

        lines.sort {
            let cyA = $0.bbox.midY, cyB = $1.bbox.midY
            if abs(cyA - cyB) <= 0.48 * min($0.bbox.height, $1.bbox.height) {
                return $0.bbox.minX < $1.bbox.minX
            }
            return cyA < cyB
        }
        let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return OcrResult(text: lines.map(\.text).joined(separator: "\n"), lines: lines, totalMs: dt)
    }

    private func recognizeCrop(crop: CGImage, session: ORTSession, vocab: Vocab) throws -> (String, Float) {
        let targetH = 32
        let newW = min(3072, max(16, Int((Double(crop.width) * 32.0 / Double(max(1, crop.height))).rounded())))
        let rgba = Self.renderRGBA(cgImage: crop, width: newW, height: targetH)

        var gray = [Float](repeating: 0, count: newW * targetH)
        for i in 0..<(newW * targetH) {
            let r = Float(rgba[4 * i])
            let g = Float(rgba[4 * i + 1])
            let b = Float(rgba[4 * i + 2])
            gray[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        }

        var border: [Float] = []
        border.reserveCapacity(2 * newW + 2 * targetH)
        for x in 0..<newW {
            border.append(gray[x])
            border.append(gray[(targetH - 1) * newW + x])
        }
        for y in 0..<targetH {
            border.append(gray[y * newW])
            border.append(gray[y * newW + newW - 1])
        }
        border.sort()
        var bg = border[border.count / 2]
        if bg > 0.5 {
            for i in gray.indices { gray[i] = 1.0 - gray[i] }
            bg = 1.0 - bg
        }

        var peak: Float = 0
        for i in gray.indices {
            let v = min(1.0, max(0.0, gray[i] - bg * 0.92))
            gray[i] = v
            peak = max(peak, v)
        }
        if peak > 0.12 {
            let denom = max(Float(0.32), peak)
            for i in gray.indices { gray[i] = min(1.0, gray[i] / denom) }
        }

        var totalW = newW + 8
        if totalW % 16 != 0 { totalW += 16 - (totalW % 16) }
        var padded = [Float](repeating: 0, count: targetH * totalW)
        for y in 0..<targetH {
            for x in 0..<newW {
                padded[y * totalW + x + 4] = gray[y * newW + x]
            }
        }

        let inData = NSMutableData(bytes: &padded, length: padded.count * MemoryLayout<Float>.size)
        let inVal = try ORTValue(
            tensorData: inData,
            elementType: .float,
            shape: [1, 1, 32, NSNumber(value: totalW)]
        )
        let outs = try session.run(withInputs: ["img_input": inVal], outputNames: Set(["probs"]), runOptions: nil)
        let probVal = outs["probs"]!
        let shp = try probVal.tensorTypeAndShapeInfo().shape
        let tSteps = shp[1].intValue
        let nClasses = shp[2].intValue
        let probs = Self.floatArray(from: try probVal.tensorData() as Data)

        var text = ""
        var confSum: Float = 0, confCnt: Float = 0
        var prev = -1
        for t in 0..<tSteps {
            let base = t * nClasses
            var bestC = 0
            var bestP = probs[base]
            for c in 1..<nClasses {
                if probs[base + c] > bestP {
                    bestP = probs[base + c]
                    bestC = c
                }
            }
            if bestC != vocab.blank_index && bestC != prev {
                let ch = vocab.chars[bestC]
                if !ch.isEmpty {
                    text += ch
                    confSum += bestP
                    confCnt += 1
                }
            }
            prev = bestC
        }
        return (text.trimmingCharacters(in: .whitespaces), confCnt > 0 ? confSum / confCnt : 0)
    }

    private static func renderRGBA(cgImage: CGImage, width: Int, height: Int) -> [UInt8] {
        var buf = [UInt8](repeating: 255, count: width * height * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        let ctx = CGContext(
            data: &buf,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        )!
        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return buf
    }

    private static func floatArray(from data: Data) -> [Float] {
        data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Float.self))
        }
    }
}
