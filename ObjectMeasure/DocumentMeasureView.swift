import ARKit
import CoreImage
import RealityKit
import SwiftUI
import UIKit
import Vision
import simd

// MARK: - 文档识别（单独模块，构建 2）
//
// 照小米相机「文档」模式的效果：对着 A4 纸、证件、小票、餐巾纸这类
// 平的矩形，黄框实时贴住四边。找边框用苹果系统自带的文档分割
// （VNDetectDocumentSegmentationRequest，专门训练认文档四角），认不到
// 时退到矩形检测（VNDetectRectanglesRequest，空白餐巾纸这类没字的
// 矩形靠它）。边框只是二维的；真实长宽靠激光雷达：在框内取一网格
// 深度点拟合出纸面平面，再把四个角的视线投到这个平面上量边长。
// 没激光雷达 / 深度拿不到时只出边框、不编尺寸。点快门把当前画面按
// 四角做透视校正，得到一张摆正的扫描图，可存相册 / 分享。

final class DocumentMeasureModel: ObservableObject {
    /// 显示用四角（屏幕坐标，顺序左上、右上、右下、左下，已平滑）。
    @Published var corners: [CGPoint] = []
    @Published var widthMeters: Float?
    @Published var heightMeters: Float?
    /// 尺寸波动 ≤1cm 持续几帧后变 true，边框由黄变绿。
    @Published var stable = false
    @Published var unit: ObjectUnit = .cm
    @Published var scannedImage: UIImage?
    @Published var showScan = false
    @Published var savedHint: String?

    private var lastSeenAt: TimeInterval = 0
    private var dimensionHistory: [(width: Float, height: Float)] = []
    var captureRequested = false

    func toggleUnit() { unit = unit.next() }

    func update(corners newCorners: [CGPoint], dimensions: (width: Float, height: Float)?, now: TimeInterval) {
        lastSeenAt = now
        if corners.count == 4 {
            let maxMove = zip(corners, newCorners).map { hypot($0.x - $1.x, $0.y - $1.y) }.max() ?? 0
            corners = maxMove < 100
                ? smoothDocumentCorners(previous: corners, new: newCorners, alpha: 0.45)
                : newCorners
        } else {
            corners = newCorners
        }
        if let dimensions {
            dimensionHistory.append(dimensions)
            if dimensionHistory.count > 5 { dimensionHistory.removeFirst() }
            let widths = dimensionHistory.map(\.width).sorted()
            let heights = dimensionHistory.map(\.height).sorted()
            widthMeters = widths[widths.count / 2]
            heightMeters = heights[heights.count / 2]
            stable = dimensionHistory.count >= 3
                && (widths.last! - widths.first!) <= 0.01
                && (heights.last! - heights.first!) <= 0.01
        }
    }

    /// 超过 0.6 秒没再认到边框就清掉，避免旧框挂在画面上骗人。
    func expire(now: TimeInterval) {
        guard !corners.isEmpty, now - lastSeenAt > 0.6 else { return }
        corners = []
        widthMeters = nil
        heightMeters = nil
        stable = false
        dimensionHistory = []
    }

    func requestCapture() {
        guard corners.count == 4 else { return }
        savedHint = nil
        captureRequested = true
    }

    func deliverScan(_ image: UIImage?) {
        guard let image else { return }
        scannedImage = image
        showScan = true
    }
}

struct DocumentMeasureView: View {
    @StateObject private var model = DocumentMeasureModel()

    var body: some View {
        ZStack {
            DocumentARViewContainer(model: model)

            if model.corners.count == 4 {
                Path { path in
                    path.move(to: model.corners[0])
                    for p in model.corners.dropFirst() { path.addLine(to: p) }
                    path.closeSubpath()
                }
                .fill((model.stable ? Color.green : Color.yellow).opacity(0.08))
                .allowsHitTesting(false)
                Path { path in
                    path.move(to: model.corners[0])
                    for p in model.corners.dropFirst() { path.addLine(to: p) }
                    path.closeSubpath()
                }
                .stroke(model.stable ? Color.green : Color.yellow, lineWidth: 3)
                .allowsHitTesting(false)
                ForEach(Array(model.corners.enumerated()), id: \.offset) { _, p in
                    Circle()
                        .fill(model.stable ? Color.green : Color.yellow)
                        .frame(width: 12, height: 12)
                        .position(p)
                        .allowsHitTesting(false)
                }
                if let w = model.widthMeters {
                    edgeLabel(model.unit.format(meters: w),
                              at: midpoint(model.corners[0], model.corners[1]))
                }
                if let h = model.heightMeters {
                    edgeLabel(model.unit.format(meters: h),
                              at: midpoint(model.corners[1], model.corners[2]))
                }
            }

            VStack {
                HStack {
                    Text("文档识别")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12)
                        .frame(height: 36)
                        .background(Color.black.opacity(0.55))
                        .clipShape(Capsule())
                    Spacer()
                    Button(model.unit.label) { model.toggleUnit() }
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12)
                        .frame(height: 36)
                        .background(Color.black.opacity(0.55))
                        .clipShape(Capsule())
                }
                .padding(.horizontal, 16)
                .padding(.top, 12)

                Spacer()

                if let savedHint = model.savedHint {
                    Text(savedHint)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(Color.black.opacity(0.65))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                        .padding(.bottom, 8)
                }

                Button {
                    model.requestCapture()
                } label: {
                    ZStack {
                        Circle().stroke(Color.white, lineWidth: 4).frame(width: 68, height: 68)
                        Circle().fill(model.corners.count == 4 ? Color.white : Color.white.opacity(0.35))
                            .frame(width: 56, height: 56)
                    }
                }
                .disabled(model.corners.count != 4)
                .padding(.bottom, 12)

                VStack(spacing: 6) {
                    HStack(spacing: 6) {
                        if model.corners.count == 4 {
                            Circle()
                                .fill(model.stable ? Color.green : Color.yellow)
                                .frame(width: 10, height: 10)
                        }
                        Text(bottomTitle)
                            .font(.system(size: 16, weight: .semibold))
                            .foregroundStyle(.white)
                    }
                    Text(bottomSubtitle)
                        .font(.system(size: 13))
                        .foregroundStyle(Color.white.opacity(0.85))
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
                .padding(.horizontal, 16)
                .background(Color.black.opacity(0.55))
            }
        }
        .background(Color.black)
        .sheet(isPresented: $model.showScan) {
            scanSheet
        }
    }

    private func midpoint(_ a: CGPoint, _ b: CGPoint) -> CGPoint {
        CGPoint(x: (a.x + b.x) / 2, y: (a.y + b.y) / 2)
    }

    private func edgeLabel(_ text: String, at point: CGPoint) -> some View {
        Text(text)
            .font(.system(size: 13, weight: .semibold))
            .foregroundStyle(.black)
            .padding(.horizontal, 6)
            .padding(.vertical, 3)
            .background(model.stable ? Color.green : Color.yellow)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .position(point)
            .allowsHitTesting(false)
    }

    private var bottomTitle: String {
        guard model.corners.count == 4 else { return "对准纸张或证件" }
        guard let w = model.widthMeters, let h = model.heightMeters else {
            return "已认到边框"
        }
        return "\(model.unit.format(meters: w)) × \(model.unit.format(meters: h))"
    }

    private var bottomSubtitle: String {
        guard model.corners.count == 4 else {
            return "把整张纸放进画面，边框会自动贴住四边"
        }
        guard let w = model.widthMeters, let h = model.heightMeters else {
            return "边框已锁定；激光没测到纸面，尺寸先不出，靠近一点或换个角度"
        }
        let short = min(w, h) * 100, long = max(w, h) * 100
        if abs(short - 21.0) <= 1.5, abs(long - 29.7) <= 1.5 {
            return "接近 A4（21.0 × 29.7 厘米）· 点快门拍扫描图"
        }
        if abs(short - 5.4) <= 0.8, abs(long - 8.56) <= 0.8 {
            return "接近身份证大小（8.56 × 5.4 厘米）· 点快门拍扫描图"
        }
        return model.stable ? "尺寸已稳定 · 点快门拍扫描图" : "保持不动，尺寸稳定后边框变绿"
    }

    @ViewBuilder
    private var scanSheet: some View {
        VStack(spacing: 16) {
            Text("扫描图")
                .font(.system(size: 17, weight: .semibold))
                .padding(.top, 20)
            if let image = model.scannedImage {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFit()
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    .padding(.horizontal, 16)
                HStack(spacing: 24) {
                    Button("存到相册") {
                        UIImageWriteToSavedPhotosAlbum(image, nil, nil, nil)
                        model.savedHint = "已存到相册"
                        model.showScan = false
                    }
                    .font(.system(size: 16, weight: .semibold))
                    ShareLink(
                        item: Image(uiImage: image),
                        preview: SharePreview("文档扫描", image: Image(uiImage: image))
                    ) {
                        Text("分享")
                            .font(.system(size: 16, weight: .semibold))
                    }
                }
                .padding(.bottom, 24)
            }
        }
        .presentationDetents([.large])
    }
}

// MARK: - AR 容器与协调器

private struct DocumentARViewContainer: UIViewRepresentable {
    let model: DocumentMeasureModel

    func makeCoordinator() -> DocumentCoordinator {
        DocumentCoordinator(model: model)
    }

    func makeUIView(context: Context) -> ARView {
        let arView = ARView(frame: .zero)
        arView.automaticallyConfigureSession = false
        let configuration = ARWorldTrackingConfiguration()
        configuration.planeDetection = [.horizontal, .vertical]
        configuration.worldAlignment = .gravity
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics.insert(.sceneDepth)
        }
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) {
            configuration.frameSemantics.insert(.smoothedSceneDepth)
        }
        context.coordinator.arView = arView
        arView.session.delegateQueue = .main
        arView.session.delegate = context.coordinator
        arView.session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
        return arView
    }

    func updateUIView(_ uiView: ARView, context: Context) {}

    static func dismantleUIView(_ uiView: ARView, coordinator: DocumentCoordinator) {
        uiView.session.delegate = nil
        uiView.session.pause()
    }
}

private final class DocumentCoordinator: NSObject, ARSessionDelegate {
    weak var arView: ARView?
    let model: DocumentMeasureModel

    private let detectQueue = DispatchQueue(label: "ObjectMeasure.documentDetect", qos: .userInitiated)
    private var detectionInFlight = false
    private var nextDetectionTime: TimeInterval = 0

    init(model: DocumentMeasureModel) {
        self.model = model
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard let arView else { return }
        let viewSize = arView.bounds.size
        guard viewSize != .zero else { return }
        model.expire(now: frame.timestamp)

        if model.captureRequested {
            model.captureRequested = false
            let corners = model.corners
            arView.snapshot(saveToHDR: false) { [weak self] image in
                guard let self, let image else { return }
                self.model.deliverScan(Self.perspectiveCorrected(image: image, corners: corners, viewSize: viewSize))
            }
        }

        guard case .normal = frame.camera.trackingState else { return }
        guard !detectionInFlight, frame.timestamp >= nextDetectionTime else { return }
        detectionInFlight = true
        nextDetectionTime = frame.timestamp + 0.12

        let pixels = frame.capturedImage
        let camera = frame.camera
        let timestamp = frame.timestamp
        let orientation = arView.window?.windowScene?.interfaceOrientation ?? .portrait
        let displayTransform = frame.displayTransform(for: orientation, viewportSize: viewSize)
        let depthData = frame.smoothedSceneDepth ?? frame.sceneDepth

        detectQueue.async { [weak self] in
            guard let self else { return }
            let corners = Self.detectDocumentCorners(
                pixels: pixels, displayTransform: displayTransform, viewSize: viewSize)
            var dimensions: (width: Float, height: Float)?
            if let corners {
                dimensions = Self.measureDimensions(
                    corners: corners, viewSize: viewSize, displayTransform: displayTransform,
                    depthData: depthData, camera: camera, orientation: orientation)
            }
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.detectionInFlight = false
                if let corners {
                    self.model.update(corners: corners, dimensions: dimensions, now: timestamp)
                }
            }
        }
    }

    /// 先用系统文档分割找四角；认不到再退矩形检测，挑面积最大且
    /// 形状合理的那个。返回屏幕坐标四角（左上、右上、右下、左下）。
    private static func detectDocumentCorners(
        pixels: CVPixelBuffer, displayTransform: CGAffineTransform, viewSize: CGSize
    ) -> [CGPoint]? {
        func toScreen(_ observation: VNRectangleObservation) -> [CGPoint] {
            [observation.topLeft, observation.topRight, observation.bottomRight, observation.bottomLeft]
                .map { p in
                    let view = CGPoint(x: p.x, y: 1 - p.y).applying(displayTransform)
                    return CGPoint(x: view.x * viewSize.width, y: view.y * viewSize.height)
                }
        }

        let documentRequest = VNDetectDocumentSegmentationRequest()
        try? VNImageRequestHandler(cvPixelBuffer: pixels, orientation: .up).perform([documentRequest])
        if let observation = documentRequest.results?.first {
            let corners = toScreen(observation)
            if isValidDocumentQuad(corners: corners, viewSize: viewSize) {
                return normalizeDocumentCorners(corners)
            }
        }

        let rectangleRequest = VNDetectRectanglesRequest()
        rectangleRequest.minimumAspectRatio = 0.2
        rectangleRequest.maximumAspectRatio = 1.0
        rectangleRequest.minimumSize = 0.08
        rectangleRequest.minimumConfidence = 0.6
        rectangleRequest.maximumObservations = 8
        try? VNImageRequestHandler(cvPixelBuffer: pixels, orientation: .up).perform([rectangleRequest])
        let candidates = (rectangleRequest.results ?? [])
            .map { toScreen($0) }
            .filter { isValidDocumentQuad(corners: $0, viewSize: viewSize) }
        return candidates.max { documentQuadArea($0) < documentQuadArea($1) }.map(normalizeDocumentCorners)
    }

    /// 框内网格深度点拟合纸面平面，四角视线投到平面上量长宽。
    /// 深度点不够、纸面太弯（残差大）或太侧（视线近平行纸面）时
    /// 返回 nil——只出边框，不编尺寸。
    private static func measureDimensions(
        corners: [CGPoint], viewSize: CGSize, displayTransform: CGAffineTransform,
        depthData: ARDepthData?, camera: ARCamera, orientation: UIInterfaceOrientation
    ) -> (width: Float, height: Float)? {
        guard let depthData else { return nil }
        var samples: [(u: CGFloat, v: CGFloat, point: ArPoint)] = []
        for v in [0.18, 0.34, 0.5, 0.66, 0.82] as [CGFloat] {
            for u in [0.18, 0.34, 0.5, 0.66, 0.82] as [CGFloat] {
                let screen = bilinearQuadPoint(corners: corners, u: u, v: v)
                if let resolved = resolveSurfacePoint(
                    screenPoint: screen, viewSize: viewSize, displayTransform: displayTransform,
                    depthData: depthData, camera: camera, plane: nil, orientation: orientation
                ) {
                    samples.append((u, v, resolved.point))
                }
            }
        }
        guard samples.count >= 10 else { return nil }

        func average(_ points: [ArPoint]) -> ArPoint? {
            guard points.count >= 3 else { return nil }
            return points.reduce(ArPoint.zero, +) / Float(points.count)
        }
        guard let left = average(samples.filter { $0.u < 0.5 }.map(\.point)),
              let right = average(samples.filter { $0.u > 0.5 }.map(\.point)),
              let top = average(samples.filter { $0.v < 0.5 }.map(\.point)),
              let bottom = average(samples.filter { $0.v > 0.5 }.map(\.point)),
              let centroid = average(samples.map(\.point))
        else { return nil }

        let uAxis = right - left
        let vAxis = bottom - top
        guard simd_length(uAxis) > 0.02, simd_length(vAxis) > 0.02 else { return nil }
        var normal = simd_cross(uAxis, vAxis).normalized
        let cameraPosition = SIMD3<Float>(
            camera.transform.columns.3.x, camera.transform.columns.3.y, camera.transform.columns.3.z)
        if simd_dot(normal, cameraPosition - centroid) < 0 { normal = -normal }

        // 纸面弯曲 / 深度噪声：点到拟合平面的距离中位超过 3cm 就不量。
        let residuals = samples.map { abs(simd_dot($0.point - centroid, normal)) }.sorted()
        guard residuals[residuals.count / 2] <= 0.03 else { return nil }
        // 太侧：视线几乎平行纸面，角点投影会飘。
        let forward = SIMD3<Float>(
            -camera.transform.columns.2.x, -camera.transform.columns.2.y, -camera.transform.columns.2.z)
        guard abs(simd_dot(normal, forward)) > 0.35 else { return nil }

        let plane = documentPlaneTransform(position: centroid, normal: normal)
        var worldCorners: [ArPoint] = []
        for corner in corners {
            guard let world = camera.unprojectPoint(
                corner, ontoPlane: plane, orientation: orientation, viewportSize: viewSize),
                forwardDepth(world, cameraTransform: camera.transform) > 0
            else { return nil }
            worldCorners.append(world)
        }
        return documentDimensions(worldCorners: worldCorners)
    }

    /// 把屏幕截图按四角做透视校正，得到摆正的扫描图。
    private static func perspectiveCorrected(image: UIImage, corners: [CGPoint], viewSize: CGSize) -> UIImage? {
        guard corners.count == 4, let cgImage = image.cgImage else { return nil }
        let scaleX = CGFloat(cgImage.width) / viewSize.width
        let scaleY = CGFloat(cgImage.height) / viewSize.height
        func ciPoint(_ p: CGPoint) -> CIVector {
            // CI 坐标原点在左下，屏幕坐标原点在左上。
            CIVector(x: p.x * scaleX, y: CGFloat(cgImage.height) - p.y * scaleY)
        }
        let filter = CIFilter(name: "CIPerspectiveCorrection")
        filter?.setValue(CIImage(cgImage: cgImage), forKey: kCIInputImageKey)
        filter?.setValue(ciPoint(corners[0]), forKey: "inputTopLeft")
        filter?.setValue(ciPoint(corners[1]), forKey: "inputTopRight")
        filter?.setValue(ciPoint(corners[2]), forKey: "inputBottomRight")
        filter?.setValue(ciPoint(corners[3]), forKey: "inputBottomLeft")
        guard let output = filter?.outputImage,
              let rendered = CIContext().createCGImage(output, from: output.extent)
        else { return nil }
        return UIImage(cgImage: rendered)
    }
}
