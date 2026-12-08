import ARKit
import RealityKit
import SwiftUI
import Vision
import simd

// MARK: - 物体识别（独立 App）
//
// 手机对着一个物体（椅子、沙发、电视、杯子），自动认成一个长方体
// （包围盒），标出长、宽、高，线框画在物体上。单视角起步、绕着扫
// 补全：前景分割 + 点云融合 + 重力约束 OBB 是主路，轮廓线拼长方体
// 是备用路（掩码/点云不足时）。
// 主路：VNGenerateForegroundInstanceMaskRequest 前景实例分割 → 掩码
// 像素经激光雷达深度反投影成点云（0.3–3m、置信度 ≥ medium）→ 体素
// 降采样累积（跨帧融合）→ 凸包 + 旋转卡尺最小矩形 → 顶底延伸成盒。
// 六个面各自算置信度，没扫到的面画虚线估算边、标“估算”，绝不写成
// 已确认的精确数；尺寸波动 ≤1cm 持续 1.5 秒才变绿，否则黄；目标
// 丢失保留 2 秒。点一下可指定目标（深度区域生长），底部可手动调
// 长/宽/高（步进 1cm），体积跟着重算。构建 22：拖动可画框选物体，
// 框只管认目标（框内实例优先），锁定后量用该实例的完整点云；
// 锁定后三维中心跟踪、不回落中央，变绿后冻住盒子；锁定后把锁定
// 实例的掩码边界轮廓（绿线）画出来作锁定证明，跟着物体走。
// 构建 23 硬规矩：黄盒投影不许出绿框（锁定时的框与锁定轮廓外接框
// 取更紧的那个）；超了就丢极端点重算，重算还超就不出盒子。锁定那
// 一刻清旧点云、跳变帧不进累积器、离群截尾，门控不再从当前盒子算。
// 老实处理看不见的那面：正对着拍只能量到两个数，就只显示两个数，
// 第三个数写“斜一点拍才能量”，绝不凭空编数。电视这种薄板：正面量
// 高宽，厚度从侧面边缘量，侧面看不到就写“厚度量不到”。
// 杯子按圆柱包围盒算：杯口顶面是椭圆、侧面看得见，深度用杯口直径
// （界面上写明这个假设）；玻璃杯、亮面杯激光雷达测不准时不硬出数。

struct ObjectMeasureView: View {
    @StateObject private var model = ObjectMeasureModel()

    var body: some View {
        ZStack {
            ObjectARViewContainer(model: model)
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            // 拖动 ≥8pt 画框；小幅移动不画框，松手时当点按。
                            let start = value.startLocation
                            let current = value.location
                            let rect = CGRect(
                                x: min(start.x, current.x), y: min(start.y, current.y),
                                width: abs(current.x - start.x), height: abs(current.y - start.y))
                            model.updateDragRect(max(rect.width, rect.height) >= 8 ? rect : nil)
                        }
                        .onEnded { value in
                            let start = value.startLocation
                            let current = value.location
                            let moved = hypot(current.x - start.x, current.y - start.y)
                            model.updateDragRect(nil)
                            if moved < 12 {
                                // 点一下指定目标（老行为，点空白处不造物体）。
                                model.setTapSeed(start)
                                return
                            }
                            let rect = CGRect(
                                x: min(start.x, current.x), y: min(start.y, current.y),
                                width: abs(current.x - start.x), height: abs(current.y - start.y))
                            if rect.width >= 24, rect.height >= 24 {
                                model.confirmSelection(rect)
                            }
                        }
                )

            // 画框中的框 / 已确认的框（锁定后淡出，只作已锁定提示）。
            // allowsHitTesting(false)：框本身不挡手势和按钮。
            if let rect = model.dragRect ?? model.selectionRect {
                Rectangle()
                    .stroke(Color.green, lineWidth: 2)
                    .frame(width: rect.width, height: rect.height)
                    .position(x: rect.midX, y: rect.midY)
                    .opacity(model.dragRect != nil ? 1 : (model.selectionLocked ? 0.35 : 0.8))
                    .allowsHitTesting(false)
            }

            // 锁定证明：锁定实例的掩码边界轮廓（绿线，跟着物体走），
            // 与测量盒子（黄/绿/红三维线框）区分开；只在锁定后显示。
            if model.lockedOutline.count >= 3 {
                Path { path in
                    path.move(to: model.lockedOutline[0])
                    for p in model.lockedOutline.dropFirst() {
                        path.addLine(to: p)
                    }
                    path.closeSubpath()
                }
                .stroke(Color.green, lineWidth: 2.5)
                .allowsHitTesting(false)
            }

            ForEach(model.labelOverlays) { overlay in
                Text(overlay.text)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(labelColor(for: overlay.tint))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 3)
                    .background(Color.black.opacity(0.55))
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                    .position(overlay.point)
            }

            VStack {
                HStack {
                    Spacer()
                    Button(model.unit.label) {
                        model.toggleUnit()
                    }
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 12)
                    .frame(height: 36)
                    .background(Color.black.opacity(0.55))
                    .clipShape(Capsule())
                    Button("重测") {
                        model.resetScan()
                    }
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 12)
                    .frame(height: 36)
                    .background(Color.black.opacity(0.55))
                    .clipShape(Capsule())
                    if model.selectionRect != nil {
                        Button("重新框选") {
                            model.clearSelection()
                        }
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12)
                        .frame(height: 36)
                        .background(Color.black.opacity(0.55))
                        .clipShape(Capsule())
                    }
                }
                .padding(.horizontal, 16)
                .padding(.top, 12)

                if model.selectionRect != nil {
                    Text(model.selectionLocked ? "已锁定框内物体，量的是它的完整尺寸" : "正在框内找物体…")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Color.black.opacity(0.55))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                        .padding(.top, 8)
                }

                Spacer()

                if let hint = model.hint {
                    Text(hint)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(Color.black.opacity(0.65))
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                        .padding(.bottom, 8)
                }

                // 手动修正：长/宽/高各 ±1cm（不要复杂的三维拖拽面）。
                if model.cuboid != nil {
                    HStack(spacing: 18) {
                        dimStepper(label: "高", dimension: .height)
                        dimStepper(label: "宽", dimension: .width)
                        dimStepper(label: "深", dimension: .depth)
                    }
                    .padding(.vertical, 8)
                    .padding(.horizontal, 14)
                    .background(Color.black.opacity(0.55))
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                    .padding(.bottom, 8)
                }

                VStack(spacing: 6) {
                    HStack(spacing: 6) {
                        if model.cuboid != nil || model.cylinder != nil {
                            Circle()
                                .fill(stateColor)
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
        .navigationBarHidden(true)
        .background(Color.black)
    }

    private var stateColor: Color {
        switch model.state {
        case .stable: return .green
        case .insufficient, .searching: return .yellow
        case .unreliable: return .red
        }
    }

    private func dimStepper(label: String, dimension: CuboidDimension) -> some View {
        HStack(spacing: 8) {
            Text(label)
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(.white)
            Button("−") { model.adjust(dimension: dimension, delta: -0.01) }
                .font(.system(size: 16, weight: .bold))
                .foregroundStyle(.white)
                .frame(width: 30, height: 30)
                .background(Color.white.opacity(0.25))
                .clipShape(Circle())
            Button("+") { model.adjust(dimension: dimension, delta: 0.01) }
                .font(.system(size: 16, weight: .bold))
                .foregroundStyle(.white)
                .frame(width: 30, height: 30)
                .background(Color.white.opacity(0.25))
                .clipShape(Circle())
        }
    }

    private var bottomTitle: String {
        if let cylinder = model.cylinder {
            // 构建 24：估算圆柱的数字后面标“估算”，不要当实测数读。
            let suffix = cylinder.isEstimated ? "（估算）" : ""
            return "直径 \(model.unit.format(meters: cylinder.diameterMeters)) · 高 \(model.unit.format(meters: cylinder.heightMeters))\(suffix)"
        }
        if let cuboid = model.cuboid {
            var parts: [String] = []
            if let h = cuboid.heightMeters {
                parts.append("高 \(model.unit.format(meters: h))")
            }
            if let w = cuboid.widthMeters {
                parts.append("宽 \(model.unit.format(meters: w))")
            }
            if let d = cuboid.depthMeters {
                parts.append("深 \(model.unit.format(meters: d))")
            }
            if parts.isEmpty { return "对准物体，慢慢斜一点拍" }
            // 构建 24：轮廓兜底/截断的盒子是估算，标题上直接标出来。
            if cuboid.source == .outlineEstimate {
                parts.append("估算")
            }
            return parts.joined(separator: " · ")
        }
        return "对准物体，慢慢斜一点拍"
    }

    private var bottomSubtitle: String {
        if let cylinder = model.cylinder {
            var text = "圆柱包围盒：深按杯口直径算 · \(formatObjectVolume(cubicMeters: cylinder.volumeCubicMeters))"
            if cylinder.isEstimated {
                text += " · 尺寸为估算"
            }
            return text
        }
        if let cuboid = model.cuboid {
            var parts: [String] = []
            if let v = cuboid.volumeCubicMeters {
                parts.append(formatObjectVolume(cubicMeters: v))
            }
            switch model.state {
            case .stable: parts.append("已稳定")
            case .insufficient: parts.append("数据不足，移动手机补充扫描")
            case .unreliable: parts.append("无法可靠测量")
            case .searching: break
            }
            if cuboid.source == .outlineEstimate {
                parts.append("尺寸为估算")
            }
            if !cuboid.estimatedFaces.isEmpty {
                parts.append("虚线边是估算，不是实测")
            }
            if model.selectionLocked {
                parts.append("已框选锁定")
            }
            if let g = model.scanGuidance {
                parts.append(g)
            }
            if !parts.isEmpty {
                return parts.joined(separator: " · ")
            }
            if cuboid.isComplete { return "长方体包围盒" }
            var missing: [String] = []
            if cuboid.heightMeters == nil { missing.append("高") }
            if cuboid.widthMeters == nil { missing.append("宽") }
            if cuboid.depthMeters == nil { missing.append("深") }
            // 薄板（电视）：只差厚度时直说厚度量不到。
            if missing == ["深"], cuboid.heightMeters != nil, cuboid.widthMeters != nil {
                return "厚度量不到：斜一点拍，让侧面露出来"
            }
            return "只量到一部分：斜一点拍才能量\(missing.joined(separator: "、"))"
        }
        return "小于 5 厘米的物体不认；对准物体，慢慢移动手机扫正面、侧面、顶面"
    }

    /// 标签颜色：绿（长方体/圆柱线框的数字），与 AR 尺的白/琥珀/青/紫区分开。
    private func labelColor(for tint: LabelTint) -> Color {
        switch tint {
        case .white: return .white
        case .amber: return Color(red: 0.95, green: 0.65, blue: 0.1)
        case .cyan: return Color(red: 0.35, green: 0.85, blue: 1.0)
        case .purple: return Color(red: 0.8, green: 0.6, blue: 1.0)
        }
    }
}

// MARK: - AR 容器（独立会话，与 AR 尺互不干扰）

private struct ObjectARViewContainer: UIViewRepresentable {
    let model: ObjectMeasureModel

    func makeCoordinator() -> ObjectCoordinator {
        ObjectCoordinator(model: model)
    }

    func makeUIView(context: Context) -> ARView {
        let arView = ARView(frame: .zero)
        arView.automaticallyConfigureSession = false

        let configuration = ARWorldTrackingConfiguration()
        configuration.planeDetection = [.horizontal, .vertical]
        // 重力对齐：OBB 的竖直轴就是世界重力方向。
        configuration.worldAlignment = .gravity
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            configuration.sceneReconstruction = .mesh
        }
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics.insert(.sceneDepth)
        }
        // 平滑深度（支持的设备上）：点云抖动比原始深度小。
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

    static func dismantleUIView(_ uiView: ARView, coordinator: ObjectCoordinator) {
        uiView.session.delegate = nil
        uiView.session.pause()
    }
}

// MARK: - 协调器：每帧管线（前景分割 → 点云 → OBB；轮廓线拼作备用）

private final class ObjectCoordinator: NSObject, ARSessionDelegate {
    weak var arView: ARView?
    let model: ObjectMeasureModel

    private var rootAnchor: AnchorEntity?
    private var lastBuiltSignature = ""

    // 轮廓检测：每 0.10 秒扫一次（构建 18，目标 10Hz；in-flight
    // 标志防重叠，处理跟不上时自动降速），后台队列跑，结果带时间戳存下来。
    private let detectQueue = DispatchQueue(label: "ObjectMeasure.objectDetect", qos: .userInitiated)
    private var detectionInFlight = false
    private var nextDetectionTime: TimeInterval = 0
    private var darkOnLight = true
    private var segments3D: [ArSegment] = []
    private var segmentsAt: TimeInterval = 0
    private var circleCandidates: [AutoCircleCandidate] = []
    private var circlesAt: TimeInterval = 0
    private var screenCircleSeenAt: TimeInterval = 0
    private var lastGlassHintAt: TimeInterval = 0

    // 前景分割（主路）：每 0.25 秒扫一次（目标 3–5 次/秒），单独队列，
    // 不跟轮廓检测抢。掩码点进体素累积器，跨帧融合。
    private let segmentQueue = DispatchQueue(label: "ObjectMeasure.objectSegment", qos: .userInitiated)
    private var maskInFlight = false
    private var nextSegmentTime: TimeInterval = 0
    private var voxelAccumulator = VoxelAccumulator()
    private var lockedCentroid: SIMD2<Float>?
    private var lockedSize = 0
    private var maskPointsAt: TimeInterval = 0
    // OBB：每 0.15 秒从累积点云重算一次（目标 5–10 次/秒）。
    private var obbCandidate: DetectedCuboid?
    private var obbAt: TimeInterval = 0
    private var lastOBBTime: TimeInterval = 0
    private var regionGrowAt: TimeInterval = 0
    private var lastDistanceHintAt: TimeInterval = 0
    // 构建 22 框选：待选的框（用户刚画的、还没锁定实例）、已锁定的
    // 三维中心（世界坐标，跟踪用）、框选代次（发现框选变了就清旧数据）。
    private var pendingBox: CGRect?
    private var boxPendingSince: TimeInterval = 0
    private var lastBoxHintAt: TimeInterval = 0
    private var lockedCenter3D: ArPoint?
    private var selectionEpochSeen = 0
    // 构建 23：锁定那一刻的框（用户画的绿框，锁定后淡出但范围还在）；
    // 黄盒投影不许出这个框（与锁定轮廓外接框取更紧的那个，见
    // allowedSelectionRect）。黄盒超框 / 半透明穿透的提示各节流一次。
    private var lockedBox: CGRect?
    private var lastOutOfBoxHintAt: TimeInterval = 0
    private var lastTranslucentHintAt: TimeInterval = 0
    // 构建 24：二维杯口拟合（屏幕点，拟合在 runContourDetection 里做，
    // 三维圆拿不到时兜底用）；轮廓兜底尺寸的节流缓存（0.5 秒算一次，
    // 深度图全量拷贝每帧算太贵）；反光估算提示节流。
    // 构建 23 的 suppressUntil 已删：超框不再直接压住盒子 1 秒，改成
    // 截断显示（fitOrClip），压住是“没有尺寸”的直接原因。
    private var screenCircleFit: (center: CGPoint, radius: CGFloat, at: TimeInterval)?
    private var lastFallbackAt: TimeInterval = 0
    private var lastFallbackCuboid: DetectedCuboid?
    private var lastFallbackCylinder: DetectedCylinder?
    private var lastFallbackOutlineBox: CGRect?
    private var lastReflectiveEstimateHintAt: TimeInterval = 0

    init(model: ObjectMeasureModel) {
        self.model = model
    }

    // MARK: 每帧

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard let arView else { return }
        let viewSize = arView.bounds.size
        guard viewSize != .zero else { return }
        guard case .normal = frame.camera.trackingState else {
            model.updateCuboid(nil, now: frame.timestamp)
            model.updateCylinder(nil, now: frame.timestamp)
            return
        }

        let camera = frame.camera
        let cameraPosition = SIMD3<Float>(camera.transform.columns.3.x, camera.transform.columns.3.y, camera.transform.columns.3.z)
        let center = CGPoint(x: viewSize.width / 2, y: viewSize.height / 2)
        let orientation = arView.window?.windowScene?.interfaceOrientation ?? .portrait
        let displayTransform = frame.displayTransform(for: orientation, viewportSize: viewSize)
        // 深度优先用平滑深度（支持的设备上），否则原始深度。
        let depthData = frame.smoothedSceneDepth ?? frame.sceneDepth

        // 点一下指定目标：清空点云重锁（协调器这边清，模型那边清显示）。
        let seed = model.tapSeed
        if seed != nil {
            voxelAccumulator.clear()
            lockedCentroid = nil
            obbCandidate = nil
            model.clearTapSeed()
        }

        // 框选代次变了（确认新框 / 重新框选 / 重测）：清旧点云和旧锁定。
        if model.selectionEpoch != selectionEpochSeen {
            selectionEpochSeen = model.selectionEpoch
            voxelAccumulator.clear()
            lockedCentroid = nil
            lockedCenter3D = nil
            lockedBox = nil
            obbCandidate = nil
            pendingBox = model.selectionRect
            boxPendingSince = frame.timestamp
        }
        // 已锁定三维中心投影到屏幕（跟踪用，主线程算好传进去，
        // 分割在后台队列，不直接调 arView.project）。
        let lockedCenterScreen: CGPoint? = lockedCenter3D.flatMap { arView.project($0) }
        // 门控矩形：待选时就是用户画的框；锁定后是锁定目标的投影包围
        // （从当前盒子 8 个角点投影算，目标伸出原框也不裁；没盒子时
        // 以锁定中心为基准放 25% 屏）。轮廓线段和圆柱圆心都要过这道门。
        let gateRect = gateRectForFrame(arView: arView, lockedCenterScreen: lockedCenterScreen)
        // 框了 2 秒还没认到东西，提示一声（最多每 3 秒一次）。
        if pendingBox != nil, lockedCenter3D == nil, model.cuboid == nil,
           frame.timestamp - boxPendingSince > 2.0,
           frame.timestamp - lastBoxHintAt > 3.0 {
            lastBoxHintAt = frame.timestamp
            model.setHint("框里没认到物体，换个位置再框")
        }

        // 正面法线：画面中心像素的激光雷达深度梯度法线（拿不到就 nil，
        // 方向分组退到最长水平线段 / 相机朝向）。
        let frontNormal = frontNormalAtCenter(depthData: depthData, frame: frame, center: center, viewSize: viewSize, displayTransform: displayTransform, cameraPosition: cameraPosition)
        // 平面后备：只取已检测平面的实际几何。
        let geometryHits = arView.raycast(from: center, allowing: .existingPlaneGeometry, alignment: .any)
            .map(hitCandidate(type: .existingPlaneGeometry, cameraPosition: cameraPosition))
        let plane = selectPlaceableHit(geometryHits)

        runContourDetection(
            frame: frame, arView: arView,
            orientation: orientation, displayTransform: displayTransform, plane: plane,
            depthData: depthData, gateRect: gateRect
        )
        runForegroundSegmentation(
            frame: frame, arView: arView,
            orientation: orientation, displayTransform: displayTransform,
            depthData: depthData, seed: seed,
            selectionBox: pendingBox, lockedCenterScreen: lockedCenterScreen
        )
        evaluate(
            frame: frame, arView: arView, center: center,
            frontNormal: frontNormal, cameraPosition: cameraPosition,
            gateRect: gateRect
        )
        updateLabelOverlays(arView: arView)
        rebuildSceneIfNeeded(arView: arView)
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        model.setHint("AR 会话出错：\(error.localizedDescription)")
    }

    // MARK: 轮廓检测（Vision，备用路）

    /// 每 0.10 秒扫一次画面：VNDetectContoursRequest 找轮廓，深浅两种
    /// 极性轮流扫。轮廓点先折线简化成边缘线段，再用激光雷达深度
    /// 反投影成三维线段（深度优先，平面后备；都拿不到就丢掉）。
    /// 同一批轮廓里顺手拟圆（杯口）：拟合在屏幕点数里做。
    /// 构建 22：gateRect 非空时，圆心和线段中点落在门外的轮廓不要
    /// （待选时门就是用户画的框，锁定后门是锁定目标的投影包围）。
    private func runContourDetection(
        frame: ARFrame, arView: ARView,
        orientation: UIInterfaceOrientation, displayTransform: CGAffineTransform, plane: HitCandidate?,
        depthData: ARDepthData?, gateRect: CGRect?
    ) {
        guard !detectionInFlight, frame.timestamp >= nextDetectionTime else { return }
        detectionInFlight = true
        nextDetectionTime = frame.timestamp + 0.10
        let dark = darkOnLight
        darkOnLight.toggle()
        let pixels = frame.capturedImage
        let camera = frame.camera
        let timestamp = frame.timestamp
        let size = arView.bounds.size
        let cameraPosition = SIMD3<Float>(camera.transform.columns.3.x, camera.transform.columns.3.y, camera.transform.columns.3.z)
        detectQueue.async { [weak self] in
            guard let self else { return }
            let request = VNDetectContoursRequest()
            request.detectsDarkOnLight = dark
            try? VNImageRequestHandler(cvPixelBuffer: pixels, orientation: .up).perform([request])
            var segments: [ArSegment] = []
            var circles: [AutoCircleCandidate] = []
            var screenCircleSeen = false
            // 构建 24：二维杯口拟合也留一份（屏幕点 + 半径），三维圆拿不到
            // 时兜底用（反光杯口）：二维拟合在、三维圆不在，正是反光的特征。
            var screenFit: (center: CGPoint, radius: CGFloat)?
            if let observation = request.results?.first {
                for contour in observation.topLevelContours.prefix(8) {
                    let rawPoints = contour.normalizedPoints
                    guard rawPoints.count >= 16 else { continue }
                    let screenPoints = rawPoints.map { np -> CGPoint in
                        let view = CGPoint(x: CGFloat(np.x), y: 1 - CGFloat(np.y)).applying(displayTransform)
                        return CGPoint(x: view.x * size.width, y: view.y * size.height)
                    }
                    // 拟圆（杯口）：拟合在屏幕点数里做（保长宽比）。
                    // 门外（框外 / 锁定目标投影包围外）的圆不要。
                    if let fit = fitCircle2D(points: screenPoints),
                       isValidCircleFit(fit, points: screenPoints),
                       gateRect?.contains(fit.center) ?? true {
                        screenCircleSeen = true
                        screenFit = (center: fit.center, radius: fit.radius)
                        if let circle = self.circleCandidate(
                            fit: fit, viewSize: size, displayTransform: displayTransform,
                            depthData: depthData, camera: camera, plane: plane,
                            orientation: orientation, cameraPosition: cameraPosition
                        ) {
                            circles.append(circle)
                        }
                    }
                    // 边缘线：折线简化 + 三维化。门外的线段不要。
                    for (from2D, to2D) in contourSegments(screenPoints) {
                        if let gate = gateRect {
                            let mid = CGPoint(x: (from2D.x + to2D.x) / 2, y: (from2D.y + to2D.y) / 2)
                            guard gate.contains(mid) else { continue }
                        }
                        guard let from = resolveSurfacePoint(
                            screenPoint: from2D, viewSize: size, displayTransform: displayTransform,
                            depthData: depthData, camera: camera, plane: plane, orientation: orientation
                        ), let to = resolveSurfacePoint(
                            screenPoint: to2D, viewSize: size, displayTransform: displayTransform,
                            depthData: depthData, camera: camera, plane: plane, orientation: orientation
                        ), from.point.distance(to: to.point) >= 0.01 else { continue }
                        segments.append(ArSegment(id: 0, from: from.point, to: to.point))
                        if segments.count >= 200 { break }
                    }
                    if segments.count >= 200 { break }
                }
            }
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.detectionInFlight = false
                self.segments3D = segments
                self.segmentsAt = timestamp
                self.circleCandidates = circles
                self.circlesAt = timestamp
                // 这一轮没拟出圆就清掉旧的拟合（新鲜度由时间戳判断，
                // evaluate 里只认 0.5 秒内的拟合）。
                self.screenCircleFit = screenFit.map { (center: $0.center, radius: $0.radius, at: timestamp) }
                if screenCircleSeen {
                    self.screenCircleSeenAt = timestamp
                }
            }
        }
    }

    /// 圆候选（杯口）：圆心 + 4 个圆周点取三维点（深度优先，平面后备），
    /// 法线优先深度梯度法线，其次平面法线，再其次圆周点自拟。
    private func circleCandidate(
        fit: CircleFit, viewSize: CGSize, displayTransform: CGAffineTransform,
        depthData: ARDepthData?, camera: ARCamera, plane: HitCandidate?,
        orientation: UIInterfaceOrientation, cameraPosition: ArPoint
    ) -> AutoCircleCandidate? {
        let angles: [CGFloat] = [0, .pi / 2, .pi, 3 * .pi / 2]
        let screenSamples = [fit.center] + angles.map { angle in
            CGPoint(x: fit.center.x + fit.radius * cos(angle),
                    y: fit.center.y + fit.radius * sin(angle))
        }
        var worldPoints: [ArPoint] = []
        var allDepth = true
        for sample in screenSamples {
            guard let resolved = resolveSurfacePoint(
                screenPoint: sample, viewSize: viewSize, displayTransform: displayTransform,
                depthData: depthData, camera: camera, plane: plane, orientation: orientation
            ) else { return nil }
            if resolved.source != .depth { allDepth = false }
            worldPoints.append(resolved.point)
        }
        guard worldPoints.count == 5 else { return nil }
        let center = worldPoints[0]
        let rim = Array(worldPoints[1...])
        let normal: ArPoint?
        if let depthNormal = circleDepthNormal(
            centerScreenPoint: screenSamples[0], viewSize: viewSize,
            displayTransform: displayTransform, depthData: depthData, camera: camera,
            cameraPosition: cameraPosition
        ) {
            normal = depthNormal
        } else if let planeNormal = plane?.normal {
            normal = planeNormal
        } else {
            let u = rim[0] - center, v = rim[1] - center
            let n = simd_cross(u, v)
            normal = simd_length(n) > 1e-9 ? n.normalized : nil
        }
        guard let normal else { return nil }
        return AutoCircleCandidate(
            center: center, rimPoints: rim, normal: normal,
            source: allDepth ? .depth : .plane
        )
    }

    private func circleDepthNormal(
        centerScreenPoint: CGPoint, viewSize: CGSize,
        displayTransform: CGAffineTransform, depthData: ARDepthData?,
        camera: ARCamera, cameraPosition: ArPoint
    ) -> ArPoint? {
        guard let depthData else { return nil }
        let depthMap = depthData.depthMap
        let depthSize = CGSize(width: CVPixelBufferGetWidth(depthMap), height: CVPixelBufferGetHeight(depthMap))
        guard let pixel = reticleDepthPixel(screenPoint: centerScreenPoint, viewportSize: viewSize, displayTransform: displayTransform, depthSize: depthSize) else { return nil }
        let intrinsics = scaledDepthIntrinsics(cameraIntrinsics: camera.intrinsics, imageSize: camera.imageResolution, depthSize: depthSize)
        return depthSurfaceNormal(
            depthMap: depthMap, intrinsics: intrinsics,
            cameraTransform: camera.transform, cameraPosition: cameraPosition,
            sampleX: Int(pixel.x.rounded()), sampleY: Int(pixel.y.rounded())
        )
    }

    // MARK: 前景分割（主路）

    /// 每 0.25 秒扫一次（目标 3–5 次/秒）：VNGenerateForegroundInstanceMaskRequest
    /// 找前景实例（任意显著物体，不依赖类别）。选哪个实例：
    /// 框选待选 → 框内像素最多的实例（框外不参与；框里没有时从框中心
    /// 做深度区域生长）；已锁定 → 离锁定三维中心投影最近的实例；
    /// 点了屏幕 → 覆盖该点的实例；已锁定目标 → 质心最近的实例
    /// （Vision 每帧编号不保证一致，靠质心邻近匹配追踪，锁定后不因
    /// 手机移动自动切换）；都没选中 → 覆盖准星的实例，其次最大实例。
    /// 选中实例的掩码像素（步长 6 采样）经深度反投影成三维点，
    /// 深度 0.3–3m、置信度 ≥ medium 才要；再按与中位深度差 ≤0.5m
    /// 过滤掉掩码边缘漏进来的背景点，进体素累积器跨帧融合。
    /// 构建 22：选到实例后取它的完整掩码，不再按框裁点；锁定后
    /// 三维中心跟踪（投影 + EMA），不回落中央最大。
    /// 掩码拿不到实例、又点了屏幕或框了范围时，退到深度区域生长。
    private func runForegroundSegmentation(
        frame: ARFrame, arView: ARView,
        orientation: UIInterfaceOrientation, displayTransform: CGAffineTransform,
        depthData: ARDepthData?, seed: CGPoint?,
        selectionBox: CGRect?, lockedCenterScreen: CGPoint?
    ) {
        guard !maskInFlight, frame.timestamp >= nextSegmentTime else { return }
        maskInFlight = true
        nextSegmentTime = frame.timestamp + 0.25
        let pixels = frame.capturedImage
        let camera = frame.camera
        let timestamp = frame.timestamp
        let size = arView.bounds.size
        let cameraPosition = SIMD3<Float>(camera.transform.columns.3.x, camera.transform.columns.3.y, camera.transform.columns.3.z)
        segmentQueue.async { [weak self] in
            guard let self else { return }
            // 区域生长种子：框中心优先于点按点（框里没实例时从框中心长）。
            let growSeed = seed ?? selectionBox.map { CGPoint(x: $0.midX, y: $0.midY) }
            let fromBox = selectionBox != nil
            let request = VNGenerateForegroundInstanceMaskRequest()
            try? VNImageRequestHandler(cvPixelBuffer: pixels, orientation: .up).perform([request])
            guard let observation = request.results?.first as? VNInstanceMaskObservation,
                  let depthData,
                  let arrays = self.depthArrays(depthData) else {
                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    self.maskInFlight = false
                    if let growSeed {
                        self.runRegionGrow(seed: growSeed, frame: frame, arView: arView, orientation: orientation, displayTransform: displayTransform, fromBox: fromBox)
                    }
                }
                return
            }
            let (depths, confs, depthW, depthH) = arrays
            let depthSize = CGSize(width: depthW, height: depthH)
            let intrinsics = scaledDepthIntrinsics(cameraIntrinsics: camera.intrinsics, imageSize: camera.imageResolution, depthSize: depthSize)
            let mask = observation.instanceMask
            guard CVPixelBufferLockBaseAddress(mask, .readOnly) == kCVReturnSuccess,
                  let maskBase = CVPixelBufferGetBaseAddress(mask) else {
                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    self.maskInFlight = false
                    if let growSeed {
                        self.runRegionGrow(seed: growSeed, frame: frame, arView: arView, orientation: orientation, displayTransform: displayTransform, fromBox: fromBox)
                    }
                }
                return
            }
            defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
            let maskW = CVPixelBufferGetWidth(mask)
            let maskH = CVPixelBufferGetHeight(mask)
            let rowBytes = CVPixelBufferGetBytesPerRow(mask)

            // 3x3 中值深度（数组里读，不反复加锁）；置信度 < medium 的不要。
            func medianDepthAt(dx: Int, dy: Int) -> Float? {
                var values: [Float] = []
                values.reserveCapacity(9)
                for oy in -1...1 {
                    for ox in -1...1 {
                        let x = dx + ox, y = dy + oy
                        guard x >= 0, x < depthW, y >= 0, y < depthH else { continue }
                        guard confs[y * depthW + x] >= UInt8(ARConfidenceLevel.medium.rawValue) else { continue }
                        let v = depths[y * depthW + x]
                        guard v.isFinite, v > 0 else { continue }
                        values.append(v)
                    }
                }
                guard !values.isEmpty else { return nil }
                values.sort()
                return values[values.count / 2]
            }

            // 框在掩码像素里的范围（屏幕框 → 图像归一化 → 掩码像素，
            // 两角取 min/max，方向翻转也不怕）。
            var maskBox: (x0: Int, x1: Int, y0: Int, y1: Int)?
            if let box = selectionBox {
                let corners = [CGPoint(x: box.minX, y: box.minY), CGPoint(x: box.maxX, y: box.maxY)]
                    .map { CGPoint(x: $0.x / size.width, y: $0.y / size.height).applying(displayTransform.inverted()) }
                let xs = corners.map { Int($0.x * CGFloat(maskW)) }
                let ys = corners.map { Int((1 - $0.y) * CGFloat(maskH)) }
                maskBox = (min(xs[0], xs[1]), max(xs[0], xs[1]), min(ys[0], ys[1]), max(ys[0], ys[1]))
            }

            // 第一遍：每个实例的像素数、质心、中央区域像素数、框内像素数。
            var stats: [UInt8: (count: Int, sumX: Int, sumY: Int, centerCount: Int, insideBox: Int)] = [:]
            for my in stride(from: 0, to: maskH, by: 2) {
                for mx in stride(from: 0, to: maskW, by: 2) {
                    let id = maskBase.load(fromByteOffset: my * rowBytes + mx, as: UInt8.self)
                    guard id != 0 else { continue }
                    var s = stats[id] ?? (0, 0, 0, 0, 0)
                    s.count += 1
                    s.sumX += mx
                    s.sumY += my
                    let nx = Float(mx) / Float(maskW), ny = Float(my) / Float(maskH)
                    if nx > 1 / 3, nx < 2 / 3, ny > 1 / 3, ny < 2 / 3 {
                        s.centerCount += 1
                    }
                    if let b = maskBox, mx >= b.x0, mx <= b.x1, my >= b.y0, my <= b.y1 {
                        s.insideBox += 1
                    }
                    stats[id] = s
                }
            }
            // 种子点落在哪个实例上（屏幕点 → 图像归一化坐标 → 掩码像素）。
            var seedId: UInt8?
            if let seed {
                let norm = CGPoint(x: seed.x / size.width, y: seed.y / size.height)
                    .applying(displayTransform.inverted())
                let mx = Int(norm.x * CGFloat(maskW))
                let my = Int((1 - norm.y) * CGFloat(maskH))
                if mx >= 0, mx < maskW, my >= 0, my < maskH {
                    let id = maskBase.load(fromByteOffset: my * rowBytes + mx, as: UInt8.self)
                    if id != 0 { seedId = id }
                }
            }
            // 选实例（构建 22 顺序）：框选待选 → 框内像素最多的实例
            // （框外不参与；框里没有时 chosenId 保持 nil，走框中心区域生长）；
            // 已锁定 → 离锁定三维中心投影最近的实例；点了屏幕 → 覆盖
            // 该点的实例；已锁定按质心追踪；都没选中且无框无锁定 →
            // 覆盖准星的实例，其次最大。框选/锁定状态下绝不回落中央最大。
            var chosenId: UInt8?
            if selectionBox != nil {
                chosenId = chooseInstanceByBox(stats.map {
                    BoxInstanceStat(id: $0.key, insideBox: $0.value.insideBox, total: $0.value.count)
                })
            } else if let lockedScreen = lockedCenterScreen {
                let norm = CGPoint(x: lockedScreen.x / size.width, y: lockedScreen.y / size.height)
                    .applying(displayTransform.inverted())
                let lockedMask = SIMD2<Float>(
                    Float(norm.x * CGFloat(maskW)), Float((1 - norm.y) * CGFloat(maskH)))
                chosenId = chooseInstanceNearLockedCenter(
                    stats.map { (id: $0.key,
                                 centerX: Float($0.value.sumX) / Float(max($0.value.count, 1)),
                                 centerY: Float($0.value.sumY) / Float(max($0.value.count, 1))) },
                    locked: lockedMask, maxDistance: 60)
            } else if let seedId, stats[seedId] != nil {
                chosenId = seedId
            } else if let locked = self.lockedCentroid {
                var bestId: UInt8?
                var bestDist = Float(60)
                for (id, s) in stats {
                    let cx = Float(s.sumX) / Float(max(s.count, 1))
                    let cy = Float(s.sumY) / Float(max(s.count, 1))
                    let d = hypot(cx - locked.x, cy - locked.y)
                    if d < bestDist {
                        bestDist = d
                        bestId = id
                    }
                }
                chosenId = bestId
            }
            if chosenId == nil, selectionBox == nil, lockedCenterScreen == nil {
                let central = stats.filter { $0.value.centerCount > 0 }
                chosenId = (central.max(by: { $0.value.centerCount < $1.value.centerCount })
                    ?? stats.max(by: { $0.value.count < $1.value.count }))?.key
            }
            guard let chosenId, stats[chosenId] != nil else {
                DispatchQueue.main.async { [weak self] in
                    guard let self else { return }
                    self.maskInFlight = false
                    if let growSeed {
                        self.runRegionGrow(seed: growSeed, frame: frame, arView: arView, orientation: orientation, displayTransform: displayTransform, fromBox: fromBox)
                    }
                }
                return
            }
            // 第二遍：选中实例的完整掩码像素反投影成三维点（步长 6，
            // 最多 2000 点）。构建 22：取完整掩码，不按框裁点——量的是
            // 锁定实例的完整尺寸，哪怕它一部分伸出框外。
            var points: [ArPoint] = []
            var pointDepths: [Float] = []
            for my in stride(from: 0, to: maskH, by: 6) {
                for mx in stride(from: 0, to: maskW, by: 6) {
                    guard maskBase.load(fromByteOffset: my * rowBytes + mx, as: UInt8.self) == chosenId else { continue }
                    // 掩码像素（左上原点）→ Vision 归一化（左下原点）→ 屏幕点。
                    let nx = CGFloat(mx) / CGFloat(maskW), ny = 1 - CGFloat(my) / CGFloat(maskH)
                    let view = CGPoint(x: nx, y: ny).applying(displayTransform)
                    let screen = CGPoint(x: view.x * size.width, y: view.y * size.height)
                    guard let pixel = reticleDepthPixel(screenPoint: screen, viewportSize: size, displayTransform: displayTransform, depthSize: depthSize),
                          let d = medianDepthAt(dx: Int(pixel.x.rounded()), dy: Int(pixel.y.rounded())),
                          d >= 0.3, d <= 3.0 else { continue }
                    points.append(unprojectDepthPoint(pixelX: Float(pixel.x), pixelY: Float(pixel.y), depth: d, intrinsics: intrinsics, cameraTransform: camera.transform))
                    pointDepths.append(d)
                    if points.count >= 2000 { break }
                }
                if points.count >= 2000 { break }
            }
            // 深度连续区域提取：去掉与中位深度差 >0.5m 的点（掩码边缘
            // 漏进来的背景）。
            if !pointDepths.isEmpty {
                let sorted = pointDepths.sorted()
                let median = sorted[sorted.count / 2]
                points = zip(points, pointDepths).filter { abs($0.1 - median) <= 0.5 }.map { $0.0 }
            }
            let chosenStats = stats[chosenId]
            // 锁定证明：锁定实例的掩码真实边界（屏幕点，按邻接顺序）。
            // 只在框选/锁定模式下算；自动模式不画。
            // 构建 24：不再画凸包——凸包只连最外面的点、直线拉过去，
            // 会把把手内侧的凹处、杯底的角拉直桥接，绿线看起来不是杯子
            // 的真外形。改成 Moore-Neighbor 边界追踪：粗网格步长 6（与
            // 原来边界采样一致），先取最大连通域（孤立噪点不跟），再沿
            // 外边界走一圈，凹处也跟着走。凸包只留在需要算外包的地方
            // 用（OBB 的旋转卡尺），不再用来画线。
            var outlinePoints: [CGPoint] = []
            if selectionBox != nil || lockedCenterScreen != nil {
                let step = 6
                var insideCells: Set<SIMD2<Int>> = []
                for my in stride(from: 0, to: maskH, by: step) {
                    for mx in stride(from: 0, to: maskW, by: step) {
                        if maskBase.load(fromByteOffset: my * rowBytes + mx, as: UInt8.self) == chosenId {
                            insideCells.insert(SIMD2<Int>(mx / step, my / step))
                        }
                    }
                }
                var traced = traceBoundaryGrid(inside: insideCells)
                // 轮廓点太多时按顺序抽稀（不断线，只是点变疏），最多 400 点。
                if traced.count > 400 {
                    let k = (traced.count + 399) / 400
                    traced = stride(from: 0, to: traced.count, by: k).map { traced[$0] }
                }
                outlinePoints = traced.map { g in
                    let mx = CGFloat(g.x * step), my = CGFloat(g.y * step)
                    let nx = mx / CGFloat(maskW), ny = 1 - my / CGFloat(maskH)
                    let view = CGPoint(x: nx, y: ny).applying(displayTransform)
                    return CGPoint(x: view.x * size.width, y: view.y * size.height)
                }
            }
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.maskInFlight = false
                if !points.isEmpty {
                    let centroid = points.reduce(SIMD3<Float>(0, 0, 0), +) / Float(points.count)
                    // 构建 23：这帧的中心离锁定三维中心跳变 >0.3m，说明
                    // 认到的已不是锁定目标——整帧点不进累积器，也不更新
                    // maskPointsAt（连续 3 秒都这样，锁定按老规矩丢失，
                    // 用同一框重新选）。以前是先插点、只不更新 EMA，
                    // 跳变帧的背景点照样永久留在累积器里拉大 OBB。
                    guard frameCentroidAcceptable(frameCentroid: centroid, lockedCenter: self.lockedCenter3D) else {
                        return
                    }
                    let dist = cameraPosition.distance(to: centroid)
                    self.voxelAccumulator.voxelSize = VoxelAccumulator.voxelSize(forDistance: dist)
                    // 构建 23：锁定那一刻清掉旧累积点云——锁定前各帧
                    // （框刚画好、实例还没认稳时）插进来的桌面/旁边
                    // 物体的点全部作废，只用锁定后、锁定实例的点重建
                    // OBB；锁定的这帧点清完再插，不丢。
                    if self.pendingBox != nil {
                        self.voxelAccumulator.clear()
                        self.lockedBox = self.pendingBox
                    }
                    self.voxelAccumulator.insert(contentsOf: points)
                    self.voxelAccumulator.pruneIsolated()
                    self.maskPointsAt = timestamp
                    if let s = chosenStats {
                        self.lockedCentroid = SIMD2<Float>(
                            Float(s.sumX) / Float(max(s.count, 1)),
                            Float(s.sumY) / Float(max(s.count, 1)))
                        self.lockedSize = s.count
                    }
                    // 构建 22 锁定：框选到实例后记下它的三维中心，框即
                    // 完成使命（pendingBox 清掉，之后不再按框裁点）；
                    // 已锁定时三维中心 EMA 跟随（跳变 >0.3m 不跟，防串目标）。
                    if self.pendingBox != nil {
                        self.lockedCenter3D = centroid
                        self.pendingBox = nil
                        self.model.markSelectionLocked()
                    } else if let old = self.lockedCenter3D, centroid.distance(to: old) <= 0.3 {
                        self.lockedCenter3D = old * 0.8 + centroid * 0.2
                    }
                    // 锁定证明：轮廓每 0.25 秒跟着当前掩码重画，贴在
                    // 同一个物体上；跳到别的物体上就是没锁住。
                    if outlinePoints.count >= 3, self.lockedCenter3D != nil {
                        self.model.setLockedOutline(outlinePoints)
                    }
                } else if let growSeed {
                    self.runRegionGrow(seed: growSeed, frame: frame, arView: arView, orientation: orientation, displayTransform: displayTransform, fromBox: fromBox)
                }
            }
        }
    }

    /// 深度图 + 置信度图一次加锁读进数组（逐点反复加锁太慢）。
    /// 没置信度图时全当可靠（老设备兼容）。
    private func depthArrays(_ depthData: ARDepthData) -> (depths: [Float], confs: [UInt8], width: Int, height: Int)? {
        let depthMap = depthData.depthMap
        let width = CVPixelBufferGetWidth(depthMap), height = CVPixelBufferGetHeight(depthMap)
        guard CVPixelBufferLockBaseAddress(depthMap, .readOnly) == kCVReturnSuccess,
              let base = CVPixelBufferGetBaseAddress(depthMap) else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        let stride = CVPixelBufferGetBytesPerRow(depthMap)
        var depths = [Float](repeating: 0, count: width * height)
        for y in 0..<height {
            for x in 0..<width {
                depths[y * width + x] = base.load(fromByteOffset: y * stride + x * 4, as: Float.self)
            }
        }
        var confs = [UInt8](repeating: UInt8(ARConfidenceLevel.high.rawValue), count: width * height)
        if let confMap = depthData.confidenceMap,
           CVPixelBufferLockBaseAddress(confMap, .readOnly) == kCVReturnSuccess {
            defer { CVPixelBufferUnlockBaseAddress(confMap, .readOnly) }
            if let cBase = CVPixelBufferGetBaseAddress(confMap) {
                let cStride = CVPixelBufferGetBytesPerRow(confMap)
                let cW = CVPixelBufferGetWidth(confMap), cH = CVPixelBufferGetHeight(confMap)
                for y in 0..<min(height, cH) {
                    for x in 0..<min(width, cW) {
                        confs[y * width + x] = cBase.load(fromByteOffset: y * cStride + x, as: UInt8.self)
                    }
                }
            }
        }
        return (depths, confs, width, height)
    }

    // MARK: 深度区域生长（降级路：掩码失败 + 点了屏幕/框了范围时用）

    private func runRegionGrow(seed: CGPoint, frame: ARFrame, arView: ARView, orientation: UIInterfaceOrientation, displayTransform: CGAffineTransform, fromBox: Bool = false) {
        guard frame.timestamp - regionGrowAt > 0.5 else { return }
        regionGrowAt = frame.timestamp
        guard let depthData = frame.smoothedSceneDepth ?? frame.sceneDepth else { return }
        let camera = frame.camera
        let size = arView.bounds.size
        let timestamp = frame.timestamp
        segmentQueue.async { [weak self] in
            guard let self else { return }
            let points = self.regionGrowPoints(seedScreenPoint: seed, viewSize: size, displayTransform: displayTransform, depthData: depthData, camera: camera)
            guard !points.isEmpty else { return }
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                let centroid = points.reduce(SIMD3<Float>(0, 0, 0), +) / Float(points.count)
                // 构建 23：与掩码路同一条规矩——跳变帧不进累积器；
                // 框中心长出来的锁定帧先清旧点云再插。
                guard frameCentroidAcceptable(frameCentroid: centroid, lockedCenter: self.lockedCenter3D) else {
                    return
                }
                if fromBox, self.pendingBox != nil {
                    self.voxelAccumulator.clear()
                    self.lockedBox = self.pendingBox
                }
                self.voxelAccumulator.insert(contentsOf: points)
                self.voxelAccumulator.pruneIsolated()
                self.maskPointsAt = timestamp
                // 从框中心长出来的区域就是框选目标：同样锁定三维中心。
                if fromBox, self.pendingBox != nil {
                    self.lockedCenter3D = centroid
                    self.pendingBox = nil
                    self.model.markSelectionLocked()
                }
            }
        }
    }

    /// 从种子点出发 BFS：只收深度连续的点（与邻格深度差 ≤6cm、
    /// 与种子深度差 ≤0.5m）、置信度 ≥ medium、深度 0.3–3m，
    /// 步长 2 采样、最多 6000 格，反投影成三维点。
    private func regionGrowPoints(
        seedScreenPoint: CGPoint, viewSize: CGSize, displayTransform: CGAffineTransform,
        depthData: ARDepthData, camera: ARCamera
    ) -> [ArPoint] {
        guard let arrays = depthArrays(depthData) else { return [] }
        let (depths, confs, width, height) = arrays
        let depthSize = CGSize(width: width, height: height)
        guard let pixel = reticleDepthPixel(screenPoint: seedScreenPoint, viewportSize: viewSize, displayTransform: displayTransform, depthSize: depthSize) else { return [] }
        let step = 2
        let gridW = (width + step - 1) / step
        let gridH = (height + step - 1) / step
        func depthAtGrid(_ gx: Int, _ gy: Int) -> Float? {
            let x = gx * step, y = gy * step
            guard x < width, y < height else { return nil }
            guard confs[y * width + x] >= UInt8(ARConfidenceLevel.medium.rawValue) else { return nil }
            let v = depths[y * width + x]
            guard v.isFinite, v > 0 else { return nil }
            return v
        }
        let sx = Int(pixel.x) / step, sy = Int(pixel.y) / step
        guard sx >= 0, sx < gridW, sy >= 0, sy < gridH,
              let seedDepth = depthAtGrid(sx, sy), seedDepth >= 0.3, seedDepth <= 3.0 else { return [] }
        var seen = [Bool](repeating: false, count: gridW * gridH)
        var queue: [(Int, Int)] = [(sx, sy)]
        seen[sy * gridW + sx] = true
        var cells: [(Int, Int, Float)] = []
        var head = 0
        while head < queue.count, cells.count < 6000 {
            let (gx, gy) = queue[head]
            head += 1
            guard let d = depthAtGrid(gx, gy), abs(d - seedDepth) <= 0.5 else { continue }
            cells.append((gx, gy, d))
            for (nx, ny) in [(gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)] {
                guard nx >= 0, nx < gridW, ny >= 0, ny < gridH, !seen[ny * gridW + nx] else { continue }
                guard let nd = depthAtGrid(nx, ny), abs(nd - d) <= 0.06 else { continue }
                seen[ny * gridW + nx] = true
                queue.append((nx, ny))
            }
        }
        let intrinsics = scaledDepthIntrinsics(cameraIntrinsics: camera.intrinsics, imageSize: camera.imageResolution, depthSize: depthSize)
        return cells.map { (gx, gy, d) in
            unprojectDepthPoint(pixelX: Float(gx * step), pixelY: Float(gy * step), depth: d, intrinsics: intrinsics, cameraTransform: camera.transform)
        }
    }

    // MARK: 每帧评估

    /// OBB 主路（点云融合）→ 轮廓线拼备用路；圆柱（杯子）优先。
    /// 只用新鲜结果（0.5 秒内）。有效距离 0.3–3m，超出不硬出数。
    /// 目标丢了 3 秒以上，点云过期清掉（稳定器另有 2 秒保留）。
    /// 构建 22：gateRect 非空时，轮廓线段中点和圆心落在门外的不要
    /// （待选时门是用户框，锁定后门是锁定目标的投影包围）。
    private func evaluate(
        frame: ARFrame, arView: ARView, center: CGPoint,
        frontNormal: ArPoint?, cameraPosition: ArPoint,
        gateRect: CGRect?
    ) {
        let now = frame.timestamp
        let fresh = now - segmentsAt < kAutoDetectCandidateFreshSeconds
        var segments = fresh ? segments3D : []
        if let gate = gateRect {
            segments = segments.filter { seg in
                let mid = seg.from.midpoint(seg.to)
                guard let screen = arView.project(mid) else { return false }
                return gate.contains(screen)
            }
        }
        let forward = SIMD3<Float>(
            -frame.camera.transform.columns.2.x,
            -frame.camera.transform.columns.2.y,
            -frame.camera.transform.columns.2.z
        )
        let axes = computeObjectAxes(frontNormal: frontNormal, segments: segments, fallbackForward: forward)
        let groups = groupSegmentsByDirection(segments, axes: axes)

        if voxelAccumulator.count > 0 && now - maskPointsAt > 3.0 {
            voxelAccumulator.clear()
            obbCandidate = nil
            // 目标丢了 3 秒以上：锁定丢了，轮廓随锁定一起清掉；
            // 框本身留着，下一轮用同一框重新选目标。
            if lockedCenter3D != nil {
                lockedCenter3D = nil
                lockedCentroid = nil
                lockedBox = nil
                pendingBox = model.selectionRect
                boxPendingSince = now
                model.clearLockOnly()
            }
        }

        // 构建 23 硬约束：黄盒投影不许出绿框。绿框基准 = 锁定时的框
        // 与锁定轮廓外接框取更紧的那个（allowedSelectionRect）；没
        // 框选也没锁定时不约束，走老路。
        // 构建 24：超框改成截断显示，不再直接不出——先丢框外极端点重算，
        // 重算还超就把盒子等比缩小到框内、标“估算”；实在截不了（中心
        // 都在框外、或要缩到 5% 以下）才不出。构建 23 的“压住备用路 1 秒、
        // 清掉冻住的盒子”已删：那是反光黑杯子“没有尺寸”的直接原因——
        // 宁可不出也不出一错的，结果深度不可靠的目标直接零尺寸。
        let outlineBox = boundingRect(of: model.lockedOutline)
        let allowedBox = allowedSelectionRect(
            lockedBox: lockedBox ?? model.selectionRect, outlineBox: outlineBox)
        func boxFits(_ cuboid: DetectedCuboid) -> Bool {
            guard let allowedBox else { return true }
            let projected = cuboid.corners().compactMap { arView.project($0) }
            return projectedBoxFitsWithin(projected, allowed: allowedBox)
        }
        /// 过硬约束： fits 就原样；超了就等比截断到框内、标估算；
        /// 截不了返回 nil（并提示重新框选）。没框选时不约束，原样返回。
        func fitOrClip(_ cuboid: DetectedCuboid) -> DetectedCuboid? {
            guard let allowedBox else { return cuboid }
            let projected = cuboid.corners().compactMap { arView.project($0) }
            guard let rect = boundingRect(of: projected) else { return nil }
            if projectedBoxFitsWithin(projected, allowed: allowedBox) { return cuboid }
            guard let scale = clippedCuboidScale(projectedRect: rect, allowed: allowedBox) else {
                if now - lastOutOfBoxHintAt > 3.0 {
                    lastOutOfBoxHintAt = now
                    model.setHint("黄盒超出框选范围，重新框选或移动手机")
                }
                return nil
            }
            return clippedCuboid(cuboid, scale: scale)
        }
        // OBB 主路：每 0.15 秒从累积点云重算一次（目标 5–10 次/秒）。
        if now - lastOBBTime >= 0.15, voxelAccumulator.count >= 4 {
            lastOBBTime = now
            var pts = voxelAccumulator.points
            // 构建 23 离群截尾：以锁定三维中心为基准，删掉离中心过远
            // 的桌面/背景点（累积器只进不出、凸包极值定尺寸，旧账在
            // 这里结）。没锁定时不截，免得把自动认的大目标截小。
            let preTrimCount = pts.count
            if let locked = lockedCenter3D {
                pts = trimOutlierPoints(pts, center: locked)
                // 截掉四成以上：这实例的深度大概率不可靠（半透明盒体
                // 激光穿透到桌面之类），提示换角度；构建 24 不再只提示
                // 不给数，下面轮廓兜底会出估算尺寸。
                if preTrimCount >= 20, preTrimCount - pts.count > preTrimCount * 2 / 5,
                   now - lastTranslucentHintAt > 3.0 {
                    lastTranslucentHintAt = now
                    model.setHint("这个面可能半透明或反光，激光可能穿透，换个角度试试")
                }
            }
            let planes = supportPlanes(frame: frame, cloud: pts)
            if let wall = planes.wall {
                // 贴墙的点（离竖直检测平面 <1.5cm）是墙面，不是物体。
                pts = pts.filter { abs(simd_dot($0 - wall.0, wall.1)) > 0.015 }
            }
            var obb = assembleOBB(points: pts, supportBottomY: planes.bottomY)
            // 算出 OBB 先过硬约束——8 个角点投影的外接矩形超出绿框
            // 就丢弃导致超出的极端点重算（投影落在绿框外的点不要）；
            // 重算还超就截断显示（等比缩小到框内、标估算），不再直接
            // 把盒子清成空白。
            if let candidate = obb, allowedBox != nil, !boxFits(candidate) {
                let kept = pts.filter { p in
                    guard let screen = arView.project(p) else { return false }
                    return allowedBox!.insetBy(dx: -6, dy: -6).contains(screen)
                }
                if kept.count >= 4,
                   let repaired = assembleOBB(points: kept, supportBottomY: planes.bottomY),
                   boxFits(repaired) {
                    obb = repaired
                } else {
                    obb = fitOrClip(candidate)
                }
            }
            obbCandidate = obb
            obbAt = now
        }
        let obb: DetectedCuboid? = (now - obbAt < 0.5) ? obbCandidate : nil
        // 轮廓线拼备用路：OBB 没出来时才用；拼出来的盒子同样过硬约束
        // （超框就截断显示，截不了才不出），不再压住 1 秒。
        let lineCuboid: DetectedCuboid? = obb == nil
            ? assembleCuboid(vertical: groups.vertical, axisA: groups.axisA, axisB: groups.axisB, axes: axes)
                .flatMap { fitOrClip($0) }
            : nil
        var cuboid = obb ?? lineCuboid

        // 圆柱（杯子）：没门控时圆心在画面中央附近（1/4 屏内）才认，
        // 避免把背景里的圆当成杯子；有门控时圆心落在门里才认。
        var cylinder: DetectedCylinder?
        if now - circlesAt < kAutoDetectCandidateFreshSeconds {
            let limit = min(arView.bounds.width, arView.bounds.height) * 0.25
            for cand in circleCandidates {
                guard let centerScreen = arView.project(cand.center),
                      gateRect?.contains(centerScreen) ?? (hypot(centerScreen.x - center.x, centerScreen.y - center.y) <= limit),
                      let measured = measureCircle3D(center: cand.center, rimPoints: cand.rimPoints, normal: cand.normal) else { continue }
                let circle = DetectedCircle(center: cand.center, radius: measured.radius, normal: cand.normal, source: cand.source)
                if let c = measureCylinder(circle: circle, verticalSegments: groups.vertical, up: axes.up) {
                    cylinder = c
                    break
                }
            }
        }

        // 构建 24 轮廓兜底：锁定后绿轮廓已画出、但 OBB/圆柱都没出来时
        // （反光黑杯子：二维看到杯口圆、三维圆拿不到，深度不可靠），
        // 用轮廓外接框＋该处深度反推尺寸，标“估算”，不要零尺寸。
        // 只在锁定后用；没锁定时走老路（什么都不显示，等实测）。
        var usedEstimate = false
        if cylinder == nil, cuboid == nil, lockedCenter3D != nil,
           model.lockedOutline.count >= 3 {
            let fallback = outlineFallback(frame: frame, arView: arView, cameraPosition: cameraPosition)
            if let fallbackCylinder = fallback.cylinder {
                cylinder = fallbackCylinder
                usedEstimate = true
            } else if let fallbackCuboid = fallback.cuboid {
                cuboid = fallbackCuboid
                usedEstimate = true
            }
        }

        func inRange(_ point: ArPoint) -> Bool {
            let d = simd_length(point - cameraPosition)
            return d >= 0.3 && d <= 3.0
        }
        if let cylinder, inRange(cylinder.center) {
            model.updateCylinder(cylinder, now: now)
            model.clearCuboid()
        } else if let cuboid, inRange(cuboid.center) {
            model.updateCylinder(nil, now: now)
            model.updateCuboid(cuboid, now: now)
        } else {
            model.updateCylinder(nil, now: now)
            model.updateCuboid(nil, now: now)
            if (cylinder != nil || cuboid != nil), now - lastDistanceHintAt > 2.0 {
                lastDistanceHintAt = now
                model.setHint("离 0.3–3 米内再量")
            }
        }

        // 反光面出了估算尺寸：提示保留，但改口径——不是“测不准就不给数”，
        // 而是“尺寸为估算，换个角度会更准”。只在刚出估算、且确实有反光
        // 迹象时提示（二秒内看到过杯口圆、或三秒内截掉过四成以上的点）。
        if usedEstimate,
           (now - screenCircleSeenAt < 2.0 || now - lastTranslucentHintAt < 3.0),
           now - lastReflectiveEstimateHintAt > 3.0 {
            lastReflectiveEstimateHintAt = now
            model.setHint("这个面反光，尺寸为估算，换个角度会更准")
        }

        // 玻璃杯、亮面杯：屏幕上明明拟出了圆，但 1 秒了都没拿到三维圆，
        // 说明激光雷达测不准，提示一声（最多每 3 秒一次）。
        // 构建 24：只有连轮廓兜底都没出尺寸时才报这句；兜底出了估算
        // 尺寸时报上面那句，不重复报。
        if cylinder == nil, cuboid == nil,
           screenCircleSeenAt > 0, now - screenCircleSeenAt > 1.0,
           now - lastGlassHintAt > 3.0 {
            lastGlassHintAt = now
            model.setHint("这个面反光，激光测不准，换个角度试试")
        }
    }

    /// 屏幕点处的中位深度（米）：3x3 邻域内所有有限深度取中位，不卡置信度——
    /// 反光面上置信度 ≥ medium 的像素可能一个都没有，卡了就永远拿不到深度；
    /// 拿不到时返回 nil，调用方退到锁定三维中心的距离。只在轮廓兜底时调
    /// （0.5 秒节流），深度图全量拷贝每帧算太贵。
    private func depthAtScreenPoint(
        _ point: CGPoint, frame: ARFrame, viewSize: CGSize, displayTransform: CGAffineTransform
    ) -> Float? {
        guard let depthData = frame.smoothedSceneDepth ?? frame.sceneDepth,
              let arrays = depthArrays(depthData) else { return nil }
        let (depths, _, depthW, depthH) = arrays
        let depthSize = CGSize(width: depthW, height: depthH)
        guard let pixel = reticleDepthPixel(
            screenPoint: point, viewportSize: viewSize, displayTransform: displayTransform, depthSize: depthSize
        ) else { return nil }
        let cx = Int(pixel.x.rounded()), cy = Int(pixel.y.rounded())
        var values: [Float] = []
        for oy in -1...1 {
            for ox in -1...1 {
                let x = cx + ox, y = cy + oy
                guard x >= 0, x < depthW, y >= 0, y < depthH else { continue }
                let v = depths[y * depthW + x]
                guard v.isFinite, v > 0 else { continue }
                values.append(v)
            }
        }
        guard !values.isEmpty else { return nil }
        values.sort()
        return values[values.count / 2]
    }

    /// 轮廓兜底（构建 24）：锁定后绿轮廓已画出、但 OBB/圆柱都没出来时，
    /// 用轮廓外接框四个角在该处深度上反投影的世界点，沿正面横向和竖直
    /// 的跨度当宽和高（深记缺）；杯口二维拟合在时优先按圆柱兜底（直径
    /// 按拟合圆心与圆周点的三维距离估、高按轮廓竖向跨度估）。都标“估算”。
    /// 0.5 秒节流：轮廓没怎么动时复用上次的结果。
    private func outlineFallback(
        frame: ARFrame, arView: ARView, cameraPosition: ArPoint
    ) -> (cuboid: DetectedCuboid?, cylinder: DetectedCylinder?) {
        let now = frame.timestamp
        let outline = model.lockedOutline
        guard let lockedCenter = lockedCenter3D, outline.count >= 3,
              let outlineBox = boundingRect(of: outline) else { return (nil, nil) }
        // 节流：0.5 秒内、轮廓外接框没动过 4pt，复用上次的结果。
        if now - lastFallbackAt < 0.5, let cachedBox = lastFallbackOutlineBox,
           abs(cachedBox.origin.x - outlineBox.origin.x) <= 4,
           abs(cachedBox.origin.y - outlineBox.origin.y) <= 4,
           abs(cachedBox.width - outlineBox.width) <= 4,
           abs(cachedBox.height - outlineBox.height) <= 4 {
            return (lastFallbackCuboid, lastFallbackCylinder)
        }
        lastFallbackAt = now
        lastFallbackOutlineBox = outlineBox
        let viewSize = arView.bounds.size
        let orientation = arView.window?.windowScene?.interfaceOrientation ?? .portrait
        let displayTransform = frame.displayTransform(for: orientation, viewportSize: viewSize)
        // 深度：轮廓中心处的中位深度（不卡置信度）；拿不到退到锁定中心
        // 离相机的距离（锁定中心本身就是掩码点的质心深度，是实测值）。
        let centerScreen = CGPoint(x: outlineBox.midX, y: outlineBox.midY)
        let depth = depthAtScreenPoint(centerScreen, frame: frame, viewSize: viewSize, displayTransform: displayTransform)
            ?? simd_distance(cameraPosition, lockedCenter)
        guard depth >= 0.3, depth <= 3.0 else {
            lastFallbackCuboid = nil
            lastFallbackCylinder = nil
            return (nil, nil)
        }
        guard let depthData = frame.smoothedSceneDepth ?? frame.sceneDepth else {
            lastFallbackCuboid = nil
            lastFallbackCylinder = nil
            return (nil, nil)
        }
        let depthSize = CGSize(width: CVPixelBufferGetWidth(depthData.depthMap), height: CVPixelBufferGetHeight(depthData.depthMap))
        let intrinsics = scaledDepthIntrinsics(cameraIntrinsics: frame.camera.intrinsics, imageSize: frame.camera.imageResolution, depthSize: depthSize)
        // 轮廓外接框四个角在该处深度上反投影成世界点。
        let screenCorners = [
            CGPoint(x: outlineBox.minX, y: outlineBox.minY),
            CGPoint(x: outlineBox.maxX, y: outlineBox.minY),
            CGPoint(x: outlineBox.minX, y: outlineBox.maxY),
            CGPoint(x: outlineBox.maxX, y: outlineBox.maxY),
        ]
        var worldCorners: [ArPoint] = []
        for corner in screenCorners {
            guard let pixel = reticleDepthPixel(
                screenPoint: corner, viewportSize: viewSize, displayTransform: displayTransform, depthSize: depthSize
            ) else {
                lastFallbackCuboid = nil
                lastFallbackCylinder = nil
                return (nil, nil)
            }
            worldCorners.append(unprojectDepthPoint(
                pixelX: Float(pixel.x), pixelY: Float(pixel.y), depth: depth,
                intrinsics: intrinsics, cameraTransform: frame.camera.transform))
        }
        // 轴向：up 是世界竖直，axisA 是相机朝向的水平垂直方向（正面横向）。
        let forward = SIMD3<Float>(
            -frame.camera.transform.columns.2.x,
            -frame.camera.transform.columns.2.y,
            -frame.camera.transform.columns.2.z)
        let up = SIMD3<Float>(0, 1, 0)
        let hForward = SIMD3<Float>(forward.x, 0, forward.z)
        let axisA: ArPoint
        if simd_length(hForward) > 1e-6 {
            axisA = simd_cross(up, hForward).normalized
        } else {
            axisA = SIMD3<Float>(1, 0, 0)
        }
        let axisB = simd_cross(up, axisA).normalized
        // 圆柱兜底：二维杯口拟合在（0.5 秒内），直径按拟合圆心与圆周点
        // 的三维距离估、高按轮廓竖向跨度估。拟合圆是屏幕上的圆，圆周点
        // 取圆心正右方半径处（与圆心同深度反投影，距离就是半径）。
        var cylinder: DetectedCylinder?
        if let fit = screenCircleFit, now - fit.at < kAutoDetectCandidateFreshSeconds,
           let circleCenterPixel = reticleDepthPixel(
               screenPoint: fit.center, viewportSize: viewSize, displayTransform: displayTransform, depthSize: depthSize),
           let rimPixel = reticleDepthPixel(
               screenPoint: CGPoint(x: fit.center.x + fit.radius, y: fit.center.y),
               viewportSize: viewSize, displayTransform: displayTransform, depthSize: depthSize) {
            let circleCenter = unprojectDepthPoint(
                pixelX: Float(circleCenterPixel.x), pixelY: Float(circleCenterPixel.y), depth: depth,
                intrinsics: intrinsics, cameraTransform: frame.camera.transform)
            let rim = unprojectDepthPoint(
                pixelX: Float(rimPixel.x), pixelY: Float(rimPixel.y), depth: depth,
                intrinsics: intrinsics, cameraTransform: frame.camera.transform)
            if let diameter = estimatedCylinderDiameter(center: circleCenter, rim: rim) {
                let height = worldCorners.map { simd_dot($0 - lockedCenter, up) }
                if let lo = height.min(), let hi = height.max(), hi - lo >= 0.03 {
                    cylinder = DetectedCylinder(
                        center: circleCenter, radius: diameter / 2, heightMeters: hi - lo, up: up, isEstimated: true)
                }
            }
        }
        let cuboid = estimatedCuboidFromOutline(
            corners: worldCorners, center: lockedCenter, axisA: axisA, axisB: axisB)
        lastFallbackCuboid = cuboid
        lastFallbackCylinder = cylinder
        return (cuboid, cylinder)
    }

    /// 构建 23 门控矩形（屏幕点坐标）：待选时就是用户画的框（放 10%）；
    /// 锁定后以锁定时的框与锁定轮廓外接框取更紧的那个（allowedSelectionRect，
    /// 只放 8pt + 5% 容差）。构建 22 的做法是从当前盒子 8 个角点投影
    /// 算门，盒子一开始就大了门就一直大，轮廓/圆柱继续从大范围里
    // 进货，自证循环——构建 23 绝不从当前盒子算门，门只以框和轮廓
    // 为基准。没框选也没锁定时返回 nil（不门控，走老路）。
    private func gateRectForFrame(arView: ARView, lockedCenterScreen: CGPoint?) -> CGRect? {
        if lockedCenter3D == nil, let box = pendingBox {
            return box.insetBy(dx: -box.width * 0.1, dy: -box.height * 0.1)
        }
        guard lockedCenter3D != nil else { return nil }
        let size = arView.bounds.size
        let outlineBox = boundingRect(of: model.lockedOutline)
        if let allowed = allowedSelectionRect(
            lockedBox: lockedBox ?? model.selectionRect, outlineBox: outlineBox) {
            return allowed.insetBy(
                dx: -allowed.width * 0.05 - 8, dy: -allowed.height * 0.05 - 8)
        }
        guard let c = lockedCenterScreen else { return nil }
        let w = size.width * 0.25, h = size.height * 0.25
        return CGRect(x: c.x - w, y: c.y - h, width: w * 2, height: h * 2)
    }

    /// 支撑平面：点云下方 15cm 内、且不高于点云底面 5cm 的水平检测
    /// 平面，取最高的那个当底面（底面贴桌面/地面时用它推底高）。
    /// 墙面：点云里 >20% 的点离某竖直检测平面 <5cm 时，认它是墙。
    private func supportPlanes(frame: ARFrame, cloud: [ArPoint]) -> (bottomY: Float?, wall: (ArPoint, ArPoint)?) {
        guard !cloud.isEmpty else { return (nil, nil) }
        let minY = cloud.map(\.y).min() ?? 0
        var bottomY: Float?
        var wall: (ArPoint, ArPoint)?
        for anchor in frame.anchors.compactMap({ $0 as? ARPlaneAnchor }) {
            let t = anchor.transform
            let v = t * SIMD4<Float>(anchor.center.x, anchor.center.y, anchor.center.z, 1)
            let worldCenter = SIMD3<Float>(v.x, v.y, v.z)
            if anchor.alignment == .horizontal {
                let y = worldCenter.y
                if y <= minY + 0.05 && y >= minY - 0.15 {
                    bottomY = max(bottomY ?? -Float.greatestFiniteMagnitude, y)
                }
            } else if anchor.alignment == .vertical {
                let n4 = t * SIMD4<Float>(0, 1, 0, 0)
                let n = SIMD3<Float>(n4.x, n4.y, n4.z).normalized
                let near = cloud.filter { abs(simd_dot($0 - worldCenter, n)) < 0.05 }.count
                if near * 5 > cloud.count {
                    wall = (worldCenter, n)
                }
            }
        }
        return (bottomY, wall)
    }

    /// 画面中心像素的激光雷达深度梯度法线（±6px 对角线法）。
    private func frontNormalAtCenter(
        depthData: ARDepthData?, frame: ARFrame, center: CGPoint, viewSize: CGSize,
        displayTransform: CGAffineTransform, cameraPosition: ArPoint
    ) -> ArPoint? {
        guard let depthData else { return nil }
        let depthMap = depthData.depthMap
        let depthSize = CGSize(width: CVPixelBufferGetWidth(depthMap), height: CVPixelBufferGetHeight(depthMap))
        guard let pixel = reticleDepthPixel(screenPoint: center, viewportSize: viewSize, displayTransform: displayTransform, depthSize: depthSize) else { return nil }
        let intrinsics = scaledDepthIntrinsics(cameraIntrinsics: frame.camera.intrinsics, imageSize: frame.camera.imageResolution, depthSize: depthSize)
        return depthSurfaceNormal(
            depthMap: depthMap, intrinsics: intrinsics,
            cameraTransform: frame.camera.transform, cameraPosition: cameraPosition,
            sampleX: Int(pixel.x.rounded()), sampleY: Int(pixel.y.rounded())
        )
    }

    private func hitCandidate(type: HitType, cameraPosition: SIMD3<Float>) -> (ARRaycastResult) -> HitCandidate {
        { result in
            let transform = result.worldTransform
            let position = SIMD3<Float>(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)
            let normal = SIMD3<Float>(transform.columns.1.x, transform.columns.1.y, transform.columns.1.z).normalized
            let planeAnchor = result.anchor as? ARPlaneAnchor
            return HitCandidate(
                type: type,
                position: position,
                normal: normal,
                planeId: planeAnchor?.identifier,
                distance: simd_length(position - cameraPosition),
                planeCenter: planeAnchor.map { SIMD3<Float>($0.center.x, $0.center.y, $0.center.z) },
                planeExtent: planeAnchor.map { SIMD3<Float>($0.extent.x, $0.extent.y, $0.extent.z) },
                planeTransform: planeAnchor?.transform
            )
        }
    }

    // MARK: 标签投影

    private func projectIfVisible(arView: ARView, world: ArPoint) -> CGPoint? {
        guard let point = arView.project(world) else { return nil }
        let bounds = arView.bounds
        guard bounds.contains(point) else { return nil }
        return point
    }

    private func updateLabelOverlays(arView: ARView) {
        var overlays: [LabelOverlay] = []
        if let cuboid = model.cuboid {
            // 每条边的长度标在对应面的中心；估算盒子标“估算”。
            let estimateSuffix = cuboid.source == .outlineEstimate ? "（估算）" : ""
            if let h = cuboid.heightMeters, let w = cuboid.widthMeters,
               let point = projectIfVisible(arView: arView, world: cuboid.center + cuboid.up * (h / 2)) {
                overlays.append(LabelOverlay(
                    id: "cuboid-hw",
                    text: "高 \(model.unit.format(meters: h)) · 宽 \(model.unit.format(meters: w))\(estimateSuffix)",
                    point: point,
                    tint: .white
                ))
            }
            if let d = cuboid.depthMeters,
               let point = projectIfVisible(arView: arView, world: cuboid.center + cuboid.axisB * (d / 2)) {
                overlays.append(LabelOverlay(
                    id: "cuboid-d",
                    text: "深 \(model.unit.format(meters: d))\(estimateSuffix)",
                    point: point,
                    tint: .white
                ))
            }
        }
        if let cylinder = model.cylinder {
            if let point = projectIfVisible(arView: arView, world: cylinder.center) {
                overlays.append(LabelOverlay(
                    id: "cylinder-d",
                    text: "直径 \(model.unit.format(meters: cylinder.diameterMeters))\(cylinder.isEstimated ? "（估算）" : "")",
                    point: point,
                    tint: .white
                ))
            }
            let side = cylinder.center - cylinder.up * (cylinder.heightMeters / 2)
            if let point = projectIfVisible(arView: arView, world: side) {
                overlays.append(LabelOverlay(
                    id: "cylinder-h",
                    text: "高 \(model.unit.format(meters: cylinder.heightMeters))",
                    point: point,
                    tint: .white
                ))
            }
        }
        model.setLabelOverlays(overlays)
    }

    // MARK: RealityKit 实体

    private func rebuildSceneIfNeeded(arView: ARView) {
        let signature = [
            model.cuboid?.dwellKey ?? "-",
            model.cylinder?.dwellKey ?? "-",
            String(describing: model.state),
            (model.cuboid?.estimatedFaces ?? []).map(\.rawValue).sorted().joined(separator: ","),
        ].joined(separator: "|")
        guard signature != lastBuiltSignature else { return }
        lastBuiltSignature = signature
        rebuildScene(arView: arView)
    }

    /// 线框颜色跟状态走：绿=已稳定，黄=数据不足（请移动手机补充扫描），
    /// 红=无法可靠测量。没扫到的面只画虚线估算边（琥珀色）。
    private func stateMaterial() -> UnlitMaterial {
        switch model.state {
        case .stable:
            return UnlitMaterial(color: UIColor(red: 0.3, green: 0.9, blue: 0.4, alpha: 1))
        case .insufficient, .searching:
            return UnlitMaterial(color: UIColor(red: 0.95, green: 0.8, blue: 0.2, alpha: 1))
        case .unreliable:
            return UnlitMaterial(color: UIColor(red: 0.95, green: 0.3, blue: 0.25, alpha: 1))
        }
    }

    private func rebuildScene(arView: ARView) {
        if rootAnchor == nil {
            let anchor = AnchorEntity(world: SIMD3<Float>(0, 0, 0))
            arView.scene.addAnchor(anchor)
            rootAnchor = anchor
        }
        guard let rootAnchor else { return }
        for child in Array(rootAnchor.children) {
            child.removeFromParent()
        }
        let material = stateMaterial()
        let dashMaterial = UnlitMaterial(color: UIColor(red: 0.95, green: 0.65, blue: 0.1, alpha: 1))
        if let cuboid = model.cuboid {
            for edge in cuboid.wireframeEdgesWithEstimate() {
                if edge.estimated {
                    addDashedEdge(rootAnchor: rootAnchor, from: edge.from, to: edge.to, material: dashMaterial)
                } else {
                    rootAnchor.addChild(lineEntity(from: edge.from, to: edge.to, material: material))
                }
            }
            for edge in cuboid.wireframeEdges() {
                rootAnchor.addChild(sphereEntity(at: edge.from, radius: 0.005, material: material))
            }
        }
        if let cylinder = model.cylinder {
            // 杯口圆环（48 段）+ 4 条杯身边线 + 直径线。
            let up = cylinder.up.normalized
            let ref = abs(up.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
            let u = simd_normalize(simd_cross(up, ref))
            let v = simd_cross(up, u)
            let steps = 48
            var prev = cylinder.center + u * cylinder.radius
            for i in 1...steps {
                let angle = Float(i) / Float(steps) * 2 * Float.pi
                let point = cylinder.center + (u * cos(angle) + v * sin(angle)) * cylinder.radius
                rootAnchor.addChild(lineEntity(from: prev, to: point, material: material))
                prev = point
            }
            rootAnchor.addChild(lineEntity(
                from: cylinder.center - u * cylinder.radius,
                to: cylinder.center + u * cylinder.radius, material: material
            ))
            for i in 0..<4 {
                let angle = Float(i) * Float.pi / 2
                let rim = cylinder.center + (u * cos(angle) + v * sin(angle)) * cylinder.radius
                rootAnchor.addChild(lineEntity(from: rim, to: rim - up * cylinder.heightMeters, material: material))
            }
            rootAnchor.addChild(sphereEntity(at: cylinder.center, radius: 0.006, material: material))
        }
    }

    /// 虚线边：8 段里画第 0、2、4、6 段，估算的边一眼能看出来。
    private func addDashedEdge(rootAnchor: AnchorEntity, from: ArPoint, to: ArPoint, material: UnlitMaterial) {
        let total = to - from
        let length = simd_length(total)
        guard length > 0.01 else { return }
        let dir = total.normalized
        let segments = 8
        for i in stride(from: 0, to: segments, by: 2) {
            let a = from + dir * (length * Float(i) / Float(segments))
            let b = from + dir * (length * Float(i + 1) / Float(segments))
            rootAnchor.addChild(lineEntity(from: a, to: b, material: material))
        }
    }

    /// 两点之间的细长方体（长边沿 X 轴摆向两点连线方向）。
    private func lineEntity(from: ArPoint, to: ArPoint, material: UnlitMaterial) -> ModelEntity {
        let direction = to - from
        let length = simd_length(direction)
        let entity = ModelEntity(
            mesh: .generateBox(size: SIMD3<Float>(max(length, 0.001), 0.005, 0.005)),
            materials: [material]
        )
        entity.position = from.midpoint(to)
        if length > 1e-6 {
            entity.orientation = simd_quatf(from: SIMD3<Float>(1, 0, 0), to: direction.normalized)
        }
        return entity
    }

    private func sphereEntity(at position: ArPoint, radius: Float, material: UnlitMaterial) -> ModelEntity {
        let entity = ModelEntity(mesh: .generateSphere(radius: radius), materials: [material])
        entity.position = position
        return entity
    }
}
