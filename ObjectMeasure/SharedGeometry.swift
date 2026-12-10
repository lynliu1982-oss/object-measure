import ARKit
import CoreGraphics
import CoreVideo
import Foundation
import simd
import UIKit

// MARK: - 共用几何与深度逻辑
//
// 只保留物体识别需要的点/向量、命中选择、激光雷达深度采样与反投影、
// 圆形拟合与标签类型；AR 尺的量角器、吸附、图形补边、手机尺等代码
// 不带入本项目。内部距离统一用米；角度用度。

// MARK: 点与向量（SIMD3<Float> 即 ArPoint）

/// 世界坐标点（米）。直接用 SIMD3<Float>，与 ARKit / RealityKit 同构，
/// 不再另包一层结构体，避免两套坐标来回换算出错。
typealias ArPoint = SIMD3<Float>

extension SIMD3 where Scalar == Float {
    /// 到另一点的欧氏距离（米）。
    func distance(to other: SIMD3<Float>) -> Float {
        simd_distance(self, other)
    }

    /// 与另一点的中点。
    func midpoint(_ other: SIMD3<Float>) -> SIMD3<Float> {
        (self + other) * 0.5
    }

    /// 单位向量；零向量退回朝上，避免除零。
    var normalized: SIMD3<Float> {
        let l = simd_length(self)
        guard l > 1e-9 else { return SIMD3<Float>(0, 1, 0) }
        return self / l
    }
}

/// 两个向量之间的夹角（度，0~180）。
func angleBetween(_ a: ArPoint, _ b: ArPoint) -> Double {
    let denom = simd_length(a) * simd_length(b)
    guard denom > 1e-9 else { return 0 }
    let cosValue = min(1, max(-1, simd_dot(a, b) / denom))
    return Double(acos(cosValue)) * 180 / Double.pi
}

// MARK: 线段与测量状态

/// 两个点之间的一段距离。
struct ArSegment: Identifiable {
    /// 线段编号（量完一条加一），橡皮擦按它删。
    let id: Int
    let from: ArPoint
    let to: ArPoint

    var meters: Double { Double(from.distance(to: to)) }
    var midpoint: ArPoint { from.midpoint(to) }
}

func pointToSegmentDistance(_ p: ArPoint, _ s: ArSegment) -> Float {
    let v = s.to - s.from
    let lenSq = simd_dot(v, v)
    guard lenSq > 1e-12 else { return p.distance(to: s.from) }
    var t = simd_dot(p - s.from, v) / lenSq
    t = min(1, max(0, t))
    return p.distance(to: s.from + t * v)
}

// MARK: 命中候选与落点选择

/// raycast 命中的类型。只认已检测平面的实际几何/实际范围；
/// 估算平面只做后备；特征点本身不当落点，只做吸附参考。
enum HitType {
    case existingPlaneGeometry
    case existingPlaneInfinite
    case estimatedPlane
    case featurePoint
}

/// 一次 raycast 命中的一个候选落点（纯数据）。
struct HitCandidate {
    let type: HitType
    let position: ArPoint
    /// 命中平面的单位法线（平面类命中才有，取自命中变换的 Y 轴）。
    let normal: ArPoint?
    /// 已检测平面的锚点标识（只有 existingPlane 类命中才有）。
    let planeId: UUID?
    /// 相机到命中点的距离（米）。
    let distance: Float
    /// 已检测平面锚点的中心 / 范围 / 变换（范围校验用；平面在局部 XZ 面上）。
    let planeCenter: ArPoint?
    let planeExtent: ArPoint?
    let planeTransform: simd_float4x4?
}

/// 命中类型优先级：已检测平面（范围内/几何）> 已检测平面（无限延伸）
/// > 估算平面 > 特征点。
private let kHitTypePriority: [HitType] = [
    .existingPlaneGeometry,
    .existingPlaneInfinite,
    .estimatedPlane,
    .featurePoint,
]

func selectBestHitIndex(_ types: [HitType]) -> Int {
    var bestIndex = -1
    var bestPriority = kHitTypePriority.count
    for (i, t) in types.enumerated() {
        if let p = kHitTypePriority.firstIndex(of: t), p < bestPriority {
            bestPriority = p
            bestIndex = i
        }
    }
    return bestIndex
}

/// 平面范围校验容差：命中点落在实测矩形外 5 厘米内还算在范围内。
let kPlaneExtentToleranceMeters: Float = 0.05

/// 命中点是否落在已检测平面的实测矩形内：把命中点换到锚点局部坐标，
/// 看 x/z 是否在 center ± extent/2（+ 容差）里。平面在局部 XZ 面上，y 不管。
func isHitWithinPlaneExtent(
    hit: ArPoint,
    planeCenter: ArPoint,
    planeExtent: ArPoint,
    planeTransform: simd_float4x4,
    tolerance: Float = kPlaneExtentToleranceMeters
) -> Bool {
    let local4 = planeTransform.inverse * SIMD4<Float>(hit.x, hit.y, hit.z, 1)
    let dx = abs(local4.x - planeCenter.x)
    let dz = abs(local4.z - planeCenter.z)
    return dx <= planeExtent.x / 2 + tolerance
        && dz <= planeExtent.z / 2 + tolerance
}

/// 这个命中不靠深度验证、直接就能当落点吗：
/// - existingPlaneGeometry：ARKit 已保证命中在实测几何内，有锚点数据时
///   再过一道矩形校验；
/// - existingPlaneInfinite（无限延伸）：必须有锚点数据且命中在实测矩形内，
///   超出范围的不算落点；没锚点数据就没法校验，也不认；
/// - 估算平面：无限延伸、没有实测范围，预览里不认，只做放点时的后备。
func isPlaceableWithoutDepth(_ h: HitCandidate) -> Bool {
    switch h.type {
    case .existingPlaneGeometry:
        if let c = h.planeCenter, let e = h.planeExtent, let t = h.planeTransform {
            return isHitWithinPlaneExtent(hit: h.position, planeCenter: c, planeExtent: e, planeTransform: t)
        }
        return true
    case .existingPlaneInfinite:
        guard let c = h.planeCenter, let e = h.planeExtent, let t = h.planeTransform else {
            return false
        }
        return isHitWithinPlaneExtent(hit: h.position, planeCenter: c, planeExtent: e, planeTransform: t)
    default:
        return false
    }
}

/// 从命中结果里挑真正能落点的那个（只认实测范围内的平面命中）；没有返回 nil。
func selectPlaceableHit(_ hits: [HitCandidate]) -> HitCandidate? {
    let placeable = hits.filter(isPlaceableWithoutDepth)
    let best = selectBestHitIndex(placeable.map(\.type))
    guard best >= 0 else { return nil }
    return placeable[best]
}

/// 估算平面里的最稳命中（放点时的后备）；没有返回 nil。
func bestEstimatedHit(_ hits: [HitCandidate]) -> HitCandidate? {
    let estimated = hits.filter { $0.type == .estimatedPlane }
    let best = selectBestHitIndex(estimated.map(\.type))
    guard best >= 0 else { return nil }
    return estimated[best]
}


// MARK: 激光雷达深度（sceneDepth）
//
/// View coordinates account for the rotation and crop of the camera preview.
func reticleDepthPixel(
    screenPoint: CGPoint,
    viewportSize: CGSize,
    displayTransform: CGAffineTransform,
    depthSize: CGSize
) -> CGPoint? {
    guard viewportSize.width > 0, viewportSize.height > 0,
          depthSize.width > 0, depthSize.height > 0 else { return nil }
    let imagePoint = CGPoint(
        x: screenPoint.x / viewportSize.width,
        y: screenPoint.y / viewportSize.height
    ).applying(displayTransform.inverted())
    let x = imagePoint.x * depthSize.width
    let y = imagePoint.y * depthSize.height
    guard x >= 0, x.rounded() < depthSize.width,
          y >= 0, y.rounded() < depthSize.height else { return nil }
    return CGPoint(x: x, y: y)
}

/// Median of neighboring samples on the center pixel's surface.
func depthSample(x: Int, y: Int, depthData: ARDepthData) -> Float? {
    let depth = depthData.depthMap
    guard let center = depthValue(atPixelX: x, y: y, depthMap: depth),
          let confidence = depthData.confidenceMap,
          CVPixelBufferLockBaseAddress(confidence, .readOnly) == kCVReturnSuccess else { return nil }
    defer { CVPixelBufferUnlockBaseAddress(confidence, .readOnly) }

    guard let confidenceBase = CVPixelBufferGetBaseAddress(confidence) else { return nil }
    let width = CVPixelBufferGetWidth(confidence)
    let height = CVPixelBufferGetHeight(confidence)
    let stride = CVPixelBufferGetBytesPerRow(confidence)
    let minimum = UInt8(ARConfidenceLevel.medium.rawValue)

    func isReliable(_ x: Int, _ y: Int) -> Bool {
        guard x >= 0, x < width, y >= 0, y < height else { return false }
        return confidenceBase.load(fromByteOffset: y * stride + x, as: UInt8.self) >= minimum
    }

    guard isReliable(x, y) else { return nil }
    var samples = [center]
    for row in (y - 1)...(y + 1) {
        for column in (x - 1)...(x + 1) where row != y || column != x {
            if isReliable(column, row),
               let sample = depthValue(atPixelX: column, y: row, depthMap: depth),
               abs(sample - center) <= 0.025 {
                samples.append(sample)
            }
        }
    }
    return samples.sorted()[samples.count / 2]
}

let kDepthAgreementToleranceMeters: Float = 0.08

/// 深度图某像素的深度（米）：拿不到 / 无效（≤0 / 非有限）返回 nil。
func depthValue(atPixelX x: Int, y: Int, depthMap: CVPixelBuffer) -> Float? {
    let width = CVPixelBufferGetWidth(depthMap)
    let height = CVPixelBufferGetHeight(depthMap)
    guard width > 0, height > 0, x >= 0, x < width, y >= 0, y < height else {
        return nil
    }
    guard CVPixelBufferLockBaseAddress(depthMap, .readOnly) == kCVReturnSuccess else {
        return nil
    }
    defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(depthMap) else { return nil }
    let bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
    let offset = y * bytesPerRow + x * MemoryLayout<Float>.size
    let value = base.load(fromByteOffset: offset, as: Float.self)
    guard value.isFinite, value > 0 else { return nil }
    return value
}

/// 把相机内参缩放到深度图分辨率：K_depth = diag(sx, sy, 1) * K，
/// 其中 sx = 深度图宽 / 图像宽，sy = 深度图高 / 图像高。
/// 深度图与相机图像同一视场、同一朝向，只是分辨率低（256x192），
/// 所以内参按比例缩放即可；主点也要跟着缩（cx*sx, cy*sy）。
/// （构建 11 审计结论：缩放这一步数学是对的，200 个随机点往返误差 5e-16 米；
/// 但反投影下一步旧版缺了 Y、Z 轴翻转（见 unprojectDepthPoint），那才是
/// 偏差的主因；吸附与法线估计是次因（构建 31 起吸附只认用户标过的点），
/// 见 depthSurfaceNormal 的注释。）
func scaledDepthIntrinsics(
    cameraIntrinsics: simd_float3x3,
    imageSize: CGSize,
    depthSize: CGSize
) -> simd_float3x3 {
    guard imageSize.width > 0, imageSize.height > 0,
          depthSize.width > 0, depthSize.height > 0 else {
        return cameraIntrinsics
    }
    let sx = Float(depthSize.width / imageSize.width)
    let sy = Float(depthSize.height / imageSize.height)
    var scaled = cameraIntrinsics
    scaled.columns.0 *= SIMD3<Float>(sx, sx, sx)
    scaled.columns.1 *= SIMD3<Float>(sy, sy, sy)
    scaled.columns.2 = SIMD3<Float>(scaled.columns.2.x * sx, scaled.columns.2.y * sy, 1)
    return scaled
}

/// 点在相机坐标系下沿光轴的深度（正值）：深度图的值就是这个 Z，
/// 不是到相机的欧氏距离。准星拖离光轴时，欧氏距离会比 Z 大，
/// 拿欧氏距离跟深度值比会误判对不上。
func forwardDepth(_ point: ArPoint, cameraTransform: simd_float4x4) -> Float {
    let local = cameraTransform.inverse * SIMD4<Float>(point, 1)
    return -local.z
}

/// 激光雷达深度和平面命中距离对得上吗：depth 为 nil（没拿到深度）算没法确认，返回 false。
func depthAgreesWithHit(hitDistance: Float, depth: Float?, tolerance: Float = kDepthAgreementToleranceMeters) -> Bool {
    guard let depth else { return false }
    return abs(hitDistance - depth) <= tolerance
}

/// 屏幕点取三维点（物体识别共用）：激光雷达深度优先（中心像素
/// 深度采样 + 反投影，真表面点），拿不到退到已检测平面反投影
/// （须在平面实测范围内）；都拿不到返回 nil。
/// 没激光雷达的设备只有平面这一路，来源记在返回值里。
/// depthData / camera / plane 全是调用方当帧的快照，纯函数，可测试
/// （除 ARKit 类型外不依赖会话状态）。
func resolveSurfacePoint(
    screenPoint: CGPoint, viewSize: CGSize, displayTransform: CGAffineTransform,
    depthData: ARDepthData?, camera: ARCamera, plane: HitCandidate?,
    orientation: UIInterfaceOrientation
) -> (point: ArPoint, source: ReticleSource)? {
    if let depthData {
        let depthMap = depthData.depthMap
        let depthSize = CGSize(width: CVPixelBufferGetWidth(depthMap), height: CVPixelBufferGetHeight(depthMap))
        if let pixel = reticleDepthPixel(screenPoint: screenPoint, viewportSize: viewSize, displayTransform: displayTransform, depthSize: depthSize) {
            let x = Int(pixel.x.rounded()), y = Int(pixel.y.rounded())
            if let depth = depthSample(x: x, y: y, depthData: depthData), depth >= 0.05, depth <= 5.0 {
                let intrinsics = scaledDepthIntrinsics(cameraIntrinsics: camera.intrinsics, imageSize: camera.imageResolution, depthSize: depthSize)
                let point = unprojectDepthPoint(pixelX: Float(pixel.x), pixelY: Float(pixel.y), depth: depth, intrinsics: intrinsics, cameraTransform: camera.transform)
                if forwardDepth(point, cameraTransform: camera.transform) > 0 {
                    return (point, .depth)
                }
            }
        }
    }
    if let plane, let transform = plane.planeTransform,
       let center = plane.planeCenter, let extent = plane.planeExtent,
       let world = camera.unprojectPoint(screenPoint, ontoPlane: transform, orientation: orientation, viewportSize: viewSize),
       forwardDepth(world, cameraTransform: camera.transform) > 0,
       isHitWithinPlaneExtent(hit: world, planeCenter: center, planeExtent: extent, planeTransform: transform) {
        return (world, .plane)
    }
    return nil
}

/// 把深度图像素 (x, y, depth) 反投影成世界坐标点。
/// depth 是沿光轴的 Z 距离；intrinsics 须是与深度图同分辨率的那组内参。
/// 关键一步（构建 11 审计主因）：内参反投影给出的是 OpenCV 相机坐标
/// （x 右、y 下、z 朝前），而 ARKit 相机变换是 OpenGL 约定（x 右、y 上、
/// z 朝后，相机看向局部 −Z，前方点局部 z 为负），两者差一个 Y、Z 轴翻转
/// （绕相机 X 轴转 180°）。旧版直接把反投影点乘相机变换，等于把深度点
/// 以相机 X 轴为轴镜像 180°，落到手机背后、上下颠倒；单段不动手机量时
/// 长度碰巧守恒（旋转保距），一挪手机两点镜像轴不同，偏差可达几十厘米。
/// 依据：ARKit 相机看向 −Z（forward = −columns.2）；NeRF 惯例
/// C2W_colmap = C2W_arkit @ diag(1,−1,−1)；ARKit 激光雷达点云教程
/// "flip Y and Z axes to align with ARKit's camera coordinate system"。
func unprojectDepthPoint(
    pixelX: Int,
    pixelY: Int,
    depth: Float,
    intrinsics: simd_float3x3,
    cameraTransform: simd_float4x4
) -> ArPoint {
    unprojectDepthPoint(
        pixelX: Float(pixelX), pixelY: Float(pixelY), depth: depth,
        intrinsics: intrinsics, cameraTransform: cameraTransform
    )
}

func unprojectDepthPoint(
    pixelX: Float,
    pixelY: Float,
    depth: Float,
    intrinsics: simd_float3x3,
    cameraTransform: simd_float4x4
) -> ArPoint {
    let pixel = SIMD3<Float>(pixelX, pixelY, 1)
    let cameraPointCV = intrinsics.inverse * pixel * depth
    // OpenCV（x 右、y 下、z 朝前）→ ARKit OpenGL（x 右、y 上、z 朝后）。
    let cameraPoint = SIMD3<Float>(cameraPointCV.x, -cameraPointCV.y, -cameraPointCV.z)
    let world4 = cameraTransform * SIMD4<Float>(cameraPoint, 1)
    return SIMD3<Float>(world4.x, world4.y, world4.z)
}

/// 从深度图局部梯度估计表面法线：中心 ±6px 四角反投影，
/// 两条对角线向量叉积。步长 6px（1 米处基线约 4.7cm）。
/// 旧版 ±2px 三点法在激光雷达 ±1cm 噪声下法线误差中位数 53°（实测），
/// 同平面判定和圆盘全跟着错；对角线法中位数约 10°。
/// 法线朝向相机。退化时返回 nil。
func depthSurfaceNormal(
    depthMap: CVPixelBuffer,
    intrinsics: simd_float3x3,
    cameraTransform: simd_float4x4,
    cameraPosition: ArPoint,
    sampleX: Int? = nil,
    sampleY: Int? = nil
) -> ArPoint? {
    let width = CVPixelBufferGetWidth(depthMap)
    let height = CVPixelBufferGetHeight(depthMap)
    let cx = sampleX ?? width / 2
    let cy = sampleY ?? height / 2
    let step = 6
    guard
        let d1 = depthValue(atPixelX: cx - step, y: cy - step, depthMap: depthMap),
        let d2 = depthValue(atPixelX: cx + step, y: cy + step, depthMap: depthMap),
        let d3 = depthValue(atPixelX: cx + step, y: cy - step, depthMap: depthMap),
        let d4 = depthValue(atPixelX: cx - step, y: cy + step, depthMap: depthMap)
    else {
        return nil
    }
    let p1 = unprojectDepthPoint(pixelX: cx - step, pixelY: cy - step, depth: d1, intrinsics: intrinsics, cameraTransform: cameraTransform)
    let p2 = unprojectDepthPoint(pixelX: cx + step, pixelY: cy + step, depth: d2, intrinsics: intrinsics, cameraTransform: cameraTransform)
    let p3 = unprojectDepthPoint(pixelX: cx + step, pixelY: cy - step, depth: d3, intrinsics: intrinsics, cameraTransform: cameraTransform)
    let p4 = unprojectDepthPoint(pixelX: cx - step, pixelY: cy + step, depth: d4, intrinsics: intrinsics, cameraTransform: cameraTransform)
    let diag1 = p2 - p1
    let diag2 = p4 - p3
    let n = simd_cross(diag1, diag2)
    guard simd_length(n) > 1e-9 else { return nil }
    var normal = n.normalized
    // 法线朝向相机。
    let toCamera = (cameraPosition - p1).normalized
    if simd_dot(normal, toCamera) < 0 {
        normal = -normal
    }
    return normal
}


extension CGPoint {
    /// 到另一点的屏幕距离（pt）。
    func distance(to other: CGPoint) -> CGFloat {
        hypot(x - other.x, y - other.y)
    }
}

func planeTransform(position: ArPoint, normal: ArPoint) -> simd_float4x4 {
    let n = normal.normalized
    let up: ArPoint = abs(n.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
    let t = simd_cross(n, up).normalized
    let b = simd_cross(n, t)
    var m = simd_float4x4()
    m.columns.0 = SIMD4<Float>(t, 0)
    m.columns.1 = SIMD4<Float>(b, 0)
    m.columns.2 = SIMD4<Float>(n, 0)
    m.columns.3 = SIMD4<Float>(position, 1)
    return m
}


/// 同平面距离容差（米）：圆周点到圆平面的距离上限。
let kSamePlaneDistanceMeters: Float = 0.02

let kAutoDetectMinSizeMeters: Float = 0.05
/// 自动识别的停留时间：准星在同一图形上稳定 0.5 秒才显示。
let kAutoDetectDwellSeconds: TimeInterval = 0.5
/// 候选新鲜度：Vision 结果超过 0.5 秒没更新就当没了。
let kAutoDetectCandidateFreshSeconds: TimeInterval = 0.5
/// 候选匹配容差：新候选的角点/圆心与上一个相差在这个范围内才算同一个图形。
let kAutoDetectMatchMeters: Float = 0.03
/// 矩形直角容差：四个内角须在 90°±15° 内（比补边的 ±10° 松一档，
/// 因为深度噪声会让角点抖）。
let kAutoRectRightAngleToleranceDegrees = 15.0
/// 圆形拟合容差（屏幕点数）：均方根误差 ≤ 半径的 5%（至少 2pt），且 ≤ 12pt。
let kAutoCircleFitRMSToleranceRatio: CGFloat = 0.05
let kAutoCircleFitRMSMinPoints: CGFloat = 2.0
let kAutoCircleFitRMSMaxPoints: CGFloat = 12.0
/// 圆形轮廓长宽比：外接框长宽比须在 0.75~1.33 内，否则是椭圆/长条。
let kAutoCircleAspectMin: CGFloat = 0.75
let kAutoCircleAspectMax: CGFloat = 1.33


struct AutoCircleCandidate {
    let center: ArPoint
    let rimPoints: [ArPoint]
    let normal: ArPoint
    let source: ReticleSource
}


struct DetectedCircle {
    let center: ArPoint
    let radius: Float
    let normal: ArPoint
    let source: ReticleSource

    var diameterMeters: Float { radius * 2 }
    var areaSquareMeters: Double { Double.pi * Double(radius * radius) }

    /// 停留键：圆心 + 半径取整到厘米。
    var dwellKey: String {
        String(format: "%.2f,%.2f,%.2f|%.2f", center.x, center.y, center.z, radius)
    }

    /// 同一个圆吗：圆心差 ≤ 容差且半径差 ≤ 容差。
    func isSameAs(_ other: DetectedCircle, tolerance: Float = kAutoDetectMatchMeters) -> Bool {
        center.distance(to: other.center) <= tolerance && abs(radius - other.radius) <= tolerance
    }
}

/// 四个角点量矩形：返回长边、短边、面积、法线；不合格返回 nil。
/// 要求：4 个点；四条边 ≥5cm；对边长度对得上（2cm 或 10% 内）；
/// 四个内角 90°±15°；第四点到前三点所在平面的距离 ≤2cm

struct CircleFit {
    let center: CGPoint
    let radius: CGFloat
    let rmsError: CGFloat
}

func fitCircle2D(points: [CGPoint]) -> CircleFit? {
    guard points.count >= 12 else { return nil }
    var sxx = 0.0, sxy = 0.0, sx = 0.0, syy = 0.0, sy = 0.0
    var sxz = 0.0, syz = 0.0, sz = 0.0
    let n = Double(points.count)
    for p in points {
        let x = Double(p.x), y = Double(p.y)
        let z = x * x + y * y
        sxx += x * x; sxy += x * y; sx += x
        syy += y * y; sy += y
        sxz += x * z; syz += y * z; sz += z
    }
    // 高斯消元（列主元），奇异返回 nil。
    var m = [
        [sxx, sxy, sx, sxz],
        [sxy, syy, sy, syz],
        [sx, sy, n, sz],
    ]
    for col in 0..<3 {
        var pivot = col
        for row in (col + 1)..<3 where abs(m[row][col]) > abs(m[pivot][col]) {
            pivot = row
        }
        guard abs(m[pivot][col]) > 1e-12 else { return nil }
        if pivot != col { m.swapAt(pivot, col) }
        for row in (col + 1)..<3 {
            let factor = m[row][col] / m[col][col]
            for k in col..<4 { m[row][k] -= factor * m[col][k] }
        }
    }
    var sol = [0.0, 0.0, 0.0]
    for row in (0..<3).reversed() {
        var sum = m[row][3]
        for k in (row + 1)..<3 { sum -= m[row][k] * sol[k] }
        sol[row] = sum / m[row][row]
    }
    let a = sol[0] / 2, b = sol[1] / 2
    let rSq = sol[2] + a * a + b * b
    guard rSq > 0 else { return nil }
    let r = sqrt(rSq)
    var sumSq = 0.0
    for p in points {
        let d = hypot(Double(p.x) - a, Double(p.y) - b)
        sumSq += (d - r) * (d - r)
    }
    return CircleFit(center: CGPoint(x: a, y: b), radius: r, rmsError: sqrt(sumSq / n))
}

/// 拟合圆够不够格：外接框近正方形、半径与外接框对得上、
/// 均方根误差 ≤ 半径 5%（至少 2pt）且 ≤ 12pt。
func isValidCircleFit(_ fit: CircleFit, points: [CGPoint]) -> Bool {
    guard points.count >= 12 else { return false }
    var minX = CGFloat.greatestFiniteMagnitude, maxX = -CGFloat.greatestFiniteMagnitude
    var minY = CGFloat.greatestFiniteMagnitude, maxY = -CGFloat.greatestFiniteMagnitude
    for p in points {
        minX = min(minX, p.x); maxX = max(maxX, p.x)
        minY = min(minY, p.y); maxY = max(maxY, p.y)
    }
    let w = maxX - minX, h = maxY - minY
    guard w > 0, h > 0 else { return false }
    let aspect = w / h
    guard aspect >= kAutoCircleAspectMin && aspect <= kAutoCircleAspectMax else { return false }
    let expected = (w + h) / 4
    guard abs(fit.radius - expected) <= 0.25 * expected else { return false }
    guard fit.rmsError <= max(kAutoCircleFitRMSToleranceRatio * fit.radius, kAutoCircleFitRMSMinPoints),
          fit.rmsError <= kAutoCircleFitRMSMaxPoints else { return false }
    return true
}

/// 圆心 + 圆周点量圆：圆周点先投影到过圆心、法线为 normal 的平面上，
/// 取面内到圆心的平均距离为半径。要求：直径 ≥5cm；每个圆周点到
/// 平面的距离 ≤2cm（沿用同平面容差）；每个面内半径与平均半径差
/// ≤ max(10%, 2cm)，否则不是圆、是椭圆或抖出来的。
func measureCircle3D(center: ArPoint, rimPoints: [ArPoint], normal: ArPoint) -> (radius: Float, area: Double)? {
    guard rimPoints.count >= 3 else { return nil }
    let n = normal.normalized
    var radii: [Float] = []
    for p in rimPoints {
        let offset = p - center
        let perp = simd_dot(offset, n)
        guard abs(perp) <= kSamePlaneDistanceMeters else { return nil }
        let inPlane = offset - perp * n
        radii.append(simd_length(inPlane))
    }
    let mean = radii.reduce(0, +) / Float(radii.count)
    guard mean * 2 >= kAutoDetectMinSizeMeters else { return nil }
    for r in radii {
        guard abs(r - mean) <= max(0.10 * mean, 0.02) else { return nil }
    }
    return (mean, Double.pi * Double(mean * mean))
}


struct AutoDetectDwell {
    private(set) var currentKey: String?
    private var since: TimeInterval = 0

    mutating func update(key: String?, now: TimeInterval, required: TimeInterval = kAutoDetectDwellSeconds) -> Bool {
        guard let key else {
            currentKey = nil
            return false
        }
        if key != currentKey {
            currentKey = key
            since = now
            return false
        }
        return now - since >= required
    }

    mutating func reset() {
        currentKey = nil
    }
}

enum ReticleSource: Equatable {
    /// 激光雷达深度点（平面法线对得上 / 仅深度法线两种子情况不区分显示）。
    case depth
    /// 已检测平面实际几何内的命中。
    case plane
    /// 估算平面（仅无激光雷达设备上的后备）。
    case estimatedPlane

    var label: String {
        switch self {
        case .depth: return "激光雷达深度"
        case .plane: return "平面"
        case .estimatedPlane: return "估算平面"
        }
    }
}

enum LabelTint {
    case white
    case amber
    case cyan
    case purple
}

/// 3D 场景覆盖层的标识（线段 / 补边 / 待定点 / 自动识别的图形）。
struct LabelOverlay: Identifiable, Equatable {
    let id: String
    let text: String
    let point: CGPoint
    let tint: LabelTint
}

/// 屏幕上线段的虚线：每段两个投影端点（+ 待定段），coordinator 每帧填入，

// MARK: - 文档识别几何（构建 2）
//
// 文档模块的纯几何：四边形面积/有效性、角点平滑、框内双线性取点、
// 三维四角量长宽。找边框靠 Vision 文档分割（二维），量距离靠激光
// 深度拟合纸面平面后把四角投上去——边框认得准，尺寸才有基础。

/// 四边形面积（鞋带公式，点序左上、右上、右下、左下）。
func documentQuadArea(_ corners: [CGPoint]) -> CGFloat {
    guard corners.count == 4 else { return 0 }
    var sum: CGFloat = 0
    for i in 0..<4 {
        let a = corners[i], b = corners[(i + 1) % 4]
        sum += a.x * b.y - b.x * a.y
    }
    return abs(sum) / 2
}

/// 文档四边形是否合理：占屏 3%–95%、每条边至少 36pt、凸四边形
/// （四个转弯同向）。太小/太大/自交的框多半是误认，丢掉。
func isValidDocumentQuad(corners: [CGPoint], viewSize: CGSize) -> Bool {
    guard corners.count == 4, viewSize.width > 0, viewSize.height > 0 else { return false }
    let ratio = documentQuadArea(corners) / (viewSize.width * viewSize.height)
    guard ratio >= 0.03, ratio <= 0.95 else { return false }
    var sign: CGFloat = 0
    for i in 0..<4 {
        let a = corners[i], b = corners[(i + 1) % 4], c = corners[(i + 2) % 4]
        guard hypot(b.x - a.x, b.y - a.y) >= 36 else { return false }
        let cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
        if sign == 0 { sign = cross }
        guard cross * sign > 0 else { return false }
    }
    return true
}

/// 角点指数平滑：新角点权重 alpha，压住逐帧抖动又不明显滞后。
func smoothDocumentCorners(previous: [CGPoint], new: [CGPoint], alpha: CGFloat) -> [CGPoint] {
    guard previous.count == 4, new.count == 4 else { return new }
    return zip(previous, new).map { p, n in
        CGPoint(x: p.x + (n.x - p.x) * alpha, y: p.y + (n.y - p.y) * alpha)
    }
}

/// 四边形内部双线性取点：u/v 0–1，(0,0)=左上、(1,1)=右下。
func bilinearQuadPoint(corners: [CGPoint], u: CGFloat, v: CGFloat) -> CGPoint {
    guard corners.count == 4 else { return .zero }
    let top = CGPoint(
        x: corners[0].x + (corners[1].x - corners[0].x) * u,
        y: corners[0].y + (corners[1].y - corners[0].y) * u)
    let bottom = CGPoint(
        x: corners[3].x + (corners[2].x - corners[3].x) * u,
        y: corners[3].y + (corners[2].y - corners[3].y) * u)
    return CGPoint(x: top.x + (bottom.x - top.x) * v, y: top.y + (bottom.y - top.y) * v)
}

/// 三维四角量长宽：宽 = 上下两边平均，高 = 左右两边平均。
/// 小于 3cm 或大于 3m、对边差超过 35%（投影飘了）返回 nil，不出数。
func documentDimensions(worldCorners: [ArPoint]) -> (width: Float, height: Float)? {
    guard worldCorners.count == 4 else { return nil }
    func edge(_ a: ArPoint, _ b: ArPoint) -> Float { simd_length(a - b) }
    let top = edge(worldCorners[0], worldCorners[1])
    let bottom = edge(worldCorners[3], worldCorners[2])
    let left = edge(worldCorners[0], worldCorners[3])
    let right = edge(worldCorners[1], worldCorners[2])
    guard min(top, bottom, left, right) >= 0.03, max(top, bottom, left, right) <= 3.0,
          max(top, bottom) / min(top, bottom) <= 1.35,
          max(left, right) / min(left, right) <= 1.35
    else { return nil }
    return ((top + bottom) / 2, (left + right) / 2)
}

/// 把 Vision 返回的四角（顺序绕圈但起点随图像朝向转）转正成屏幕
/// 左上、右上、右下、左下。起点取 x+y 最小的角，再按屏幕坐标
/// （y 向下）顺时针排。长宽标签、扫描图朝向都靠这个顺序。
func normalizeDocumentCorners(_ corners: [CGPoint]) -> [CGPoint] {
    guard corners.count == 4 else { return corners }
    let start = corners.indices.min { corners[$0].x + corners[$0].y < corners[$1].x + corners[$1].y } ?? 0
    var rotated = (0..<4).map { corners[(start + $0) % 4] }
    var signed: CGFloat = 0
    for i in 0..<4 {
        let a = rotated[i], b = rotated[(i + 1) % 4]
        signed += a.x * b.y - b.x * a.y
    }
    if signed < 0 {
        rotated = [rotated[0], rotated[3], rotated[2], rotated[1]]
    }
    return rotated
}

/// 文档纸面平面变换：ARCamera.unprojectPoint(ontoPlane:) 认的平面
/// 法线是变换的 Y 轴（同 ARPlaneAnchor），不是 Z 轴。构建 2 误用
/// planeTransform（法线在 Z 轴，量角器圆盘用的），等于把纸面转
/// 90° 投影，A4 量成 29.2×41.0（整体放大约 1.39 倍）。这里法线
/// 放 Y 列，X/Z 两列张成纸面。
func documentPlaneTransform(position: ArPoint, normal: ArPoint) -> simd_float4x4 {
    let n = normal.normalized
    let helper: ArPoint = abs(n.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
    let t = simd_cross(helper, n).normalized
    let b = simd_cross(t, n)
    var m = simd_float4x4()
    m.columns.0 = SIMD4<Float>(t, 0)
    m.columns.1 = SIMD4<Float>(n, 0)
    m.columns.2 = SIMD4<Float>(b, 0)
    m.columns.3 = SIMD4<Float>(position, 1)
    return m
}
