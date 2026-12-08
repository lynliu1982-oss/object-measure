import CoreGraphics
import Foundation
import simd

// MARK: - 视觉识别物体尺寸（单独模块，不复用 AR 尺的自动识别）
//
// 构建 20（按 ChatGPT《iOS物体测量方案》重做）：主路不再是“轮廓找线、
// 按三方向分组拼截面”，改成前景分割 + 点云融合 + 重力约束 OBB。
// 1. VNGenerateForegroundInstanceMaskRequest 前景实例分割（任意显著
//    物体，不依赖类别），优先覆盖准星的实例，跨帧按质心追踪锁定，
//    锁定后不因手机移动自动切换目标；分割失败退到轮廓线拼长方体。
// 2. 掩码像素经激光雷达深度反投影成三维点云（深度 0.3–3m、置信度
//    ≥ medium 才要），深度连续区域提取 + 体素降采样（3–10mm 自适应，
//    体素哈希存点、上限 20000 防内存无限增长）+ 孤立噪点去除，
//    只保留目标主区域；椅背、椅腿、杯把手是连续体素柱，不会误删；
//    贴墙的点（离竖直检测平面 <1.5cm）当墙面剔掉，不把墙量进去。
// 3. 重力约束 OBB：点云投影到水平 XZ 平面 → 二维凸包（Andrew 单调链）
//    → 旋转卡尺最小面积矩形 → 顶底沿垂直方向延伸成盒；默认水平较长边
//    为宽、较短边为深、垂直为高；底面贴桌面/地面时用支撑平面推底高。
// 4. 多角度融合：点云在世界坐标系里跨帧累积，不再单帧覆盖重写；
//    按六面置信度提示补扫方向（顶面/背面/侧面）；背面没扫到的面只画
//    虚线估算边、标“估算”，绝不写成已确认的精确数。
// 5. 稳定：尺寸波动 ≤1cm 持续 1.5 秒才算稳（绿），否则黄（数据不足，
//    请移动手机补充扫描）；目标暂时丢失保留 2 秒；六个面各自算置信度。
// 6. 备用与手动：Vision+LiDAR → 深度区域生长 → 平面交线/边缘拟合
//    （轮廓线拼）→ 点一下指定目标 → 手动调长/宽/高（步进 1cm）。
// 7. 体积：长方体 长×宽×高、圆柱 πr²h，底部显示（m³）；单位本地循环
//    厘米→米→英寸→英尺，本地循环。
// 保留的好规矩：小于 5cm 不认；深度置信度过滤；内参缩放到深度图；
// 玻璃杯/亮面反光测不准时提示不硬出数；看不见的维不编精确数。
//
// 构建 22（画框选物体）：框只管“认物体”，不管“量尺寸”。
// 1. 拖动在画面上画矩形框，松手确认；框内掩码实例优先，框外实例
//    不参与选目标；框里没实例时从框中心做深度区域生长。
// 2. 一旦靠框锁定目标实例，量就用该实例的完整掩码/完整点云算包围盒，
//    哪怕它有一部分伸出框外、或手机一动它移出框一点，也不裁掉；
//    框只在选目标那一刻起作用，锁定后框淡出、只留“已锁定”提示。
// 3. 锁定后用三维中心跟踪（投影到屏幕找最近实例 + 中心 EMA），
//    不再回落到“中央最大”，不再只靠二维掩码质心。
// 4. 稳定器：尺寸波动 ≤1cm 持续 1.5 秒才变绿（现状不变），变绿后
//    冻住显示盒子；新候选要持续 1 秒都超过 1cm 才接替冻住的盒子；
//    显示的尺寸取最近 5 个候选的中值，不再每帧跟最新候选跳。
// 5. 锁定证明：锁定后把锁定实例的掩码边界轮廓画在画面上，绿线，与
//    测量盒子（黄/绿/红）区分开；轮廓跟着物体走，重新框选/重测/
//    锁定丢失时清除。构建 24 起画真实边界（Moore-Neighbor 追踪），
//    不再画凸包——凸包会把把手内侧的凹处拉直桥接。
// 构建 23 硬规矩：黄盒投影不许出绿框（锁定时的框与锁定轮廓外接框取更紧
// 的那个）；超了就丢极端点重算，重算还超就不出盒子。锁定那一刻清旧点云、
// 跳变帧不进累积器、离群截尾（MAD 自适应），门控不再从当前盒子算。
// 构建 24：有轮廓就得有尺寸，宁可标“估算”，不要零尺寸——
// 1. 锁定后绿轮廓已画出、但 OBB/圆柱都没出来时（反光黑杯子），用轮廓
//    外接框＋该处深度反推宽和高（圆柱兜底：二维杯口拟合圆估直径、
//    轮廓竖向跨度估高），标“估算”；2. 黄盒超框改成截断显示（等比缩小
//    到框内、标估算），不再直接压住备用路、清掉冻住的盒子；
// 3. 绿轮廓改画掩码真实边界（Moore-Neighbor 追踪），不再画凸包——
//    凸包会把把手内侧的凹处、杯底的角拉直桥接。

// MARK: - 物体模块本地单位（本地循环）

/// 物体模块自己的单位循环：厘米 → 米 → 英寸 → 英尺。
enum ObjectUnit: String, CaseIterable, Equatable {
    case cm, m, inch, foot

    var label: String {
        switch self {
        case .cm: return "厘米"
        case .m: return "米"
        case .inch: return "英寸"
        case .foot: return "英尺"
        }
    }

    func next() -> ObjectUnit {
        switch self {
        case .cm: return .m
        case .m: return .inch
        case .inch: return .foot
        case .foot: return .cm
        }
    }

    /// 长度格式化（米 → 当前单位）。
    func format(meters: Float) -> String {
        switch self {
        case .cm: return String(format: "%.1f 厘米", meters * 100)
        case .m: return String(format: "%.2f 米", meters)
        case .inch: return String(format: "%.1f 英寸", meters * 39.3701)
        case .foot: return String(format: "%.2f 英尺", meters * 3.28084)
        }
    }
}

/// 体积一律按 m³ 显示（方案示例：0.1836 m³），太小才用 cm³。
func formatObjectVolume(cubicMeters: Float) -> String {
    if cubicMeters >= 0.001 {
        return String(format: "体积 %.4f m³", cubicMeters)
    }
    return String(format: "体积 %.0f cm³", cubicMeters * 1_000_000)
}

// MARK: - 六个面

enum ObjectFace: String, CaseIterable, Hashable {
    case top, bottom, front, back, left, right

    var label: String {
        switch self {
        case .top: return "顶面"
        case .bottom: return "底面"
        case .front: return "正面"
        case .back: return "背面"
        case .left: return "左侧面"
        case .right: return "右侧面"
        }
    }
}

/// 六面置信度（0–1）：每面按落到该面的点云数量算（30 个点以上算满）。
/// 不是测量准确率，只是“这面有没有扫到”的覆盖度。
struct FaceConfidence {
    var top: Float = 0
    var bottom: Float = 0
    var front: Float = 0
    var back: Float = 0
    var left: Float = 0
    var right: Float = 0

    static let empty = FaceConfidence()

    func confidence(for face: ObjectFace) -> Float {
        switch face {
        case .top: return top
        case .bottom: return bottom
        case .front: return front
        case .back: return back
        case .left: return left
        case .right: return right
        }
    }

    /// 置信度 <0.35 的面算“没扫到”，画虚线估算边。
    var estimatedFaces: Set<ObjectFace> {
        var out = Set<ObjectFace>()
        for face in ObjectFace.allCases where confidence(for: face) < 0.35 {
            out.insert(face)
        }
        return out
    }
}

/// 点云按离哪个面最近，给六个面计分；底面有支撑平面推定时至少 0.9。
/// 纯函数，可测试。
func faceConfidences(points: [ArPoint], cuboid: DetectedCuboid, supportBottom: Bool) -> FaceConfidence {
    guard let h = cuboid.heightMeters, let w = cuboid.widthMeters, let d = cuboid.depthMeters else {
        return .empty
    }
    var counts: [ObjectFace: Int] = [:]
    let halfH = max(h / 2, 0.001), halfW = max(w / 2, 0.001), halfD = max(d / 2, 0.001)
    for p in points {
        let o = p - cuboid.center
        let x = simd_dot(o, cuboid.axisA) / halfW
        let y = simd_dot(o, cuboid.up) / halfH
        let z = simd_dot(o, cuboid.axisB) / halfD
        let ax = abs(x), ay = abs(y), az = abs(z)
        if ay >= ax && ay >= az {
            counts[y > 0 ? .top : .bottom, default: 0] += 1
        } else if ax >= az {
            counts[x > 0 ? .right : .left, default: 0] += 1
        } else {
            counts[z > 0 ? .front : .back, default: 0] += 1
        }
    }
    func conf(_ n: Int) -> Float { min(1, Float(n) / 30) }
    var out = FaceConfidence(
        top: conf(counts[.top] ?? 0), bottom: conf(counts[.bottom] ?? 0),
        front: conf(counts[.front] ?? 0), back: conf(counts[.back] ?? 0),
        left: conf(counts[.left] ?? 0), right: conf(counts[.right] ?? 0))
    if supportBottom {
        out.bottom = max(out.bottom, 0.9)
    }
    return out
}

// MARK: - 凸包 + 旋转卡尺（重力约束 OBB 的水平部分）

/// 二维凸包（Andrew 单调链）：去重、按 x 再 y 排序，上下链各一遍。
/// 共线中间点去掉（叉积 ≤0 就弹）。纯函数，可测试。
func convexHull2D(_ points: [SIMD2<Float>]) -> [SIMD2<Float>] {
    let pts = Array(Set(points)).sorted { $0.x < $1.x || ($0.x == $1.x && $0.y < $1.y) }
    guard pts.count > 2 else { return pts }
    func cross(_ o: SIMD2<Float>, _ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float {
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    }
    var lower: [SIMD2<Float>] = []
    for p in pts {
        while lower.count >= 2 && cross(lower[lower.count - 2], lower[lower.count - 1], p) <= 0 {
            lower.removeLast()
        }
        lower.append(p)
    }
    var upper: [SIMD2<Float>] = []
    for p in pts.reversed() {
        while upper.count >= 2 && cross(upper[upper.count - 2], upper[upper.count - 1], p) <= 0 {
            upper.removeLast()
        }
        upper.append(p)
    }
    lower.removeLast()
    upper.removeLast()
    return lower + upper
}

struct MinAreaRect {
    let center: SIMD2<Float>
    /// 较长边的方向（单位向量）。
    let axisA: SIMD2<Float>
    /// 较短边的方向（与 axisA 垂直）。
    let axisB: SIMD2<Float>
    let length: Float
    let width: Float
}

/// 旋转卡尺最小面积矩形：每条凸包边当一个候选方向，把全部点投影到
/// 该方向及其垂线方向上求面积，取最小。纯函数，可测试。
func minAreaRect(_ hull: [SIMD2<Float>]) -> MinAreaRect? {
    guard hull.count >= 3 else { return nil }
    var best: MinAreaRect?
    var bestArea = Float.greatestFiniteMagnitude
    for i in hull.indices {
        let a = hull[i], b = hull[(i + 1) % hull.count]
        let edge = b - a
        guard simd_length(edge) > 1e-6 else { continue }
        let u = simd_normalize(edge)
        let v = SIMD2<Float>(-u.y, u.x)
        var minU = Float.greatestFiniteMagnitude, maxU = -Float.greatestFiniteMagnitude
        var minV = Float.greatestFiniteMagnitude, maxV = -Float.greatestFiniteMagnitude
        for p in hull {
            let pu = simd_dot(p, u), pv = simd_dot(p, v)
            minU = min(minU, pu); maxU = max(maxU, pu)
            minV = min(minV, pv); maxV = max(maxV, pv)
        }
        let lenU = maxU - minU, lenV = maxV - minV
        let area = lenU * lenV
        guard area < bestArea else { continue }
        bestArea = area
        let c = u * ((minU + maxU) / 2) + v * ((minV + maxV) / 2)
        if lenU >= lenV {
            best = MinAreaRect(center: c, axisA: u, axisB: v, length: lenU, width: lenV)
        } else {
            best = MinAreaRect(center: c, axisA: v, axisB: u, length: lenV, width: lenU)
        }
    }
    return best
}

// MARK: - 体素累积（点云融合）

struct VoxelKey: Hashable {
    let x: Int
    let y: Int
    let z: Int
}

/// 体素哈希累积点云：同一体素内的点取均值，多角度扫同一处不重复占
/// 内存；上限 20000 个体素，满了不再收新体素。纯逻辑，可测试。
struct VoxelAccumulator {
    /// 体素边长（米）。方案区间 3–10mm：近处 5mm、远处 10mm。
    var voxelSize: Float = 0.01
    static let maxVoxels = 20000

    private(set) var voxels: [VoxelKey: ArPoint] = [:]
    private var counts: [VoxelKey: Int] = [:]

    var count: Int { voxels.count }
    var points: [ArPoint] { Array(voxels.values) }

    static func voxelSize(forDistance meters: Float) -> Float {
        meters < 0.8 ? 0.005 : 0.01
    }

    func key(for p: ArPoint) -> VoxelKey {
        VoxelKey(
            x: Int(floor(p.x / voxelSize)),
            y: Int(floor(p.y / voxelSize)),
            z: Int(floor(p.z / voxelSize)))
    }

    mutating func insert(_ p: ArPoint) {
        let k = key(for: p)
        if let old = voxels[k], let n = counts[k] {
            voxels[k] = (old * Float(n) + p) / Float(n + 1)
            counts[k] = n + 1
        } else {
            guard voxels.count < Self.maxVoxels else { return }
            voxels[k] = p
            counts[k] = 1
        }
    }

    mutating func insert(contentsOf points: [ArPoint]) {
        for p in points { insert(p) }
    }

    mutating func clear() {
        voxels.removeAll()
        counts.removeAll()
    }

    /// 孤立噪点去除：删掉 26 邻域里没有任何邻居体素的单点体素。
    /// 椅腿、杯把手是连续的体素柱，邻域里有邻居，不会被删。
    mutating func pruneIsolated() {
        let keys = Set(voxels.keys)
        voxels = voxels.filter { (k, _) in
            for dx in -1...1 {
                for dy in -1...1 {
                    for dz in -1...1 {
                        if dx == 0 && dy == 0 && dz == 0 { continue }
                        if keys.contains(VoxelKey(x: k.x + dx, y: k.y + dy, z: k.z + dz)) {
                            return true
                        }
                    }
                }
            }
            return false
        }
        counts = counts.filter { voxels[$0.key] != nil }
    }
}

// MARK: 折线简化（轮廓线拼长方体备用路用，构建 16 原样保留）

/// 折线简化（Douglas–Peucker）：轮廓点太多时压成少数几个拐点，
/// 相邻拐点连起来就是边缘线。tolerance 用屏幕点数。纯函数，可测试。
func simplifyPolyline(_ points: [CGPoint], tolerance: CGFloat) -> [CGPoint] {
    guard points.count > 2, tolerance > 0 else { return points }
    var keep = [Bool](repeating: false, count: points.count)
    keep[0] = true
    keep[points.count - 1] = true
    var stack = [(0, points.count - 1)]
    while let (first, last) = stack.popLast() {
        guard last - first > 1 else { continue }
        let a = points[first], b = points[last]
        let dx = b.x - a.x, dy = b.y - a.y
        let len = hypot(dx, dy)
        var maxDist: CGFloat = 0
        var maxIndex = first
        for i in (first + 1)..<last {
            let p = points[i]
            let dist: CGFloat
            if len < 1e-9 {
                dist = hypot(p.x - a.x, p.y - a.y)
            } else {
                dist = abs(dy * p.x - dx * p.y + b.x * a.y - b.y * a.x) / len
            }
            if dist > maxDist {
                maxDist = dist
                maxIndex = i
            }
        }
        if maxDist > tolerance {
            keep[maxIndex] = true
            stack.append((first, maxIndex))
            stack.append((maxIndex, last))
        }
    }
    return points.enumerated().compactMap { keep[$0.offset] ? $0.element : nil }
}

/// 闭合轮廓点转边缘线段：简化后相邻拐点连线（含首尾相连），
/// 太短的（<8pt）不要。纯函数，可测试。
func contourSegments(_ points: [CGPoint], tolerance: CGFloat = 4, minLengthPoints: CGFloat = 8) -> [(CGPoint, CGPoint)] {
    let simplified = simplifyPolyline(points, tolerance: tolerance)
    guard simplified.count >= 2 else { return [] }
    var segments: [(CGPoint, CGPoint)] = []
    for i in simplified.indices {
        let from = simplified[i]
        let to = simplified[(i + 1) % simplified.count]
        if hypot(to.x - from.x, to.y - from.y) >= minLengthPoints {
            segments.append((from, to))
        }
    }
    return segments
}

// MARK: 三个主方向（轮廓线拼长方体备用路用，构建 16 原样保留）

/// 物体的三个主方向：up（竖直 = 高）、axisA（正面横向 = 宽）、
/// axisB（深度方向，与 up、axisA 正交）。
struct ObjectAxes {
    let up: ArPoint
    let axisA: ArPoint
    let axisB: ArPoint
}

/// 方向分组容差：线段方向与主方向夹角 ≤15° 归入该组。
let kObjectDirectionToleranceDegrees = 15.0

/// 定三个主方向：up 取世界竖直 (0,1,0)；axisA 取正面法线的水平垂直
/// 方向（正面横向）；axisB = up × axisA（深度方向）。
/// 正面法线拿不到时，axisA 取最长水平线段的方向；再没有就取相机
/// 朝向的水平垂直方向（调用方给 fallbackForward，朝向相机前方）。
func computeObjectAxes(
    frontNormal: ArPoint?,
    segments: [ArSegment],
    fallbackForward: ArPoint
) -> ObjectAxes {
    let up = SIMD3<Float>(0, 1, 0)
    var axisA: ArPoint?
    if let frontNormal {
        // 正面法线去掉竖直分量，剩下的水平方向就是正面朝向；
        // axisA 与它垂直（沿正面横向）。
        let horizontal = SIMD3<Float>(frontNormal.x, 0, frontNormal.z)
        if simd_length(horizontal) > 0.2 {
            axisA = simd_cross(up, horizontal).normalized
        }
    }
    if axisA == nil {
        // 最长水平线段的方向（与竖直夹角 >75° 才算水平）。
        var longest: ArSegment?
        var longestLen: Float = 0
        for s in segments {
            let dir = (s.to - s.from).normalized
            let angleToUp = angleBetween(dir, up)
            guard angleToUp > 75 && angleToUp < 105 else { continue }
            let len = simd_length(s.to - s.from)
            if len > longestLen {
                longestLen = len
                longest = s
            }
        }
        if let longest {
            let dir = (longest.to - longest.from).normalized
            let horizontal = SIMD3<Float>(dir.x, 0, dir.z)
            if simd_length(horizontal) > 1e-6 {
                axisA = horizontal.normalized
            }
        }
    }
    if axisA == nil {
        let forward = SIMD3<Float>(fallbackForward.x, 0, fallbackForward.z)
        axisA = simd_length(forward) > 1e-6
            ? simd_cross(up, forward).normalized
            : SIMD3<Float>(1, 0, 0)
    }
    let a = axisA!
    let b = simd_cross(up, a).normalized
    return ObjectAxes(up: up, axisA: a, axisB: b)
}

/// 按三个主方向给 3D 线段分组：线段方向与主方向夹角 ≤15° 归入该组；
/// 哪个都不贴的丢掉（斜线、噪声）。
func groupSegmentsByDirection(
    _ segments: [ArSegment],
    axes: ObjectAxes,
    toleranceDegrees: Double = kObjectDirectionToleranceDegrees
) -> (vertical: [ArSegment], axisA: [ArSegment], axisB: [ArSegment]) {
    var vertical: [ArSegment] = []
    var axisA: [ArSegment] = []
    var axisB: [ArSegment] = []
    for s in segments {
        let dir = (s.to - s.from).normalized
        func angleTo(_ axis: ArPoint) -> Double {
            let angle = angleBetween(dir, axis)
            return min(angle, 180 - angle)
        }
        let angles = [
            (angleTo(axes.up), 0),
            (angleTo(axes.axisA), 1),
            (angleTo(axes.axisB), 2),
        ]
        let best = angles.min(by: { $0.0 < $1.0 })!
        guard best.0 <= toleranceDegrees else { continue }
        switch best.1 {
        case 0: vertical.append(s)
        case 1: axisA.append(s)
        default: axisB.append(s)
        }
    }
    return (vertical, axisA, axisB)
}

/// 一组线段沿某个方向轴的跨度（米）：端点投影到轴上，取最大减最小。
/// 空组返回 nil。
func axisExtent(segments: [ArSegment], axis: ArPoint) -> Float? {
    guard !segments.isEmpty else { return nil }
    let a = axis.normalized
    var minValue = Float.greatestFiniteMagnitude
    var maxValue = -Float.greatestFiniteMagnitude
    for s in segments {
        for p in [s.from, s.to] {
            let t = simd_dot(p, a)
            minValue = min(minValue, t)
            maxValue = max(maxValue, t)
        }
    }
    return maxValue - minValue
}

// MARK: 长方体

/// 长方体从哪条路来的：掩码点云 OBB 主路 / 轮廓线拼备用路 / 手动调整 /
/// 轮廓兜底估算（构建 24：深度不可靠时用轮廓外接框反推，标“估算”）。
enum CuboidSource: Equatable {
    case maskOBB
    case lineFallback
    case manual
    case outlineEstimate
}

/// 手动调整改哪个维。
enum CuboidDimension {
    case height, width, depth
}

/// 长方体测量结果：三个数都可能缺（没看到那个方向的线）。
/// 缺的数界面显示“斜一点拍才能量”，绝不编数。
/// 整体太小（三个数里最大的 <5cm）时整个物体不认，返回 nil。
struct DetectedCuboid {
    let center: ArPoint
    let up: ArPoint
    let axisA: ArPoint
    let axisB: ArPoint
    let heightMeters: Float?
    let widthMeters: Float?
    let depthMeters: Float?
    /// 六面置信度（OBB 主路填，线拼备用路为空）。
    var faceConfidence: FaceConfidence = .empty
    /// 没扫到的面（置信度 <0.35）：这些面上的边画虚线、标“估算”。
    var estimatedFaces: Set<ObjectFace> = []
    let source: CuboidSource

    var maxDimensionMeters: Float {
        [heightMeters, widthMeters, depthMeters].compactMap { $0 }.max() ?? 0
    }

    var isComplete: Bool {
        heightMeters != nil && widthMeters != nil && depthMeters != nil
    }

    /// 外包体积（m³）：三个数齐了才算。
    var volumeCubicMeters: Float? {
        guard let h = heightMeters, let w = widthMeters, let d = depthMeters else { return nil }
        return h * w * d
    }

    /// 停留键：中心 + 三个数取整到厘米。
    var dwellKey: String {
        let dims = [heightMeters, widthMeters, depthMeters]
            .map { $0.map { String(format: "%.2f", $0) } ?? "-" }
            .joined(separator: "|")
        return String(format: "%.2f,%.2f,%.2f|%@", center.x, center.y, center.z, dims)
    }

    /// 同一个长方体吗：中心差 ≤ 容差且各维差 ≤ 容差（缺失状态也要一致）。
    func isSameAs(_ other: DetectedCuboid, tolerance: Float = kAutoDetectMatchMeters) -> Bool {
        guard center.distance(to: other.center) <= tolerance else { return false }
        for (a, b) in [(heightMeters, other.heightMeters), (widthMeters, other.widthMeters), (depthMeters, other.depthMeters)] {
            switch (a, b) {
            case (nil, nil): continue
            case let (x?, y?): guard abs(x - y) <= tolerance else { return false }
            default: return false
            }
        }
        return true
    }

    /// 手动调整：某维 ±1cm（步进），中心不动，来源记手动。
    func withAdjusted(dimension: CuboidDimension, delta: Float) -> DetectedCuboid {
        let h: Float?
        let w: Float?
        let d: Float?
        switch dimension {
        case .height:
            h = max(0.01, (heightMeters ?? 0) + delta); w = widthMeters; d = depthMeters
        case .width:
            h = heightMeters; w = max(0.01, (widthMeters ?? 0) + delta); d = depthMeters
        case .depth:
            h = heightMeters; w = widthMeters; d = max(0.01, (depthMeters ?? 0) + delta)
        }
        return DetectedCuboid(
            center: center, up: up, axisA: axisA, axisB: axisB,
            heightMeters: h, widthMeters: w, depthMeters: d,
            faceConfidence: faceConfidence, estimatedFaces: estimatedFaces, source: .manual)
    }

    /// 8 个角点：y=高，x=宽（axisA），z=深（axisB）。
    func corners() -> [ArPoint] {
        let h = (heightMeters ?? 0) / 2
        let w = (widthMeters ?? 0) / 2
        let d = (depthMeters ?? 0) / 2
        func corner(_ sy: Float, _ sx: Float, _ sz: Float) -> ArPoint {
            center + up * (sy * h) + axisA * (sx * w) + axisB * (sz * d)
        }
        return [
            corner(-1, -1, -1), corner(-1, -1, 1),
            corner(-1, 1, -1), corner(-1, 1, 1),
            corner(1, -1, -1), corner(1, -1, 1),
            corner(1, 1, -1), corner(1, 1, 1),
        ]
    }

    /// 线框边：缺失的维按 0 算，只画能量到的面（正对着拍只有高×宽
    /// 的正面；斜着拍三面全有时画完整 12 条边）。
    func wireframeEdges() -> [(from: ArPoint, to: ArPoint)] {
        wireframeEdgesWithEstimate().map { ($0.from, $0.to) }
    }

    /// 线框边 + 该边是不是估算边：边两边的面都没扫到（置信度 <0.35）
    /// 时才算估算边；只要有一边的面扫到了，边的位置就是实测的。
    /// 边表沿用旧版 wireframeEdges 的画法（12 条边各画一次，正对着拍
    /// 只画高×宽那面 4 条边）：前面 4 条、左右侧面各 3 条（与前面共
    /// 用的竖边不重复画）、三面全有时补前面顶底 2 条。
    /// 12 条边按角点下标：0:(−,−,−) 1:(−,−,+) 2:(−,+,−) 3:(−,+,+)
    /// 4:(+,−,−) 5:(+,−,+) 6:(+,+,−) 7:(+,+,+)。
    func wireframeEdgesWithEstimate() -> [(from: ArPoint, to: ArPoint, estimated: Bool)] {
        let c = corners()
        // 每条边 + 它两边的面。
        let faceEdges: [(Int, Int, ObjectFace, ObjectFace)] = [
            (0, 2, .back, .bottom), (2, 6, .back, .right),
            (6, 4, .back, .top), (4, 0, .back, .left),
        ]
        let sideEdges: [(Int, Int, ObjectFace, ObjectFace)] = [
            (0, 1, .left, .bottom), (1, 5, .left, .front), (5, 4, .left, .top),
        ]
        let otherSideEdges: [(Int, Int, ObjectFace, ObjectFace)] = [
            (2, 3, .right, .bottom), (3, 7, .right, .front), (7, 6, .right, .top),
        ]
        let frontEdges: [(Int, Int, ObjectFace, ObjectFace)] = [
            (1, 3, .front, .bottom), (5, 7, .front, .top),
        ]
        var list: [(Int, Int, ObjectFace, ObjectFace)] = []
        // 前面（高×宽）：宽和高都已知时画。
        if widthMeters != nil, heightMeters != nil {
            list += faceEdges
        }
        // 侧面（高×深）：深和高都已知时画；右面还要宽已知。
        if depthMeters != nil, heightMeters != nil {
            list += sideEdges
            if widthMeters != nil {
                list += otherSideEdges
            }
        }
        // 前面顶底连线：三面全有时补齐。
        if isComplete {
            list += frontEdges
        }
        return list.map { (a, b, f1, f2) in
            let estimated = estimatedFaces.contains(f1) && estimatedFaces.contains(f2)
            return (c[a], c[b], estimated)
        }
    }
}

/// 三个截面拼长方体（备用路）：每组线段沿各自方向轴的跨度就是那个
/// 维度的长度。某组没有线、或跨度 <1cm，那个数记缺（不硬编）；三个数
/// 里最大的 <5cm 时整个物体不认，返回 nil。中心取三组端点的包围盒中心。
func assembleCuboid(
    vertical: [ArSegment], axisA: [ArSegment], axisB: [ArSegment], axes: ObjectAxes
) -> DetectedCuboid? {
    func dim(_ segments: [ArSegment], _ axis: ArPoint) -> Float? {
        guard let extent = axisExtent(segments: segments, axis: axis), extent >= 0.01 else { return nil }
        return extent
    }
    let height = dim(vertical, axes.up)
    let width = dim(axisA, axes.axisA)
    let depth = dim(axisB, axes.axisB)
    guard height != nil || width != nil || depth != nil else { return nil }
    let maxDim = [height, width, depth].compactMap { $0 }.max() ?? 0
    guard maxDim >= kAutoDetectMinSizeMeters else { return nil }
    // 包围盒中心：三组端点在各自轴上的中点合成。
    let allPoints = (vertical + axisA + axisB).flatMap { [$0.from, $0.to] }
    func axisCenter(_ axis: ArPoint) -> Float {
        let ts = allPoints.map { simd_dot($0, axis.normalized) }
        guard let lo = ts.min(), let hi = ts.max() else { return 0 }
        return (lo + hi) / 2
    }
    // 参考点取端点质心，再沿各轴挪到包围盒中点。
    let centroid = allPoints.reduce(SIMD3<Float>(0, 0, 0), +) / Float(max(allPoints.count, 1))
    var center = centroid
    for (axis, _) in [(axes.up, height), (axes.axisA, width), (axes.axisB, depth)] {
        let a = axis.normalized
        let current = simd_dot(centroid, a)
        center += a * (axisCenter(a) - current)
    }
    return DetectedCuboid(
        center: center, up: axes.up, axisA: axes.axisA, axisB: axes.axisB,
        heightMeters: height, widthMeters: width, depthMeters: depth, source: .lineFallback
    )
}

/// 重力约束 OBB（主路）：点云投影到水平 XZ 平面 → 凸包 → 旋转卡尺
/// 最小面积矩形 → 顶底沿垂直方向延伸成盒。水平较长边为宽、较短边为深。
/// 底面贴支撑平面（桌面/地面）3cm 内时，底高用支撑平面推。
/// 点太少（<4）、高度 <1cm、最大维 <5cm 时不认，返回 nil。
/// 纯函数，可测试。
func assembleOBB(points: [ArPoint], supportBottomY: Float?) -> DetectedCuboid? {
    guard points.count >= 4 else { return nil }
    let xz = points.map { SIMD2<Float>($0.x, $0.z) }
    let hull = convexHull2D(xz)
    guard let rect = minAreaRect(hull) else { return nil }
    var minY = Float.greatestFiniteMagnitude
    var maxY = -Float.greatestFiniteMagnitude
    for p in points {
        minY = min(minY, p.y)
        maxY = max(maxY, p.y)
    }
    if let bottom = supportBottomY, abs(minY - bottom) <= 0.03 {
        minY = bottom
    }
    let height = maxY - minY
    guard height >= 0.01 else { return nil }
    let maxDim = max(rect.length, rect.width, height)
    guard maxDim >= kAutoDetectMinSizeMeters else { return nil }
    let axisA = SIMD3<Float>(rect.axisA.x, 0, rect.axisA.y).normalized
    let axisB = SIMD3<Float>(rect.axisB.x, 0, rect.axisB.y).normalized
    let center = SIMD3<Float>(rect.center.x, (minY + maxY) / 2, rect.center.y)
    var cuboid = DetectedCuboid(
        center: center, up: SIMD3<Float>(0, 1, 0), axisA: axisA, axisB: axisB,
        heightMeters: height, widthMeters: rect.length, depthMeters: rect.width,
        source: .maskOBB)
    let conf = faceConfidences(points: points, cuboid: cuboid, supportBottom: supportBottomY != nil)
    cuboid.faceConfidence = conf
    cuboid.estimatedFaces = conf.estimatedFaces
    return cuboid
}

// MARK: 圆柱（杯子）

/// 圆柱包围盒（杯子）：杯口圆直径 = 深度（单视角假设，界面上写明
/// “深按杯口直径算”，因为单视角看不到杯底前后）；高 = 杯身竖直
/// 线段的跨度。玻璃杯、亮面杯激光雷达测不准（深度置信度不够、
/// 取不到点）时，调用方根本拿不到圆，就不硬出数。
struct DetectedCylinder {
    let center: ArPoint
    let radius: Float
    let heightMeters: Float
    let up: ArPoint
    /// 估算圆柱（构建 24）：直径/高是二维拟合＋轮廓反推的，不是三维圆
    /// 实测的；界面标“估算”，停留键与实测圆柱区分开（免得估算值
    /// 顶掉实测值、或实测值顶不掉估算值）。
    var isEstimated: Bool = false

    var diameterMeters: Float { radius * 2 }
    /// 深度按杯口直径算（单视角假设）。
    var depthMeters: Float { diameterMeters }
    var areaSquareMeters: Double { Double.pi * Double(radius * radius) }
    /// 外包体积 πr²h（m³）。
    var volumeCubicMeters: Float { Float.pi * radius * radius * heightMeters }

    /// 停留键：圆心 + 半径 + 高取整到厘米；估算的后缀 E。
    var dwellKey: String {
        String(format: "%.2f,%.2f,%.2f|%.2f|%.2f%@", center.x, center.y, center.z, radius, heightMeters, isEstimated ? "E" : "")
    }

    func isSameAs(_ other: DetectedCylinder, tolerance: Float = kAutoDetectMatchMeters) -> Bool {
        center.distance(to: other.center) <= tolerance
            && abs(radius - other.radius) <= tolerance
            && abs(heightMeters - other.heightMeters) <= tolerance
    }
}

/// 杯口圆 + 杯身边线量圆柱：竖直线段里、水平方向离圆心轴 ≤ 直径的
/// 那些，沿 up 轴的跨度就是杯高。直径 ≥5cm、高 ≥3cm 才认。
func measureCylinder(
    circle: DetectedCircle, verticalSegments: [ArSegment], up: ArPoint
) -> DetectedCylinder? {
    guard circle.diameterMeters >= kAutoDetectMinSizeMeters else { return nil }
    let axis = up.normalized
    let near = verticalSegments.filter { s in
        let mid = s.from.midpoint(s.to)
        let offset = mid - circle.center
        let lateral = offset - simd_dot(offset, axis) * axis
        return simd_length(lateral) <= circle.diameterMeters
    }
    guard let height = axisExtent(segments: near, axis: axis), height >= 0.03 else { return nil }
    return DetectedCylinder(center: circle.center, radius: circle.radius, heightMeters: height, up: axis)
}

// MARK: - 构建 22：框选的纯逻辑（可测试）

/// 框选时每个掩码实例的统计：框内像素数 / 总像素数。
struct BoxInstanceStat {
    let id: UInt8
    let insideBox: Int
    let total: Int
}

/// 框内选目标：框内像素最多的实例胜出；平局取总像素多的那个；
/// 框里一个像素都没有时返回 nil（不回落到中央最大）。
/// 纯函数，可测试。
func chooseInstanceByBox(_ stats: [BoxInstanceStat]) -> UInt8? {
    stats
        .filter { $0.insideBox > 0 }
        .max(by: { $0.insideBox < $1.insideBox || ($0.insideBox == $1.insideBox && $0.total < $1.total) })?
        .id
}

/// 锁定后跟踪：已锁定三维中心投影到屏幕后，离它最近的实例质心
/// （掩码像素坐标），在 maxDistance 内才算同一个目标，否则 nil。
/// 纯函数，可测试。
func chooseInstanceNearLockedCenter(
    _ candidates: [(id: UInt8, centerX: Float, centerY: Float)],
    locked: SIMD2<Float>, maxDistance: Float
) -> UInt8? {
    var best: UInt8?
    var bestDist = maxDistance
    for c in candidates {
        let d = hypot(c.centerX - locked.x, c.centerY - locked.y)
        if d < bestDist {
            bestDist = d
            best = c.id
        }
    }
    return best
}

func medianFloat(_ values: [Float]) -> Float? {
    guard !values.isEmpty else { return nil }
    let sorted = values.sorted()
    let mid = sorted.count / 2
    if sorted.count % 2 == 1 { return sorted[mid] }
    return (sorted[mid - 1] + sorted[mid]) / 2
}

/// 最近几个候选盒子的中值盒：中心各分量取中值，各维取中值；
/// 轴向/置信度/来源取最新候选的；最新候选缺失的维不编数，仍记缺。
/// 纯函数，可测试。
func medianCuboid(of candidates: [DetectedCuboid]) -> DetectedCuboid? {
    guard let latest = candidates.last else { return nil }
    func medianCenter() -> ArPoint {
        ArPoint(
            medianFloat(candidates.map { $0.center.x }) ?? latest.center.x,
            medianFloat(candidates.map { $0.center.y }) ?? latest.center.y,
            medianFloat(candidates.map { $0.center.z }) ?? latest.center.z)
    }
    func medianDim(_ keyPath: KeyPath<DetectedCuboid, Float?>) -> Float? {
        guard latest[keyPath: keyPath] != nil else { return nil }
        return medianFloat(candidates.compactMap { $0[keyPath: keyPath] })
    }
    return DetectedCuboid(
        center: medianCenter(), up: latest.up, axisA: latest.axisA, axisB: latest.axisB,
        heightMeters: medianDim(\.heightMeters),
        widthMeters: medianDim(\.widthMeters),
        depthMeters: medianDim(\.depthMeters),
        faceConfidence: latest.faceConfidence,
        estimatedFaces: latest.estimatedFaces, source: latest.source)
}

// MARK: - 构建 23：离群截尾 + 黄盒不出绿框（纯逻辑，可测试）
//
// 构建 22 截图的教训：绿轮廓（当前帧掩码）基本框住了棉签盒，但黄盒
// 宽 37.5cm、深 28.0cm，横跨整张桌子。黄盒来自体素累积点云的 OBB，
// 是多帧累积的最大外包，不是当前帧轮廓。污染已查实三处（见
// ObjectMeasureView 的 evaluate / gateRectForFrame /
// runForegroundSegmentation）：①累积器只进不出，背景/桌面点一旦进
// 来就永久留下，凸包极值点决定尺寸；②锁定后门控从当前盒子 8 个角
// 点投影算，盒子大了门跟着大，自证循环；③半透明盒体激光穿透到
// 桌面，中位深度 ±0.5m 的粗筛拦不住。下面三个纯函数就是修这三处
// 的判断本身，真正的投影/累积动作在 View 里。

/// 离群截尾：以锁定三维中心为基准，删掉离中心过远的点（桌面/背景
/// 点）。阈值按中位距离 + 中位绝对偏差（MAD）自适应：
/// max(中位距离 + 3×MAD, 中位距离 + 0.08m, 1.5×中位距离)。
/// 只用“3×中位距离”太松：棉签盒点中位距离 0.064m 时阈值 0.19m，
/// 0.166m 外的桌面点截不掉，OBB 仍宽 0.32m（构建 23 首轮云端测试
/// 抓到的真失败）。MAD 项让阈值跟上点云自身的离散程度：盒子点
/// 集中（MAD 约 0.013m）时阈值约 0.144m，桌面点全删；合法长条
/// 物体（点沿 0.4m 长 spread，中位距离约 0.1m、MAD 约 0.05m）
/// 阈值约 0.25m，端点全留。点太少（<8）不截，免得把刚锁定的小
/// 目标截没。纯函数，可测试。
func trimOutlierPoints(_ points: [ArPoint], center: ArPoint) -> [ArPoint] {
    guard points.count >= 8 else { return points }
    let distances = points.map { simd_distance($0, center) }
    guard let median = medianFloat(distances), median > 0 else { return points }
    let mad = medianFloat(distances.map { abs($0 - median) }) ?? 0
    let threshold = max(median + 3 * mad, median + 0.08, 1.5 * median)
    return points.filter { simd_distance($0, center) <= threshold }
}

/// 某帧点云的中心离锁定三维中心跳变过大（>0.3m），说明这帧认到
/// 的已不是锁定目标，那帧点不进累积器。没锁定时永远接受。
/// 纯函数，可测试。
func frameCentroidAcceptable(frameCentroid: ArPoint, lockedCenter: ArPoint?, maxJump: Float = 0.3) -> Bool {
    guard let lockedCenter else { return true }
    return simd_distance(frameCentroid, lockedCenter) <= maxJump
}

/// 一组屏幕点的外接矩形；空数组返回 nil。纯函数，可测试。
func boundingRect(of points: [CGPoint]) -> CGRect? {
    guard let first = points.first else { return nil }
    var rect = CGRect(x: first.x, y: first.y, width: 0, height: 0)
    for p in points.dropFirst() {
        rect = rect.union(CGRect(x: p.x, y: p.y, width: 0, height: 0))
    }
    return rect
}

/// 黄盒投影是否落在绿框内：8 个角点投影的外接矩形，须整个落在
/// 绿框里（留 tolerance 点容差，抵投影抖动）。任一边超了就是错，
/// 不许显示。纯函数，可测试。
func projectedBoxFitsWithin(_ projectedCorners: [CGPoint], allowed: CGRect, tolerance: CGFloat = 6) -> Bool {
    guard let box = boundingRect(of: projectedCorners) else { return false }
    return allowed.insetBy(dx: -tolerance, dy: -tolerance).contains(box)
}

/// 绿框范围（构建 23 硬约束的基准）：锁定时的框和锁定轮廓外接框
/// 取更紧的那个（交集）；两者都没给返回 nil（不约束，走老路）。
/// 交集退化（空、或任一边 <24pt，说明手机动得太多、旧框已过期）
/// 时回落到轮廓外接框——轮廓是当前帧的证据，旧框是锁定那一刻的
/// 证据，不能让过期旧框把跟上来的目标勒死。纯函数，可测试。
func allowedSelectionRect(lockedBox: CGRect?, outlineBox: CGRect?) -> CGRect? {
    switch (lockedBox, outlineBox) {
    case (nil, nil):
        return nil
    case (let box?, nil):
        return box
    case (nil, let outline?):
        return outline
    case (let box?, let outline?):
        let inter = box.intersection(outline)
        if inter.isNull || inter.isEmpty || inter.width < 24 || inter.height < 24 {
            return outline
        }
        return inter
    }
}

// MARK: - 构建 24：轮廓兜底尺寸 + 黄盒截断显示 + 真实边界追踪（纯逻辑，可测试）
//
// 构建 23 截图的教训变了：从“黄盒太大”变成“没有尺寸”——反光黑杯子，
// 绿轮廓正确沿杯身勾了一圈，但黄盒和尺寸数字全没了。原因是构建 23
// 的硬约束“超框就直接不出”：OBB 修不好就 nil、备用路压住 1 秒、
// 冻住的盒子清掉，宁可不出也不出一错的，结果深度不可靠的目标直接
// 零尺寸。构建 24 改成：有轮廓就得有尺寸，宁可标“估算”，不要零尺寸；
// 黄盒超框改成截断显示，不再直接隐藏。绿轮廓同时改画真实边界：
// 构建 22/23 的轮廓是掩码边界的凸包，凸包只连最外面的点、直线拉过去，
// 杯子把手内侧的凹处、杯底的角都被拉直桥接，看起来不是杯子的真外形。

/// 轮廓兜底长方体：锁定后绿轮廓已画出、但 OBB/圆柱都没出来时，用轮廓
/// 外接框四个角在该处深度上反投影的世界点，沿正面横向（axisA）和竖直
/// （up）的跨度当宽和高；深看不见，不编数，记缺。来源记 outlineEstimate、
/// 六面全标估算，界面画虚线边、标“估算”。最大维 <5cm 时不认，返回 nil。
/// 注意：单视角下轮廓竖向跨度会把深度分量也算进高里（俯视时更明显），
/// 高是估算、可能偏大，误差来源要向用户说清。纯函数，可测试。
func estimatedCuboidFromOutline(
    corners: [ArPoint], center: ArPoint, axisA: ArPoint, axisB: ArPoint
) -> DetectedCuboid? {
    guard corners.count >= 4 else { return nil }
    let a = axisA.normalized, up = SIMD3<Float>(0, 1, 0)
    // axisB 不参与宽/高换算（深记缺），只留着定盒子的朝向。
    var minA = Float.greatestFiniteMagnitude, maxA = -Float.greatestFiniteMagnitude
    var minU = Float.greatestFiniteMagnitude, maxU = -Float.greatestFiniteMagnitude
    for p in corners {
        let pa = simd_dot(p - center, a)
        let pu = simd_dot(p - center, up)
        minA = min(minA, pa); maxA = max(maxA, pa)
        minU = min(minU, pu); maxU = max(maxU, pu)
    }
    let width = maxA - minA, height = maxU - minU
    guard width > 0, height > 0, max(width, height) >= kAutoDetectMinSizeMeters else { return nil }
    return DetectedCuboid(
        center: center, up: up, axisA: a, axisB: axisB.normalized,
        heightMeters: height, widthMeters: width, depthMeters: nil,
        faceConfidence: .empty, estimatedFaces: Set(ObjectFace.allCases), source: .outlineEstimate)
}

/// 圆柱兜底直径：杯口圆心与圆周点的三维距离就是半径（两点已在该处深度
/// 上反投影过），直径 = 2×半径；直径 <5cm 不认，返回 nil。纯函数，可测试。
func estimatedCylinderDiameter(center: ArPoint, rim: ArPoint) -> Float? {
    let diameter = simd_distance(center, rim) * 2
    guard diameter >= kAutoDetectMinSizeMeters else { return nil }
    return diameter
}

/// 黄盒截断显示的等比缩放：投影外接矩形超绿框时，把盒子按中心等比缩小，
/// 直到投影框整个落进绿框；中心本身在绿框外、或要缩到 5% 以下时返回 nil
/// （缩了也没意义，不如不出）。已在框里时返回 1（不用缩）。纯函数，可测试。
func clippedCuboidScale(projectedRect: CGRect, allowed: CGRect) -> CGFloat? {
    let cx = projectedRect.midX, cy = projectedRect.midY
    guard allowed.contains(CGPoint(x: cx, y: cy)) else { return nil }
    let halfW = projectedRect.width / 2, halfH = projectedRect.height / 2
    guard halfW > 0, halfH > 0 else { return nil }
    let scaleX = min(cx - allowed.minX, allowed.maxX - cx) / halfW
    let scaleY = min(cy - allowed.minY, allowed.maxY - cy) / halfH
    let scale = min(1, scaleX, scaleY)
    guard scale > 0.05 else { return nil }
    return scale
}

/// 按缩放比把长方体等比缩小（缺失的维仍记缺），来源改记 outlineEstimate、
/// 六面全标估算——截断后的盒子是估算，不是实测。纯函数，可测试。
func clippedCuboid(_ cuboid: DetectedCuboid, scale: CGFloat) -> DetectedCuboid {
    let s = Float(scale)
    return DetectedCuboid(
        center: cuboid.center, up: cuboid.up, axisA: cuboid.axisA, axisB: cuboid.axisB,
        heightMeters: cuboid.heightMeters.map { $0 * s },
        widthMeters: cuboid.widthMeters.map { $0 * s },
        depthMeters: cuboid.depthMeters.map { $0 * s },
        faceConfidence: cuboid.faceConfidence, estimatedFaces: Set(ObjectFace.allCases), source: .outlineEstimate)
}

/// 最大连通域（8 连通）：掩码里可能有孤立噪点，轮廓只跟最大的那块走，
/// 不然起点落在噪点上，勾出来的就是噪点的小圈。纯函数，可测试。
func largestConnectedComponent(_ points: Set<SIMD2<Int>>) -> Set<SIMD2<Int>> {
    let neighbors = [SIMD2<Int>(1, 0), SIMD2<Int>(-1, 0), SIMD2<Int>(0, 1), SIMD2<Int>(0, -1),
                     SIMD2<Int>(1, 1), SIMD2<Int>(1, -1), SIMD2<Int>(-1, 1), SIMD2<Int>(-1, -1)]
    var remaining = points
    var best: Set<SIMD2<Int>> = []
    while let seed = remaining.first {
        var component: Set<SIMD2<Int>> = [seed]
        var queue = [seed]
        remaining.remove(seed)
        var head = 0
        while head < queue.count {
            let p = queue[head]
            head += 1
            for d in neighbors {
                // 整数 SIMD 向量没有 +（会报 checked arithmetic 不可用），用 &+。
                let n = p &+ d
                if remaining.contains(n) {
                    remaining.remove(n)
                    component.insert(n)
                    queue.append(n)
                }
            }
        }
        if component.count > best.count { best = component }
    }
    return best
}

/// 有序边界追踪（Moore-Neighbor）：在粗网格上沿前景区域外边界走一圈，
/// 返回按邻接顺序的网格点（首尾相连画一圈）。凸包只连最外面的点、直线
/// 拉过去，会把把手内侧的凹处、杯底的角拉直桥接；真实边界跟着凹处走。
/// 起点是最上面一行里最左边的点（它的西边一定是背景）；每步从回溯方向
/// 的下一个顺时针方向开始找，第一个前景邻格就是下一个轮廓点；回到起点
/// 本身不追加、继续走，直到回到起点、且下一步就是轮廓第二个点，才算
/// 走完一圈。步数有上限，防死循环。纯函数，可测试。
func traceBoundaryGrid(inside: Set<SIMD2<Int>>) -> [SIMD2<Int>] {
    let main = largestConnectedComponent(inside)
    guard !main.isEmpty else { return [] }
    guard let start = main.min(by: { $0.y < $1.y || ($0.y == $1.y && $0.x < $1.x) }) else { return [] }
    // 8 个方向，y 朝下，顺时针：北、东北、东、东南、南、西南、西、西北。
    let dirs = [SIMD2<Int>(0, -1), SIMD2<Int>(1, -1), SIMD2<Int>(1, 0), SIMD2<Int>(1, 1),
                SIMD2<Int>(0, 1), SIMD2<Int>(-1, 1), SIMD2<Int>(-1, 0), SIMD2<Int>(-1, -1)]
    func dirIndex(from: SIMD2<Int>, to: SIMD2<Int>) -> Int {
        dirs.firstIndex(of: to &- from) ?? 0
    }
    var contour: [SIMD2<Int>] = [start]
    var current = start
    // 最初的“上一个点”是起点西边的背景格。
    var previous = start &+ SIMD2<Int>(-1, 0)
    let maxSteps = main.count * 4 + 16
    var steps = 0
    while steps < maxSteps {
        steps += 1
        let backtrack = dirIndex(from: current, to: previous)
        var next: SIMD2<Int>?
        for k in 1...8 {
            let cand = current &+ dirs[(backtrack + k) % 8]
            if main.contains(cand) { next = cand; break }
        }
        guard let found = next else { break }
        // 走完一圈：当前就在起点、且下一步就是轮廓第二个点。
        if contour.count > 1, current == start, found == contour[1] { break }
        // 回到起点本身不追加（contour[0] 已是起点），继续走。
        if found == start {
            previous = current
            current = found
            continue
        }
        contour.append(found)
        previous = current
        current = found
    }
    if contour.count > 1, contour.last == contour.first { contour.removeLast() }
    return contour
}

// MARK: - 稳定器：1.5 秒确认 + 丢失保留 2 秒

/// 连续稳定确认 1.5 秒（与锚点比，尺寸波动 ≤1cm 才算稳），目标暂时
/// 丢失保留 2 秒（2 秒内回来继续显示，不闪）。构建 22 加冻住：
/// 变绿后显示的盒子就冻住，不再跟每帧新候选走；新候选要持续 1 秒
/// 都超过 1cm 才接替冻住的盒子。显示的盒子取最近 5 个候选的中值。
/// 纯逻辑，可测试。
struct ObjectStabilizer {
    static let stableSeconds: TimeInterval = 1.5
    static let lossRetentionSeconds: TimeInterval = 2.0
    static let toleranceMeters: Float = 0.01
    /// 冻住后，新候选持续超过该秒数都与冻住的盒子差 >1cm，才接替。
    static let freezeAdoptSeconds: TimeInterval = 1.0
    static let historyCount = 5

    private(set) var shown: DetectedCuboid?
    private(set) var isStable = false

    private var anchor: DetectedCuboid?
    private var stableSince: TimeInterval?
    private var lastSeenAt: TimeInterval = 0
    private var held = false
    private var frozen: DetectedCuboid?
    private var pendingSince: TimeInterval?
    private var history: [DetectedCuboid] = []

    /// 返回（当前显示的长方体，是否已稳定）。
    mutating func update(candidate: DetectedCuboid?, now: TimeInterval) -> (DetectedCuboid?, Bool) {
        guard let candidate else {
            if held { return (shown, isStable) }
            if now - lastSeenAt < Self.lossRetentionSeconds {
                return (shown, isStable)
            }
            shown = nil
            isStable = false
            anchor = nil
            stableSince = nil
            frozen = nil
            pendingSince = nil
            history = []
            return (nil, false)
        }
        held = false
        lastSeenAt = now
        history.append(candidate)
        if history.count > Self.historyCount { history.removeFirst() }
        // 显示用中值盒，单帧的毛刺抖不动它。
        let effective = medianCuboid(of: history) ?? candidate
        if let a = anchor, a.isSameAs(effective, tolerance: Self.toleranceMeters) {
            // 仍在锚点 1cm 内，计时继续。
        } else {
            anchor = effective
            stableSince = now
            isStable = false
        }
        if let since = stableSince, now - since >= Self.stableSeconds {
            isStable = true
        }
        // 冻住的盒子优先：与冻住的差 ≤1cm 就继续显示冻住的；差 >1cm
        // 持续 1 秒才接替最新候选，单帧跳变不接替。
        if let f = frozen {
            if effective.isSameAs(f, tolerance: Self.toleranceMeters) {
                pendingSince = nil
                shown = f
                return (shown, isStable)
            }
            if pendingSince == nil {
                pendingSince = now
            } else if now - pendingSince! >= Self.freezeAdoptSeconds {
                frozen = effective
                anchor = effective
                stableSince = now
                pendingSince = nil
                shown = frozen
                return (shown, isStable)
            }
            shown = f
            return (shown, isStable)
        }
        if !isStable {
            shown = effective
            return (shown, isStable)
        }
        frozen = effective
        shown = frozen
        return (shown, isStable)
    }

    /// 手动调整后直接锁定显示（不再等 1.5 秒），丢失也不隐藏，
    /// 直到下一次自动候选进来或 resetScan。
    mutating func force(_ cuboid: DetectedCuboid) {
        shown = cuboid
        anchor = cuboid
        isStable = true
        stableSince = nil
        held = true
        frozen = cuboid
        pendingSince = nil
        history = [cuboid]
    }

    mutating func reset() {
        shown = nil
        isStable = false
        anchor = nil
        stableSince = nil
        lastSeenAt = 0
        held = false
        frozen = nil
        pendingSince = nil
        history = []
    }
}

// MARK: - ObjectMeasureModel：视觉识别会话状态机

/// 测量状态：搜索中 / 数据不足（黄）/ 已稳定（绿）/ 无法可靠测量（红）。
enum ObjectMeasureState {
    case searching
    case insufficient
    case stable
    case unreliable
}

/// 视觉识别物体尺寸的会话状态（ObservableObject）。
/// 圆柱优先：杯口圆 + 杯身边线都对得上时显示圆柱，否则显示长方体；
/// 两者都没有时什么都不显示。长方体要尺寸波动 ≤1cm 持续 1.5 秒才变绿，
/// 之前是黄（数据不足，请移动手机补充扫描）；目标丢失保留 2 秒。
final class ObjectMeasureModel: ObservableObject {
    @Published var unit: ObjectUnit = .cm
    @Published private(set) var cuboid: DetectedCuboid?
    @Published private(set) var cylinder: DetectedCylinder?
    @Published private(set) var labelOverlays: [LabelOverlay] = []
    /// 提示（比如玻璃杯面反光测不准）；2.5 秒后自动消失。
    @Published private(set) var hint: String?
    @Published private(set) var state: ObjectMeasureState = .searching
    /// 补扫提示：按六面置信度算（顶面/背面/侧面哪个没扫到）。
    @Published private(set) var scanGuidance: String?
    /// 点一下指定的目标（屏幕坐标，协调器读到后用来做区域生长并锁定）。
    @Published private(set) var tapSeed: CGPoint?
    /// 画框选目标：用户拖出的矩形（视图点坐标），nil = 没框选。
    /// 框只在选目标那一刻起作用，锁定后量用锁定实例的完整点云，
    /// 不再按框裁点。
    @Published private(set) var selectionRect: CGRect?
    /// 拖动中的框（还没松手确认）。
    @Published private(set) var dragRect: CGRect?
    /// 框已锁定到一个目标实例（协调器在选到实例后置 true）。
    @Published private(set) var selectionLocked = false
    /// 锁定证明：锁定实例的掩码边界轮廓（屏幕点坐标，凸包顺序，
    /// 首尾相连画一圈），只在锁定后显示，绿线。
    @Published private(set) var lockedOutline: [CGPoint] = []
    /// 框选代次：确认/清除/重测时 +1，协调器靠它发现框选变了、
    /// 清掉旧点云和旧锁定（不靠 tapSeed 那种“只生效一帧”）。
    private(set) var selectionEpoch = 0

    private var stabilizer = ObjectStabilizer()
    private var cylinderDwell = AutoDetectDwell()
    private var hintToken = 0

    func toggleUnit() {
        unit = unit.next()
    }

    func updateCuboid(_ candidate: DetectedCuboid?, now: TimeInterval) {
        let (shown, stable) = stabilizer.update(candidate: candidate, now: now)
        cuboid = shown
        guard let shown else {
            state = .searching
            scanGuidance = nil
            return
        }
        state = stable ? .stable : .insufficient
        scanGuidance = guidance(for: shown)
    }

    /// 按六面置信度给补扫方向：顶面没扫到 → 移高一点；背面没扫到 →
    /// 绕到另一侧；侧面没扫到 → 斜一点拍。线拼备用路没有置信度时，
    /// 缺维就按老文案提示斜一点拍。
    private func guidance(for cuboid: DetectedCuboid) -> String? {
        if cuboid.source == .maskOBB {
            if cuboid.faceConfidence.top < 0.35 { return "移高一点，扫一下顶面" }
            if cuboid.faceConfidence.back < 0.35 { return "绕到另一侧，扫一下背面" }
            if cuboid.faceConfidence.left < 0.35 || cuboid.faceConfidence.right < 0.35 {
                return "斜一点拍，让侧面露出来"
            }
            return nil
        }
        if !cuboid.isComplete { return "只量到一部分，斜一点拍才能量全" }
        return nil
    }

    /// 距离不在 0.3–3m 有效区间、或深度不可靠：标红，不硬出数。
    func setUnreliable(_ text: String) {
        state = .unreliable
        setHint(text)
    }

    /// 点一下指定目标：协调器读到后清空点云重锁该物体。
    func setTapSeed(_ point: CGPoint) {
        tapSeed = point
    }

    func clearTapSeed() {
        tapSeed = nil
    }

    /// 拖动中的框（松手前实时显示）。
    func updateDragRect(_ rect: CGRect?) {
        dragRect = rect
    }

    /// 松手确认框选：太小的框不算（当点按处理，由调用方另行判断）。
    func confirmSelection(_ rect: CGRect) {
        guard rect.width >= 24, rect.height >= 24 else { return }
        selectionRect = rect
        dragRect = nil
        selectionLocked = false
        tapSeed = nil
        selectionEpoch += 1
    }

    /// “重新框选”：解锁，回到自动认（中央最大）；协调器靠代次
    /// 变化清掉旧点云和旧锁定。
    func clearSelection() {
        selectionRect = nil
        dragRect = nil
        selectionLocked = false
        lockedOutline = []
        selectionEpoch += 1
    }

    /// 协调器靠框选到实例后调用：之后只跟踪这个实例，不再回落中央。
    func markSelectionLocked() {
        selectionLocked = true
    }

    /// 锁定轮廓（协调器每 0.25 秒从当前掩码边界重算，跟着物体走）。
    func setLockedOutline(_ points: [CGPoint]) {
        lockedOutline = points
    }

    /// 锁定丢失（目标丢了 3 秒以上）：清锁定和轮廓，框本身留着，
    /// 协调器会用同一框重新选目标。
    func clearLockOnly() {
        selectionLocked = false
        lockedOutline = []
    }

    /// 手动修正：某维 ±1cm，改完直接锁定显示，体积跟着重算。
    func adjust(dimension: CuboidDimension, delta: Float) {
        guard let current = cuboid else { return }
        let adjusted = current.withAdjusted(dimension: dimension, delta: delta)
        stabilizer.force(adjusted)
        cuboid = adjusted
        state = .stable
        scanGuidance = "已手动调整，可继续微调"
    }

    /// 圆柱显示时立刻清掉长方体（不等稳定器 2 秒保留），避免两套线框叠画。
    func clearCuboid() {
        stabilizer.reset()
        cuboid = nil
        scanGuidance = nil
    }

    /// 重新测量：清空稳定器与显示，协调器同时清空点云。
    func resetScan() {
        stabilizer.reset()
        cuboid = nil
        cylinder = nil
        state = .searching
        scanGuidance = nil
        tapSeed = nil
        selectionRect = nil
        dragRect = nil
        selectionLocked = false
        lockedOutline = []
        selectionEpoch += 1
    }

    func updateCylinder(_ candidate: DetectedCylinder?, now: TimeInterval) {
        guard let candidate else {
            cylinderDwell.reset()
            hideCylinder()
            return
        }
        if cylinderDwell.currentKey != candidate.dwellKey {
            hideCylinder()
        }
        if cylinderDwell.update(key: candidate.dwellKey, now: now) {
            if let current = cylinder, current.isSameAs(candidate) {
                if !current.isSameAs(candidate, tolerance: 0.01) {
                    cylinder = candidate
                }
            } else {
                cylinder = candidate
            }
            state = .stable
        }
    }

    private func hideCylinder() {
        if cylinder != nil {
            cylinder = nil
        }
    }

    func setLabelOverlays(_ overlays: [LabelOverlay]) {
        if overlays != labelOverlays {
            labelOverlays = overlays
        }
    }

    func setHint(_ text: String) {
        hint = text
        hintToken += 1
        let token = hintToken
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) { [weak self] in
            guard let self, self.hintToken == token else { return }
            self.hint = nil
        }
    }
}
