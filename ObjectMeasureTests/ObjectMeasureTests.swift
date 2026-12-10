import CoreGraphics
import CoreVideo
import Foundation
import simd
import XCTest

/// 物体识别纯逻辑测试：共用深度/几何数学 + 物体包围盒、框选锁定、
/// 轮廓与估算尺寸。用合成数据验证，不依赖真机 AR 会话。

final class ObjectMeasureTests: XCTestCase {

    private func makeK(fx: Float, fy: Float, cx: Float, cy: Float) -> simd_float3x3 {
        simd_float3x3(
            SIMD3<Float>(fx, 0, 0),
            SIMD3<Float>(0, fy, 0),
            SIMD3<Float>(cx, cy, 1)
        )
    }

    /// 按相机内参把世界点投影到深度图像素，返回 (x, y, Z)。
    /// 世界点 → ARKit 相机坐标（OpenGL：y 上、z 朝后，前方 z 为负）
    /// → 翻转 Y、Z 到 OpenCV 像素坐标（y 下、z 朝前）→ 内参投影；
    /// 返回的 Z 是正的沿光轴深度（−z），与深度图的值一致。

    private func projectToDepthPixel(
        _ world: ArPoint,
        cameraTransform: simd_float4x4,
        intrinsics: simd_float3x3
    ) -> (Float, Float, Float) {
        let cam4 = cameraTransform.inverse * SIMD4<Float>(world, 1)
        let cam = SIMD3<Float>(cam4.x, cam4.y, cam4.z)
        // OpenGL（y 上、z 朝后）→ OpenCV（y 下、z 朝前）。
        let cv = SIMD3<Float>(cam.x, -cam.y, -cam.z)
        let z = cv.z
        let pix = intrinsics * (cv / z)
        return (pix.x, pix.y, z)
    }

    /// 建一个 256x192 Float32 深度图：每个像素的深度由相机空间里的
    /// 一个平面（法线 normal、过点 p0）沿该像素射线求得；可加高斯噪声。
    /// 平面按真实 ARKit 约定给：前方点局部 z 为负，法线朝向相机。
    /// 像素射线先由内参求得（OpenCV：y 下、z 朝前），再翻转 Y、Z
    /// 到 ARKit 相机空间（y 上、z 朝后）求交；深度值取正的沿光轴
    /// 距离（射线参数 t），与真实深度图的值一致。

    private func makeDepthBuffer(
        width: Int = 256,
        height: Int = 192,
        intrinsics: simd_float3x3,
        planeNormal: ArPoint,
        planePoint: ArPoint,
        noise: Float = 0,
        seed: UInt64 = 42
    ) -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height,
            kCVPixelFormatType_DepthFloat32, nil, &buffer
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        guard let buffer else { fatalError("depth buffer alloc failed") }
        let n = planeNormal.normalized
        let kInv = intrinsics.inverse
        // 确定性伪随机（LCG），测试不依赖真随机。
        var state = seed
        func nextNoise() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Float((state >> 33) & 0xFFFF) / Float(0xFFFF) - 0.5
            return u * 2 * noise
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let base = CVPixelBufferGetBaseAddress(buffer)!
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<height {
            for x in 0..<width {
                // OpenCV 射线（y 下、z 朝前）→ 翻转 Y、Z 到 ARKit 相机空间。
                let rayCV = kInv * SIMD3<Float>(Float(x), Float(y), 1)
                let ray = SIMD3<Float>(rayCV.x, -rayCV.y, -rayCV.z)
                let denom = simd_dot(n, ray)
                var z: Float = 0
                if abs(denom) > 1e-9 {
                    // 射线参数 t：交点 = ray * t，前方 t > 0，深度值就是 t。
                    z = simd_dot(n, planePoint) / denom
                }
                if noise > 0 { z += nextNoise() }
                base.storeBytes(of: z, toByteOffset: y * bytesPerRow + x * MemoryLayout<Float>.size, as: Float.self)
            }
        }
        return buffer
    }

    private func angleDegrees(_ a: ArPoint, _ b: ArPoint) -> Double {
        angleBetween(a, b)
    }

    private func boxSegments() -> [ArSegment] {
        // 0.4（宽）× 0.5（高）× 0.45（深）的长方体，轴对齐。
        var segments: [ArSegment] = []
        var id = 0
        func add(_ from: ArPoint, _ to: ArPoint) {
            segments.append(ArSegment(id: id, from: from, to: to))
            id += 1
        }
        // 4 条竖直线（高 0.5）。
        for (x, z) in [(Float(0), Float(0)), (0.4, 0), (0, 0.45), (0.4, 0.45)] {
            add(SIMD3<Float>(x, 0, z), SIMD3<Float>(x, 0.5, z))
        }
        // 正面上下两条横线（宽 0.4）。
        add(SIMD3<Float>(0, 0, 0), SIMD3<Float>(0.4, 0, 0))
        add(SIMD3<Float>(0, 0.5, 0), SIMD3<Float>(0.4, 0.5, 0))
        // 侧面两条纵线（深 0.45）。
        add(SIMD3<Float>(0, 0, 0), SIMD3<Float>(0, 0, 0.45))
        add(SIMD3<Float>(0.4, 0, 0), SIMD3<Float>(0.4, 0, 0.45))
        return segments
    }

    private func gridSet(_ cells: [(Int, Int)]) -> Set<SIMD2<Int>> {
        Set(cells.map { SIMD2<Int>($0.0, $0.1) })
    }

    /// 追踪出来的轮廓每一步都落在 8 邻格里（含首尾相接），才是“一圈线”。

    private func assertClosedLoop(_ contour: [SIMD2<Int>], file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertGreaterThanOrEqual(contour.count, 3, file: file, line: line)
        for i in contour.indices {
            let a = contour[i], b = contour[(i + 1) % contour.count]
            let step = max(abs(a.x - b.x), abs(a.y - b.y))
            XCTAssertEqual(step, 1, "轮廓在 \(a) 到 \(b) 处断了（步长 \(step)）", file: file, line: line)
        }
    }

    func testScaledDepthIntrinsics() {
        // 相机图像 1920x1440，fx=fy=1500，主点 (960, 720)；深度图 256x192。
        let k = makeK(fx: 1500, fy: 1500, cx: 960, cy: 720)
        let scaled = scaledDepthIntrinsics(
            cameraIntrinsics: k,
            imageSize: CGSize(width: 1920, height: 1440),
            depthSize: CGSize(width: 256, height: 192)
        )
        // K_depth 必须等于 diag(sx, sy, 1) * K：fx、fy、主点同比例缩。
        let sx: Float = 256.0 / 1920.0
        let sy: Float = 192.0 / 1440.0
        let expected = makeK(fx: 1500 * sx, fy: 1500 * sy, cx: 960 * sx, cy: 720 * sy)
        // simd_float3x3.columns 是三元组，不能用下标取列，先拆成数组。
        let scaledCols = [scaled.columns.0, scaled.columns.1, scaled.columns.2]
        let expectedCols = [expected.columns.0, expected.columns.1, expected.columns.2]
        for c in 0..<3 {
            for r in 0..<3 {
                XCTAssertEqual(scaledCols[c][r], expectedCols[c][r], accuracy: 1e-5,
                               "scaled K mismatch at column \(c) row \(r)")
            }
        }
    }

    func testOffsetReticleAccountsForCameraRotationAndCrop() throws {
        // x_view = 1.2 - 1.4 * y_image; y_view = x_image.
        let transform = CGAffineTransform(a: 0, b: 1, c: -1.4, d: 0, tx: 1.2, ty: 0)
        let pixel = try XCTUnwrap(reticleDepthPixel(
            screenPoint: CGPoint(x: 130, y: 600),
            viewportSize: CGSize(width: 400, height: 800),
            displayTransform: transform,
            depthSize: CGSize(width: 256, height: 192)
        ))
        XCTAssertEqual(pixel.x, 192, accuracy: 0.001)
        XCTAssertEqual(pixel.y, 120, accuracy: 0.001)
    }

    func testUnprojectCenterPixelIsOpticalAxis() {
        // 中心像素就是光轴：深度 0.8 米的点必须落在相机前方 0.8 米处。
        let k = makeK(fx: 1500, fy: 1500, cx: 960, cy: 720)
        let depthK = scaledDepthIntrinsics(
            cameraIntrinsics: k,
            imageSize: CGSize(width: 1920, height: 1440),
            depthSize: CGSize(width: 256, height: 192)
        )
        // 相机在 (0.2, 1.2, 0.5)，绕 X 轴俯 30°。
        let angle: Float = .pi / 6
        var transform = matrix_identity_float4x4
        transform.columns.1 = SIMD4<Float>(0, cos(angle), sin(angle), 0)
        transform.columns.2 = SIMD4<Float>(0, -sin(angle), cos(angle), 0)
        transform.columns.3 = SIMD4<Float>(0.2, 1.2, 0.5, 1)
        let forward = SIMD3<Float>(transform.columns.2.x, transform.columns.2.y, transform.columns.2.z)
        let cameraPosition = SIMD3<Float>(0.2, 1.2, 0.5)
        let point = unprojectDepthPoint(
            pixelX: 128, pixelY: 96, depth: 0.8,
            intrinsics: depthK, cameraTransform: transform
        )
        // 光轴方向是相机局部 -Z。
        let expected = cameraPosition - forward * 0.8
        XCTAssertEqual(point.x, expected.x, accuracy: 1e-4)
        XCTAssertEqual(point.y, expected.y, accuracy: 1e-4)
        XCTAssertEqual(point.z, expected.z, accuracy: 1e-4)
    }

    func testUnprojectFlipsYZToARKitConvention() {
        // 专钉 Y、Z 翻转（构建 11 主因）：单位相机变换下，
        // 中心右侧 20px、上方 10px、深度 1.0 米的像素，
        // 必须落在相机前方 1 米、x 为正（右）、y 为正（上）、z 为负（前方）。
        // 旧版（缺翻转）会给出 (0.1, -0.05, +1.0)：上下颠倒且在手机背后。
        let depthK = makeK(fx: 200, fy: 200, cx: 128, cy: 96)
        let point = unprojectDepthPoint(
            pixelX: 148, pixelY: 86, depth: 1.0,
            intrinsics: depthK, cameraTransform: matrix_identity_float4x4
        )
        XCTAssertEqual(point.x, 0.1, accuracy: 1e-5)
        XCTAssertEqual(point.y, 0.05, accuracy: 1e-5)
        XCTAssertEqual(point.z, -1.0, accuracy: 1e-5)
    }

    func testUnprojectRoundTrip() {
        // 合成相机 + 随机世界点：投影到深度像素再反投影回来，
        // 误差必须在像素量化（0.5px ≈ 2.5mm）以内。
        let k = makeK(fx: 1500, fy: 1500, cx: 960, cy: 720)
        let depthK = scaledDepthIntrinsics(
            cameraIntrinsics: k,
            imageSize: CGSize(width: 1920, height: 1440),
            depthSize: CGSize(width: 256, height: 192)
        )
        let angle: Float = .pi / 6
        var transform = matrix_identity_float4x4
        transform.columns.1 = SIMD4<Float>(0, cos(angle), sin(angle), 0)
        transform.columns.2 = SIMD4<Float>(0, -sin(angle), cos(angle), 0)
        transform.columns.3 = SIMD4<Float>(0.2, 1.2, 0.5, 1)
        // 确定性伪随机点（ARKit 相机空间：前方 z 为负）。
        var state: UInt64 = 1234
        func nextUniform() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float((state >> 33) & 0xFFFFFF) / Float(0xFFFFFF)
        }
        var worst: Float = 0
        for _ in 0..<50 {
            let camPoint = SIMD3<Float>(
                (nextUniform() - 0.5) * 0.8,
                (nextUniform() - 0.5) * 0.6,
                -(0.3 + nextUniform() * 1.7)
            )
            let world4 = transform * SIMD4<Float>(camPoint, 1)
            let world = SIMD3<Float>(world4.x, world4.y, world4.z)
            let (px, py, z) = projectToDepthPixel(world, cameraTransform: transform, intrinsics: depthK)
            guard px >= 0, px < 256, py >= 0, py < 192 else { continue }
            let recovered = unprojectDepthPoint(
                pixelX: Int(px.rounded()), pixelY: Int(py.rounded()), depth: z,
                intrinsics: depthK, cameraTransform: transform
            )
            worst = max(worst, recovered.distance(to: world))
        }
        XCTAssertLessThan(worst, 0.01, "round-trip error \(worst) m exceeds pixel quantisation")
    }

    func testDepthSurfaceNormalDiagonal() {
        // 相机空间里一块倾斜平面：法线朝向相机 (−0.3, 0.2, 1) 归一化，
        // 过点 (0.05, −0.03, −1.0)（前方 1 米，z 为负）。
        let k = makeK(fx: 1500, fy: 1500, cx: 960, cy: 720)
        let depthK = scaledDepthIntrinsics(
            cameraIntrinsics: k,
            imageSize: CGSize(width: 1920, height: 1440),
            depthSize: CGSize(width: 256, height: 192)
        )
        let normal = SIMD3<Float>(-0.3, 0.2, 1.0).normalized
        let buffer = makeDepthBuffer(
            intrinsics: depthK, planeNormal: normal,
            planePoint: SIMD3<Float>(0.05, -0.03, -1.0)
        )
        let estimated = depthSurfaceNormal(
            depthMap: buffer, intrinsics: depthK,
            cameraTransform: matrix_identity_float4x4,
            cameraPosition: SIMD3<Float>(0, 0, 0)
        )
        XCTAssertNotNil(estimated)
        XCTAssertLessThan(angleDegrees(estimated!, normal), 5.0,
                          "noiseless normal should match the plane")
    }

    func testDepthSurfaceNormalWithNoise() {
        // 同一块平面，加 ±1cm 激光雷达噪声：对角线法误差应 < 20°。
        // 旧版 ±2px 三点法同样本下误差中位数 53°（Python 验算）。
        let k = makeK(fx: 1500, fy: 1500, cx: 960, cy: 720)
        let depthK = scaledDepthIntrinsics(
            cameraIntrinsics: k,
            imageSize: CGSize(width: 1920, height: 1440),
            depthSize: CGSize(width: 256, height: 192)
        )
        let normal = SIMD3<Float>(-0.3, 0.2, 1.0).normalized
        let buffer = makeDepthBuffer(
            intrinsics: depthK, planeNormal: normal,
            planePoint: SIMD3<Float>(0.05, -0.03, -1.0),
            noise: 0.01
        )
        let estimated = depthSurfaceNormal(
            depthMap: buffer, intrinsics: depthK,
            cameraTransform: matrix_identity_float4x4,
            cameraPosition: SIMD3<Float>(0, 0, 0)
        )
        XCTAssertNotNil(estimated)
        XCTAssertLessThan(angleDegrees(estimated!, normal), 20.0,
                          "diagonal normal under 1cm noise should stay within 20 deg")
    }

    func testForwardDepthIsZNotEuclidean() {
        // 相机在原点、无旋转：前方偏轴的点，Z 深度 0.8 米，
        // 欧氏距离却是 0.806 米——深度一致校验必须按 Z 比。
        let point = SIMD3<Float>(0.1, 0.05, -0.8)
        XCTAssertEqual(forwardDepth(point, cameraTransform: matrix_identity_float4x4), 0.8, accuracy: 1e-6)
        XCTAssertGreaterThan(simd_length(point), 0.8)
    }

    func testFitCircleDiameter() {
        // 屏幕上半径 100pt 的圆（24 个点 + ±0.5pt 噪声）。
        var points: [CGPoint] = []
        for i in 0..<24 {
            let angle = Double(i) / 24 * 2 * Double.pi
            let noise = (i % 2 == 0) ? 0.5 : -0.5
            points.append(CGPoint(
                x: 200 + (100 + noise) * cos(angle),
                y: 200 + (100 + noise) * sin(angle)
            ))
        }
        guard let fit = fitCircle2D(points: points) else {
            return XCTFail("应拟合出圆")
        }
        XCTAssertTrue(isValidCircleFit(fit, points: points))
        XCTAssertEqual(fit.center.x, 200, accuracy: 2)
        XCTAssertEqual(fit.center.y, 200, accuracy: 2)
        XCTAssertEqual(fit.radius, 100, accuracy: 2)

        // 三维：桌面上直径 20cm 的圆（圆心 + 4 个圆周点，水平面）。
        let center = SIMD3<Float>(0, 0.9, -0.6)
        let rim: [ArPoint] = [
            SIMD3<Float>(0.1, 0.9, -0.6),
            SIMD3<Float>(0, 0.9, -0.5),
            SIMD3<Float>(-0.1, 0.9, -0.6),
            SIMD3<Float>(0, 0.9, -0.7),
        ]
        guard let measured = measureCircle3D(center: center, rimPoints: rim, normal: SIMD3<Float>(0, 1, 0)) else {
            return XCTFail("应量出圆")
        }
        XCTAssertEqual(measured.radius, 0.1, accuracy: 0.001)
        XCTAssertEqual(measured.area, Double.pi * 0.01, accuracy: 0.001)
    }

    func testFitCircleRejectsLine() {
        // 12 个共线点：拟合矩阵奇异 → 拟不出圆。
        let points = (0..<12).map { CGPoint(x: Double($0) * 10, y: 50) }
        XCTAssertNil(fitCircle2D(points: points))
    }

    func testFitCircleRejectsEllipse() {
        // 2:1 椭圆（长轴 100、短轴 50）：外接框不是正方形 → 不认。
        var points: [CGPoint] = []
        for i in 0..<24 {
            let angle = Double(i) / 24 * 2 * Double.pi
            points.append(CGPoint(x: 200 + 100 * cos(angle), y: 200 + 50 * sin(angle)))
        }
        guard let fit = fitCircle2D(points: points) else {
            return XCTFail("椭圆应拟出一个圆（再由校验拒绝）")
        }
        XCTAssertFalse(isValidCircleFit(fit, points: points))
    }

    func testCircleTooSmall() {
        // 直径 4cm（<5cm）→ 不认。
        let center = SIMD3<Float>(0, 0.9, -0.6)
        let rim: [ArPoint] = [
            SIMD3<Float>(0.02, 0.9, -0.6),
            SIMD3<Float>(0, 0.9, -0.58),
            SIMD3<Float>(-0.02, 0.9, -0.6),
            SIMD3<Float>(0, 0.9, -0.62),
        ]
        XCTAssertNil(measureCircle3D(center: center, rimPoints: rim, normal: SIMD3<Float>(0, 1, 0)))
    }

    func testCircleRejectsNonCoplanarRim() {
        // 一个圆周点抬高 5cm（离面容差 2cm）→ 不认。
        let center = SIMD3<Float>(0, 0.9, -0.6)
        let rim: [ArPoint] = [
            SIMD3<Float>(0.1, 0.9, -0.6),
            SIMD3<Float>(0, 0.9, -0.5),
            SIMD3<Float>(-0.1, 0.9, -0.6),
            SIMD3<Float>(0, 0.95, -0.7),
        ]
        XCTAssertNil(measureCircle3D(center: center, rimPoints: rim, normal: SIMD3<Float>(0, 1, 0)))
    }

    func testAutoDetectDwellRequiresStableHalfSecond() {
        var dwell = AutoDetectDwell()
        XCTAssertFalse(dwell.update(key: "a", now: 0))
        XCTAssertFalse(dwell.update(key: "a", now: 0.4))
        XCTAssertTrue(dwell.update(key: "a", now: 0.5))
        // 换 key 重计。
        XCTAssertFalse(dwell.update(key: "b", now: 0.6))
        XCTAssertTrue(dwell.update(key: "b", now: 1.1))
        // key 为 nil 重计。
        XCTAssertFalse(dwell.update(key: nil, now: 1.2))
        XCTAssertFalse(dwell.update(key: "b", now: 1.3))
    }

    func testCuboidAssembly() {
        let axes = ObjectAxes(up: SIMD3<Float>(0, 1, 0), axisA: SIMD3<Float>(1, 0, 0), axisB: SIMD3<Float>(0, 0, 1))
        let groups = groupSegmentsByDirection(boxSegments(), axes: axes)
        XCTAssertEqual(groups.vertical.count, 4)
        XCTAssertEqual(groups.axisA.count, 2)
        XCTAssertEqual(groups.axisB.count, 2)
        guard let cuboid = assembleCuboid(vertical: groups.vertical, axisA: groups.axisA, axisB: groups.axisB, axes: axes) else {
            return XCTFail("应拼出长方体")
        }
        XCTAssertEqual(cuboid.heightMeters ?? -1, 0.5, accuracy: 0.001)
        XCTAssertEqual(cuboid.widthMeters ?? -1, 0.4, accuracy: 0.001)
        XCTAssertEqual(cuboid.depthMeters ?? -1, 0.45, accuracy: 0.001)
        XCTAssertTrue(cuboid.isComplete)
        XCTAssertEqual(cuboid.center.x, 0.2, accuracy: 0.001)
        XCTAssertEqual(cuboid.center.y, 0.25, accuracy: 0.001)
        XCTAssertEqual(cuboid.center.z, 0.225, accuracy: 0.001)
        XCTAssertEqual(cuboid.wireframeEdges().count, 12)
    }

    func testCuboidMissingDepth() {
        // 正对着拍：只有竖直 + 正面横向两组线，深没有 → 那个数不出，
        // 其余两个数照常出，线框只画正面。
        let axes = ObjectAxes(up: SIMD3<Float>(0, 1, 0), axisA: SIMD3<Float>(1, 0, 0), axisB: SIMD3<Float>(0, 0, 1))
        let all = boxSegments()
        let vertical = all.filter { $0.from.x == $0.to.x && $0.from.z == $0.to.z }
        let axisA = all.filter { $0.from.y == $0.to.y && $0.from.z == $0.to.z }
        guard let cuboid = assembleCuboid(vertical: vertical, axisA: axisA, axisB: [], axes: axes) else {
            return XCTFail("应拼出缺深的长方体")
        }
        XCTAssertEqual(cuboid.heightMeters ?? -1, 0.5, accuracy: 0.001)
        XCTAssertEqual(cuboid.widthMeters ?? -1, 0.4, accuracy: 0.001)
        XCTAssertNil(cuboid.depthMeters)
        XCTAssertFalse(cuboid.isComplete)
        XCTAssertEqual(cuboid.wireframeEdges().count, 4)
    }

    func testCuboidTooSmall() {
        // 最大的维只有 4cm（<5cm）→ 整个物体不认。
        let axes = ObjectAxes(up: SIMD3<Float>(0, 1, 0), axisA: SIMD3<Float>(1, 0, 0), axisB: SIMD3<Float>(0, 0, 1))
        let segments = [
            ArSegment(id: 0, from: SIMD3<Float>(0, 0, 0), to: SIMD3<Float>(0, 0.04, 0)),
            ArSegment(id: 1, from: SIMD3<Float>(0, 0, 0), to: SIMD3<Float>(0.03, 0, 0)),
            ArSegment(id: 2, from: SIMD3<Float>(0, 0, 0), to: SIMD3<Float>(0, 0, 0.02)),
        ]
        let groups = groupSegmentsByDirection(segments, axes: axes)
        XCTAssertNil(assembleCuboid(vertical: groups.vertical, axisA: groups.axisA, axisB: groups.axisB, axes: axes))
    }

    func testCylinderMeasurement() {
        // 杯子：杯口直径 8cm，高 12cm，深度按杯口直径算。
        let circle = DetectedCircle(
            center: SIMD3<Float>(0, 0.1, 0), radius: 0.04,
            normal: SIMD3<Float>(0, 1, 0), source: .depth
        )
        let sides = [
            ArSegment(id: 0, from: SIMD3<Float>(0.03, 0, 0.02), to: SIMD3<Float>(0.03, 0.12, 0.02)),
            ArSegment(id: 1, from: SIMD3<Float>(-0.03, 0, -0.02), to: SIMD3<Float>(-0.03, 0.12, -0.02)),
        ]
        guard let cylinder = measureCylinder(circle: circle, verticalSegments: sides, up: SIMD3<Float>(0, 1, 0)) else {
            return XCTFail("应量出圆柱")
        }
        XCTAssertEqual(cylinder.diameterMeters, 0.08, accuracy: 0.001)
        XCTAssertEqual(cylinder.heightMeters, 0.12, accuracy: 0.001)
        XCTAssertEqual(cylinder.depthMeters, cylinder.diameterMeters)
    }

    func testSimplifyPolylineAndContourSegments() {
        // 共线点压掉。
        let line: [CGPoint] = [
            CGPoint(x: 0, y: 0), CGPoint(x: 25, y: 0), CGPoint(x: 50, y: 0),
            CGPoint(x: 75, y: 0), CGPoint(x: 100, y: 0),
        ]
        XCTAssertEqual(simplifyPolyline(line, tolerance: 4).count, 2)
        // 正方形轮廓 → 4 条边。
        let square: [CGPoint] = [
            CGPoint(x: 0, y: 0), CGPoint(x: 100, y: 0),
            CGPoint(x: 100, y: 100), CGPoint(x: 0, y: 100),
        ]
        XCTAssertEqual(contourSegments(square).count, 4)
    }

    func testConvexHull2D() {
        // 正方形 + 内部点 + 底边共线点：凸包只剩 4 个角。
        let pts: [SIMD2<Float>] = [
            SIMD2(0, 0), SIMD2(1, 0), SIMD2(1, 1), SIMD2(0, 1),
            SIMD2(0.5, 0.5), SIMD2(0.5, 0),
        ]
        let hull = convexHull2D(pts)
        XCTAssertEqual(hull.count, 4)
        XCTAssertTrue(hull.contains(SIMD2<Float>(0, 0)))
        XCTAssertTrue(hull.contains(SIMD2<Float>(1, 1)))
    }

    func testMinAreaRectRotated() {
        // 0.6 x 0.4 的矩形转 30°：旋转卡尺应找回原来的长宽。
        let angle: Float = .pi / 6
        let c = cos(angle), s = sin(angle)
        func rot(_ x: Float, _ y: Float) -> SIMD2<Float> {
            SIMD2<Float>(x * c - y * s, x * s + y * c)
        }
        let corners = [rot(-0.3, -0.2), rot(0.3, -0.2), rot(0.3, 0.2), rot(-0.3, 0.2)]
        let rect = minAreaRect(convexHull2D(corners))
        XCTAssertNotNil(rect)
        XCTAssertEqual(rect!.length, 0.6, accuracy: 0.002)
        XCTAssertEqual(rect!.width, 0.4, accuracy: 0.002)
    }

    func testAssembleOBBBox() {
        // 0.6（宽）x 0.5（高）x 0.4（深）的盒子点云：OBB 应量出三维。
        var points: [ArPoint] = []
        for x in stride(from: Float(-0.3), through: Float(0.3), by: 0.1) {
            for z in stride(from: Float(-0.2), through: Float(0.2), by: 0.1) {
                for y in [Float(0), Float(0.25), Float(0.5)] {
                    points.append(SIMD3<Float>(x, y, z))
                }
            }
        }
        let box = assembleOBB(points: points, supportBottomY: nil)
        XCTAssertNotNil(box)
        XCTAssertEqual(box!.heightMeters ?? 0, 0.5, accuracy: 0.002)
        XCTAssertEqual(box!.widthMeters ?? 0, 0.6, accuracy: 0.002)
        XCTAssertEqual(box!.depthMeters ?? 0, 0.4, accuracy: 0.002)
        XCTAssertEqual(box!.volumeCubicMeters ?? 0, 0.12, accuracy: 0.002)
        XCTAssertEqual(box!.source, .maskOBB)
    }

    func testAssembleOBBTooSmall() {
        // 3cm 的小盒子：小于 5cm 不认。
        var points: [ArPoint] = []
        for x in [Float(-0.015), Float(0.015)] {
            for z in [Float(-0.015), Float(0.015)] {
                for y in [Float(0), Float(0.03)] {
                    points.append(SIMD3<Float>(x, y, z))
                }
            }
        }
        XCTAssertNil(assembleOBB(points: points, supportBottomY: nil))
    }

    func testVoxelAccumulatorDedupAndPrune() {
        var acc = VoxelAccumulator()
        acc.voxelSize = 0.01
        for _ in 0..<100 { acc.insert(SIMD3<Float>(0.001, 0.001, 0.001)) }
        XCTAssertEqual(acc.count, 1)
        acc.insert(SIMD3<Float>(0.5, 0.5, 0.5))
        XCTAssertEqual(acc.count, 2)
        // 两个体素互不相邻：都是孤立噪点，删干净。
        acc.pruneIsolated()
        XCTAssertEqual(acc.count, 0)
        // 连续的体素柱（椅腿）：邻域里有邻居，不删。
        var column = VoxelAccumulator()
        column.voxelSize = 0.01
        for i in 0..<10 { column.insert(SIMD3<Float>(Float(i) * 0.01, 0, 0)) }
        XCTAssertEqual(column.count, 10)
        column.pruneIsolated()
        XCTAssertEqual(column.count, 10)
    }

    func testFaceConfidencesTopOnly() {
        // 点全在顶面上：顶面满置信度，其余面为 0。
        let cuboid = DetectedCuboid(
            center: SIMD3<Float>(0, 0.25, 0),
            up: SIMD3<Float>(0, 1, 0), axisA: SIMD3<Float>(1, 0, 0), axisB: SIMD3<Float>(0, 0, 1),
            heightMeters: 0.5, widthMeters: 0.6, depthMeters: 0.4, source: .maskOBB)
        var points: [ArPoint] = []
        for x in stride(from: Float(-0.3), through: Float(0.3), by: 0.1) {
            for z in stride(from: Float(-0.2), through: Float(0.2), by: 0.1) {
                points.append(SIMD3<Float>(x, 0.5, z))
            }
        }
        let conf = faceConfidences(points: points, cuboid: cuboid, supportBottom: false)
        XCTAssertEqual(conf.top, 1, accuracy: 0.01)
        XCTAssertEqual(conf.bottom, 0, accuracy: 0.01)
        XCTAssertTrue(conf.estimatedFaces.contains(.bottom))
        XCTAssertFalse(conf.estimatedFaces.contains(.top))
    }

    func testObjectVolume() {
        let cuboid = DetectedCuboid(
            center: .zero, up: SIMD3<Float>(0, 1, 0),
            axisA: SIMD3<Float>(1, 0, 0), axisB: SIMD3<Float>(0, 0, 1),
            heightMeters: 0.5, widthMeters: 0.6, depthMeters: 0.4, source: .maskOBB)
        XCTAssertEqual(cuboid.volumeCubicMeters ?? 0, 0.12, accuracy: 0.0001)
        // 缺一个数不算体积。
        let partial = DetectedCuboid(
            center: .zero, up: SIMD3<Float>(0, 1, 0),
            axisA: SIMD3<Float>(1, 0, 0), axisB: SIMD3<Float>(0, 0, 1),
            heightMeters: 0.5, widthMeters: 0.6, depthMeters: nil, source: .lineFallback)
        XCTAssertNil(partial.volumeCubicMeters)
        // 圆柱 πr²h。
        let cylinder = DetectedCylinder(center: .zero, radius: 0.05, heightMeters: 0.2, up: SIMD3<Float>(0, 1, 0))
        XCTAssertEqual(cylinder.volumeCubicMeters, Float.pi * 0.05 * 0.05 * 0.2, accuracy: 0.00001)
    }

    func testObjectUnitFormattingAndCycle() {
        XCTAssertEqual(ObjectUnit.cm.format(meters: 0.5), "50.0 厘米")
        XCTAssertEqual(ObjectUnit.m.format(meters: 0.5), "0.50 米")
        XCTAssertEqual(ObjectUnit.inch.format(meters: 0.0254), "1.0 英寸")
        XCTAssertEqual(ObjectUnit.foot.format(meters: 0.3048), "1.00 英尺")
        XCTAssertEqual(ObjectUnit.cm.next(), .m)
        XCTAssertEqual(ObjectUnit.m.next(), .inch)
        XCTAssertEqual(ObjectUnit.inch.next(), .foot)
        XCTAssertEqual(ObjectUnit.foot.next(), .cm)
    }

    func testObjectStabilizerStableAndLossRetention() {
        let candidate = DetectedCuboid(
            center: .zero, up: SIMD3<Float>(0, 1, 0),
            axisA: SIMD3<Float>(1, 0, 0), axisB: SIMD3<Float>(0, 0, 1),
            heightMeters: 0.5, widthMeters: 0.6, depthMeters: 0.4, source: .maskOBB)
        var stabilizer = ObjectStabilizer()
        var (shown, stable) = stabilizer.update(candidate: candidate, now: 0)
        XCTAssertNotNil(shown)
        XCTAssertFalse(stable)
        (shown, stable) = stabilizer.update(candidate: candidate, now: 1.0)
        XCTAssertFalse(stable)
        (shown, stable) = stabilizer.update(candidate: candidate, now: 1.5)
        XCTAssertTrue(stable)
        // 丢失 1 秒内保留显示。
        (shown, stable) = stabilizer.update(candidate: nil, now: 2.5)
        XCTAssertNotNil(shown)
        // 丢失超过 2 秒隐藏。
        (shown, stable) = stabilizer.update(candidate: nil, now: 3.6)
        XCTAssertNil(shown)
        XCTAssertFalse(stable)
    }

    func testChooseInstanceByBoxPrefersMostPixelsInside() {
        // 框内像素最多的实例胜出（不是总像素最大的那个）。
        XCTAssertEqual(chooseInstanceByBox([
            BoxInstanceStat(id: 1, insideBox: 10, total: 100),
            BoxInstanceStat(id: 2, insideBox: 80, total: 90),
            BoxInstanceStat(id: 3, insideBox: 0, total: 500),
        ]), 2)
        // 框里谁都没有：不回落中央最大，返回 nil。
        XCTAssertNil(chooseInstanceByBox([
            BoxInstanceStat(id: 1, insideBox: 0, total: 500),
            BoxInstanceStat(id: 2, insideBox: 0, total: 300),
        ]))
        XCTAssertNil(chooseInstanceByBox([]))
    }

    func testChooseInstanceNearLockedCenter() {
        let chosen = chooseInstanceNearLockedCenter(
            [(id: 1, centerX: 10, centerY: 10), (id: 2, centerX: 100, centerY: 100)],
            locked: SIMD2<Float>(12, 12), maxDistance: 60)
        XCTAssertEqual(chosen, 1)
        // 都离锁定中心太远：不认，返回 nil（不回落中央最大）。
        XCTAssertNil(chooseInstanceNearLockedCenter(
            [(id: 1, centerX: 100, centerY: 100)],
            locked: SIMD2<Float>(0, 0), maxDistance: 60))
    }

    func testMedianCuboidSmoothsSingleOutlier() {
        func box(_ h: Float, _ x: Float) -> DetectedCuboid {
            DetectedCuboid(center: ArPoint(x, 0, 0), up: SIMD3<Float>(0, 1, 0),
                axisA: SIMD3<Float>(1, 0, 0), axisB: SIMD3<Float>(0, 0, 1),
                heightMeters: h, widthMeters: 0.6, depthMeters: 0.4, source: .maskOBB)
        }
        // 5 个候选里 1 个高 0.9m 的毛刺，中值仍是 0.5m。
        let median = medianCuboid(of: [box(0.5, 0), box(0.5, 0.01), box(0.9, 0), box(0.5, 0), box(0.5, -0.01)])
        XCTAssertEqual(median?.heightMeters ?? 0, 0.5, accuracy: 0.001)
        XCTAssertEqual(median?.center.x ?? 99, 0, accuracy: 0.001)
        // 最新候选缺失的维不编数。
        let partial = DetectedCuboid(center: .zero, up: SIMD3<Float>(0, 1, 0),
            axisA: SIMD3<Float>(1, 0, 0), axisB: SIMD3<Float>(0, 0, 1),
            heightMeters: nil, widthMeters: 0.6, depthMeters: 0.4, source: .maskOBB)
        XCTAssertNil(medianCuboid(of: [box(0.5, 0), partial])?.heightMeters)
        XCTAssertNil(medianCuboid(of: []))
    }

    func testStabilizerFreezesAfterStable() {
        func box(_ h: Float, _ x: Float) -> DetectedCuboid {
            DetectedCuboid(center: ArPoint(x, 0, 0), up: SIMD3<Float>(0, 1, 0),
                axisA: SIMD3<Float>(1, 0, 0), axisB: SIMD3<Float>(0, 0, 1),
                heightMeters: h, widthMeters: 0.6, depthMeters: 0.4, source: .maskOBB)
        }
        var stabilizer = ObjectStabilizer()
        let base = box(0.5, 0)
        var (shown, stable) = stabilizer.update(candidate: base, now: 0)
        XCTAssertFalse(stable)
        (shown, stable) = stabilizer.update(candidate: base, now: 1.5)
        XCTAssertTrue(stable)
        XCTAssertEqual(shown?.heightMeters ?? 0, 0.5, accuracy: 0.001)
        // 新候选高了 5cm：0.5 秒、1.1 秒内仍显示冻住的旧盒子。
        let shifted = box(0.55, 0.05)
        (shown, _) = stabilizer.update(candidate: shifted, now: 2.0)
        XCTAssertEqual(shown?.heightMeters ?? 0, 0.5, accuracy: 0.001)
        (shown, _) = stabilizer.update(candidate: shifted, now: 2.6)
        XCTAssertEqual(shown?.heightMeters ?? 0, 0.5, accuracy: 0.001)
        (shown, _) = stabilizer.update(candidate: shifted, now: 3.1)
        XCTAssertEqual(shown?.heightMeters ?? 0, 0.5, accuracy: 0.001)
        // 差 >1cm 持续满 1 秒（从 2.6 起算）才接替新盒子。
        (shown, _) = stabilizer.update(candidate: shifted, now: 3.7)
        XCTAssertEqual(shown?.heightMeters ?? 0, 0.55, accuracy: 0.001)
    }

    func testLockedOutlineHullOrdersBoundaryPoints() {
        // 掩码边界的凸包：四个角在包上，中间的点不在包上；
        // 画出来就是沿外形勾一圈（首尾相连）。
        let pts: [SIMD2<Float>] = [
            SIMD2<Float>(0, 0), SIMD2<Float>(10, 0), SIMD2<Float>(10, 10),
            SIMD2<Float>(0, 10), SIMD2<Float>(5, 5),
        ]
        let hull = convexHull2D(pts)
        XCTAssertEqual(hull.count, 4)
        XCTAssertFalse(hull.contains(SIMD2<Float>(5, 5)))
        XCTAssertEqual(Set(hull), Set([SIMD2<Float>(0, 0), SIMD2<Float>(10, 0), SIMD2<Float>(10, 10), SIMD2<Float>(0, 10)]))
    }

    func testLockedOutlineShownOnlyWhenLockedAndClearedOnReselect() {
        let model = ObjectMeasureModel()
        XCTAssertTrue(model.lockedOutline.isEmpty)
        let outline = [CGPoint(x: 0, y: 0), CGPoint(x: 10, y: 0), CGPoint(x: 10, y: 10)]
        model.setLockedOutline(outline)
        XCTAssertEqual(model.lockedOutline, outline)
        // 锁定丢失：轮廓随锁定一起清。
        model.clearLockOnly()
        XCTAssertTrue(model.lockedOutline.isEmpty)
        XCTAssertFalse(model.selectionLocked)
        // 重新框选：轮廓和框一起清。
        model.confirmSelection(CGRect(x: 0, y: 0, width: 100, height: 100))
        model.markSelectionLocked()
        model.setLockedOutline(outline)
        XCTAssertTrue(model.selectionLocked)
        model.clearSelection()
        XCTAssertTrue(model.lockedOutline.isEmpty)
        XCTAssertNil(model.selectionRect)
        XCTAssertFalse(model.selectionLocked)
        // 重测：同样清轮廓。
        model.confirmSelection(CGRect(x: 0, y: 0, width: 100, height: 100))
        model.setLockedOutline(outline)
        model.resetScan()
        XCTAssertTrue(model.lockedOutline.isEmpty)
    }

    func testTrimOutlierPointsDropsFarTablePointsAndOBBShrinksToBox() throws {
        // 构建 22 截图复现（纯逻辑版）：棉签盒约 9×9×8.7cm，点离中心
        // ≤0.08m；桌面点在 0.2m 外。没截尾时 OBB 宽 0.40m（横跨桌子），
        // 截尾后 OBB 回到盒子本身大小。
        let center = ArPoint(0, 0.0435, 0)
        var boxPoints: [ArPoint] = []
        for x in [-0.045, 0, 0.045] as [Float] {
            for z in [-0.045, 0, 0.045] as [Float] {
                for y in [0, 0.0435, 0.087] as [Float] {
                    boxPoints.append(ArPoint(x, y, z))
                }
            }
        }
        let tablePoints: [ArPoint] = [
            ArPoint(0.20, 0, 0.16), ArPoint(-0.20, 0, 0.16),
            ArPoint(0.20, 0, -0.16), ArPoint(-0.20, 0, -0.16),
            ArPoint(0.20, 0, 0), ArPoint(-0.20, 0, 0),
            ArPoint(0, 0, 0.16), ArPoint(0, 0, -0.16),
        ]
        let all = boxPoints + tablePoints
        let untrimmed = try XCTUnwrap(assembleOBB(points: all, supportBottomY: nil))
        XCTAssertGreaterThan(untrimmed.widthMeters ?? 0, 0.3)
        let trimmed = trimOutlierPoints(all, center: center)
        XCTAssertEqual(trimmed.count, boxPoints.count)
        let fixed = try XCTUnwrap(assembleOBB(points: trimmed, supportBottomY: nil))
        XCTAssertLessThan(fixed.widthMeters ?? 1, 0.15)
        XCTAssertLessThan(fixed.depthMeters ?? 1, 0.15)
        XCTAssertEqual(fixed.heightMeters ?? 0, 0.087, accuracy: 0.001)
    }

    func testTrimOutlierPointsKeepsLegitLongObject() {
        // 合法长条物体（0.4m 长的杆，点沿杆 spread）：中位距离约
        // 0.1m，阈值约 0.3m，最远的端点 0.2m，全留，不许截小。
        let points = stride(from: -0.2, through: 0.2, by: 0.05).map {
            ArPoint(Float($0), 0, 0)
        }
        let kept = trimOutlierPoints(points, center: ArPoint(0, 0, 0))
        XCTAssertEqual(kept.count, points.count)
    }

    func testFrameCentroidJumpRejected() {
        // 锁定后某帧中心跳变 >0.3m：那帧不是锁定目标，不进累积器。
        XCTAssertFalse(frameCentroidAcceptable(
            frameCentroid: ArPoint(0.4, 0, 0), lockedCenter: ArPoint(0, 0, 0)))
        XCTAssertTrue(frameCentroidAcceptable(
            frameCentroid: ArPoint(0.1, 0, 0), lockedCenter: ArPoint(0, 0, 0)))
        XCTAssertTrue(frameCentroidAcceptable(
            frameCentroid: ArPoint(5, 0, 0), lockedCenter: nil))
    }

    func testAllowedRectTakesTighterIntersection() {
        // 锁定时的框与锁定轮廓外接框取更紧的那个（交集）。
        let locked = CGRect(x: 0, y: 0, width: 200, height: 200)
        let outline = CGRect(x: 50, y: 50, width: 100, height: 100)
        XCTAssertEqual(allowedSelectionRect(lockedBox: locked, outlineBox: outline), outline)
        XCTAssertEqual(allowedSelectionRect(lockedBox: locked, outlineBox: nil), locked)
        XCTAssertEqual(allowedSelectionRect(lockedBox: nil, outlineBox: outline), outline)
        XCTAssertNil(allowedSelectionRect(lockedBox: nil, outlineBox: nil))
        // 交集退化（手机动太多、旧框过期）：回落到当前帧的轮廓框，
        // 不能让过期旧框把跟上来的目标勒死。
        let far = CGRect(x: 500, y: 500, width: 100, height: 100)
        XCTAssertEqual(allowedSelectionRect(lockedBox: locked, outlineBox: far), far)
        let sliver = CGRect(x: 190, y: 190, width: 100, height: 100)
        XCTAssertEqual(allowedSelectionRect(lockedBox: locked, outlineBox: sliver), sliver)
    }

    func testYellowBoxMustStayInsideGreenBox() {
        // 黄盒投影 300×300，绿框 200×200：超了，不许显示。
        let green = CGRect(x: 50, y: 50, width: 200, height: 200)
        let outside = [CGPoint(x: 0, y: 0), CGPoint(x: 300, y: 0),
                       CGPoint(x: 300, y: 300), CGPoint(x: 0, y: 300)]
        XCTAssertFalse(projectedBoxFitsWithin(outside, allowed: green))
        // 完全在绿框里：可以显示。
        let inside = [CGPoint(x: 60, y: 60), CGPoint(x: 240, y: 60),
                      CGPoint(x: 240, y: 240), CGPoint(x: 60, y: 240)]
        XCTAssertTrue(projectedBoxFitsWithin(inside, allowed: green))
        // 只超 4pt，在 6pt 容差内：投影抖动，不算超。
        let barely = [CGPoint(x: 46, y: 50), CGPoint(x: 246, y: 250)]
        XCTAssertTrue(projectedBoxFitsWithin(barely, allowed: green))
        XCTAssertFalse(projectedBoxFitsWithin([], allowed: green))
    }

    func testTraceBoundaryGridSquareOrdersLoop() {
        // 3x3 方块：外边界 8 个格，按邻接顺序走一圈，不重不漏。
        let cells = gridSet((0...2).flatMap { x in (0...2).map { y in (x, y) } })
        let traced = traceBoundaryGrid(inside: cells)
        XCTAssertEqual(traced.count, 8)
        XCTAssertEqual(Set(traced), Set(cells).subtracting([SIMD2<Int>(1, 1)]))
        assertClosedLoop(traced)
    }

    func testTraceBoundaryGridFollowsNotch() {
        // 杯子把手式的凹口：5x5 方块顶边挖掉 (2,0)、(2,1) 两格，
        // 凹口底 (2,2) 必须在轮廓线上；凸包会把凹口桥接，(2,2) 不在包上。
        var cells: [(Int, Int)] = []
        for x in 0...4 {
            for y in 0...4 where !(x == 2 && y <= 1) {
                cells.append((x, y))
            }
        }
        let traced = traceBoundaryGrid(inside: gridSet(cells))
        XCTAssertTrue(traced.contains(SIMD2<Int>(2, 2)), "轮廓没跟着凹口走到底")
        assertClosedLoop(traced)
        let hull = convexHull2D(cells.map { SIMD2<Float>(Float($0.0), Float($0.1)) })
        XCTAssertFalse(hull.contains(SIMD2<Float>(2, 2)), "凸包不该含凹口底点")
    }

    func testTraceBoundaryGridLargestComponent() {
        // 主块上面飘一个孤立噪点：轮廓只跟最大的那块走，不勾噪点的小圈。
        var cells: [(Int, Int)] = [(10, 0)]
        for x in 0...2 {
            for y in 5...7 { cells.append((x, y)) }
        }
        let traced = traceBoundaryGrid(inside: gridSet(cells))
        XCTAssertEqual(traced.count, 8)
        XCTAssertTrue(traced.contains(SIMD2<Int>(0, 5)))
        XCTAssertFalse(traced.contains(SIMD2<Int>(10, 0)))
        assertClosedLoop(traced)
    }

    func testTraceBoundaryGridDegenerate() {
        XCTAssertEqual(traceBoundaryGrid(inside: []), [])
        XCTAssertEqual(traceBoundaryGrid(inside: gridSet([(3, 3)])), [SIMD2<Int>(3, 3)])
    }

    func testOutlineEstimateCuboidFromCorners() {
        // 黑杯子兜底（纯逻辑版）：轮廓外接框四个角在同一深度上反投影，
        // 宽 10cm、高 12cm，中心 (0, 0.06, 0)；深记缺，来源记估算。
        let center = ArPoint(0, 0.06, 0)
        let corners: [ArPoint] = [
            ArPoint(-0.05, 0, 0), ArPoint(0.05, 0, 0),
            ArPoint(-0.05, 0.12, 0), ArPoint(0.05, 0.12, 0),
        ]
        let cuboid = estimatedCuboidFromOutline(
            corners: corners, center: center,
            axisA: ArPoint(1, 0, 0), axisB: ArPoint(0, 0, 1))
        XCTAssertNotNil(cuboid)
        XCTAssertEqual(cuboid?.widthMeters ?? 0, 0.10, accuracy: 0.001)
        XCTAssertEqual(cuboid?.heightMeters ?? 0, 0.12, accuracy: 0.001)
        XCTAssertNil(cuboid?.depthMeters)
        XCTAssertEqual(cuboid?.source, .outlineEstimate)
        XCTAssertEqual(cuboid?.estimatedFaces, Set(ObjectFace.allCases))
        // 最大维 <5cm 不认。
        let tiny = estimatedCuboidFromOutline(
            corners: [ArPoint(-0.02, 0, 0), ArPoint(0.02, 0, 0),
                      ArPoint(-0.02, 0.04, 0), ArPoint(0.02, 0.04, 0)],
            center: center, axisA: ArPoint(1, 0, 0), axisB: ArPoint(0, 0, 1))
        XCTAssertNil(tiny)
        XCTAssertNil(estimatedCuboidFromOutline(
            corners: Array(corners.prefix(3)), center: center,
            axisA: ArPoint(1, 0, 0), axisB: ArPoint(0, 0, 1)))
    }

    func testClippedCuboidScaleShrinksToFit() {
        // 投影 300×300、中心 (150,150)，绿框 200×200（50,50）：
        // 四边各剩 100pt 余量，半宽 150pt，等比缩到 2/3 正好贴边。
        let projected = CGRect(x: 0, y: 0, width: 300, height: 300)
        let green = CGRect(x: 50, y: 50, width: 200, height: 200)
        XCTAssertEqual(clippedCuboidScale(projectedRect: projected, allowed: green) ?? 0, 2.0 / 3.0, accuracy: 0.001)
        // 已在框里：不用缩。
        XCTAssertEqual(clippedCuboidScale(
            projectedRect: CGRect(x: 60, y: 60, width: 100, height: 100), allowed: green) ?? 0, 1, accuracy: 0.001)
        // 中心本身在框外：缩了也没意义，不出。
        XCTAssertNil(clippedCuboidScale(
            projectedRect: CGRect(x: 300, y: 300, width: 100, height: 100), allowed: green))
        // 要缩到 5% 以下：不如不出。
        XCTAssertNil(clippedCuboidScale(
            projectedRect: CGRect(x: -900, y: -900, width: 2000, height: 2000), allowed: green))
    }

    func testClippedCuboidMarksEstimate() {
        // 截断后的盒子各维等比缩小、来源改记估算、六面全标估算；
        // 缺失的维仍记缺，不编数。
        let original = DetectedCuboid(
            center: ArPoint(0, 0.06, 0), up: ArPoint(0, 1, 0),
            axisA: ArPoint(1, 0, 0), axisB: ArPoint(0, 0, 1),
            heightMeters: 0.12, widthMeters: 0.10, depthMeters: nil, source: .maskOBB)
        let clipped = clippedCuboid(original, scale: 0.5)
        XCTAssertEqual(clipped.heightMeters ?? 0, 0.06, accuracy: 0.001)
        XCTAssertEqual(clipped.widthMeters ?? 0, 0.05, accuracy: 0.001)
        XCTAssertNil(clipped.depthMeters)
        XCTAssertEqual(clipped.source, .outlineEstimate)
        XCTAssertEqual(clipped.estimatedFaces, Set(ObjectFace.allCases))
    }

    func testEstimatedCylinderDiameter() {
        // 圆心与圆周点三维距离 4cm → 直径 8cm；距离 2cm → 直径 4cm，
        // <5cm 不认。
        XCTAssertEqual(
            estimatedCylinderDiameter(center: ArPoint(0, 0, 0), rim: ArPoint(0.04, 0, 0)) ?? 0,
            0.08, accuracy: 0.001)
        XCTAssertNil(estimatedCylinderDiameter(center: ArPoint(0, 0, 0), rim: ArPoint(0.02, 0, 0)))
    }

    func testEstimatedCylinderDwellKeyDiffers() {
        // 估算圆柱与实测圆柱停留键不同：估算值顶不掉实测值，反过来也一样。
        let measured = DetectedCylinder(center: .zero, radius: 0.05, heightMeters: 0.2, up: SIMD3<Float>(0, 1, 0))
        let estimated = DetectedCylinder(center: .zero, radius: 0.05, heightMeters: 0.2, up: SIMD3<Float>(0, 1, 0), isEstimated: true)
        XCTAssertNotEqual(measured.dwellKey, estimated.dwellKey)
        XCTAssertTrue(estimated.dwellKey.hasSuffix("E"))
    }


    // planeTransform 是共享工具（量角器圆盘基底用它），构建 25 的其余测试随管线删除。

    func testPlaneTransformBuildsOrthonormalBasis() {
        // 平面变换：旋转列 (t, b, n) 两两正交、单位长、右手系；平移为 position。
        let m = planeTransform(position: ArPoint(1, 2, 3), normal: ArPoint(0, 0, 1))
        let t = SIMD3<Float>(m.columns.0.x, m.columns.0.y, m.columns.0.z)
        let b = SIMD3<Float>(m.columns.1.x, m.columns.1.y, m.columns.1.z)
        let n = SIMD3<Float>(m.columns.2.x, m.columns.2.y, m.columns.2.z)
        XCTAssertEqual(simd_dot(t, b), 0, accuracy: 0.001)
        XCTAssertEqual(simd_dot(t, n), 0, accuracy: 0.001)
        XCTAssertEqual(simd_dot(b, n), 0, accuracy: 0.001)
        XCTAssertEqual(simd_length(t), 1, accuracy: 0.001)
        XCTAssertEqual(simd_length(n), 1, accuracy: 0.001)
        XCTAssertEqual(m.columns.3.x, 1, accuracy: 0.001)
        XCTAssertEqual(m.columns.3.y, 2, accuracy: 0.001)
        XCTAssertEqual(m.columns.3.z, 3, accuracy: 0.001)
        XCTAssertEqual(simd_cross(t, b).x, n.x, accuracy: 0.001)
        XCTAssertEqual(simd_cross(t, b).y, n.y, accuracy: 0.001)
        XCTAssertEqual(simd_cross(t, b).z, n.z, accuracy: 0.001)
    }

    // MARK: 文档识别几何（构建 2）

    func testDocumentQuadAreaAndValidity() {
        let view = CGSize(width: 400, height: 800)
        let a4 = [CGPoint(x: 50, y: 100), CGPoint(x: 350, y: 100),
                  CGPoint(x: 350, y: 520), CGPoint(x: 50, y: 520)]
        XCTAssertEqual(documentQuadArea(a4), 300 * 420, accuracy: 1)
        XCTAssertTrue(isValidDocumentQuad(corners: a4, viewSize: view))
        // 太小的框（占屏不到 3%）不认。
        let tiny = [CGPoint(x: 190, y: 390), CGPoint(x: 210, y: 390),
                    CGPoint(x: 210, y: 410), CGPoint(x: 190, y: 410)]
        XCTAssertFalse(isValidDocumentQuad(corners: tiny, viewSize: view))
        // 自交（蝴蝶结）不认。
        let bowtie = [CGPoint(x: 50, y: 100), CGPoint(x: 350, y: 520),
                      CGPoint(x: 350, y: 100), CGPoint(x: 50, y: 520)]
        XCTAssertFalse(isValidDocumentQuad(corners: bowtie, viewSize: view))
    }

    func testSmoothDocumentCorners() {
        let prev = [CGPoint(x: 0, y: 0), CGPoint(x: 100, y: 0),
                    CGPoint(x: 100, y: 100), CGPoint(x: 0, y: 100)]
        let new = prev.map { CGPoint(x: $0.x + 10, y: $0.y) }
        let smoothed = smoothDocumentCorners(previous: prev, new: new, alpha: 0.5)
        XCTAssertEqual(smoothed[0].x, 5, accuracy: 0.001)
        XCTAssertEqual(smoothed[1].x, 105, accuracy: 0.001)
    }

    func testBilinearQuadPoint() {
        let quad = [CGPoint(x: 0, y: 0), CGPoint(x: 100, y: 0),
                    CGPoint(x: 100, y: 200), CGPoint(x: 0, y: 200)]
        let center = bilinearQuadPoint(corners: quad, u: 0.5, v: 0.5)
        XCTAssertEqual(center.x, 50, accuracy: 0.001)
        XCTAssertEqual(center.y, 100, accuracy: 0.001)
        let corner = bilinearQuadPoint(corners: quad, u: 0, v: 0)
        XCTAssertEqual(corner.x, 0, accuracy: 0.001)
        XCTAssertEqual(corner.y, 0, accuracy: 0.001)
    }

    func testDocumentDimensionsA4() {
        // A4 平放在桌面：宽 21cm、高 29.7cm。
        let corners: [ArPoint] = [
            ArPoint(0, 0, 0), ArPoint(0.21, 0, 0),
            ArPoint(0.21, 0, 0.297), ArPoint(0, 0, 0.297),
        ]
        let dims = documentDimensions(worldCorners: corners)
        XCTAssertEqual(dims?.width ?? 0, 0.21, accuracy: 0.001)
        XCTAssertEqual(dims?.height ?? 0, 0.297, accuracy: 0.001)
    }

    func testDocumentDimensionsRejectsSkewed() {
        // 对边差一倍：投影飘了，不出数。
        let corners: [ArPoint] = [
            ArPoint(0, 0, 0), ArPoint(0.21, 0, 0),
            ArPoint(0.42, 0, 0.297), ArPoint(0, 0, 0.297),
        ]
        XCTAssertNil(documentDimensions(worldCorners: corners))
    }

    func testNormalizeDocumentCornersRotatesToTopLeft() {
        // Vision 角点起点转了 90°（从右上开始绕圈）也要转正。
        let rotated = [CGPoint(x: 350, y: 100), CGPoint(x: 350, y: 520),
                       CGPoint(x: 50, y: 520), CGPoint(x: 50, y: 100)]
        let normalized = normalizeDocumentCorners(rotated)
        XCTAssertEqual(normalized[0], CGPoint(x: 50, y: 100))
        XCTAssertEqual(normalized[1], CGPoint(x: 350, y: 100))
        XCTAssertEqual(normalized[2], CGPoint(x: 350, y: 520))
        XCTAssertEqual(normalized[3], CGPoint(x: 50, y: 520))
    }

    func testDocumentPlaneTransformNormalIsYAxis() {
        // unprojectPoint(ontoPlane:) 认 Y 轴法线，法线必须在 Y 列。
        let m = documentPlaneTransform(position: ArPoint(0, 0, -0.4), normal: ArPoint(0, 0, 1))
        XCTAssertEqual(m.columns.1.x, 0, accuracy: 0.001)
        XCTAssertEqual(m.columns.1.y, 0, accuracy: 0.001)
        XCTAssertEqual(m.columns.1.z, 1, accuracy: 0.001)
        let x = SIMD3<Float>(m.columns.0.x, m.columns.0.y, m.columns.0.z)
        let y = SIMD3<Float>(m.columns.1.x, m.columns.1.y, m.columns.1.z)
        let z = SIMD3<Float>(m.columns.2.x, m.columns.2.y, m.columns.2.z)
        XCTAssertEqual(simd_dot(x, y), 0, accuracy: 0.001)
        XCTAssertEqual(simd_dot(y, z), 0, accuracy: 0.001)
        XCTAssertEqual(simd_length(x), 1, accuracy: 0.001)
        XCTAssertEqual(simd_length(z), 1, accuracy: 0.001)
    }
}
