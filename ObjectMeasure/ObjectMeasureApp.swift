import SwiftUI
import UIKit

final class AppDelegate: NSObject, UIApplicationDelegate {
    func application(
        _ application: UIApplication,
        supportedInterfaceOrientationsFor window: UIWindow?
    ) -> UIInterfaceOrientationMask {
        .portrait
    }
}

@main
struct ObjectMeasureApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) var appDelegate

    var body: some Scene {
        WindowGroup {
            RootView()
        }
    }
}

/// 两个单独模块：物体识别 / 文档识别，底部切换。
/// 只渲染选中的模块，切换时旧模块的 AR 会话随视图销毁暂停，
/// 避免两个 AR 会话同时抢摄像头。
struct RootView: View {
    @State private var selected = 0

    var body: some View {
        ZStack(alignment: .bottom) {
            Group {
                if selected == 0 {
                    ObjectMeasureView()
                } else {
                    DocumentMeasureView()
                }
            }
            .padding(.bottom, 64)

            HStack(spacing: 0) {
                moduleButton(index: 0, title: "物体识别", icon: "cube")
                moduleButton(index: 1, title: "文档识别", icon: "doc.viewfinder")
            }
            .frame(height: 64)
            .background(Color.black)
        }
        .background(Color.black)
        .ignoresSafeArea(.container, edges: .bottom)
    }

    private func moduleButton(index: Int, title: String, icon: String) -> some View {
        Button {
            selected = index
        } label: {
            VStack(spacing: 4) {
                Image(systemName: icon)
                    .font(.system(size: 20))
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
            }
            .foregroundStyle(selected == index ? Color.yellow : Color.white.opacity(0.6))
            .frame(maxWidth: .infinity)
            .frame(height: 64)
        }
    }
}
