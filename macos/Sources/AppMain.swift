import SwiftUI
import AppKit

final class AppDelegate: NSObject, NSApplicationDelegate {
    var onTerminate: (() -> Void)?

    func applicationWillTerminate(_ notification: Notification) {
        onTerminate?()
    }
}

@main
struct ContextualApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var store = ContextualStore()

    var body: some Scene {
        WindowGroup(ContextualConstants.appName) {
            ContentView()
                .environmentObject(store)
                .preferredColorScheme(store.settings.appearance.swiftUIColorScheme)
                .frame(minWidth: 920, minHeight: 620)
                .onAppear {
                    appDelegate.onTerminate = { [weak store] in
                        Task { @MainActor in
                            store?.shutdown()
                        }
                    }
                }
        }
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Chat") {
                    store.newChat()
                }
                .keyboardShortcut("n", modifiers: [.command])

                Button("Refresh Models") {
                    Task { await store.refreshModels() }
                }
                .keyboardShortcut("r", modifiers: [.command])
            }
            CommandGroup(replacing: .appSettings) {
                Button("Settings…") {
                    store.showSettingsSheet = true
                }
                .keyboardShortcut(",", modifiers: [.command])
            }
        }
    }
}

private extension AppAppearance {
    var swiftUIColorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }
}
