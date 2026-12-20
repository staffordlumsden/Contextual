import SwiftUI
import AppKit

private extension Color {
    static let contextualTeal = Color(red: 0.055, green: 0.424, blue: 0.463)      // #0e6c76
    static let contextualDeep = Color(red: 0.035, green: 0.290, blue: 0.322)      // #094a52
    static let contextualAqua = Color(red: 0.647, green: 0.937, blue: 0.914)      // #a5efe9
    static let contextualGold = Color(red: 1.000, green: 0.757, blue: 0.169)      // #ffc12b
}

struct ContentView: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        NavigationSplitView {
            SidebarView()
                .navigationSplitViewColumnWidth(min: 245, ideal: 270, max: 320)
        } detail: {
            VStack(spacing: 0) {
                TopToolbarView()
                Divider()
                if let err = store.errorBanner {
                    ErrorBannerView(message: err) {
                        store.errorBanner = nil
                    }
                }
                switch store.activeTab {
                case .chat:
                    ChatPaneView()
                case .rag:
                    RAGPaneView()
                case .csv:
                    CSVPrepView()
                }
                Divider()
                FooterStatusBar()
            }
        }
        .sheet(isPresented: $store.showSettingsSheet) {
            SettingsSheet(
                draft: SettingsDraft(from: store.settings),
                hfDraft: store.hfPullDraft,
                store: store
            )
        }
        .sheet(isPresented: $store.showHelpSheet) {
            HelpSheet(isPresented: $store.showHelpSheet)
        }
    }
}

// MARK: - Sidebar

struct SidebarView: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        VStack(spacing: 0) {
            // App Brand Header
            HStack(spacing: 10) {
                if let icon = NSApp.applicationIconImage {
                    Image(nsImage: icon)
                        .resizable()
                        .frame(width: 34, height: 34)
                        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text(ContextualConstants.appName)
                        .font(.system(size: 15, weight: .bold))
                    Text("V8.0.1 [MLX]")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(Color.contextualTeal)
                        .tracking(1.0)
                }
                Spacer()
                Button {
                    Task { await store.refreshModels() }
                } label: {
                    Image(systemName: store.isDiscovering ? "arrow.triangle.2.circlepath.circle.fill" : "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .help("Refresh models (⌘R)")
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
            .background(Color.contextualDeep.opacity(0.08))

            Divider()

            // Mode Tabs
            Picker("Mode", selection: $store.activeTab) {
                ForEach(AppTab.allCases) { tab in
                    Label(tab.label, systemImage: tab.sfSymbol).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .padding(10)

            // Grouped Model List
            List(selection: Binding(
                get: { store.selectedModel?.id },
                set: { newID in
                    if let id = newID, let model = store.availableModels.first(where: { $0.id == id }) {
                        store.selectModel(model)
                    }
                }
            )) {
                ForEach(BackendType.allCases) { backend in
                    let group = store.models(for: backend)
                    Section {
                        if group.isEmpty {
                            Text(emptyHint(for: backend))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        } else {
                            ForEach(group) { model in
                                HStack(spacing: 6) {
                                    Circle()
                                        .fill(statusColor(for: model))
                                        .frame(width: 7, height: 7)
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text(model.displayName)
                                            .font(.system(size: 12, weight: store.selectedModel?.id == model.id ? .semibold : .regular))
                                            .lineLimit(1)
                                        if model.isCachedOnly {
                                            Text(model.backend == .afm ? "On-device · auto-starts fm serve" : "Cached · auto-starts mlx_lm.server")
                                                .font(.system(size: 9))
                                                .foregroundStyle(.secondary)
                                        }
                                    }
                                    Spacer()
                                }
                                .tag(model.id)
                            }
                        }
                    } header: {
                        Label(backend.label, systemImage: backend.sfSymbol)
                            .font(.system(size: 10, weight: .bold))
                            .tracking(0.6)
                    }
                }
            }
            .listStyle(.sidebar)

            Divider()

            // Appearance Toggle (System / Light / Dark)
            AppearancePickerRow()
                .padding(.horizontal, 10)
                .padding(.top, 8)
                .padding(.bottom, 4)

            // Server Status Cards (Ollama, LiteRT-LM, MLX, AFM)
            ServerStatusSidebarSection()
                .padding(.horizontal, 10)
                .padding(.bottom, 10)
        }
    }

    private func emptyHint(for backend: BackendType) -> String {
        switch backend {
        case .ollama: return "Start Ollama daemon"
        case .litert: return "No LiteRT-LM server on :9379"
        case .mlx: return "No cached safetensors models"
        case .afm: return "No AFM bridge on :1976"
        }
    }

    private func statusColor(for model: ChatModel) -> Color {
        if model.backend == .mlx {
            if case .running(let m, _) = store.mlxServerState, m == model.model {
                return .green
            }
            if case .starting(let m) = store.mlxServerState, m == model.model {
                return Color.contextualGold
            }
            return model.isCachedOnly ? .orange : .green
        }
        return .green
    }
}

struct AppearancePickerRow: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("APPEARANCE")
                .font(.system(size: 9, weight: .bold))
                .tracking(0.6)
                .foregroundStyle(.secondary)
            Picker("Appearance", selection: Binding(
                get: { store.settings.appearance },
                set: { store.setAppearance($0) }
            )) {
                ForEach(AppAppearance.allCases) { mode in
                    Label(mode.label, systemImage: mode.sfSymbol).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
        }
    }
}

struct ServerStatusSidebarSection: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        VStack(spacing: 6) {
            BackendStatusCard(
                title: "Ollama",
                sfSymbol: "shippingbox",
                statusText: store.ollamaServerState.statusText,
                dotColor: dotColor(running: store.ollamaServerState.isRunning, busy: store.ollamaServerState.isBusy, isError: isError(store.ollamaServerState)),
                canStop: false,
                onStop: nil
            )
            BackendStatusCard(
                title: "LiteRT-LM",
                sfSymbol: "cpu",
                statusText: store.litertServerState.statusText,
                dotColor: dotColor(running: store.litertServerState.isRunning, busy: store.litertServerState.isBusy, isError: isError(store.litertServerState)),
                canStop: false,
                onStop: nil
            )
            BackendStatusCard(
                title: "MLX Server",
                sfSymbol: "bolt.fill",
                statusText: store.mlxServerState.statusText,
                dotColor: dotColor(running: store.mlxServerState.isRunning, busy: store.mlxServerState.isBusy, isError: isMLXError(store.mlxServerState)),
                canStop: isManagedMLX(store.mlxServerState),
                onStop: { store.stopMLXServer() }
            )
            BackendStatusCard(
                title: "Apple FM",
                sfSymbol: "apple.logo",
                statusText: store.afmServerState.statusText,
                dotColor: dotColor(running: store.afmServerState.isRunning, busy: store.afmServerState.isBusy, isError: isError(store.afmServerState)),
                canStop: isManagedAFM(store.afmServerState),
                onStop: { store.stopAFMServer() }
            )
        }
    }

    private func isError(_ state: BackendServerState) -> Bool {
        if case .error = state { return true }
        return false
    }

    private func isMLXError(_ state: MLXServerState) -> Bool {
        if case .error = state { return true }
        return false
    }

    private func isManagedMLX(_ state: MLXServerState) -> Bool {
        if case .running(_, let managed) = state { return managed }
        return false
    }

    private func isManagedAFM(_ state: BackendServerState) -> Bool {
        if case .running(_, let managed) = state { return managed }
        return false
    }

    private func dotColor(running: Bool, busy: Bool, isError: Bool) -> Color {
        if isError { return .red }
        if busy { return Color.contextualGold }
        if running { return .green }
        return .secondary.opacity(0.5)
    }
}

struct BackendStatusCard: View {
    let title: String
    let sfSymbol: String
    let statusText: String
    let dotColor: Color
    let canStop: Bool
    let onStop: (() -> Void)?

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 5) {
                Circle()
                    .fill(dotColor)
                    .frame(width: 6, height: 6)
                Label(title, systemImage: sfSymbol)
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(Color.contextualTeal)
                Spacer()
                if canStop, let onStop {
                    Button("Stop", action: onStop)
                        .font(.system(size: 9))
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                }
            }
            Text(statusText)
                .font(.system(size: 9.5, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .textSelection(.enabled)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .stroke(Color.contextualTeal.opacity(0.28), lineWidth: 1)
        )
    }
}

// MARK: - Top Toolbar

struct TopToolbarView: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        HStack(spacing: 10) {
            if let model = store.selectedModel {
                HStack(spacing: 6) {
                    Image(systemName: model.backend.sfSymbol)
                        .foregroundStyle(Color.contextualTeal)
                    Text(model.displayName)
                        .font(.system(size: 13, weight: .semibold))
                        .lineLimit(1)
                    Text(model.backend.shortLabel.uppercased())
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(Color.contextualTeal.opacity(0.15)))
                        .foregroundStyle(Color.contextualTeal)
                }
            } else {
                Text("No model selected")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
            }

            if let rag = store.activeRAGDocument {
                HStack(spacing: 4) {
                    Image(systemName: "doc.text.fill")
                        .font(.caption2)
                    Text(rag.fileName)
                        .font(.caption2)
                        .lineLimit(1)
                    Button {
                        store.clearRAGDocument()
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.caption2)
                    }
                    .buttonStyle(.borderless)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(Capsule().fill(Color.contextualGold.opacity(0.2)))
            }

            Spacer()

            // Quick Presets
            Menu {
                ForEach(ParameterPreset.allCases) { preset in
                    Button(preset.label) { store.applyPreset(preset) }
                }
            } label: {
                Label("Presets", systemImage: "slider.horizontal.3")
                    .font(.caption)
            }
            .menuStyle(.borderlessButton)
            .fixedSize()

            // Thinking toggle
            Toggle(isOn: Binding(
                get: { store.settings.thinkingEnabled },
                set: { _ in store.toggleThinking() }
            )) {
                Text("Think")
                    .font(.caption)
            }
            .toggleStyle(.button)
            .controlSize(.small)

            Button {
                store.showStatsPopover.toggle()
            } label: {
                Image(systemName: "chart.bar")
            }
            .buttonStyle(.borderless)
            .help("Session statistics (/stats)")
            .popover(isPresented: $store.showStatsPopover) {
                StatsPopoverView()
            }

            Button {
                store.exportConversation()
            } label: {
                Image(systemName: "square.and.arrow.up")
            }
            .buttonStyle(.borderless)
            .disabled(store.messages.isEmpty)
            .help("Save conversation (/save)")

            Button {
                store.newChat()
            } label: {
                Image(systemName: "plus.message")
            }
            .buttonStyle(.borderless)
            .help("New chat (⌘N)")

            Button {
                store.showSettingsSheet = true
            } label: {
                Image(systemName: "gearshape")
            }
            .buttonStyle(.borderless)
            .help("Settings & Parameters (⌘,)")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(.bar)
    }
}

struct ErrorBannerView: View {
    let message: String
    let onDismiss: () -> Void

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)
            Text(message)
                .font(.caption)
                .textSelection(.enabled)
            Spacer()
            Button(action: onDismiss) {
                Image(systemName: "xmark")
                    .font(.caption2)
            }
            .buttonStyle(.borderless)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .background(Color.orange.opacity(0.14))
    }
}

// MARK: - Chat Pane

struct ChatPaneView: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        VStack(spacing: 0) {
            if store.messages.isEmpty {
                WelcomeView()
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 14) {
                            ForEach(store.messages) { msg in
                                MessageRowView(message: msg)
                                    .id(msg.id)
                            }
                        }
                        .padding(18)
                    }
                    .onChange(of: store.messages.last?.content) { _ in
                        if let lastID = store.messages.last?.id {
                            withAnimation(.easeOut(duration: 0.15)) {
                                proxy.scrollTo(lastID, anchor: .bottom)
                            }
                        }
                    }
                }
            }

            Divider()

            ComposerView()
        }
    }
}

struct WelcomeView: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        ScrollView {
            VStack(spacing: 20) {
                Spacer(minLength: 36)

                if let icon = NSApp.applicationIconImage {
                    Image(nsImage: icon)
                        .resizable()
                        .frame(width: 72, height: 72)
                        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                        .shadow(color: Color.contextualTeal.opacity(0.35), radius: 12, y: 6)
                }

                VStack(spacing: 6) {
                    Text(ContextualConstants.appName)
                        .font(.system(size: 28, weight: .bold))
                    Text(ContextualConstants.displayVersion)
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundStyle(Color.contextualTeal)
                }

                Text(ContextualConstants.preface)
                    .font(.system(size: 13))
                    .multilineTextAlignment(.center)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: 580)
                    .padding(16)
                    .background(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .fill(Color(nsColor: .controlBackgroundColor))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .stroke(Color.contextualTeal.opacity(0.3), lineWidth: 1)
                    )

                HStack(spacing: 12) {
                    FeatureBadge(icon: "shippingbox", title: "Ollama", detail: "GGUF & Embeddings")
                    FeatureBadge(icon: "cpu", title: "LiteRT-LM", detail: "Local Server :9379")
                    FeatureBadge(icon: "bolt.fill", title: "MLX (mlx_lm)", detail: "Auto-managed :8080")
                    FeatureBadge(icon: "apple.logo", title: "Apple FM", detail: "AFM3 Core Advanced")
                }

                Text("Tip: type /help for slash commands (/set cold|balanced|warm, /set think, /chunks N, /stats, /save).")
                    .font(.caption)
                    .foregroundStyle(.tertiary)

                Spacer(minLength: 36)
            }
            .frame(maxWidth: .infinity)
            .padding(24)
        }
    }
}

struct FeatureBadge: View {
    let icon: String
    let title: String
    let detail: String

    var body: some View {
        VStack(spacing: 4) {
            Image(systemName: icon)
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(Color.contextualTeal)
            Text(title)
                .font(.system(size: 11, weight: .semibold))
            Text(detail)
                .font(.system(size: 9))
                .foregroundStyle(.secondary)
        }
        .frame(width: 130)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(Color.contextualTeal.opacity(0.25), lineWidth: 1)
        )
    }
}

struct MessageRowView: View {
    let message: ChatMessage

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            if message.role == .user {
                Spacer(minLength: 60)
            }

            VStack(alignment: message.role == .user ? .trailing : .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Text(roleLabel)
                        .font(.system(size: 10, weight: .bold))
                        .textCase(.uppercase)
                        .tracking(0.6)
                        .foregroundStyle(roleColor)
                    if let meta = message.modelLabel {
                        Text(meta)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    if let elapsed = message.elapsedSeconds {
                        Text(String(format: "%.2fs", elapsed))
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.tertiary)
                    }
                }

                if !message.reasoning.isEmpty {
                    DisclosureGroup("Thinking") {
                        Text(message.reasoning)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.top, 4)
                    }
                    .font(.caption)
                    .padding(10)
                    .background(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(Color.contextualTeal.opacity(0.08))
                    )
                }

                if message.content.isEmpty && message.isStreaming {
                    HStack(spacing: 6) {
                        ProgressView().controlSize(.small)
                        Text("Generating…")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(12)
                } else {
                    markdownText(message.content)
                        .textSelection(.enabled)
                        .padding(12)
                        .background(bubbleBackground)
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .stroke(bubbleBorder, lineWidth: 1)
                        )
                }
            }
            .frame(maxWidth: message.role == .user ? 620 : .infinity, alignment: message.role == .user ? .trailing : .leading)

            if message.role != .user {
                Spacer(minLength: 36)
            }
        }
    }

    private var roleLabel: String {
        switch message.role {
        case .user: return "You"
        case .assistant: return "Assistant"
        case .system: return "System"
        }
    }

    private var roleColor: Color {
        switch message.role {
        case .user: return Color.contextualTeal
        case .assistant: return .primary
        case .system: return .orange
        }
    }

    private var bubbleBackground: some View {
        let color: Color
        switch message.role {
        case .user: color = Color.contextualTeal.opacity(0.14)
        case .assistant: color = Color(nsColor: .controlBackgroundColor)
        case .system: color = Color.contextualGold.opacity(0.14)
        }
        return RoundedRectangle(cornerRadius: 12, style: .continuous).fill(color)
    }

    private var bubbleBorder: Color {
        switch message.role {
        case .user: return Color.contextualTeal.opacity(0.35)
        case .assistant: return Color.secondary.opacity(0.2)
        case .system: return Color.contextualGold.opacity(0.45)
        }
    }

    private func markdownText(_ text: String) -> Text {
        if let attr = try? AttributedString(markdown: text, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)) {
            return Text(attr).font(.system(size: 13))
        }
        return Text(text).font(.system(size: 13))
    }
}

struct ComposerView: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        VStack(spacing: 6) {
            HStack(alignment: .bottom, spacing: 10) {
                TextEditor(text: $store.composerText)
                    .font(.system(size: 13))
                    .frame(minHeight: 52, maxHeight: 130)
                    .padding(6)
                    .background(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .fill(Color(nsColor: .textBackgroundColor))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(Color.contextualTeal.opacity(0.35), lineWidth: 1)
                    )

                VStack(spacing: 6) {
                    if store.isGenerating {
                        Button {
                            store.stopGeneration()
                        } label: {
                            Label("Stop", systemImage: "stop.fill")
                                .frame(width: 72)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                    } else {
                        Button {
                            store.sendMessage()
                        } label: {
                            Label("Send", systemImage: "paperplane.fill")
                                .frame(width: 72)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(Color.contextualTeal)
                        .keyboardShortcut(.return, modifiers: [.command])
                        .disabled(store.composerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }

                    Button {
                        store.showHelpSheet = true
                    } label: {
                        Text("/help")
                            .font(.caption2)
                            .frame(width: 72)
                    }
                    .buttonStyle(.bordered)
                }
            }
            HStack {
                Text("⌘↩ to send · Slash commands supported")
                    .font(.system(size: 10))
                    .foregroundStyle(.tertiary)
                Spacer()
                if let active = store.selectedModel {
                    let inactive = store.settings.parameters.inactiveKeys(for: active.backend)
                    if !inactive.isEmpty {
                        Text("Ignored on \(active.backend.shortLabel): \(inactive.joined(separator: ", "))")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.orange)
                    }
                }
            }
        }
        .padding(12)
        .background(.bar)
    }
}

// MARK: - RAG Pane

struct RAGPaneView: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("DOCUMENT CHAT (RAG)")
                    .font(.system(size: 11, weight: .bold))
                    .tracking(1.0)
                    .foregroundStyle(Color.contextualTeal)

                Text("Load a local document (.txt, .md, .csv, .docx, or .pdf). Contextual chunks it with overlap (4,000 / 400 chars), generates embeddings through Ollama, and retrieves the most relevant chunks per prompt.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)

                HStack(spacing: 12) {
                    Text("Embedding model:")
                        .font(.system(size: 12, weight: .semibold))
                    Picker("Embedding", selection: $store.selectedEmbeddingModel) {
                        if store.embeddingModels.isEmpty {
                            Text("None found in Ollama").tag("")
                        }
                        ForEach(store.embeddingModels, id: \.self) { name in
                            Text(name).tag(name)
                        }
                    }
                    .frame(maxWidth: 320)

                    Stepper("Top chunks: \(store.settings.ragChunkCount)", value: $store.settings.ragChunkCount, in: 1...20)
                }

                HStack(spacing: 10) {
                    Button {
                        store.pickAndIndexDocument()
                    } label: {
                        Label("Select & Index Document…", systemImage: "doc.badge.plus")
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(Color.contextualTeal)
                    .disabled(store.isIndexingRAG || store.embeddingModels.isEmpty)

                    if store.activeRAGDocument != nil {
                        Button("Clear Document") {
                            store.clearRAGDocument()
                        }
                        .buttonStyle(.bordered)
                    }

                    if store.isIndexingRAG {
                        ProgressView().controlSize(.small)
                    }
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Status")
                        .font(.caption.bold())
                    Text(store.ragStatusText)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(14)
                .background(RoundedRectangle(cornerRadius: 12).fill(Color(nsColor: .controlBackgroundColor)))
                .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.contextualTeal.opacity(0.3), lineWidth: 1))
            }
            .padding(24)
            .frame(maxWidth: 760, alignment: .leading)
        }
    }
}

// MARK: - CSV Prep Pane

struct CSVPrepView: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        CSVPrepInnerView(csvState: store.csvState)
    }
}

struct CSVPrepInnerView: View {
    @EnvironmentObject var store: ContextualStore
    @ObservedObject var csvState: CSVPrepState

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("CSV PREPARATION & CLEANING")
                    .font(.system(size: 11, weight: .bold))
                    .tracking(1.0)
                    .foregroundStyle(Color.contextualTeal)

                Text("Normalises transcript CSVs: UTF-8 encoding, single-line turns, whitespace trimming, drops empty and System: rows, unifies speaker labels (human→user, assistant→ai), adds conversation_id if missing, and sorts by turn_id. Applies the CLI's default CSV parameters.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)

                HStack(spacing: 10) {
                    TextField("Select a CSV file…", text: $csvState.selectedFilePath)
                        .textFieldStyle(.roundedBorder)
                    Button("Browse…") {
                        store.pickCSVToClean()
                    }
                    .buttonStyle(.bordered)
                    Button("Clean CSV") {
                        store.runCSVCleaning()
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(Color.contextualTeal)
                    .disabled(csvState.selectedFilePath.isEmpty || csvState.isProcessing)
                }

                if let err = csvState.errorMessage {
                    Text(err)
                        .font(.caption)
                        .foregroundStyle(.red)
                }

                if let res = csvState.lastResult {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Cleaning Complete")
                            .font(.headline)
                        Text("Saved: \(res.outputPath)")
                            .font(.system(size: 11, design: .monospaced))
                            .textSelection(.enabled)
                        Text("Rows: \(res.inputRows) input → \(res.outputRows) kept (\(res.droppedRows) dropped)")
                            .font(.system(size: 12))
                        Divider()
                        Text(res.previewLines.joined(separator: "\n"))
                            .font(.system(size: 10, design: .monospaced))
                            .textSelection(.enabled)
                        HStack {
                            Button("Index Cleaned CSV for RAG") {
                                store.loadCleanedCSVIntoRAG()
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(Color.contextualTeal)
                            .disabled(store.embeddingModels.isEmpty)
                        }
                    }
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 12).fill(Color(nsColor: .controlBackgroundColor)))
                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.contextualTeal.opacity(0.35), lineWidth: 1))
                }
            }
            .padding(24)
            .frame(maxWidth: 780, alignment: .leading)
        }
    }
}

// MARK: - Footer

struct FooterStatusBar: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(store.isGenerating || store.mlxServerState.isBusy || store.afmServerState.isBusy ? Color.contextualGold : Color.green)
                .frame(width: 7, height: 7)
            Text(store.statusMessage)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .lineLimit(1)
            Spacer()
            Text("Turns: \(store.totalTurns) · In: \(store.totalInputTokens) · Out: \(store.totalOutputTokens) · Ctx: \(store.contextWindowEstimate)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.tertiary)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 6)
        .background(.bar)
    }
}

// MARK: - Popovers & Sheets

struct StatsPopoverView: View {
    @EnvironmentObject var store: ContextualStore

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Session Statistics")
                .font(.headline)
            Divider()
            LabeledContent("Model", value: store.selectedModel?.displayName ?? "None")
            LabeledContent("Backend", value: store.selectedModel?.backendLabel ?? "—")
            LabeledContent("Turns", value: "\(store.totalTurns)")
            LabeledContent("Input tokens", value: "\(store.totalInputTokens)")
            LabeledContent("Output tokens", value: "\(store.totalOutputTokens)")
            LabeledContent("Context window", value: "\(store.contextWindowEstimate)")
            LabeledContent("Duration", value: String(format: "%.1fs", Date().timeIntervalSince(store.sessionStartTime)))
            Divider()
            Text("Active Parameters")
                .font(.caption.bold())
            if store.settings.parameters.summaryLines.isEmpty {
                Text("None set").font(.caption).foregroundStyle(.secondary)
            } else {
                ForEach(store.settings.parameters.summaryLines, id: \.self) { line in
                    Text(line).font(.system(size: 11, design: .monospaced))
                }
            }
        }
        .padding(14)
        .frame(width: 280)
    }
}

struct HelpSheet: View {
    @Binding var isPresented: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Contextual Slash Commands")
                .font(.title3.bold())
            Divider()
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
                GridRow { Text("/help").font(.system(.body, design: .monospaced)); Text("Show this command reference") }
                GridRow { Text("/stats").font(.system(.body, design: .monospaced)); Text("Show session statistics and parameters") }
                GridRow { Text("/new").font(.system(.body, design: .monospaced)); Text("Start a new chat session") }
                GridRow { Text("/save").font(.system(.body, design: .monospaced)); Text("Export conversation to Markdown or text") }
                GridRow { Text("/switch").font(.system(.body, design: .monospaced)); Text("Refresh available models") }
                GridRow { Text("/prompt <text>").font(.system(.body, design: .monospaced)); Text("Set custom system prompt") }
                GridRow { Text("/chunks N").font(.system(.body, design: .monospaced)); Text("Set RAG chunks retrieved per query") }
                GridRow { Text("/set think | nothink").font(.system(.body, design: .monospaced)); Text("Toggle reasoning / thinking mode") }
                GridRow { Text("/set cold | balanced | warm").font(.system(.body, design: .monospaced)); Text("Apply sampling preset") }
                GridRow { Text("/set parameter <k> <v>").font(.system(.body, design: .monospaced)); Text("Set a generation parameter") }
            }
            .font(.system(size: 12))
            Spacer()
            HStack {
                Spacer()
                Button("Close") { isPresented = false }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 500, height: 340)
    }
}

struct SettingsSheet: View {
    @ObservedObject var draft: SettingsDraft
    @ObservedObject var hfDraft: HFPullDraft
    @ObservedObject var store: ContextualStore

    var body: some View {
        VStack(spacing: 0) {
            Form {
                Section("Appearance") {
                    Picker("Theme", selection: Binding(
                        get: { store.settings.appearance },
                        set: { store.setAppearance($0) }
                    )) {
                        ForEach(AppAppearance.allCases) { mode in
                            Label(mode.label, systemImage: mode.sfSymbol).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                }

                Section("Backends") {
                    TextField("Ollama Base URL", text: $draft.ollamaBaseURL)
                    TextField("LiteRT-LM Base URL", text: $draft.litertBaseURL)
                    TextField("MLX (mlx_lm.server) Base URL", text: $draft.mlxBaseURL)
                    TextField("MLX Server Executable (optional override)", text: $draft.mlxServerExecutable)
                    TextField("Apple FM Bridge Base URL", text: $draft.afmBaseURL)
                }

                Section("Context Windows") {
                    TextField("MLX Context Tokens", text: $draft.mlxContextTokens)
                    TextField("LiteRT-LM Context Tokens", text: $draft.litertContextTokens)
                }

                Section("System Prompt") {
                    TextEditor(text: $draft.systemPrompt)
                        .font(.system(size: 12))
                        .frame(height: 70)
                }

                Section("Generation Parameters (blank = unset)") {
                    ForEach(ParameterCatalog.allKeys, id: \.self) { key in
                        HStack {
                            Text(key)
                                .font(.system(size: 12, design: .monospaced))
                                .frame(width: 130, alignment: .leading)
                            TextField(
                                ParameterCatalog.descriptions[key] ?? "",
                                text: Binding(
                                    get: { draft.paramValues[key] ?? "" },
                                    set: { draft.paramValues[key] = $0 }
                                )
                            )
                            if let backend = store.selectedModel?.backend,
                               !backend.supportedParameters.contains(key) {
                                Text("N/A")
                                    .font(.caption2)
                                    .foregroundStyle(.orange)
                            }
                        }
                    }
                }

                Section("Pull Model via Ollama") {
                    HStack {
                        TextField("owner/model-name", text: $hfDraft.modelReference)
                        Button(hfDraft.isPulling ? "Pulling…" : "Pull") {
                            store.startHFPull()
                        }
                        .disabled(hfDraft.isPulling)
                    }
                    if let err = hfDraft.errorMessage {
                        Text(err).font(.caption).foregroundStyle(.red)
                    }
                    if !hfDraft.statusLog.isEmpty {
                        ScrollView {
                            Text(hfDraft.statusLog.joined(separator: "\n"))
                                .font(.system(size: 10, design: .monospaced))
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .frame(height: 70)
                    }
                }
            }
            .formStyle(.grouped)

            if let err = draft.validationError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .padding(.horizontal)
            }

            Divider()
            HStack {
                Button("Cancel") {
                    store.showSettingsSheet = false
                }
                Spacer()
                Button("Save Settings") {
                    var updated = store.settings
                    if draft.apply(to: &updated) {
                        store.saveSettings(updated)
                        store.showSettingsSheet = false
                    }
                }
                .buttonStyle(.borderedProminent)
                .tint(Color.contextualTeal)
                .keyboardShortcut(.defaultAction)
            }
            .padding(14)
        }
        .frame(width: 560, height: 640)
    }
}
