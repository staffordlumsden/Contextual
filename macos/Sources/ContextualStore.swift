import Foundation
import AppKit
import UniformTypeIdentifiers

@MainActor
final class CSVPrepState: ObservableObject {
    @Published var selectedFilePath: String = ""
    @Published var isProcessing: Bool = false
    @Published var lastResult: CSVPrepResult?
    @Published var errorMessage: String?
}

@MainActor
final class HFPullDraft: ObservableObject {
    @Published var modelReference: String = ""
    @Published var isPulling: Bool = false
    @Published var statusLog: [String] = []
    @Published var errorMessage: String?
}

@MainActor
final class SettingsDraft: ObservableObject {
    @Published var ollamaBaseURL: String
    @Published var litertBaseURL: String
    @Published var mlxBaseURL: String
    @Published var afmBaseURL: String
    @Published var mlxServerExecutable: String
    @Published var mlxContextTokens: String
    @Published var litertContextTokens: String
    @Published var systemPrompt: String
    @Published var paramValues: [String: String] = [:]
    @Published var validationError: String?

    init(from settings: ContextualSettings) {
        self.ollamaBaseURL = settings.ollamaBaseURL
        self.litertBaseURL = settings.litertBaseURL
        self.mlxBaseURL = settings.mlxBaseURL
        self.afmBaseURL = settings.afmBaseURL
        self.mlxServerExecutable = settings.mlxServerExecutable
        self.mlxContextTokens = String(settings.mlxContextTokens)
        self.litertContextTokens = String(settings.litertContextTokens)
        self.systemPrompt = settings.systemPrompt

        let p = settings.parameters
        self.paramValues = [
            "temperature": p.temperature.map { String($0) } ?? "",
            "top_p": p.topP.map { String($0) } ?? "",
            "top_k": p.topK.map { String($0) } ?? "",
            "min_p": p.minP.map { String($0) } ?? "",
            "num_predict": p.numPredict.map { String($0) } ?? "",
            "num_ctx": p.numCtx.map { String($0) } ?? "",
            "repeat_penalty": p.repeatPenalty.map { String($0) } ?? "",
            "repeat_last_n": p.repeatLastN.map { String($0) } ?? "",
            "seed": p.seed.map { String($0) } ?? "",
            "num_gpu": p.numGPU.map { String($0) } ?? "",
            "stop": p.stop ?? ""
        ]
    }

    func apply(to settings: inout ContextualSettings) -> Bool {
        validationError = nil
        settings.ollamaBaseURL = ollamaBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        settings.litertBaseURL = litertBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        settings.mlxBaseURL = mlxBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        settings.afmBaseURL = afmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        settings.mlxServerExecutable = mlxServerExecutable.trimmingCharacters(in: .whitespacesAndNewlines)
        settings.systemPrompt = systemPrompt

        if let mCtx = Int(mlxContextTokens.trimmingCharacters(in: .whitespaces)), mCtx > 0 {
            settings.mlxContextTokens = mCtx
        }
        if let lCtx = Int(litertContextTokens.trimmingCharacters(in: .whitespaces)), lCtx > 0 {
            settings.litertContextTokens = lCtx
        }

        var params = GenerationParameters()
        for key in ParameterCatalog.allKeys {
            let val = paramValues[key] ?? ""
            if !params.setParameter(name: key, rawValue: val) {
                validationError = "Invalid value for '\(key)': \(val)"
                return false
            }
        }
        settings.parameters = params
        return true
    }
}

@MainActor
final class ContextualStore: ObservableObject {
    @Published var settings: ContextualSettings
    @Published var activeTab: AppTab = .chat
    @Published var availableModels: [ChatModel] = []
    @Published var embeddingModels: [String] = []
    @Published var selectedModel: ChatModel?
    @Published var selectedEmbeddingModel: String = ""

    @Published var messages: [ChatMessage] = []
    @Published var composerText: String = ""
    @Published var isGenerating: Bool = false
    @Published var isDiscovering: Bool = false
    @Published var statusMessage: String = "Ready"
    @Published var errorBanner: String?

    @Published var ollamaServerState: BackendServerState = .stopped
    @Published var litertServerState: BackendServerState = .stopped
    @Published var mlxServerState: MLXServerState = .stopped
    @Published var afmServerState: BackendServerState = .stopped
    @Published var activeRAGDocument: RAGDocument?
    @Published var isIndexingRAG: Bool = false
    @Published var ragStatusText: String = "No document loaded."

    @Published var showSettingsSheet: Bool = false
    @Published var showStatsPopover: Bool = false
    @Published var showHelpSheet: Bool = false

    @Published var sessionStartTime: Date = Date()
    @Published var totalTurns: Int = 0
    @Published var totalInputTokens: Int = 0
    @Published var totalOutputTokens: Int = 0

    let backendManager = BackendManager()
    let csvState = CSVPrepState()
    let hfPullDraft = HFPullDraft()

    private var streamTask: Task<Void, Never>?
    private var mlxLaunchTask: Task<Void, Never>?

    init() {
        self.settings = ContextualSettings.load()
        Task { await refreshModels() }
    }

    func models(for backend: BackendType) -> [ChatModel] {
        availableModels.filter { $0.backend == backend }
    }

    var contextWindowEstimate: Int {
        guard let model = selectedModel else {
            return settings.parameters.numCtx ?? 4096
        }
        switch model.backend {
        case .ollama: return settings.parameters.numCtx ?? 4096
        case .litert: return settings.litertContextTokens
        case .mlx: return settings.mlxContextTokens
        case .afm: return 4096
        }
    }

    // MARK: - Discovery & Model Selection

    func refreshModels() async {
        isDiscovering = true
        statusMessage = "Scanning local backends…"
        let result = await backendManager.discoverAll(settings: settings)
        availableModels = result.chatModels
        embeddingModels = result.embeddingModels

        if selectedEmbeddingModel.isEmpty || !embeddingModels.contains(selectedEmbeddingModel) {
            selectedEmbeddingModel = embeddingModels.first ?? ""
        }

        ollamaServerState = result.ollamaModelCount > 0
            ? .running(detail: "\(result.ollamaModelCount) model\(result.ollamaModelCount == 1 ? "" : "s")", managed: false)
            : .stopped

        litertServerState = result.litertModelCount > 0
            ? .running(detail: "\(result.litertModelCount) model\(result.litertModelCount == 1 ? "" : "s")", managed: false)
            : .stopped

        if let runningMLX = result.mlxRunningModel {
            if case .starting = mlxServerState {
                // Keep starting state until ensureMLXServer resolves
            } else {
                mlxServerState = .running(model: runningMLX, managed: false)
            }
        } else if case .running(_, let managed) = mlxServerState, !managed {
            mlxServerState = .stopped
        }

        if result.afmRunningModel != nil {
            if case .starting = afmServerState {
                // Keep starting state until ensureAFMServer resolves
            } else {
                afmServerState = .running(detail: ContextualConstants.afmDisplayName, managed: backendManager.isManagingAFM())
            }
        } else if case .running(_, let managed) = afmServerState, !managed {
            afmServerState = .stopped
        }

        if let current = selectedModel,
           !availableModels.contains(where: { $0.id == current.id }) {
            selectedModel = availableModels.first
        } else if selectedModel == nil {
            selectedModel = availableModels.first
        }

        isDiscovering = false
        statusMessage = availableModels.isEmpty
            ? "No models discovered. Start Ollama, LiteRT-LM, or cache an MLX model."
            : "Found \(availableModels.count) model\(availableModels.count == 1 ? "" : "s")"
    }

    func selectModel(_ model: ChatModel) {
        selectedModel = model
        errorBanner = nil

        if model.backend == .mlx {
            mlxLaunchTask?.cancel()
            mlxLaunchTask = Task {
                do {
                    statusMessage = "Starting mlx_lm.server for \(model.model)…"
                    try await backendManager.ensureMLXServer(
                        modelID: model.model,
                        settings: settings
                    ) { [weak self] state in
                        Task { @MainActor in
                            self?.mlxServerState = state
                        }
                    }
                    statusMessage = "MLX ready: \(model.displayName)"
                } catch is CancellationError {
                    // User switched away
                } catch {
                    errorBanner = error.localizedDescription
                    statusMessage = "MLX start failed"
                }
            }
        } else if model.backend == .afm {
            Task {
                do {
                    statusMessage = "Starting Apple Foundation Models (fm serve)…"
                    try await backendManager.ensureAFMServer(settings: settings) { [weak self] state in
                        Task { @MainActor in
                            self?.afmServerState = state
                        }
                    }
                    statusMessage = "Apple FM ready: \(model.displayName)"
                } catch {
                    errorBanner = error.localizedDescription
                    statusMessage = "Apple FM start failed"
                }
            }
        } else {
            statusMessage = "Selected \(model.displayName) (\(model.backendLabel))"
        }
    }

    func stopMLXServer() {
        mlxLaunchTask?.cancel()
        backendManager.stopMLXServer()
        mlxServerState = .stopped
        statusMessage = "MLX server stopped"
    }

    func stopAFMServer() {
        backendManager.stopAFMServer()
        afmServerState = .stopped
        statusMessage = "Apple FM server stopped"
    }

    func setAppearance(_ appearance: AppAppearance) {
        settings.appearance = appearance
        settings.save()
    }

    func shutdown() {
        streamTask?.cancel()
        mlxLaunchTask?.cancel()
        backendManager.stopMLXServer()
        backendManager.stopAFMServer()
    }

    // MARK: - Presets & Session Actions

    func applyPreset(_ preset: ParameterPreset) {
        settings.parameters = preset.parameters
        settings.save()
        appendSystemNotice("Applied **\(preset.label)** preset:\n" + settings.parameters.summaryLines.map { "- `\($0)`" }.joined(separator: "\n"))
    }

    func toggleThinking() {
        settings.thinkingEnabled.toggle()
        settings.save()
        statusMessage = settings.thinkingEnabled ? "Thinking mode enabled" : "Thinking mode disabled"
    }

    func newChat() {
        stopGeneration()
        messages = []
        totalTurns = 0
        totalInputTokens = 0
        totalOutputTokens = 0
        sessionStartTime = Date()
        errorBanner = nil
        statusMessage = "Started new chat"
    }

    func stopGeneration() {
        streamTask?.cancel()
        streamTask = nil
        isGenerating = false
        if let lastIdx = messages.indices.last, messages[lastIdx].isStreaming {
            messages[lastIdx].isStreaming = false
        }
        statusMessage = "Stopped"
    }

    func saveSettings(_ newSettings: ContextualSettings) {
        settings = newSettings
        settings.save()
        statusMessage = "Settings saved"
        Task { await refreshModels() }
    }

    // MARK: - Sending Messages & Slash Commands

    func sendMessage() {
        let raw = composerText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else { return }
        composerText = ""
        errorBanner = nil

        if raw.hasPrefix("/") && handleSlashCommand(raw) {
            return
        }

        guard let model = selectedModel else {
            errorBanner = "Select a chat model from the sidebar first."
            return
        }

        stopGeneration()
        isGenerating = true
        totalTurns += 1

        let userMsg = ChatMessage(role: .user, content: raw)
        messages.append(userMsg)

        let assistantID = UUID()
        let placeholder = ChatMessage(
            id: assistantID,
            role: .assistant,
            content: "",
            reasoning: "",
            modelLabel: "\(model.displayName) · \(model.backend.shortLabel)",
            isStreaming: true
        )
        messages.append(placeholder)

        let started = Date()
        let historySnapshot = messages.dropLast(1)
        let activeRAG = activeRAGDocument
        let topK = settings.ragChunkCount
        let currentSettings = settings

        streamTask = Task {
            do {
                if model.backend == .mlx {
                    statusMessage = "Ensuring mlx_lm.server is running…"
                    try await backendManager.ensureMLXServer(
                        modelID: model.model,
                        settings: currentSettings
                    ) { [weak self] state in
                        Task { @MainActor in
                            self?.mlxServerState = state
                        }
                    }
                } else if model.backend == .afm {
                    statusMessage = "Ensuring Apple Foundation Models (fm serve) is running…"
                    try await backendManager.ensureAFMServer(settings: currentSettings) { [weak self] state in
                        Task { @MainActor in
                            self?.afmServerState = state
                        }
                    }
                }

                var payloadMessages: [[String: String]] = []
                if !currentSettings.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    payloadMessages.append(["role": "system", "content": currentSettings.systemPrompt])
                }

                for (idx, msg) in historySnapshot.enumerated() where msg.role != .system {
                    let isLatestUser = (idx == historySnapshot.count - 1 && msg.role == .user)
                    if isLatestUser, let ragDoc = activeRAG {
                        statusMessage = "Retrieving top \(topK) document chunks…"
                        let ragPrompt = try await RAGEngine.buildRAGPrompt(
                            query: msg.content,
                            document: ragDoc,
                            topK: topK,
                            ollamaBaseURL: currentSettings.ollamaBaseURL
                        )
                        payloadMessages.append(["role": "user", "content": ragPrompt])
                    } else {
                        payloadMessages.append(["role": msg.role.rawValue, "content": msg.content])
                    }
                }

                statusMessage = "Generating with \(model.displayName)…"
                let stream = backendManager.streamChat(
                    model: model,
                    messages: payloadMessages,
                    parameters: currentSettings.parameters,
                    thinkingEnabled: currentSettings.thinkingEnabled,
                    settings: currentSettings
                )

                var fullContent = ""
                var fullReasoning = ""
                var inTokens: Int?
                var outTokens: Int?

                for try await delta in stream {
                    try Task.checkCancellation()
                    if !delta.content.isEmpty { fullContent += delta.content }
                    if !delta.reasoning.isEmpty { fullReasoning += delta.reasoning }
                    if let i = delta.inputTokens { inTokens = i }
                    if let o = delta.outputTokens { outTokens = o }

                    let (parsedReasoning, parsedAnswer) = extractThinkingTags(from: fullContent, existingReasoning: fullReasoning)

                    if let idx = messages.firstIndex(where: { $0.id == assistantID }) {
                        messages[idx].content = parsedAnswer
                        messages[idx].reasoning = parsedReasoning
                        messages[idx].elapsedSeconds = Date().timeIntervalSince(started)
                    }
                }

                let elapsed = Date().timeIntervalSince(started)
                let (finalReasoning, finalAnswer) = extractThinkingTags(from: fullContent, existingReasoning: fullReasoning)

                if let idx = messages.firstIndex(where: { $0.id == assistantID }) {
                    messages[idx].content = finalAnswer
                    messages[idx].reasoning = finalReasoning
                    messages[idx].elapsedSeconds = elapsed
                    messages[idx].inputTokens = inTokens
                    messages[idx].outputTokens = outTokens
                    messages[idx].isStreaming = false
                }
                if let i = inTokens { totalInputTokens += i }
                if let o = outTokens { totalOutputTokens += o }
                statusMessage = String(format: "Completed in %.2fs", elapsed)
            } catch is CancellationError {
                if let idx = messages.firstIndex(where: { $0.id == assistantID }) {
                    messages[idx].isStreaming = false
                }
                statusMessage = "Generation interrupted"
            } catch {
                if let idx = messages.firstIndex(where: { $0.id == assistantID }) {
                    messages[idx].content = "Error: \(error.localizedDescription)"
                    messages[idx].isStreaming = false
                }
                errorBanner = error.localizedDescription
                statusMessage = "Request failed"
            }
            isGenerating = false
            streamTask = nil
        }
    }

    private func extractThinkingTags(from text: String, existingReasoning: String) -> (reasoning: String, answer: String) {
        let pattern = #"<(?:thinking|thought)>([\s\S]*?)</(?:thinking|thought)>"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else {
            return (existingReasoning, text)
        }
        let range = NSRange(text.startIndex..., in: text)
        guard let match = regex.firstMatch(in: text, range: range),
              let innerRange = Range(match.range(at: 1), in: text),
              let fullRange = Range(match.range(at: 0), in: text) else {
            return (existingReasoning, text)
        }
        let extracted = String(text[innerRange]).trimmingCharacters(in: .whitespacesAndNewlines)
        var answer = text
        answer.removeSubrange(fullRange)
        let combinedReasoning = existingReasoning.isEmpty ? extracted : existingReasoning
        return (combinedReasoning, answer.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    private func handleSlashCommand(_ command: String) -> Bool {
        let parts = command.split(separator: " ").map(String.init)
        guard let first = parts.first?.lowercased() else { return false }

        switch first {
        case "/help":
            showHelpSheet = true
            return true
        case "/stats":
            showStatsPopover = true
            return true
        case "/new":
            newChat()
            return true
        case "/save":
            exportConversation()
            return true
        case "/switch":
            Task { await refreshModels() }
            appendSystemNotice("Refreshed model list. Choose a model from the sidebar.")
            return true
        case "/chunks":
            if parts.count >= 2, let n = Int(parts[1]), n > 0 {
                settings.ragChunkCount = n
                settings.save()
                appendSystemNotice("RAG chunk count set to **\(n)**.")
            } else {
                appendSystemNotice("Usage: `/chunks N`")
            }
            return true
        case "/prompt":
            if parts.count >= 2 {
                let prompt = parts.dropFirst().joined(separator: " ")
                settings.systemPrompt = prompt
                settings.save()
                appendSystemNotice("System prompt updated.")
            } else {
                showSettingsSheet = true
            }
            return true
        case "/set":
            guard parts.count >= 2 else { return true }
            let sub = parts[1].lowercased()
            if sub == "think" {
                settings.thinkingEnabled = true
                settings.save()
                appendSystemNotice("Thinking mode **enabled**.")
            } else if sub == "nothink" {
                settings.thinkingEnabled = false
                settings.save()
                appendSystemNotice("Thinking mode **disabled**.")
            } else if let preset = ParameterPreset(rawValue: sub) {
                applyPreset(preset)
            } else if sub == "parameter", parts.count >= 4 {
                let pName = parts[2]
                let pVal = parts.dropFirst(3).joined(separator: " ")
                if settings.parameters.setParameter(name: pName, rawValue: pVal) {
                    settings.save()
                    appendSystemNotice("Set `\(pName)` = `\(pVal)`.")
                } else {
                    appendSystemNotice("Invalid parameter or value: `\(pName) \(pVal)`")
                }
            } else {
                appendSystemNotice("Unknown `/set` command. Try `/set cold`, `/set balanced`, `/set warm`, `/set think`, `/set nothink`, or `/set parameter <name> <value>`.")
            }
            return true
        default:
            return false
        }
    }

    private func appendSystemNotice(_ text: String) {
        messages.append(ChatMessage(role: .system, content: text))
    }

    // MARK: - RAG Document Indexing

    func pickAndIndexDocument() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [
            .plainText, .commaSeparatedText, .pdf,
            UTType(filenameExtension: "md") ?? .plainText,
            UTType(filenameExtension: "docx") ?? .data
        ]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        indexDocument(at: url)
    }

    func indexDocument(at url: URL) {
        guard !selectedEmbeddingModel.isEmpty else {
            errorBanner = "No Ollama embedding model selected. Pull one (e.g. nomic-embed-text) and refresh."
            return
        }
        isIndexingRAG = true
        ragStatusText = "Reading \(url.lastPathComponent)…"
        let embModel = selectedEmbeddingModel
        let baseURL = settings.ollamaBaseURL

        Task {
            do {
                let content = try RAGEngine.readText(from: url)
                let rawChunks = RAGEngine.chunkText(content)
                guard !rawChunks.isEmpty else {
                    throw ContextualError.message("No readable text found in \(url.lastPathComponent).")
                }
                var chunks: [RAGChunk] = []
                for (i, text) in rawChunks.enumerated() {
                    ragStatusText = "Embedding chunk \(i + 1) of \(rawChunks.count)…"
                    let vec = try await RAGEngine.embed(text: text, model: embModel, ollamaBaseURL: baseURL)
                    chunks.append(RAGChunk(id: i, source: url.lastPathComponent, text: text, embedding: vec))
                }
                activeRAGDocument = RAGDocument(
                    filePath: url.path,
                    fileName: url.lastPathComponent,
                    embeddingModel: embModel,
                    chunks: chunks
                )
                ragStatusText = "Indexed \(url.lastPathComponent) (\(chunks.count) chunks) with \(embModel)."
                statusMessage = "RAG ready: \(url.lastPathComponent)"
                activeTab = .chat
                appendSystemNotice("Loaded **\(url.lastPathComponent)** (\(chunks.count) chunks) for RAG using `\(embModel)`. Retrieving top **\(settings.ragChunkCount)** chunks per prompt.")
            } catch {
                ragStatusText = "Failed: \(error.localizedDescription)"
                errorBanner = error.localizedDescription
            }
            isIndexingRAG = false
        }
    }

    func clearRAGDocument() {
        activeRAGDocument = nil
        ragStatusText = "No document loaded."
        statusMessage = "RAG document cleared"
    }

    // MARK: - CSV Preparation

    func pickCSVToClean() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.commaSeparatedText]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        csvState.selectedFilePath = url.path
        csvState.errorMessage = nil
    }

    func runCSVCleaning() {
        guard !csvState.selectedFilePath.isEmpty else {
            csvState.errorMessage = "Select a CSV file first."
            return
        }
        csvState.isProcessing = true
        csvState.errorMessage = nil
        let url = URL(fileURLWithPath: csvState.selectedFilePath)
        Task {
            do {
                let result = try RAGEngine.cleanCSV(at: url)
                csvState.lastResult = result
                settings.parameters = ParameterPreset.csvCleaningDefaults
                settings.save()
                statusMessage = "Cleaned CSV: \(result.outputRows) rows kept"
            } catch {
                csvState.errorMessage = error.localizedDescription
            }
            csvState.isProcessing = false
        }
    }

    func loadCleanedCSVIntoRAG() {
        guard let outputPath = csvState.lastResult?.outputPath else { return }
        indexDocument(at: URL(fileURLWithPath: outputPath))
    }

    // MARK: - Export Conversation

    func exportConversation() {
        guard !messages.isEmpty else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "md") ?? .plainText, .plainText]
        let df = DateFormatter()
        df.dateFormat = "yyyyMMdd_HHmmss"
        panel.nameFieldStringValue = "conversation_\(df.string(from: Date())).md"
        guard panel.runModal() == .OK, let url = panel.url else { return }

        let isPlain = url.pathExtension.lowercased() == "txt"
        var out = ""
        let headerDate = DateFormatter.localizedString(from: Date(), dateStyle: .medium, timeStyle: .short)
        if !isPlain {
            out += "# Chat Conversation\n\n"
            out += "**Model:** \(selectedModel?.displayName ?? "Unknown") (\(selectedModel?.backendLabel ?? ""))\n"
            out += "**Date:** \(headerDate)\n"
            if let rag = activeRAGDocument {
                out += "**Document:** \(rag.fileName)\n"
            }
            out += "\n---\n\n"
        }

        for msg in messages where msg.role != .system {
            if isPlain {
                out += "--- \(msg.role.rawValue.capitalized) ---\n\(msg.content)\n\n"
            } else {
                let heading = msg.role == .user ? "### User" : "### Assistant"
                out += "\(heading)\n\n\(msg.content)\n\n"
            }
        }

        do {
            try out.write(to: url, atomically: true, encoding: .utf8)
            statusMessage = "Saved to \(url.lastPathComponent)"
        } catch {
            errorBanner = "Failed to save conversation: \(error.localizedDescription)"
        }
    }

    // MARK: - Model Pull via Ollama

    func startHFPull() {
        let ref = hfPullDraft.modelReference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !ref.isEmpty else {
            hfPullDraft.errorMessage = "Enter a model reference to pull."
            return
        }
        hfPullDraft.isPulling = true
        hfPullDraft.errorMessage = nil
        hfPullDraft.statusLog = ["Starting ollama pull \(ref)…"]

        Task {
            do {
                try await backendManager.pullOllamaModel(reference: ref) { [weak self] line in
                    Task { @MainActor in
                        guard let self else { return }
                        self.hfPullDraft.statusLog.append(line)
                        if self.hfPullDraft.statusLog.count > 40 {
                            self.hfPullDraft.statusLog.removeFirst(self.hfPullDraft.statusLog.count - 40)
                        }
                    }
                }
                hfPullDraft.statusLog.append("Pull completed.")
                await refreshModels()
            } catch {
                hfPullDraft.errorMessage = error.localizedDescription
            }
            hfPullDraft.isPulling = false
        }
    }
}
