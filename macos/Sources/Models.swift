import Foundation

enum ContextualConstants {
    static let appName = "Contextual"
    static let version = "8.0.1"
    static let displayVersion = "v. 8.0.1 [MLX] (20 December 2026)"
    static let bundleIdentifier = "au.greatbespoke.contextual"

    static let preface = "Contextual: a native macOS app (based on the original CLI) for local chat, RAG, and data prep using local LLMs (.GGUF) served by Ollama, LiteRT-LM, Apple Foundation Models, as well as MLX Safetensors."

    static func loopbackBaseURL(port: Int, suffix: String = "") -> String {
        var comps = URLComponents()
        comps.scheme = "http"
        comps.host = "127.0.0.1"
        comps.port = port
        comps.path = suffix
        return comps.string ?? ""
    }

    static let defaultOllamaBaseURL = loopbackBaseURL(port: 11434)
    static let defaultLiteRTBaseURL = loopbackBaseURL(port: 9379, suffix: "/v1")
    static let defaultMLXBaseURL = loopbackBaseURL(port: 8080, suffix: "/v1")
    static let defaultAFMBaseURL = loopbackBaseURL(port: 1976, suffix: "/v1")

    static let afmModelID = "system"
    static let afmDisplayName = "AFM3 Core Advanced"

    static let chunkSize = 4000
    static let chunkOverlap = 400

    static let defaultMLXContextTokens = 8192
    static let defaultLiteRTContextTokens = 8192
    static let defaultMLXMaxTokens = 1024
    static let defaultLiteRTMaxTokens = 1024
    static let mlxServerStartTimeoutSeconds: TimeInterval = 60
    static let discoveryTimeoutSeconds: TimeInterval = 2.0
    static let inferenceTimeoutSeconds: TimeInterval = 600.0

    static let searchPATH = [
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "\(NSHomeDirectory())/.local/bin",
        "/usr/bin",
        "/bin",
        "/usr/sbin",
        "/sbin"
    ].joined(separator: ":")

    static let configDirURL: URL = {
        URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".config")
            .appendingPathComponent("contextual")
    }()

    static let settingsURL: URL = {
        configDirURL.appendingPathComponent("settings.json")
    }()
}

enum BackendType: String, CaseIterable, Codable, Identifiable {
    case ollama
    case litert
    case mlx
    case afm

    var id: String { rawValue }

    var label: String {
        switch self {
        case .ollama: return "Ollama"
        case .litert: return "LiteRT-LM"
        case .mlx: return "MLX (mlx_lm)"
        case .afm: return "Apple Foundation Models"
        }
    }

    var shortLabel: String {
        switch self {
        case .ollama: return "Ollama"
        case .litert: return "LiteRT"
        case .mlx: return "MLX"
        case .afm: return "Apple FM"
        }
    }

    var sfSymbol: String {
        switch self {
        case .ollama: return "shippingbox"
        case .litert: return "cpu"
        case .mlx: return "bolt.fill"
        case .afm: return "apple.logo"
        }
    }

    var supportedParameters: Set<String> {
        switch self {
        case .ollama:
            return Set(ParameterCatalog.allKeys)
        case .litert:
            return ["seed", "num_predict", "top_k", "top_p", "temperature"]
        case .mlx:
            return ["seed", "num_predict", "top_k", "top_p", "min_p", "temperature", "repeat_penalty", "stop"]
        case .afm:
            return ["num_predict", "temperature"]
        }
    }
}

struct ChatModel: Identifiable, Hashable, Codable {
    let backend: BackendType
    let model: String
    let isCachedOnly: Bool

    init(backend: BackendType, model: String, isCachedOnly: Bool = false) {
        self.backend = backend
        self.model = model
        self.isCachedOnly = isCachedOnly
    }

    var id: String { "\(backend.rawValue)::\(model)" }

    var displayName: String {
        if backend == .afm && model == ContextualConstants.afmModelID {
            return ContextualConstants.afmDisplayName
        }
        return model
    }

    var backendLabel: String { backend.label }
}

enum ParameterCatalog {
    static let allKeys: [String] = [
        "temperature", "top_p", "top_k", "min_p",
        "num_predict", "num_ctx", "repeat_penalty",
        "repeat_last_n", "seed", "num_gpu", "stop"
    ]

    static let descriptions: [String: String] = [
        "seed": "Random number seed",
        "num_predict": "Maximum number of tokens to generate",
        "top_k": "Sample from the top k tokens",
        "top_p": "Cumulative probability sampling threshold",
        "min_p": "Minimum probability ratio vs top token",
        "num_ctx": "Context window size in tokens",
        "temperature": "Sampling creativity (0.0-2.0)",
        "repeat_penalty": "Repetition penalty multiplier",
        "repeat_last_n": "Lookback window for repetition penalty",
        "num_gpu": "Number of layers offloaded to GPU",
        "stop": "Stop sequence string"
    ]
}

enum ParameterPreset: String, CaseIterable, Identifiable {
    case cold
    case balanced
    case warm

    var id: String { rawValue }

    var label: String {
        rawValue.capitalized
    }

    var parameters: GenerationParameters {
        switch self {
        case .cold:
            return GenerationParameters(
                numPredict: 1024,
                topP: 0.85,
                temperature: 0.35,
                repeatPenalty: 1.10
            )
        case .balanced:
            return GenerationParameters(
                numPredict: 768,
                topP: 0.97,
                temperature: 0.70,
                repeatPenalty: 1.15
            )
        case .warm:
            return GenerationParameters(
                numPredict: 768,
                topP: 0.95,
                temperature: 0.95,
                repeatPenalty: 1.05
            )
        }
    }

    static var csvCleaningDefaults: GenerationParameters {
        GenerationParameters(
            seed: 42,
            numPredict: 2048,
            topK: 50,
            topP: 0.90,
            numCtx: 8192,
            temperature: 0.20,
            repeatPenalty: 1.10,
            stop: "<<END>>"
        )
    }
}

struct GenerationParameters: Codable, Equatable {
    var seed: Int?
    var numPredict: Int?
    var topK: Int?
    var topP: Double?
    var minP: Double?
    var numCtx: Int?
    var temperature: Double?
    var repeatPenalty: Double?
    var repeatLastN: Int?
    var numGPU: Int?
    var stop: String?

    func activeKeys(for backend: BackendType) -> [String] {
        let supported = backend.supportedParameters
        var keys: [String] = []
        if seed != nil && supported.contains("seed") { keys.append("seed") }
        if numPredict != nil && supported.contains("num_predict") { keys.append("num_predict") }
        if topK != nil && supported.contains("top_k") { keys.append("top_k") }
        if topP != nil && supported.contains("top_p") { keys.append("top_p") }
        if minP != nil && supported.contains("min_p") { keys.append("min_p") }
        if numCtx != nil && supported.contains("num_ctx") { keys.append("num_ctx") }
        if temperature != nil && supported.contains("temperature") { keys.append("temperature") }
        if repeatPenalty != nil && supported.contains("repeat_penalty") { keys.append("repeat_penalty") }
        if repeatLastN != nil && supported.contains("repeat_last_n") { keys.append("repeat_last_n") }
        if numGPU != nil && supported.contains("num_gpu") { keys.append("num_gpu") }
        if let s = stop, !s.isEmpty, supported.contains("stop") { keys.append("stop") }
        return keys
    }

    func inactiveKeys(for backend: BackendType) -> [String] {
        let supported = backend.supportedParameters
        var keys: [String] = []
        if seed != nil && !supported.contains("seed") { keys.append("seed") }
        if numPredict != nil && !supported.contains("num_predict") { keys.append("num_predict") }
        if topK != nil && !supported.contains("top_k") { keys.append("top_k") }
        if topP != nil && !supported.contains("top_p") { keys.append("top_p") }
        if minP != nil && !supported.contains("min_p") { keys.append("min_p") }
        if numCtx != nil && !supported.contains("num_ctx") { keys.append("num_ctx") }
        if temperature != nil && !supported.contains("temperature") { keys.append("temperature") }
        if repeatPenalty != nil && !supported.contains("repeat_penalty") { keys.append("repeat_penalty") }
        if repeatLastN != nil && !supported.contains("repeat_last_n") { keys.append("repeat_last_n") }
        if numGPU != nil && !supported.contains("num_gpu") { keys.append("num_gpu") }
        if let s = stop, !s.isEmpty, !supported.contains("stop") { keys.append("stop") }
        return keys
    }

    mutating func setParameter(name: String, rawValue: String) -> Bool {
        let trimmed = rawValue.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed.lowercased() == "none" || trimmed.lowercased() == "unset" {
            switch name {
            case "seed": seed = nil
            case "num_predict": numPredict = nil
            case "top_k": topK = nil
            case "top_p": topP = nil
            case "min_p": minP = nil
            case "num_ctx": numCtx = nil
            case "temperature": temperature = nil
            case "repeat_penalty": repeatPenalty = nil
            case "repeat_last_n": repeatLastN = nil
            case "num_gpu": numGPU = nil
            case "stop": stop = nil
            default: return false
            }
            return true
        }
        switch name {
        case "seed":
            guard let v = Int(trimmed) else { return false }
            seed = v
        case "num_predict":
            guard let v = Int(trimmed) else { return false }
            numPredict = v
        case "top_k":
            guard let v = Int(trimmed) else { return false }
            topK = v
        case "top_p":
            guard let v = Double(trimmed) else { return false }
            topP = v
        case "min_p":
            guard let v = Double(trimmed) else { return false }
            minP = v
        case "num_ctx":
            guard let v = Int(trimmed) else { return false }
            numCtx = v
        case "temperature":
            guard let v = Double(trimmed) else { return false }
            temperature = v
        case "repeat_penalty":
            guard let v = Double(trimmed) else { return false }
            repeatPenalty = v
        case "repeat_last_n":
            guard let v = Int(trimmed) else { return false }
            repeatLastN = v
        case "num_gpu":
            guard let v = Int(trimmed) else { return false }
            numGPU = v
        case "stop":
            stop = trimmed
        default:
            return false
        }
        return true
    }

    var summaryLines: [String] {
        var lines: [String] = []
        if let v = temperature { lines.append("temperature: \(String(format: "%.2f", v))") }
        if let v = topP { lines.append("top_p: \(String(format: "%.2f", v))") }
        if let v = topK { lines.append("top_k: \(v)") }
        if let v = minP { lines.append("min_p: \(String(format: "%.2f", v))") }
        if let v = numPredict { lines.append("num_predict: \(v)") }
        if let v = numCtx { lines.append("num_ctx: \(v)") }
        if let v = repeatPenalty { lines.append("repeat_penalty: \(String(format: "%.2f", v))") }
        if let v = repeatLastN { lines.append("repeat_last_n: \(v)") }
        if let v = seed { lines.append("seed: \(v)") }
        if let v = numGPU { lines.append("num_gpu: \(v)") }
        if let v = stop, !v.isEmpty { lines.append("stop: \(v)") }
        return lines
    }
}

enum AppAppearance: String, CaseIterable, Codable, Identifiable {
    case system
    case light
    case dark

    var id: String { rawValue }

    var label: String {
        switch self {
        case .system: return "System"
        case .light: return "Light"
        case .dark: return "Dark"
        }
    }

    var sfSymbol: String {
        switch self {
        case .system: return "circle.lefthalf.filled"
        case .light: return "sun.max.fill"
        case .dark: return "moon.fill"
        }
    }
}

struct ContextualSettings: Codable, Equatable {
    var ollamaBaseURL: String = ContextualConstants.defaultOllamaBaseURL
    var litertBaseURL: String = ContextualConstants.defaultLiteRTBaseURL
    var mlxBaseURL: String = ContextualConstants.defaultMLXBaseURL
    var afmBaseURL: String = ContextualConstants.defaultAFMBaseURL
    var mlxServerExecutable: String = ""
    var mlxContextTokens: Int = ContextualConstants.defaultMLXContextTokens
    var litertContextTokens: Int = ContextualConstants.defaultLiteRTContextTokens
    var systemPrompt: String = ""
    var thinkingEnabled: Bool = false
    var ragChunkCount: Int = 5
    var appearance: AppAppearance = .system
    var parameters: GenerationParameters = ParameterPreset.balanced.parameters

    init() {}

    enum CodingKeys: String, CodingKey {
        case ollamaBaseURL, litertBaseURL, mlxBaseURL, afmBaseURL
        case mlxServerExecutable, mlxContextTokens, litertContextTokens
        case systemPrompt, thinkingEnabled, ragChunkCount, appearance, parameters
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        ollamaBaseURL = try c.decodeIfPresent(String.self, forKey: .ollamaBaseURL) ?? ContextualConstants.defaultOllamaBaseURL
        litertBaseURL = try c.decodeIfPresent(String.self, forKey: .litertBaseURL) ?? ContextualConstants.defaultLiteRTBaseURL
        mlxBaseURL = try c.decodeIfPresent(String.self, forKey: .mlxBaseURL) ?? ContextualConstants.defaultMLXBaseURL
        afmBaseURL = try c.decodeIfPresent(String.self, forKey: .afmBaseURL) ?? ContextualConstants.defaultAFMBaseURL
        mlxServerExecutable = try c.decodeIfPresent(String.self, forKey: .mlxServerExecutable) ?? ""
        mlxContextTokens = try c.decodeIfPresent(Int.self, forKey: .mlxContextTokens) ?? ContextualConstants.defaultMLXContextTokens
        litertContextTokens = try c.decodeIfPresent(Int.self, forKey: .litertContextTokens) ?? ContextualConstants.defaultLiteRTContextTokens
        systemPrompt = try c.decodeIfPresent(String.self, forKey: .systemPrompt) ?? ""
        thinkingEnabled = try c.decodeIfPresent(Bool.self, forKey: .thinkingEnabled) ?? false
        ragChunkCount = try c.decodeIfPresent(Int.self, forKey: .ragChunkCount) ?? 5
        appearance = try c.decodeIfPresent(AppAppearance.self, forKey: .appearance) ?? .system
        parameters = try c.decodeIfPresent(GenerationParameters.self, forKey: .parameters) ?? ParameterPreset.balanced.parameters
    }

    static func load() -> ContextualSettings {
        guard let data = try? Data(contentsOf: ContextualConstants.settingsURL),
              let decoded = try? JSONDecoder().decode(ContextualSettings.self, from: data) else {
            return ContextualSettings()
        }
        return decoded
    }

    func save() {
        do {
            let fm = FileManager.default
            let dir = ContextualConstants.configDirURL
            if !fm.fileExists(atPath: dir.path) {
                try fm.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(self)
            let tmpURL = dir.appendingPathComponent("settings.json.tmp")
            try data.write(to: tmpURL)
            try fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: tmpURL.path)
            if fm.fileExists(atPath: ContextualConstants.settingsURL.path) {
                _ = try fm.replaceItemAt(ContextualConstants.settingsURL, withItemAt: tmpURL)
            } else {
                try fm.moveItem(at: tmpURL, to: ContextualConstants.settingsURL)
            }
        } catch {
            // Non-fatal persistence failure
        }
    }
}

enum ChatRole: String, Codable {
    case system
    case user
    case assistant
}

struct ChatMessage: Identifiable, Equatable {
    let id: UUID
    let role: ChatRole
    var content: String
    var reasoning: String
    let timestamp: Date
    var modelLabel: String?
    var elapsedSeconds: Double?
    var inputTokens: Int?
    var outputTokens: Int?
    var isStreaming: Bool

    init(
        id: UUID = UUID(),
        role: ChatRole,
        content: String,
        reasoning: String = "",
        timestamp: Date = Date(),
        modelLabel: String? = nil,
        elapsedSeconds: Double? = nil,
        inputTokens: Int? = nil,
        outputTokens: Int? = nil,
        isStreaming: Bool = false
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.timestamp = timestamp
        self.modelLabel = modelLabel
        self.elapsedSeconds = elapsedSeconds
        self.inputTokens = inputTokens
        self.outputTokens = outputTokens
        self.isStreaming = isStreaming
    }
}

struct StreamDelta {
    var content: String = ""
    var reasoning: String = ""
    var inputTokens: Int?
    var outputTokens: Int?
    var done: Bool = false
}

struct RAGChunk: Identifiable {
    let id: Int
    let source: String
    let text: String
    let embedding: [Float]
}

struct RAGDocument {
    let filePath: String
    let fileName: String
    let embeddingModel: String
    let chunks: [RAGChunk]
}

struct CSVPrepResult {
    let inputPath: String
    let outputPath: String
    let inputRows: Int
    let outputRows: Int
    let droppedRows: Int
    let previewLines: [String]
}

enum BackendServerState: Equatable {
    case stopped
    case starting(detail: String)
    case running(detail: String, managed: Bool)
    case error(message: String)

    var statusText: String {
        switch self {
        case .stopped: return "Stopped"
        case .starting(let detail): return "Starting \(detail)…"
        case .running(let detail, let managed):
            return managed ? "Running (managed): \(detail)" : "Running (external): \(detail)"
        case .error(let msg): return "Error: \(msg)"
        }
    }

    var isRunning: Bool {
        if case .running = self { return true }
        return false
    }

    var isBusy: Bool {
        if case .starting = self { return true }
        return false
    }
}

enum MLXServerState: Equatable {
    case stopped
    case starting(model: String)
    case running(model: String, managed: Bool)
    case error(message: String)

    var statusText: String {
        switch self {
        case .stopped: return "Stopped"
        case .starting(let model): return "Starting \(model)…"
        case .running(let model, let managed):
            return managed ? "Running (managed): \(model)" : "Running (external): \(model)"
        case .error(let msg): return "Error: \(msg)"
        }
    }

    var isRunning: Bool {
        if case .running = self { return true }
        return false
    }

    var isBusy: Bool {
        if case .starting = self { return true }
        return false
    }
}

enum AppTab: String, CaseIterable, Identifiable {
    case chat
    case rag
    case csv

    var id: String { rawValue }

    var label: String {
        switch self {
        case .chat: return "Chat"
        case .rag: return "RAG Docs"
        case .csv: return "CSV Prep"
        }
    }

    var sfSymbol: String {
        switch self {
        case .chat: return "bubble.left.and.text.bubble.right"
        case .rag: return "doc.text.magnifyingglass"
        case .csv: return "tablecells"
        }
    }
}

enum ContextualError: LocalizedError {
    case message(String)
    case httpError(status: Int, body: String)
    case noModelSelected
    case executableNotFound(String)
    case serverStartTimeout(String)

    var errorDescription: String? {
        switch self {
        case .message(let msg): return msg
        case .httpError(let status, let body):
            let clean = body.trimmingCharacters(in: .whitespacesAndNewlines)
            return clean.isEmpty ? "HTTP \(status)" : "HTTP \(status): \(clean)"
        case .noModelSelected: return "Select a chat model first."
        case .executableNotFound(let name): return "\(name) not found on PATH."
        case .serverStartTimeout(let name): return "\(name) did not become ready before timing out."
        }
    }
}
