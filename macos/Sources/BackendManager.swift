import Foundation

final class BackendManager {
    private var mlxProcess: Process?
    private var mlxProcessModel: String?
    private var afmProcess: Process?
    private let processLock = NSLock()

    private let reservedTokenRegex = try? NSRegularExpression(
        pattern: #"(?:\[multimodal\]|<unused\d+>|<mask>)"#,
        options: [.caseInsensitive]
    )

    deinit {
        stopMLXServer()
        stopAFMServer()
    }

    // MARK: - Discovery

    struct DiscoverySnapshot {
        let chatModels: [ChatModel]
        let embeddingModels: [String]
        let mlxRunningModel: String?
        let ollamaModelCount: Int
        let litertModelCount: Int
        let afmRunningModel: String?
    }

    func discoverAll(settings: ContextualSettings) async -> DiscoverySnapshot {
        async let ollamaModels = discoverOllamaModels(baseURL: settings.ollamaBaseURL)
        async let litertModels = discoverOpenAIModels(baseURL: settings.litertBaseURL, backend: .litert)
        async let mlxServerModels = discoverOpenAIModels(baseURL: settings.mlxBaseURL, backend: .mlx)
        async let afmModels = discoverOpenAIModels(baseURL: settings.afmBaseURL, backend: .afm)

        let ollama = await ollamaModels
        let litert = await litertModels
        let mlxServed = await mlxServerModels
        let afm = await afmModels

        let embeddingModels = ollama
            .filter { $0.model.lowercased().contains("embed") }
            .map { $0.model }
            .sorted { a, b in
                if a == "nomic-embed-text" { return true }
                if b == "nomic-embed-text" { return false }
                return a < b
            }

        let ollamaChat = ollama.filter { !$0.model.lowercased().contains("embed") }

        var mlxCombined: [ChatModel] = mlxServed
        let servedIDs = Set(mlxServed.map { $0.model })
        let localCached = discoverLocalMLXCacheModels()
        for id in localCached where !servedIDs.contains(id) {
            mlxCombined.append(ChatModel(backend: .mlx, model: id, isCachedOnly: true))
        }

        let afmFinal: [ChatModel] = afm.isEmpty
            ? (findExecutable(named: "fm") != nil
                ? [ChatModel(backend: .afm, model: ContextualConstants.afmModelID, isCachedOnly: true)]
                : [])
            : afm

        var all: [ChatModel] = []
        all.append(contentsOf: ollamaChat)
        all.append(contentsOf: litert)
        all.append(contentsOf: mlxCombined)
        all.append(contentsOf: afmFinal)

        return DiscoverySnapshot(
            chatModels: all,
            embeddingModels: embeddingModels,
            mlxRunningModel: mlxServed.first?.model,
            ollamaModelCount: ollama.count,
            litertModelCount: litert.count,
            afmRunningModel: afm.first?.model
        )
    }

    private func discoverOllamaModels(baseURL: String) async -> [ChatModel] {
        let base = baseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let url = URL(string: "\(base)/api/tags") else { return [] }
        var req = URLRequest(url: url, timeoutInterval: ContextualConstants.discoveryTimeoutSeconds)
        req.httpMethod = "GET"
        do {
            let (data, response) = try await URLSession.shared.data(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200,
                  let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let models = json["models"] as? [[String: Any]] else {
                return []
            }
            return models.compactMap { item in
                guard let name = item["name"] as? String ?? item["model"] as? String, !name.isEmpty else { return nil }
                return ChatModel(backend: .ollama, model: name)
            }.sorted { $0.model < $1.model }
        } catch {
            return []
        }
    }

    func discoverOpenAIModels(baseURL: String, backend: BackendType) async -> [ChatModel] {
        let base = baseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let url = URL(string: "\(base)/models") else { return [] }
        var req = URLRequest(url: url, timeoutInterval: ContextualConstants.discoveryTimeoutSeconds)
        req.httpMethod = "GET"
        do {
            let (data, response) = try await URLSession.shared.data(for: req)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200,
                  let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let dataArr = json["data"] as? [[String: Any]] else {
                return []
            }
            return dataArr.compactMap { item in
                guard let id = item["id"] as? String, !id.isEmpty else { return nil }
                return ChatModel(backend: backend, model: id)
            }
        } catch {
            return []
        }
    }

    func discoverLocalMLXCacheModels() -> [String] {
        let fm = FileManager.default
        let env = ProcessInfo.processInfo.environment
        let cacheDir: URL
        if let explicit = env["HF_HUB_CACHE"] ?? env["HUGGINGFACE_HUB_CACHE"], !explicit.isEmpty {
            cacheDir = URL(fileURLWithPath: explicit)
        } else if let hfHome = env["HF_HOME"], !hfHome.isEmpty {
            cacheDir = URL(fileURLWithPath: hfHome).appendingPathComponent("hub")
        } else {
            cacheDir = URL(fileURLWithPath: NSHomeDirectory())
                .appendingPathComponent(".cache/huggingface/hub")
        }

        guard let entries = try? fm.contentsOfDirectory(
            at: cacheDir,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        var found: [String] = []
        for entry in entries where entry.lastPathComponent.hasPrefix("models--") {
            let snapshotsDir = entry.appendingPathComponent("snapshots")
            guard let snapshots = try? fm.contentsOfDirectory(
                at: snapshotsDir,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) else {
                continue
            }
            var hasConfigAndSafetensors = false
            for snap in snapshots {
                let configURL = snap.appendingPathComponent("config.json")
                guard fm.fileExists(atPath: configURL.path),
                      let files = try? fm.contentsOfDirectory(atPath: snap.path) else {
                    continue
                }
                if files.contains(where: { $0.hasSuffix(".safetensors") }) {
                    hasConfigAndSafetensors = true
                    break
                }
            }
            if hasConfigAndSafetensors {
                let repo = entry.lastPathComponent
                    .replacingOccurrences(of: "models--", with: "")
                    .replacingOccurrences(of: "--", with: "/")
                found.append(repo)
            }
        }
        return found.sorted()
    }

    // MARK: - MLX Background Server Lifecycle

    func findExecutable(named name: String, overridePath: String = "") -> String? {
        let fm = FileManager.default
        if !overridePath.isEmpty {
            let expanded = (overridePath as NSString).expandingTildeInPath
            if fm.isExecutableFile(atPath: expanded) {
                return expanded
            }
        }
        let candidates = ContextualConstants.searchPATH
            .split(separator: ":")
            .map { "\($0)/\(name)" }
        for path in candidates where fm.isExecutableFile(atPath: path) {
            return path
        }
        return nil
    }

    func ensureMLXServer(
        modelID: String,
        settings: ContextualSettings,
        onStatus: @escaping (MLXServerState) -> Void
    ) async throws {
        // 1. Check if an external or already-managed server is already serving this exact model
        let existing = await discoverOpenAIModels(baseURL: settings.mlxBaseURL, backend: .mlx)
        if existing.contains(where: { $0.model == modelID }) {
            let managed = isManagingMLXModel(modelID)
            onStatus(.running(model: modelID, managed: managed))
            return
        }

        // 2. If we manage a different model process, stop it first
        stopMLXServer()

        guard let executable = findExecutable(named: "mlx_lm.server", overridePath: settings.mlxServerExecutable) else {
            let err = ContextualError.executableNotFound("mlx_lm.server")
            onStatus(.error(message: err.localizedDescription))
            throw err
        }

        guard let parsed = URL(string: settings.mlxBaseURL),
              let host = parsed.host else {
            let err = ContextualError.message("Invalid MLX base URL.")
            onStatus(.error(message: err.localizedDescription))
            throw err
        }
        let port = parsed.port ?? 8080

        onStatus(.starting(model: modelID))

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = [
            "--model", modelID,
            "--host", host,
            "--port", String(port)
        ]
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = ContextualConstants.searchPATH + ":" + (env["PATH"] ?? "")
        proc.environment = env
        proc.standardOutput = FileHandle.nullDevice
        let errPipe = Pipe()
        proc.standardError = errPipe

        do {
            try proc.run()
        } catch {
            onStatus(.error(message: error.localizedDescription))
            throw error
        }

        processLock.lock()
        mlxProcess = proc
        mlxProcessModel = modelID
        processLock.unlock()

        // 3. Poll /models until ready or timeout
        let deadline = Date().addingTimeInterval(ContextualConstants.mlxServerStartTimeoutSeconds)
        while Date() < deadline {
            try Task.checkCancellation()
            if !proc.isRunning {
                let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
                let errText = String(data: errData, encoding: .utf8)?
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                stopMLXServer()
                let msg = errText.isEmpty
                    ? "mlx_lm.server exited with status \(proc.terminationStatus)."
                    : "mlx_lm.server exited: \(errText.suffix(300))"
                onStatus(.error(message: msg))
                throw ContextualError.message(msg)
            }
            let served = await discoverOpenAIModels(baseURL: settings.mlxBaseURL, backend: .mlx)
            if served.contains(where: { $0.model == modelID }) || !served.isEmpty {
                onStatus(.running(model: modelID, managed: true))
                return
            }
            try await Task.sleep(nanoseconds: 500_000_000)
        }

        stopMLXServer()
        let timeoutErr = ContextualError.serverStartTimeout("mlx_lm.server (\(modelID))")
        onStatus(.error(message: timeoutErr.localizedDescription))
        throw timeoutErr
    }

    func stopMLXServer() {
        processLock.lock()
        let proc = mlxProcess
        mlxProcess = nil
        mlxProcessModel = nil
        processLock.unlock()

        guard let proc, proc.isRunning else { return }
        proc.terminate()
        let deadline = Date().addingTimeInterval(3.0)
        while proc.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.1)
        }
        if proc.isRunning {
            kill(proc.processIdentifier, SIGKILL)
        }
    }

    private func isManagingMLXModel(_ modelID: String) -> Bool {
        processLock.lock()
        defer { processLock.unlock() }
        guard let proc = mlxProcess, proc.isRunning else { return false }
        return mlxProcessModel == modelID
    }

    // MARK: - Apple Foundation Models (fm serve) Lifecycle

    func isManagingAFM() -> Bool {
        processLock.lock()
        defer { processLock.unlock() }
        guard let proc = afmProcess, proc.isRunning else { return false }
        return true
    }

    func ensureAFMServer(
        settings: ContextualSettings,
        onStatus: ((BackendServerState) -> Void)? = nil
    ) async throws {
        let existing = await discoverOpenAIModels(baseURL: settings.afmBaseURL, backend: .afm)
        if !existing.isEmpty {
            onStatus?(.running(detail: ContextualConstants.afmDisplayName, managed: isManagingAFM()))
            return
        }

        guard let fmExecutable = findExecutable(named: "fm") else {
            let err = ContextualError.executableNotFound("fm")
            onStatus?(.error(message: err.localizedDescription))
            throw err
        }

        guard let parsed = URL(string: settings.afmBaseURL),
              let host = parsed.host else {
            let err = ContextualError.message("Invalid Apple FM base URL.")
            onStatus?(.error(message: err.localizedDescription))
            throw err
        }
        let port = parsed.port ?? 1976

        onStatus?(.starting(detail: "fm serve"))

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: fmExecutable)
        proc.arguments = ["serve", "--host", host, "--port", String(port)]
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = ContextualConstants.searchPATH + ":" + (env["PATH"] ?? "")
        proc.environment = env
        proc.standardOutput = FileHandle.nullDevice
        let errPipe = Pipe()
        proc.standardError = errPipe

        do {
            try proc.run()
        } catch {
            onStatus?(.error(message: error.localizedDescription))
            throw error
        }

        processLock.lock()
        afmProcess = proc
        processLock.unlock()

        let deadline = Date().addingTimeInterval(15.0)
        while Date() < deadline {
            try Task.checkCancellation()
            if !proc.isRunning {
                let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
                let errText = String(data: errData, encoding: .utf8)?
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                stopAFMServer()
                let msg = errText.isEmpty
                    ? "fm serve exited with status \(proc.terminationStatus)."
                    : "fm serve exited: \(errText.suffix(300))"
                onStatus?(.error(message: msg))
                throw ContextualError.message(msg)
            }
            let served = await discoverOpenAIModels(baseURL: settings.afmBaseURL, backend: .afm)
            if !served.isEmpty {
                onStatus?(.running(detail: ContextualConstants.afmDisplayName, managed: true))
                return
            }
            try await Task.sleep(nanoseconds: 500_000_000)
        }

        stopAFMServer()
        let err = ContextualError.serverStartTimeout("fm serve")
        onStatus?(.error(message: err.localizedDescription))
        throw err
    }

    func stopAFMServer() {
        processLock.lock()
        let proc = afmProcess
        afmProcess = nil
        processLock.unlock()

        guard let proc, proc.isRunning else { return }
        proc.terminate()
        let deadline = Date().addingTimeInterval(3.0)
        while proc.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.1)
        }
        if proc.isRunning {
            kill(proc.processIdentifier, SIGKILL)
        }
    }

    // MARK: - Streaming Chat Dispatch

    func streamChat(
        model: ChatModel,
        messages: [[String: String]],
        parameters: GenerationParameters,
        thinkingEnabled: Bool,
        settings: ContextualSettings
    ) -> AsyncThrowingStream<StreamDelta, Error> {
        switch model.backend {
        case .ollama:
            return streamOllamaChat(
                baseURL: settings.ollamaBaseURL,
                model: model.model,
                messages: messages,
                parameters: parameters,
                thinkingEnabled: thinkingEnabled
            )
        case .litert, .mlx, .afm:
            let baseURL: String
            switch model.backend {
            case .litert: baseURL = settings.litertBaseURL
            case .mlx: baseURL = settings.mlxBaseURL
            case .afm: baseURL = settings.afmBaseURL
            default: baseURL = settings.mlxBaseURL
            }
            return streamOpenAIChat(
                backend: model.backend,
                baseURL: baseURL,
                model: model.model,
                messages: messages,
                parameters: parameters,
                thinkingEnabled: thinkingEnabled
            )
        }
    }

    private func streamOllamaChat(
        baseURL: String,
        model: String,
        messages: [[String: String]],
        parameters: GenerationParameters,
        thinkingEnabled: Bool
    ) -> AsyncThrowingStream<StreamDelta, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let base = baseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
                    guard let url = URL(string: "\(base)/api/chat") else {
                        throw ContextualError.message("Invalid Ollama URL.")
                    }

                    var options: [String: Any] = [:]
                    if let v = parameters.seed { options["seed"] = v }
                    if let v = parameters.numPredict { options["num_predict"] = v }
                    if let v = parameters.topK { options["top_k"] = v }
                    if let v = parameters.topP { options["top_p"] = v }
                    if let v = parameters.minP { options["min_p"] = v }
                    if let v = parameters.numCtx { options["num_ctx"] = v }
                    if let v = parameters.temperature { options["temperature"] = v }
                    if let v = parameters.repeatPenalty { options["repeat_penalty"] = v }
                    if let v = parameters.repeatLastN { options["repeat_last_n"] = v }
                    if let v = parameters.numGPU { options["num_gpu"] = v }
                    if let v = parameters.stop, !v.isEmpty { options["stop"] = [v] }

                    var body: [String: Any] = [
                        "model": model,
                        "messages": messages,
                        "stream": true,
                        "keep_alive": "30m",
                        "think": thinkingEnabled
                    ]
                    if !options.isEmpty {
                        body["options"] = options
                    }

                    var req = URLRequest(url: url, timeoutInterval: ContextualConstants.inferenceTimeoutSeconds)
                    req.httpMethod = "POST"
                    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                    req.httpBody = try JSONSerialization.data(withJSONObject: body)

                    let (bytes, response) = try await URLSession.shared.bytes(for: req)
                    guard let http = response as? HTTPURLResponse else {
                        throw ContextualError.message("Invalid response from Ollama.")
                    }
                    guard http.statusCode == 200 else {
                        var errText = ""
                        for try await line in bytes.lines { errText.append(line) }
                        throw ContextualError.httpError(status: http.statusCode, body: errText)
                    }

                    for try await line in bytes.lines {
                        try Task.checkCancellation()
                        guard let data = line.data(using: .utf8),
                              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                            continue
                        }
                        if let err = json["error"] as? String {
                            throw ContextualError.message(err)
                        }
                        let messageObj = json["message"] as? [String: Any]
                        let content = messageObj?["content"] as? String ?? ""
                        let thinking = messageObj?["thinking"] as? String ?? ""
                        let done = json["done"] as? Bool ?? false
                        let inTok = json["prompt_eval_count"] as? Int
                        let outTok = json["eval_count"] as? Int

                        continuation.yield(StreamDelta(
                            content: content,
                            reasoning: thinking,
                            inputTokens: inTok,
                            outputTokens: outTok,
                            done: done
                        ))
                        if done { break }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func streamOpenAIChat(
        backend: BackendType,
        baseURL: String,
        model: String,
        messages: [[String: String]],
        parameters: GenerationParameters,
        thinkingEnabled: Bool
    ) -> AsyncThrowingStream<StreamDelta, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let base = baseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
                    guard let url = URL(string: "\(base)/chat/completions") else {
                        throw ContextualError.message("Invalid \(backend.label) URL.")
                    }

                    var body: [String: Any] = [
                        "model": model,
                        "messages": messages,
                        "stream": true
                    ]

                    switch backend {
                    case .mlx:
                        body["max_tokens"] = parameters.numPredict ?? ContextualConstants.defaultMLXMaxTokens
                        if let v = parameters.temperature { body["temperature"] = v }
                        if let v = parameters.topP { body["top_p"] = v }
                        if let v = parameters.topK { body["top_k"] = v }
                        if let v = parameters.minP { body["min_p"] = v }
                        if let v = parameters.repeatPenalty { body["repetition_penalty"] = v }
                        if let v = parameters.seed { body["seed"] = v }
                        if let v = parameters.stop, !v.isEmpty { body["stop"] = [v] }
                        body["stream_options"] = ["include_usage": true]
                        body["chat_template_kwargs"] = ["enable_thinking": thinkingEnabled]

                    case .litert:
                        body["max_tokens"] = parameters.numPredict ?? ContextualConstants.defaultLiteRTMaxTokens
                        if let v = parameters.temperature { body["temperature"] = v }
                        if let v = parameters.topP { body["top_p"] = v }
                        if let v = parameters.topK { body["top_k"] = v }
                        if let v = parameters.seed { body["seed"] = v }

                    case .afm:
                        if let v = parameters.numPredict { body["max_tokens"] = v }
                        if let v = parameters.temperature { body["temperature"] = v }

                    default:
                        break
                    }

                    var req = URLRequest(url: url, timeoutInterval: ContextualConstants.inferenceTimeoutSeconds)
                    req.httpMethod = "POST"
                    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                    req.httpBody = try JSONSerialization.data(withJSONObject: body)

                    let (bytes, response) = try await URLSession.shared.bytes(for: req)
                    guard let http = response as? HTTPURLResponse else {
                        throw ContextualError.message("Invalid response from \(backend.label).")
                    }
                    guard http.statusCode == 200 else {
                        var errText = ""
                        for try await line in bytes.lines { errText.append(line) }
                        throw ContextualError.httpError(status: http.statusCode, body: errText)
                    }

                    var accumulatedText = ""
                    var accumulatedReasoning = ""

                    for try await line in bytes.lines {
                        try Task.checkCancellation()
                        guard line.hasPrefix("data:") else { continue }
                        let payload = String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces)
                        if payload == "[DONE]" {
                            continuation.yield(StreamDelta(done: true))
                            break
                        }
                        guard let data = payload.data(using: .utf8),
                              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                            continue
                        }

                        var deltaContent = ""
                        var deltaReasoning = ""
                        var inTok: Int?
                        var outTok: Int?

                        if let usage = json["usage"] as? [String: Any] {
                            inTok = usage["prompt_tokens"] as? Int
                            outTok = usage["completion_tokens"] as? Int
                        }

                        if let choices = json["choices"] as? [[String: Any]],
                           let first = choices.first,
                           let delta = first["delta"] as? [String: Any] {
                            if let c = delta["content"] as? String {
                                deltaContent = c
                                accumulatedText += c
                            }
                            if let r = (delta["reasoning"] as? String) ?? (delta["reasoning_content"] as? String) {
                                deltaReasoning = r
                                accumulatedReasoning += r
                            }
                        }

                        continuation.yield(StreamDelta(
                            content: deltaContent,
                            reasoning: deltaReasoning,
                            inputTokens: inTok,
                            outputTokens: outTok,
                            done: false
                        ))
                    }

                    if backend == .litert && !accumulatedText.isEmpty,
                       let regex = reservedTokenRegex,
                       regex.firstMatch(
                           in: accumulatedText,
                           range: NSRange(accumulatedText.startIndex..., in: accumulatedText)
                       ) != nil {
                        throw ContextualError.message("LiteRT-LM emitted reserved Gemma control tokens. Restart LiteRT-LM or set activation_data_type to fp32.")
                    }

                    if backend == .litert && accumulatedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !accumulatedReasoning.isEmpty {
                        throw ContextualError.message("LiteRT-LM used all output tokens for reasoning without a final answer. Increase num_predict or disable Thinking.")
                    }

                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    // MARK: - Hugging Face Pull via Ollama

    func pullOllamaModel(reference: String, onLine: @escaping (String) -> Void) async throws {
        guard let ollamaPath = findExecutable(named: "ollama") else {
            throw ContextualError.executableNotFound("Ollama CLI not found on PATH.")
        }

        var normalized = reference
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        for prefix in ["ollama run ", "ollama pull "] {
            if normalized.lowercased().hasPrefix(prefix) {
                normalized = String(normalized.dropFirst(prefix.count)).trimmingCharacters(in: .whitespaces)
                break
            }
        }
        guard !normalized.isEmpty else {
            throw ContextualError.message("Enter a Hugging Face model reference (e.g. hf.co/[owner]/[model name]).")
        }
        if normalized.lowercased().hasPrefix("hf.co/"), let colonIdx = normalized.lastIndex(of: ":") {
            let base = String(normalized[..<colonIdx])
            let tag = String(normalized[normalized.index(after: colonIdx)...]).uppercased()
            normalized = "\(base):\(tag)"
        }

        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: ollamaPath)
            proc.arguments = ["pull", normalized]
            var env = ProcessInfo.processInfo.environment
            env["PATH"] = ContextualConstants.searchPATH + ":" + (env["PATH"] ?? "")
            proc.environment = env

            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe

            pipe.fileHandleForReading.readabilityHandler = { handle in
                let data = handle.availableData
                guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
                let clean = chunk.replacingOccurrences(of: #"\x1B\[[0-9;?]*[A-Za-z]"#, with: "", options: .regularExpression)
                for line in clean.components(separatedBy: CharacterSet.newlines) {
                    let trimmed = line.trimmingCharacters(in: .whitespaces)
                    if !trimmed.isEmpty {
                        onLine(trimmed)
                    }
                }
            }

            proc.terminationHandler = { finished in
                pipe.fileHandleForReading.readabilityHandler = nil
                if finished.terminationStatus == 0 {
                    continuation.resume()
                } else {
                    continuation.resume(throwing: ContextualError.message("ollama pull exited with status \(finished.terminationStatus)"))
                }
            }

            do {
                try proc.run()
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                continuation.resume(throwing: error)
            }
        }
    }
}
