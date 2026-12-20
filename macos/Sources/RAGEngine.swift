import Foundation
import PDFKit

final class SimpleXMLTextExtractor: NSObject, XMLParserDelegate {
    private var output = ""
    private var inTextElement = false

    func extract(from xmlData: Data) -> String {
        output = ""
        inTextElement = false
        let parser = XMLParser(data: xmlData)
        parser.delegate = self
        parser.parse()
        return output
    }

    func parser(
        _ parser: XMLParser,
        didStartElement elementName: String,
        namespaceURI: String?,
        qualifiedName qName: String?,
        attributes attributeDict: [String: String] = [:]
    ) {
        if elementName == "w:t" || elementName.hasSuffix(":t") {
            inTextElement = true
        } else if elementName == "w:tab" || elementName.hasSuffix(":tab") {
            output.append("\t")
        } else if elementName == "w:br" || elementName.hasSuffix(":br") {
            output.append("\n")
        }
    }

    func parser(_ parser: XMLParser, foundCharacters string: String) {
        if inTextElement {
            output.append(string)
        }
    }

    func parser(
        _ parser: XMLParser,
        didEndElement elementName: String,
        namespaceURI: String?,
        qualifiedName qName: String?
    ) {
        if elementName == "w:t" || elementName.hasSuffix(":t") {
            inTextElement = false
        } else if elementName == "w:p" || elementName.hasSuffix(":p") {
            output.append("\n")
        }
    }
}

enum RAGEngine {
    static let supportedExtensions: Set<String> = ["txt", "md", "csv", "docx", "pdf"]

    static func readText(from url: URL) throws -> String {
        let ext = url.pathExtension.lowercased()
        switch ext {
        case "txt", "md", "csv":
            if let text = try? String(contentsOf: url, encoding: .utf8) {
                return text
            }
            return try String(contentsOf: url, encoding: .isoLatin1)

        case "pdf":
            guard let doc = PDFDocument(url: url) else {
                throw ContextualError.message("Could not open PDF document.")
            }
            var pages: [String] = []
            for i in 0..<doc.pageCount {
                if let text = doc.page(at: i)?.string, !text.isEmpty {
                    pages.append(text)
                }
            }
            return pages.joined(separator: "\n")

        case "docx":
            return try extractDOCXText(from: url)

        default:
            throw ContextualError.message("Unsupported file type (.\(ext)). Supported: .txt, .md, .csv, .docx, .pdf")
        }
    }

    private static func extractDOCXText(from url: URL) throws -> String {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/unzip")
        proc.arguments = ["-p", url.path, "word/document.xml"]
        let pipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = errPipe
        try proc.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0, !data.isEmpty else {
            throw ContextualError.message("Failed to extract text from DOCX archive.")
        }
        return SimpleXMLTextExtractor().extract(from: data)
    }

    static func chunkText(_ text: String, size: Int = ContextualConstants.chunkSize, overlap: Int = ContextualConstants.chunkOverlap) -> [String] {
        var out: [String] = []
        let chars = Array(text)
        let n = chars.count
        var i = 0
        let step = max(1, size - overlap)
        while i < n {
            let end = min(n, i + size)
            let slice = String(chars[i..<end]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !slice.isEmpty {
                out.append(slice)
            }
            if end == n { break }
            i += step
        }
        return out
    }

    static func embed(text: String, model: String, ollamaBaseURL: String) async throws -> [Float] {
        let base = ollamaBaseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        // Try newer /api/embed first
        if let embedVec = try? await callEmbedEndpoint(urlString: "\(base)/api/embed", payload: ["model": model, "input": text]) {
            return embedVec
        }
        // Fallback to legacy /api/embeddings
        return try await callLegacyEmbeddingsEndpoint(urlString: "\(base)/api/embeddings", payload: ["model": model, "prompt": text])
    }

    private static func callEmbedEndpoint(urlString: String, payload: [String: Any]) async throws -> [Float] {
        guard let url = URL(string: urlString) else { throw ContextualError.message("Invalid Ollama URL.") }
        var req = URLRequest(url: url, timeoutInterval: 60)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)
        let (data, response) = try await URLSession.shared.data(for: req)
        guard let http = response as? HTTPURLResponse else { throw ContextualError.message("Invalid response from Ollama.") }
        guard http.statusCode == 200 else {
            throw ContextualError.httpError(status: http.statusCode, body: String(data: data, encoding: .utf8) ?? "")
        }
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let embeddings = json["embeddings"] as? [[Double]],
              let first = embeddings.first, !first.isEmpty else {
            throw ContextualError.message("Ollama returned unexpected /api/embed response.")
        }
        return first.map { Float($0) }
    }

    private static func callLegacyEmbeddingsEndpoint(urlString: String, payload: [String: Any]) async throws -> [Float] {
        guard let url = URL(string: urlString) else { throw ContextualError.message("Invalid Ollama URL.") }
        var req = URLRequest(url: url, timeoutInterval: 60)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)
        let (data, response) = try await URLSession.shared.data(for: req)
        guard let http = response as? HTTPURLResponse else { throw ContextualError.message("Invalid response from Ollama.") }
        guard http.statusCode == 200 else {
            throw ContextualError.httpError(status: http.statusCode, body: String(data: data, encoding: .utf8) ?? "")
        }
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let embedding = json["embedding"] as? [Double], !embedding.isEmpty else {
            throw ContextualError.message("Ollama returned unexpected /api/embeddings response.")
        }
        return embedding.map { Float($0) }
    }

    static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var dot: Float = 0
        var normA: Float = 0
        var normB: Float = 0
        for i in 0..<a.count {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        let denom = sqrt(normA) * sqrt(normB)
        return denom > 0 ? dot / denom : 0
    }

    static func buildRAGPrompt(
        query: String,
        document: RAGDocument,
        topK: Int,
        ollamaBaseURL: String
    ) async throws -> String {
        let qVec = try await embed(text: query, model: document.embeddingModel, ollamaBaseURL: ollamaBaseURL)
        let ranked = document.chunks
            .map { chunk in (chunk: chunk, score: cosineSimilarity(qVec, chunk.embedding)) }
            .sorted { $0.score > $1.score }
            .prefix(max(1, topK))

        let labeled = ranked.map { item in
            "[\(item.chunk.source) chunk \(item.chunk.id)]\n\(item.chunk.text)"
        }.joined(separator: "\n\n")

        let guardInstruction = "You are a RAG assistant. Use ONLY the context below. Cite the bracketed labels. If the answer is not in the context, say 'Not found in the provided context.'"
        return "\(guardInstruction)\n\nContext:\n\(labeled)\n\nQuestion: \(query)\n"
    }

    // MARK: - CSV Cleaning & Preparation

    static func cleanCSV(at inputURL: URL) throws -> CSVPrepResult {
        let raw: String
        if let utf8 = try? String(contentsOf: inputURL, encoding: .utf8) {
            raw = utf8
        } else {
            raw = try String(contentsOf: inputURL, encoding: .isoLatin1)
        }

        let rows = parseCSV(raw)
        guard let headerRow = rows.first, !headerRow.isEmpty else {
            throw ContextualError.message("CSV file is empty.")
        }

        var headers = headerRow.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        let dataRows = Array(rows.dropFirst())
        let textIdx = headers.firstIndex { $0.lowercased() == "text" }
        let speakerIdx = headers.firstIndex { $0.lowercased() == "speaker" }
        let turnIdx = headers.firstIndex { $0.lowercased() == "turn_id" }
        var convoIdx = headers.firstIndex { $0.lowercased() == "conversation_id" }

        let stem = inputURL.deletingPathExtension().lastPathComponent
        var cleanedRows: [[String]] = []
        var dropped = 0
        var prevTurn: Int?
        var convoCounter = 0

        if convoIdx == nil {
            headers.append("conversation_id")
            convoIdx = headers.count - 1
        }

        for var row in dataRows {
            while row.count < headerRow.count { row.append("") }

            if let tIdx = textIdx {
                var txt = row[tIdx]
                txt = txt.replacingOccurrences(of: #"\r?\n+"#, with: " ", options: .regularExpression)
                txt = txt.trimmingCharacters(in: .whitespacesAndNewlines)
                if txt.isEmpty || txt.lowercased().hasPrefix("system:") {
                    dropped += 1
                    continue
                }
                row[tIdx] = txt
            }

            if let sIdx = speakerIdx {
                let low = row[sIdx].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if low == "human" {
                    row[sIdx] = "user"
                } else if low == "assistant" {
                    row[sIdx] = "ai"
                } else {
                    row[sIdx] = row[sIdx].trimmingCharacters(in: .whitespacesAndNewlines)
                }
            }

            if row.count < headers.count {
                if let tnIdx = turnIdx, let tn = Int(row[tnIdx].trimmingCharacters(in: .whitespaces)) {
                    if let p = prevTurn, tn < p {
                        convoCounter += 1
                    }
                    prevTurn = tn
                    row.append("conv_\(stem)_\(convoCounter)")
                } else {
                    row.append("conv_\(stem)")
                }
            }

            cleanedRows.append(row)
        }

        if let cIdx = convoIdx, let tnIdx = turnIdx {
            cleanedRows.sort { a, b in
                if a[cIdx] != b[cIdx] { return a[cIdx] < b[cIdx] }
                let ta = Int(a[tnIdx].trimmingCharacters(in: .whitespaces)) ?? 0
                let tb = Int(b[tnIdx].trimmingCharacters(in: .whitespaces)) ?? 0
                return ta < tb
            }
        }

        let outputURL = inputURL.deletingLastPathComponent()
            .appendingPathComponent("clean_\(inputURL.lastPathComponent)")

        var csvOut = [escapeCSVRow(headers)]
        csvOut.append(contentsOf: cleanedRows.map(escapeCSVRow))
        try csvOut.joined(separator: "\n").write(to: outputURL, atomically: true, encoding: .utf8)

        let preview = Array(csvOut.prefix(8))
        return CSVPrepResult(
            inputPath: inputURL.path,
            outputPath: outputURL.path,
            inputRows: dataRows.count,
            outputRows: cleanedRows.count,
            droppedRows: dropped,
            previewLines: preview
        )
    }

    private static func parseCSV(_ input: String) -> [[String]] {
        var rows: [[String]] = []
        var row: [String] = []
        var field = ""
        var inQuotes = false
        var chars = input.makeIterator()
        var pending: Character?

        while let ch = pending ?? chars.next() {
            pending = nil
            if inQuotes {
                if ch == "\"" {
                    if let next = chars.next() {
                        if next == "\"" {
                            field.append("\"")
                        } else {
                            inQuotes = false
                            pending = next
                        }
                    } else {
                        inQuotes = false
                    }
                } else {
                    field.append(ch)
                }
            } else {
                if ch == "\"" {
                    inQuotes = true
                } else if ch == "," {
                    row.append(field)
                    field = ""
                } else if ch == "\r" || ch == "\n" {
                    if ch == "\r", let next = chars.next(), next != "\n" {
                        pending = next
                    }
                    row.append(field)
                    field = ""
                    if !(row.count == 1 && row[0].isEmpty) {
                        rows.append(row)
                    }
                    row = []
                } else {
                    field.append(ch)
                }
            }
        }
        if !field.isEmpty || !row.isEmpty {
            row.append(field)
            rows.append(row)
        }
        return rows
    }

    private static func escapeCSVRow(_ row: [String]) -> String {
        row.map { field in
            if field.contains(",") || field.contains("\"") || field.contains("\n") {
                return "\"" + field.replacingOccurrences(of: "\"", with: "\"\"") + "\""
            }
            return field
        }.joined(separator: ",")
    }
}
