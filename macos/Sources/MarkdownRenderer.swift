import SwiftUI
import AppKit

// MARK: - Block-Level Markdown AST

enum MarkdownAlignment {
    case leading
    case center
    case trailing

    var horizontalAlignment: Alignment {
        switch self {
        case .leading: return .leading
        case .center: return .center
        case .trailing: return .trailing
        }
    }

    var textAlignment: TextAlignment {
        switch self {
        case .leading: return .leading
        case .center: return .center
        case .trailing: return .trailing
        }
    }
}

struct MarkdownTableData {
    let headers: [String]
    let alignments: [MarkdownAlignment]
    let rows: [[String]]
}

struct MarkdownListItemData {
    let indent: Int
    let marker: String
    let isTask: Bool
    let isChecked: Bool
    let text: String
}

enum MarkdownBlock {
    case heading(level: Int, text: String)
    case paragraph(text: String)
    case codeBlock(language: String?, code: String)
    case blockquote(lines: [String])
    case list(items: [MarkdownListItemData])
    case table(data: MarkdownTableData)
    case horizontalRule
}

// MARK: - Parser

enum MarkdownBlockParser {
    static func parse(_ source: String) -> [MarkdownBlock] {
        let normalized = source
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        let lines = normalized.components(separatedBy: "\n")
        var blocks: [MarkdownBlock] = []
        var i = 0

        while i < lines.count {
            let line = lines[i]
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            // Skip blank lines
            if trimmed.isEmpty {
                i += 1
                continue
            }

            // 1. Fenced code block (``` or ~~~)
            if trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                let fenceChar = trimmed.first!
                let fence = String(trimmed.prefix(while: { $0 == fenceChar }))
                let fenceLen = max(3, fence.count)
                let langRaw = trimmed.dropFirst(fenceLen).trimmingCharacters(in: .whitespaces)
                let language = langRaw.isEmpty ? nil : langRaw
                i += 1
                var codeLines: [String] = []
                while i < lines.count {
                    let candidateTrim = lines[i].trimmingCharacters(in: .whitespaces)
                    if candidateTrim.hasPrefix(String(repeating: fenceChar, count: fenceLen)) &&
                        candidateTrim.drop(while: { $0 == fenceChar }).trimmingCharacters(in: .whitespaces).isEmpty {
                        i += 1
                        break
                    }
                    codeLines.append(lines[i])
                    i += 1
                }
                blocks.append(.codeBlock(language: language, code: codeLines.joined(separator: "\n")))
                continue
            }

            // 2. ATX Heading (# ... ######)
            if let heading = parseHeading(trimmed) {
                blocks.append(heading)
                i += 1
                continue
            }

            // 3. Horizontal rule (---, ***, ___)
            if isHorizontalRule(trimmed) {
                blocks.append(.horizontalRule)
                i += 1
                continue
            }

            // 4. GFM Table (header row + separator row)
            if i + 1 < lines.count,
               isTableRowCandidate(lines[i]),
               let alignments = parseTableSeparator(lines[i + 1]) {
                let headers = splitTableCells(lines[i])
                i += 2
                var rows: [[String]] = []
                while i < lines.count {
                    let rowLine = lines[i]
                    if rowLine.trimmingCharacters(in: .whitespaces).isEmpty || !isTableRowCandidate(rowLine) {
                        break
                    }
                    rows.append(splitTableCells(rowLine))
                    i += 1
                }
                let colCount = max(headers.count, alignments.count, rows.map(\.count).max() ?? 0)
                let paddedHeaders = pad(headers, to: colCount, fill: "")
                let paddedAligns = pad(alignments, to: colCount, fill: .leading)
                let paddedRows = rows.map { pad($0, to: colCount, fill: "") }
                blocks.append(.table(data: MarkdownTableData(
                    headers: paddedHeaders,
                    alignments: paddedAligns,
                    rows: paddedRows
                )))
                continue
            }

            // 5. Blockquote (>)
            if trimmed.hasPrefix(">") {
                var quoteLines: [String] = []
                while i < lines.count {
                    let qTrim = lines[i].trimmingCharacters(in: .whitespaces)
                    if qTrim.hasPrefix(">") {
                        var content = String(qTrim.dropFirst())
                        if content.hasPrefix(" ") { content.removeFirst() }
                        quoteLines.append(content)
                        i += 1
                    } else if !qTrim.isEmpty && !quoteLines.isEmpty {
                        // Lazy continuation line
                        quoteLines.append(qTrim)
                        i += 1
                    } else {
                        break
                    }
                }
                blocks.append(.blockquote(lines: quoteLines))
                continue
            }

            // 6. List (unordered, ordered, task list)
            if let firstItem = parseListItem(line) {
                var items: [MarkdownListItemData] = [firstItem]
                i += 1
                while i < lines.count {
                    let nextLine = lines[i]
                    let nextTrim = nextLine.trimmingCharacters(in: .whitespaces)
                    if nextTrim.isEmpty {
                        // Peek ahead: keep list together across a single blank line only if another list item follows
                        if i + 1 < lines.count, parseListItem(lines[i + 1]) != nil {
                            i += 1
                            continue
                        }
                        break
                    }
                    if let nextItem = parseListItem(nextLine) {
                        items.append(nextItem)
                        i += 1
                    } else if nextLine.hasPrefix("  ") || nextLine.hasPrefix("\t") {
                        // Continuation line for the previous list item
                        let lastIdx = items.count - 1
                        let prev = items[lastIdx]
                        items[lastIdx] = MarkdownListItemData(
                            indent: prev.indent,
                            marker: prev.marker,
                            isTask: prev.isTask,
                            isChecked: prev.isChecked,
                            text: prev.text + "\n" + nextTrim
                        )
                        i += 1
                    } else {
                        break
                    }
                }
                blocks.append(.list(items: items))
                continue
            }

            // 7. Paragraph (accumulate until blank line or start of another block)
            var paraLines: [String] = [line]
            i += 1
            while i < lines.count {
                let nextLine = lines[i]
                let nextTrim = nextLine.trimmingCharacters(in: .whitespaces)
                if nextTrim.isEmpty { break }
                if nextTrim.hasPrefix("```") || nextTrim.hasPrefix("~~~") { break }
                if parseHeading(nextTrim) != nil { break }
                if isHorizontalRule(nextTrim) { break }
                if nextTrim.hasPrefix(">") { break }
                if parseListItem(nextLine) != nil { break }
                if i + 1 < lines.count, isTableRowCandidate(nextLine), parseTableSeparator(lines[i + 1]) != nil {
                    break
                }
                paraLines.append(nextLine)
                i += 1
            }
            blocks.append(.paragraph(text: paraLines.joined(separator: "\n")))
        }

        return blocks
    }

    private static func parseHeading(_ trimmed: String) -> MarkdownBlock? {
        var level = 0
        for ch in trimmed {
            if ch == "#" {
                level += 1
            } else {
                break
            }
        }
        guard level >= 1 && level <= 6 else { return nil }
        let rest = trimmed.dropFirst(level)
        guard rest.first == " " || rest.first == "\t" else { return nil }
        var text = rest.trimmingCharacters(in: .whitespaces)
        // Strip optional closing # sequence
        while text.hasSuffix("#") {
            let withoutHash = text.dropLast()
            if withoutHash.last == " " || withoutHash.last == "\t" || withoutHash.isEmpty {
                text = withoutHash.trimmingCharacters(in: .whitespaces)
            } else {
                break
            }
        }
        return .heading(level: level, text: text)
    }

    private static func isHorizontalRule(_ trimmed: String) -> Bool {
        let stripped = trimmed.replacingOccurrences(of: " ", with: "")
            .replacingOccurrences(of: "\t", with: "")
        guard stripped.count >= 3 else { return false }
        let first = stripped.first!
        guard first == "-" || first == "*" || first == "_" else { return false }
        return stripped.allSatisfy { $0 == first }
    }

    private static func isTableRowCandidate(_ line: String) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty, trimmed.contains("|") else { return false }
        // Ignore lines that are just a single pipe
        return trimmed != "|"
    }

    private static func parseTableSeparator(_ line: String) -> [MarkdownAlignment]? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard trimmed.contains("|"), trimmed.contains("-") else { return nil }
        let cells = splitTableCells(line)
        guard !cells.isEmpty else { return nil }
        var alignments: [MarkdownAlignment] = []
        for rawCell in cells {
            let cell = rawCell.trimmingCharacters(in: .whitespaces)
            guard !cell.isEmpty else { return nil }
            let startsColon = cell.hasPrefix(":")
            let endsColon = cell.hasSuffix(":")
            var inner = cell[...]
            if startsColon { inner = inner.dropFirst() }
            if endsColon { inner = inner.dropLast() }
            guard !inner.isEmpty, inner.allSatisfy({ $0 == "-" }) else {
                return nil
            }
            if startsColon && endsColon {
                alignments.append(.center)
            } else if endsColon {
                alignments.append(.trailing)
            } else {
                alignments.append(.leading)
            }
        }
        return alignments
    }

    private static func splitTableCells(_ line: String) -> [String] {
        var working = line.trimmingCharacters(in: .whitespaces)
        if working.hasPrefix("|") {
            working.removeFirst()
        }
        if working.hasSuffix("|") && !working.hasSuffix("\\|") {
            working.removeLast()
        }

        var cells: [String] = []
        var current = ""
        var inCodeSpan = false
        var escaped = false

        for ch in working {
            if escaped {
                current.append(ch)
                escaped = false
                continue
            }
            if ch == "\\" {
                escaped = true
                continue
            }
            if ch == "`" {
                inCodeSpan.toggle()
                current.append(ch)
                continue
            }
            if ch == "|" && !inCodeSpan {
                cells.append(current.trimmingCharacters(in: .whitespaces))
                current = ""
            } else {
                current.append(ch)
            }
        }
        cells.append(current.trimmingCharacters(in: .whitespaces))
        return cells
    }

    private static func parseListItem(_ line: String) -> MarkdownListItemData? {
        var leadingSpaces = 0
        var idx = line.startIndex
        while idx < line.endIndex {
            let ch = line[idx]
            if ch == " " {
                leadingSpaces += 1
                idx = line.index(after: idx)
            } else if ch == "\t" {
                leadingSpaces += 2
                idx = line.index(after: idx)
            } else {
                break
            }
        }
        let indent = leadingSpaces / 2
        let rest = line[idx...]
        guard !rest.isEmpty else { return nil }

        // Unordered: -, *, +
        if let first = rest.first, (first == "-" || first == "*" || first == "+") {
            let afterMarker = rest.dropFirst()
            guard afterMarker.first == " " || afterMarker.first == "\t" else { return nil }
            let body = afterMarker.trimmingCharacters(in: .whitespaces)
            if body.hasPrefix("[ ] ") {
                return MarkdownListItemData(
                    indent: indent,
                    marker: "•",
                    isTask: true,
                    isChecked: false,
                    text: String(body.dropFirst(4))
                )
            }
            if body.hasPrefix("[x] ") || body.hasPrefix("[X] ") {
                return MarkdownListItemData(
                    indent: indent,
                    marker: "•",
                    isTask: true,
                    isChecked: true,
                    text: String(body.dropFirst(4))
                )
            }
            return MarkdownListItemData(
                indent: indent,
                marker: indent == 0 ? "•" : (indent == 1 ? "◦" : "▪"),
                isTask: false,
                isChecked: false,
                text: body
            )
        }

        // Ordered: 1. or 1)
        let digits = rest.prefix(while: { $0.isNumber })
        if !digits.isEmpty {
            let afterDigits = rest.dropFirst(digits.count)
            if let delim = afterDigits.first, (delim == "." || delim == ")") {
                let afterDelim = afterDigits.dropFirst()
                if afterDelim.first == " " || afterDelim.first == "\t" {
                    let body = afterDelim.trimmingCharacters(in: .whitespaces)
                    return MarkdownListItemData(
                        indent: indent,
                        marker: "\(digits).",
                        isTask: false,
                        isChecked: false,
                        text: body
                    )
                }
            }
        }

        return nil
    }

    private static func pad<T>(_ array: [T], to count: Int, fill: T) -> [T] {
        guard array.count < count else { return array }
        return array + Array(repeating: fill, count: count - array.count)
    }
}

// MARK: - SwiftUI Views

struct MarkdownContentView: View {
    let markdown: String

    private static let accentTeal = Color(red: 0.055, green: 0.424, blue: 0.463) // #0e6c76

    var body: some View {
        let blocks = MarkdownBlockParser.parse(markdown)
        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                blockView(block)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private func blockView(_ block: MarkdownBlock) -> some View {
        switch block {
        case .heading(let level, let text):
            VStack(alignment: .leading, spacing: 4) {
                inlineMarkdownText(text, size: headingSize(level), weight: headingWeight(level))
                    .foregroundStyle(level <= 2 ? .primary : Self.accentTeal)
                    .textSelection(.enabled)
                if level == 1 {
                    Divider()
                }
            }
            .padding(.top, level == 1 ? 6 : (level == 2 ? 5 : 3))

        case .paragraph(let text):
            inlineMarkdownText(text, size: 13, weight: .regular)
                .lineSpacing(3)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)

        case .codeBlock(let language, let code):
            MarkdownCodeBlockView(language: language, code: code)

        case .blockquote(let lines):
            HStack(alignment: .top, spacing: 10) {
                RoundedRectangle(cornerRadius: 2)
                    .fill(Self.accentTeal.opacity(0.65))
                    .frame(width: 3)
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(Array(lines.enumerated()), id: \.offset) { _, qLine in
                        if qLine.isEmpty {
                            Spacer().frame(height: 4)
                        } else {
                            inlineMarkdownText(qLine, size: 12.5, weight: .regular)
                                .foregroundStyle(.secondary)
                                .textSelection(.enabled)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
            }
            .padding(.vertical, 6)
            .padding(.horizontal, 10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(Self.accentTeal.opacity(0.07))
            )

        case .list(let items):
            VStack(alignment: .leading, spacing: 5) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 7) {
                        if item.isTask {
                            Image(systemName: item.isChecked ? "checkmark.square.fill" : "square")
                                .font(.system(size: 12))
                                .foregroundStyle(item.isChecked ? Self.accentTeal : .secondary)
                        } else {
                            Text(item.marker)
                                .font(.system(size: 12.5, weight: .semibold, design: item.marker.hasSuffix(".") ? .monospaced : .default))
                                .foregroundStyle(Self.accentTeal)
                                .frame(minWidth: item.marker.hasSuffix(".") ? 20 : 12, alignment: .trailing)
                        }
                        inlineMarkdownText(item.text, size: 13, weight: .regular)
                            .lineSpacing(2.5)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.leading, CGFloat(min(item.indent, 5)) * 18)
                }
            }

        case .table(let data):
            MarkdownTableView(data: data)

        case .horizontalRule:
            Divider()
                .padding(.vertical, 4)
        }
    }

    private func headingSize(_ level: Int) -> CGFloat {
        switch level {
        case 1: return 20
        case 2: return 17
        case 3: return 15
        case 4: return 13.5
        default: return 13
        }
    }

    private func headingWeight(_ level: Int) -> Font.Weight {
        switch level {
        case 1, 2: return .bold
        case 3, 4: return .semibold
        default: return .medium
        }
    }
}

@MainActor
private final class CodeBlockCopyState: ObservableObject {
    @Published var copied = false
    func copy(_ text: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        copied = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
            self?.copied = false
        }
    }
}

private struct MarkdownCodeBlockView: View {
    let language: String?
    let code: String
    @StateObject private var copyState = CodeBlockCopyState()

    private static let accentTeal = Color(red: 0.055, green: 0.424, blue: 0.463)

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text((language?.isEmpty == false ? language! : "code").uppercased())
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .tracking(0.6)
                Spacer()
                Button {
                    copyState.copy(code)
                } label: {
                    Label(copyState.copied ? "Copied" : "Copy", systemImage: copyState.copied ? "checkmark" : "doc.on.doc")
                        .font(.system(size: 10))
                }
                .buttonStyle(.borderless)
                .foregroundStyle(copyState.copied ? Self.accentTeal : .secondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Color.secondary.opacity(0.1))

            Divider()

            ScrollView(.horizontal, showsIndicators: true) {
                Text(code)
                    .font(.system(size: 12, design: .monospaced))
                    .textSelection(.enabled)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Color(nsColor: .textBackgroundColor))
        )
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .stroke(Color.secondary.opacity(0.25), lineWidth: 1)
        )
    }
}

private struct MarkdownTableView: View {
    let data: MarkdownTableData

    private static let accentTeal = Color(red: 0.055, green: 0.424, blue: 0.463)

    var body: some View {
        ScrollView(.horizontal, showsIndicators: true) {
            Grid(alignment: .leading, horizontalSpacing: 0, verticalSpacing: 0) {
                // Header row
                GridRow {
                    ForEach(Array(data.headers.enumerated()), id: \.offset) { col, header in
                        let align = col < data.alignments.count ? data.alignments[col] : .leading
                        inlineMarkdownText(header, size: 12, weight: .bold)
                            .multilineTextAlignment(align.textAlignment)
                            .textSelection(.enabled)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 7)
                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: align.horizontalAlignment)
                            .background(Self.accentTeal.opacity(0.14))
                            .overlay(alignment: .trailing) {
                                if col < data.headers.count - 1 {
                                    Rectangle()
                                        .fill(Color.secondary.opacity(0.22))
                                        .frame(width: 1)
                                }
                            }
                    }
                }
                .overlay(alignment: .bottom) {
                    Rectangle()
                        .fill(Self.accentTeal.opacity(0.45))
                        .frame(height: 1)
                }

                // Data rows
                ForEach(Array(data.rows.enumerated()), id: \.offset) { rowIdx, row in
                    GridRow {
                        ForEach(Array(row.enumerated()), id: \.offset) { col, cell in
                            let align = col < data.alignments.count ? data.alignments[col] : .leading
                            inlineMarkdownText(cell, size: 12, weight: .regular)
                                .multilineTextAlignment(align.textAlignment)
                                .textSelection(.enabled)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: align.horizontalAlignment)
                                .background(rowIdx % 2 == 1 ? Color.secondary.opacity(0.05) : Color.clear)
                                .overlay(alignment: .trailing) {
                                    if col < row.count - 1 {
                                        Rectangle()
                                            .fill(Color.secondary.opacity(0.18))
                                            .frame(width: 1)
                                    }
                                }
                        }
                    }
                    .overlay(alignment: .bottom) {
                        if rowIdx < data.rows.count - 1 {
                            Rectangle()
                                .fill(Color.secondary.opacity(0.18))
                                .frame(height: 1)
                        }
                    }
                }
            }
            .fixedSize(horizontal: true, vertical: false)
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .stroke(Color.secondary.opacity(0.3), lineWidth: 1)
            )
        }
    }
}

private func inlineMarkdownText(_ raw: String, size: CGFloat, weight: Font.Weight) -> Text {
    let options = AttributedString.MarkdownParsingOptions(
        interpretedSyntax: .inlineOnlyPreservingWhitespace,
        failurePolicy: .returnPartiallyParsedIfPossible
    )
    if let attr = try? AttributedString(markdown: raw, options: options) {
        return Text(attr).font(.system(size: size, weight: weight))
    }
    return Text(raw).font(.system(size: size, weight: weight))
}
