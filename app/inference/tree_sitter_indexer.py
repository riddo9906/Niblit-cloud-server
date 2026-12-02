from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import tree_sitter
import tree_sitter_javascript as tsjs
import tree_sitter_python as tspython
import tree_sitter_typescript as tsts


@dataclass(frozen=True)
class SymbolRecord:
    file_path: str
    language: str
    symbol_type: str
    symbol_name: str
    start_line: int
    end_line: int
    signature: str


_LANGUAGE_MAP: dict[str, tree_sitter.Language] = {
    ".py": tree_sitter.Language(tspython.language()),
    ".js": tree_sitter.Language(tsjs.language()),
    ".jsx": tree_sitter.Language(tsjs.language()),
    ".ts": tree_sitter.Language(tsts.language_typescript()),
    ".tsx": tree_sitter.Language(tsts.language_tsx()),
}


def detect_language(path: Path | str) -> str | None:
    ext = Path(path).suffix.lower()
    if ext == ".py":
        return "python"
    if ext in {".js", ".jsx"}:
        return "javascript"
    if ext in {".ts", ".tsx"}:
        return "typescript"
    return None


def _node_name(node: Any, source_bytes: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8", errors="replace")
    first_line = source_bytes[node.start_byte : node.end_byte].splitlines()[0] if node.end_byte > node.start_byte else b""
    return first_line.decode("utf-8", errors="replace").strip()[:80]


def extract_symbols_from_source(source_code: str, file_path: str = "<memory>") -> list[SymbolRecord]:
    lang_key = detect_language(file_path)
    ext = Path(file_path).suffix.lower()
    if lang_key is None or ext not in _LANGUAGE_MAP:
        return []
    parser = tree_sitter.Parser(_LANGUAGE_MAP[ext])
    source_bytes = source_code.encode("utf-8")
    tree = parser.parse(source_bytes)
    symbols: list[SymbolRecord] = []

    target_types = {
        "function_definition": "function",
        "async_function_definition": "async_function",
        "class_definition": "class",
        "method_definition": "method",
        "function_declaration": "function",
        "class_declaration": "class",
    }

    stack: list[Any] = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type in target_types:
            sym_type = target_types[node.type]
            name = _node_name(node, source_bytes)
            lines = source_bytes[node.start_byte : node.end_byte].splitlines()
            sig = lines[0].decode("utf-8", errors="replace").strip()[:200] if lines else name
            symbols.append(
                SymbolRecord(
                    file_path=str(file_path),
                    language=lang_key,
                    symbol_type=sym_type,
                    symbol_name=name,
                    start_line=int(node.start_point[0]) + 1,
                    end_line=int(node.end_point[0]) + 1,
                    signature=sig,
                )
            )
        stack.extend(reversed(node.children))

    symbols.sort(key=lambda s: (s.start_line, s.symbol_name))
    return symbols


async def index_file_to_pgvector(store: Any, file_path: Path | str) -> list[SymbolRecord]:
    path = Path(file_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    records = extract_symbols_from_source(text, str(path))
    if store is None or getattr(store, "_pool", None) is None:
        return records
    async with store._pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                CREATE TABLE IF NOT EXISTS niblit_ast_symbols (
                    file_path TEXT NOT NULL,
                    symbol_name TEXT NOT NULL,
                    symbol_type TEXT NOT NULL,
                    language TEXT NOT NULL,
                    start_line INT NOT NULL,
                    end_line INT NOT NULL,
                    signature TEXT NOT NULL,
                    PRIMARY KEY (file_path, symbol_name, start_line)
                );
                """
            )
            for rec in records:
                await cur.execute(
                    """
                    INSERT INTO niblit_ast_symbols
                        (file_path, symbol_name, symbol_type, language, start_line, end_line, signature)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (file_path, symbol_name, start_line) DO UPDATE SET
                        symbol_type = EXCLUDED.symbol_type,
                        language = EXCLUDED.language,
                        end_line = EXCLUDED.end_line,
                        signature = EXCLUDED.signature;
                    """,
                    (
                        rec.file_path,
                        rec.symbol_name,
                        rec.symbol_type,
                        rec.language,
                        rec.start_line,
                        rec.end_line,
                        rec.signature,
                    ),
                )
        await conn.commit()
    return records
