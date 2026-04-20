"""Stateful Cypher interpreter backed by LadybugDB."""

from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
from typing import Any, Callable

from dspy_repl.core.code_interpreter import CodeInterpreterError, FinalOutput

logger = logging.getLogger(__name__)

__all__ = ["LadybugInterpreter"]


class LadybugInterpreter:
    """Stateful Cypher interpreter backed by LadybugDB.

    Variables are injected as explicit node tables so the LLM can write
    natural Cypher (``MATCH (n:label) RETURN n.property``).
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        tools: dict[str, Callable[..., Any]] | None = None,
        output_fields: list[dict] | None = None,
        statement_timeout_seconds: float = 30.0,
        tool_timeout_seconds: float = 45.0,
        max_display_rows: int = 200,
        graph_name: str | None = None,
    ) -> None:
        self.db_path = db_path
        self.tools = dict(tools) if tools else {}
        self.output_fields = output_fields
        self.statement_timeout_seconds = statement_timeout_seconds
        self.tool_timeout_seconds = tool_timeout_seconds
        self.max_display_rows = max(1, int(max_display_rows))
        self.graph_name = graph_name or f"repl_graph_{id(self)}"

        self._db: Any | None = None
        self._conn: Any | None = None
        self._owner_thread: int | None = None
        self._variables_injected: set[str] = set()
        self._final_output: Any | None = None
        self._profile: dict[str, float] = {
            "table_load_seconds": 0.0,
            "query_exec_seconds": 0.0,
            "format_seconds": 0.0,
            "execute_calls": 0.0,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._ensure_connection()

    def shutdown(self) -> None:
        self._conn = None
        self._db = None
        self._owner_thread = None
        self._variables_injected.clear()
        self._final_output = None
        self._profile = {
            "table_load_seconds": 0.0,
            "query_exec_seconds": 0.0,
            "format_seconds": 0.0,
            "execute_calls": 0.0,
        }

    def __enter__(self) -> LadybugInterpreter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.shutdown()

    def __call__(self, code: str, variables: dict[str, Any] | None = None) -> Any:
        return self.execute(code, variables)

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def _ensure_connection(self) -> Any:
        if self._conn is not None:
            return self._conn
        try:
            import real_ladybug as lb
        except ImportError as exc:
            raise CodeInterpreterError(
                "real_ladybug is not installed. Install it with: uv pip install real_ladybug"
            ) from exc
        self._db = lb.Database(self.db_path)
        self._conn = lb.Connection(self._db)
        self._setup_graph()
        return self._conn

    def _setup_graph(self) -> None:
        conn = self._conn
        # Try to create an open-type graph; ignore if it already exists.
        try:
            conn.execute(f"CREATE GRAPH {self.graph_name} ANY;")
        except Exception:
            pass
        conn.execute(f"USE GRAPH {self.graph_name};")
        # Load JSON extension for JSON type support.
        try:
            conn.execute("INSTALL JSON;")
        except Exception:
            pass
        try:
            conn.execute("LOAD JSON;")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Thread safety
    # ------------------------------------------------------------------

    def _check_thread_ownership(self) -> None:
        current = threading.current_thread().ident
        if self._owner_thread is None:
            self._owner_thread = current
        elif self._owner_thread != current:
            raise RuntimeError(
                "LadybugInterpreter is not thread-safe and cannot be shared across threads."
            )

    # ------------------------------------------------------------------
    # Variables (explicit node tables)
    # ------------------------------------------------------------------

    def _inject_variables(self, variables: dict[str, Any]) -> None:
        if not variables:
            return
        conn = self._ensure_connection()
        load_started = time.perf_counter()
        for name, value in variables.items():
            if name in self._variables_injected:
                continue
            self._inject_variable(conn, name, value)
            self._variables_injected.add(name)
        self._profile["table_load_seconds"] += time.perf_counter() - load_started

    def _inject_variable(self, conn: Any, name: str, value: Any) -> None:
        safe_name = self._sanitize_label(name)

        # Drop existing table in case of re-use.
        try:
            conn.execute(f"DROP TABLE IF EXISTS {safe_name};")
        except Exception:
            pass

        if (
            isinstance(value, list)
            and value
            and all(isinstance(item, dict) for item in value)
        ):
            self._create_node_table_from_dicts(conn, safe_name, value)
            self._insert_dicts(conn, safe_name, value)
            return

        if isinstance(value, dict):
            self._create_node_table_from_dicts(conn, safe_name, [value])
            self._insert_dicts(conn, safe_name, [value])
            return

        if isinstance(value, list):
            self._create_node_table_from_primitives(conn, safe_name, value)
            self._insert_primitives(conn, safe_name, value)
            return

        # Single primitive
        self._create_node_table_from_primitives(conn, safe_name, [value])
        self._insert_primitives(conn, safe_name, [value])

    @staticmethod
    def _sanitize_label(name: str) -> str:
        if not name:
            return "_empty"
        cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
        if cleaned[0].isdigit():
            cleaned = "_" + cleaned
        return cleaned

    def _create_node_table_from_dicts(
        self, conn: Any, table_name: str, items: list[dict]
    ) -> None:
        columns = self._infer_columns_from_dicts(items)
        col_defs = ["id INT64 PRIMARY KEY"]
        for col_name, col_type in columns.items():
            col_defs.append(f"{self._quote_ident(col_name)} {col_type}")
        ddl = f"CREATE NODE TABLE {self._quote_ident(table_name)} ({', '.join(col_defs)});"
        conn.execute(ddl)

    def _create_node_table_from_primitives(
        self, conn: Any, table_name: str, items: list[Any]
    ) -> None:
        col_type = self._infer_type_for_values(items)
        ddl = f"CREATE NODE TABLE {self._quote_ident(table_name)} (id INT64 PRIMARY KEY, value {col_type});"
        conn.execute(ddl)

    def _insert_dicts(self, conn: Any, table_name: str, items: list[dict]) -> None:
        columns = list(self._infer_columns_from_dicts(items).keys())
        parts: list[str] = []
        for idx, item in enumerate(items):
            props = [f"id: {idx}"]
            for col in columns:
                val = item.get(col)
                props.append(f"{self._quote_ident(col)}: {self._cypher_literal(val)}")
            parts.append(
                f"(n{idx}:{self._quote_ident(table_name)} {{{', '.join(props)}}})"
            )
        # Batch into groups to avoid overly long statements.
        batch_size = 100
        for i in range(0, len(parts), batch_size):
            batch = parts[i : i + batch_size]
            stmt = f"CREATE {', '.join(batch)};"
            conn.execute(stmt)

    def _insert_primitives(self, conn: Any, table_name: str, items: list[Any]) -> None:
        parts: list[str] = []
        for idx, val in enumerate(items):
            parts.append(
                f"(n{idx}:{self._quote_ident(table_name)} {{id: {idx}, value: {self._cypher_literal(val)}}})"
            )
        batch_size = 100
        for i in range(0, len(parts), batch_size):
            batch = parts[i : i + batch_size]
            stmt = f"CREATE {', '.join(batch)};"
            conn.execute(stmt)

    @staticmethod
    def _infer_columns_from_dicts(items: list[dict]) -> dict[str, str]:
        columns: dict[str, list[Any]] = {}
        for item in items:
            for key, val in item.items():
                columns.setdefault(key, []).append(val)
        result: dict[str, str] = {}
        for key, values in columns.items():
            result[key] = LadybugInterpreter._infer_type_for_values(values)
        return result

    @staticmethod
    def _infer_type_for_values(values: list[Any]) -> str:
        for val in values:
            if val is None:
                continue
            if isinstance(val, bool):
                return "BOOLEAN"
            if isinstance(val, int):
                return "INT64"
            if isinstance(val, float):
                return "DOUBLE"
            if isinstance(val, list | dict):
                return "JSON"
            return "STRING"
        return "STRING"

    @staticmethod
    def _cypher_literal(value: Any) -> str:
        if value is None:
            return "NULL"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            return str(value)
        if isinstance(value, list | dict):
            return json.dumps(value, ensure_ascii=False)
        # String - escape single quotes and wrap in single quotes.
        s = str(value).replace("\\", "\\\\").replace("'", "\\'")
        return f"'{s}'"

    @staticmethod
    def _quote_ident(name: str) -> str:
        return "`" + name.replace("`", "``") + "`"

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(self, code: str, variables: dict[str, Any] | None = None) -> Any:
        self._check_thread_ownership()
        conn = self._ensure_connection()
        self._final_output = None
        self._inject_variables(variables or {})

        statements = self._split_statements(code)
        if not statements:
            return None

        outputs: list[str] = []
        for stmt in statements:
            stmt = stmt.strip()
            if not stmt:
                continue

            # 1) Stand-alone tool call?
            tool_out = self._try_execute_tool_call(stmt)
            if tool_out is not None:
                outputs.append(tool_out)
                continue

            # 2) SUBMIT pattern?
            submit_out = self._try_execute_submit(stmt)
            if submit_out is not None:
                if isinstance(submit_out, FinalOutput):
                    return submit_out
                outputs.append(submit_out)
                continue

            # 3) Regular Cypher
            exec_started = time.perf_counter()
            try:
                result = conn.execute(stmt)
            except Exception as exc:
                raise CodeInterpreterError(f"Ladybug error: {exc}") from exc
            self._profile["query_exec_seconds"] += time.perf_counter() - exec_started

            fmt_started = time.perf_counter()
            outputs.append(self._format_result(result))
            self._profile["format_seconds"] += time.perf_counter() - fmt_started

        self._profile["execute_calls"] += 1
        return "\n".join(outputs)

    # ------------------------------------------------------------------
    # Statement splitting (semicolon aware)
    # ------------------------------------------------------------------

    @staticmethod
    def _split_statements(code: str) -> list[str]:
        statements: list[str] = []
        buf: list[str] = []
        in_single_quote = False
        in_double_quote = False
        i = 0
        n = len(code)

        while i < n:
            ch = code[i]
            nxt = code[i + 1] if i + 1 < n else ""

            if in_single_quote:
                buf.append(ch)
                if ch == "'" and nxt == "'":
                    buf.append(nxt)
                    i += 2
                    continue
                if ch == "'":
                    in_single_quote = False
                i += 1
                continue

            if in_double_quote:
                buf.append(ch)
                if ch == '"' and nxt == '"':
                    buf.append(nxt)
                    i += 2
                    continue
                if ch == '"':
                    in_double_quote = False
                i += 1
                continue

            if ch == "'":
                buf.append(ch)
                in_single_quote = True
                i += 1
                continue

            if ch == '"':
                buf.append(ch)
                in_double_quote = True
                i += 1
                continue

            if ch == ";":
                statement = "".join(buf).strip()
                if statement:
                    statements.append(statement)
                buf = []
                i += 1
                continue

            buf.append(ch)
            i += 1

        tail = "".join(buf).strip()
        if tail:
            statements.append(tail)
        return statements

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    _STANDALONE_TOOL_RE = re.compile(
        r"^\s*(?:RETURN\s+)?(\w+)\s*\((.*)\)\s*(?:AS\s+\w+)?\s*;?\s*$",
        re.DOTALL | re.IGNORECASE,
    )

    def _try_execute_tool_call(self, statement: str) -> str | None:
        match = self._STANDALONE_TOOL_RE.match(statement)
        if not match:
            return None
        name = match.group(1)
        args_str = match.group(2)
        if name not in self.tools:
            return None
        args = self._parse_tool_args(args_str)
        result = self._call_tool_with_timeout(self.tools[name], args)
        return self._format_tool_result(result)

    @staticmethod
    def _parse_tool_args(args_str: str) -> list[Any]:
        args: list[Any] = []
        pattern = r"""(?:"([^"\\]*(?:\\.[^"\\]*)*)"|'([^'\\]*(?:\\.[^'\\]*)*)'|([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|(true|false|null))"""
        i = 0
        while i < len(args_str):
            while i < len(args_str) and args_str[i] in " \t\n\r,":
                i += 1
            if i >= len(args_str):
                break
            m = re.match(pattern, args_str[i:])
            if not m:
                remaining = args_str[i:].strip().rstrip(",").strip()
                if remaining:
                    args.append(remaining)
                break
            if m.group(1) is not None:
                args.append(m.group(1).replace('\\"', '"').replace("\\\\", "\\"))
            elif m.group(2) is not None:
                args.append(m.group(2).replace("\\'", "'").replace("\\\\", "\\"))
            elif m.group(3) is not None:
                num = m.group(3)
                args.append(
                    float(num) if ("." in num or "e" in num.lower()) else int(num)
                )
            elif m.group(4) is not None:
                v = m.group(4).lower()
                args.append(True if v == "true" else False if v == "false" else None)
            i += m.end()
        return args

    def _call_tool_with_timeout(self, fn: Callable[..., Any], args: list[Any]) -> Any:
        result_queue: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
        cancel_event = threading.Event()

        def worker() -> None:
            try:
                import inspect

                sig = inspect.signature(fn)
                if "cancel_event" in sig.parameters:
                    result = fn(*args, cancel_event=cancel_event)
                elif "_cancel_event" in sig.parameters:
                    result = fn(*args, _cancel_event=cancel_event)
                else:
                    result = fn(*args)
                result_queue.put((True, result))
            except Exception as exc:
                result_queue.put((False, exc))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        thread.join(self.tool_timeout_seconds)
        if thread.is_alive():
            cancel_event.set()
            raise TimeoutError(
                f"Tool call timed out after {self.tool_timeout_seconds:.1f}s."
            )
        ok, payload = result_queue.get_nowait()
        if ok:
            return payload
        raise payload

    @staticmethod
    def _format_tool_result(result: Any) -> str:
        if result is None:
            return "(null)"
        if isinstance(result, str | int | float | bool):
            return str(result)
        try:
            return json.dumps(result, ensure_ascii=False)
        except Exception:
            return str(result)

    # ------------------------------------------------------------------
    # SUBMIT
    # ------------------------------------------------------------------

    _SUBMIT_RE = re.compile(
        r"^\s*RETURN\s+SUBMIT\s*\((.*)\)\s*(?:AS\s+\w+)?\s*;?\s*$",
        re.DOTALL | re.IGNORECASE,
    )

    def _try_execute_submit(self, statement: str) -> FinalOutput | str | None:
        match = self._SUBMIT_RE.match(statement)
        if not match:
            return None
        inner = match.group(1).strip()
        conn = self._ensure_connection()
        try:
            result = conn.execute(f"RETURN {inner}")
        except Exception as exc:
            return f"[Error] SUBMIT evaluation failed: {exc}"
        value = self._extract_first_value(result)
        if isinstance(value, dict):
            self._final_output = value
            return FinalOutput(value)
        return f"[Error] SUBMIT expects a map, got {type(value).__name__}"

    # ------------------------------------------------------------------
    # Result formatting
    # ------------------------------------------------------------------

    def _format_result(self, result: Any) -> str:
        # Prefer Arrow, then pandas, then row iteration.
        if hasattr(result, "get_as_arrow"):
            try:
                table = result.get_as_arrow()
                return self._format_arrow_table(table)
            except Exception:
                pass
        if hasattr(result, "get_arrow"):
            try:
                table = result.get_arrow()
                return self._format_arrow_table(table)
            except Exception:
                pass
        if hasattr(result, "get_as_df"):
            try:
                df = result.get_as_df()
                return self._format_pandas_df(df)
            except Exception:
                pass
        if hasattr(result, "has_next") and hasattr(result, "get_next"):
            rows: list[list[Any]] = []
            columns: list[str] = []
            if hasattr(result, "get_column_names"):
                try:
                    columns = result.get_column_names()
                except Exception:
                    pass
            while result.has_next():
                row = result.get_next()
                if hasattr(row, "__iter__") and not isinstance(row, str | bytes):
                    rows.append(list(row))
                else:
                    rows.append([row])
            if not columns and rows:
                columns = [f"col{i}" for i in range(len(rows[0]))]
            return self._format_ascii_table(columns, rows)
        return str(result)

    def _format_arrow_table(self, table: Any) -> str:
        import pyarrow as pa

        if not isinstance(table, pa.Table):
            return str(table)
        total = table.num_rows
        truncated = total > self.max_display_rows
        view = table.slice(0, self.max_display_rows)
        columns = view.column_names
        rows: list[list[str]] = []
        for batch in view.to_batches():
            for row_idx in range(batch.num_rows):
                rows.append([str(batch.column(col)[row_idx]) for col in columns])
        return self._format_ascii_table(
            columns, rows, total_rows=total, truncated=truncated
        )

    def _format_pandas_df(self, df: Any) -> str:
        total = len(df)
        truncated = total > self.max_display_rows
        view = df.head(self.max_display_rows)
        columns = list(view.columns)
        rows = [[str(v) for v in row] for row in view.values]
        return self._format_ascii_table(
            columns, rows, total_rows=total, truncated=truncated
        )

    def _format_ascii_table(
        self,
        columns: list[str],
        rows: list[list[str]],
        total_rows: int | None = None,
        truncated: bool = False,
    ) -> str:
        if not columns:
            return "(no columns)"
        if not rows:
            return "| " + " | ".join(columns) + " |\n(empty result set)"
        str_rows = [["" if v is None else str(v) for v in row] for row in rows]
        widths = [len(c) for c in columns]
        for row in str_rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(cell))
        header = (
            "| "
            + " | ".join(columns[i].ljust(widths[i]) for i in range(len(columns)))
            + " |"
        )
        sep = "|-" + "-|-".join("-" * widths[i] for i in range(len(columns))) + "-|"
        body = [
            "| "
            + " | ".join(row[i].ljust(widths[i]) for i in range(len(columns)))
            + " |"
            for row in str_rows
        ]
        total = total_rows if total_rows is not None else len(rows)
        summary = f"({total} rows)"
        if truncated:
            summary = f"(showing {len(rows)} of {total} rows; add LIMIT for targeted inspection)"
        return "\n".join([header, sep] + body + [summary])

    @staticmethod
    def _extract_first_value(result: Any) -> Any:
        # Try Arrow first
        if hasattr(result, "get_as_arrow"):
            try:
                table = result.get_as_arrow()
                if table.num_rows > 0 and table.num_columns > 0:
                    return table.column(0)[0].as_py()
            except Exception:
                pass
        if hasattr(result, "get_arrow"):
            try:
                table = result.get_arrow()
                if table.num_rows > 0 and table.num_columns > 0:
                    return table.column(0)[0].as_py()
            except Exception:
                pass
        if hasattr(result, "has_next") and hasattr(result, "get_next"):
            if result.has_next():
                row = result.get_next()
                if hasattr(row, "__iter__") and not isinstance(row, str | bytes):
                    return next(iter(row))
                return row
        return None

    # ------------------------------------------------------------------
    # Profiling
    # ------------------------------------------------------------------

    def get_profile(self) -> dict[str, float]:
        return dict(self._profile)
