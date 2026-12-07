"""Read part of ONE table file and print it as JSON. Run by Fred's read_table tool.

WHY a program of its own: Fred's daemon has no pandas or pyarrow, and should not carry
them. The owner's Python 3.13 has both (the data pipeline uses them). So agent/core/
file_readers.py starts this file with that Python, in isolated mode, with a fixed list of
arguments and a time limit. It reads the one file it is given and writes nothing.

Usage (one JSON object as the only argument):
    python -I table_reader.py '{"path": "...", "mode": "head", "rows": 20,
                                "columns": ["close"], "where": "close > 100", "sheet": ""}'

Prints {"ok": true, "text": "..."} or {"ok": false, "error": "..."}.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

MAX_ROWS = 200
CELL_CHARS = 60
_CONDITION = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_ .\-]{0,60}?)\s*(==|!=|>=|<=|>|<|=)\s*(.+?)\s*$")


def _value(text: str) -> Any:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _ordered(kind: Any) -> bool:
    """True for a column of numbers, dates or times: values that have an order to ask for."""
    import pyarrow as pa
    t = pa.types
    return bool(kind is not None and (
        t.is_integer(kind) or t.is_floating(kind) or t.is_decimal(kind) or t.is_date(kind)
        or t.is_timestamp(kind) or t.is_time(kind) or t.is_duration(kind) or t.is_boolean(kind)))


def _filter(where: str, names: list[str], schema: Any = None, strict: bool = False) -> Any:
    """`col > 5 and name == 'x'` as a pyarrow expression. Only comparisons joined by and.
    A date written as text is compared as a date when the column holds dates.
    strict: < and > only on a column of numbers or dates (on text they spell a value out)."""
    import datetime as dt

    import pyarrow as pa
    import pyarrow.compute as pc
    expression = None
    for part in re.split(r"\s+and\s+", where.strip(), flags=re.I):
        match = _CONDITION.match(part)
        if not match:
            raise ValueError(f"cannot read the condition {part!r}; write it as "
                             "column > 5 and other == 'text'")
        column, op, raw = match.group(1).strip(), match.group(2), _value(match.group(3))
        if column not in names:
            raise ValueError(f"no column {column!r} (columns: {', '.join(names)[:400]})")
        kind = schema.field(column).type if schema is not None else None
        if strict and op not in ("==", "=", "!=") and not _ordered(kind):
            raise ValueError(f"{column} holds text: it is compared only with == or !=")
        if isinstance(raw, str) and kind is not None and (
                pa.types.is_date(kind) or pa.types.is_timestamp(kind)):
            try:
                moment = dt.datetime.fromisoformat(raw)
            except ValueError:
                raise ValueError(f"{column} holds dates; write the value as 2026-01-31") from None
            raw = pa.scalar(moment.date() if pa.types.is_date(kind) else moment, type=kind)
        field = pc.field(column)
        one = {"==": field == raw, "=": field == raw, "!=": field != raw, ">": field > raw,
               ">=": field >= raw, "<": field < raw, "<=": field <= raw}[op]
        expression = one if expression is None else expression & one
    return expression


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        text = f"{value:.10g}"
    else:
        text = str(value)
    text = " ".join(text.split())
    if len(text) > CELL_CHARS:
        text = text[:CELL_CHARS - 1] + "…"
    return text.replace(",", ";")


SECRET: list[Any] = [None]     # the pattern for column names that hold a secret (main)


def _hidden(names: list[Any]) -> set[int]:
    pattern = SECRET[0]
    if pattern is None:
        return set()
    return {i for i, name in enumerate(names) if name is not None and pattern.search(str(name))}


def _render(names: list[str], rows: list[list[Any]], hidden: set[int] | None = None) -> str:
    """The rows as comma-separated lines under their header. A column whose name says it
    holds a secret is blanked HERE, in the data, wherever the rows are printed (the first
    rows of mode info too), and a comma in a name cannot shift the columns."""
    hidden = _hidden(names) if hidden is None else hidden
    lines = [",".join(_cell(n) for n in names)]
    lines += [",".join("[hidden]" if i in hidden and v not in (None, "") else _cell(v)
                       for i, v in enumerate(row)) for row in rows]
    return "\n".join(lines)


def _arrow_table(path: Path, request: dict[str, Any]) -> str:
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    suffix = path.suffix.lower()
    kind = {".parquet": "parquet", ".pq": "parquet", ".feather": "feather", ".arrow": "feather",
            ".csv": "csv", ".tsv": "csv"}[suffix]
    if suffix == ".tsv":
        import pyarrow.csv as pacsv
        kind = ds.CsvFileFormat(parse_options=pacsv.ParseOptions(delimiter="\t"))
    data = ds.dataset(str(path), format=kind)
    names = list(data.schema.names)
    mode = request.get("mode") or "head"
    rows = max(1, min(int(request.get("rows") or 20), MAX_ROWS))
    wanted = [c for c in (request.get("columns") or []) if c]
    missing = [c for c in wanted if c not in names]
    if missing:
        raise ValueError(f"no column {missing[0]!r} (columns: {', '.join(names)[:400]})")
    where = str(request.get("where") or "").strip()
    expression = _filter(where, names, data.schema,
                         strict=bool(request.get("strict"))) if where else None

    if mode == "info":
        lines = [f"{path.name}: {len(names)} columns"]
        if suffix in (".parquet", ".pq"):
            meta = pq.ParquetFile(str(path)).metadata
            lines[0] += f", {meta.num_rows:,} rows, {meta.num_row_groups} row groups"
        lines += [f"  {field.name}: {field.type}" for field in data.schema][:120]
        head = data.head(3)
        lines.append("First rows:")
        lines.append(_render(head.column_names, [list(r.values()) for r in head.to_pylist()]))
        return "\n".join(lines)

    columns = wanted or None
    if mode == "tail":
        import pyarrow as pa
        if suffix in (".parquet", ".pq") and expression is None:
            # The last row groups only: the one-minute price file is 7 GB.
            pf = pq.ParquetFile(str(path))
            group = pf.metadata.num_row_groups - 1
            if group < 0:
                return "(no rows match)"
            table = pf.read_row_group(group, columns=columns)
            while table.num_rows < rows and group > 0:
                group -= 1
                table = pa.concat_tables([pf.read_row_group(group, columns=columns), table])
        else:
            from collections import deque
            kept: deque[Any] = deque()
            total = 0
            for batch in data.scanner(columns=columns, filter=expression).to_batches():
                if not batch.num_rows:
                    continue
                kept.append(batch)
                total += batch.num_rows
                while len(kept) > 1 and total - kept[0].num_rows >= rows:
                    total -= kept.popleft().num_rows
            if not kept:
                return "(no rows match)"
            table = pa.Table.from_batches(list(kept))
        table = table.slice(max(0, table.num_rows - rows))
    else:
        table = data.head(rows, columns=columns, filter=expression)
    if table.num_rows == 0:
        return "(no rows match)"
    body = _render(table.column_names, [list(r.values()) for r in table.to_pylist()])
    return f"{table.num_rows} rows ({mode}" + (f", where {where}" if where else "") + f")\n{body}"


def _excel(path: Path, request: dict[str, Any]) -> str:
    import openpyxl

    book = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    try:
        sheets = book.sheetnames
        mode = request.get("mode") or "head"
        if mode == "info":
            return f"{path.name}: sheets: " + ", ".join(sheets)
        name = str(request.get("sheet") or "") or sheets[0]
        if name not in sheets:
            raise ValueError(f"no sheet {name!r} (sheets: {', '.join(sheets)[:400]})")
        rows = max(1, min(int(request.get("rows") or 20), MAX_ROWS))
        sheet = book[name]
        # A sheet's column names stand in one of its first rows, often under a title:
        # a column is hidden when ANY of the first ten rows names it as a secret.
        hidden: set[int] = set()
        for row in sheet.iter_rows(values_only=True, max_row=10):
            hidden |= _hidden(list(row))
        taken: list[list[Any]] = []
        if mode == "tail":
            from collections import deque
            window: deque[list[Any]] = deque(maxlen=rows)
            for row in sheet.iter_rows(values_only=True):
                window.append(list(row))
            taken = list(window)
        else:
            for row in sheet.iter_rows(values_only=True):
                taken.append(list(row))
                if len(taken) >= rows:
                    break
        if not taken:
            return f"sheet {name!r} is empty"
        width = max(len(r) for r in taken)
        header = [f"c{i + 1}" for i in range(width)]
        return f"sheet {name!r}, {len(taken)} rows ({mode})\n" + _render(
            header, [r + [None] * (width - len(r)) for r in taken], hidden)
    finally:
        book.close()


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        request = json.loads(argv[1])
        if request.get("secret"):
            SECRET[0] = re.compile(str(request["secret"]))
        path = Path(str(request["path"]))
        if not path.is_file():
            raise ValueError("not a file")
        if path.suffix.lower() in (".xlsx", ".xlsm"):
            text = _excel(path, request)
        else:
            text = _arrow_table(path, request)
        print(json.dumps({"ok": True, "text": text}, ensure_ascii=False))
    except Exception as e:  # noqa: BLE001 - every failure is an answer for the caller
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:600]},
                         ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
