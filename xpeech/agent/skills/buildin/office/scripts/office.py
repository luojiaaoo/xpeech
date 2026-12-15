#!/usr/bin/env python3
"""Render, convert, recalculate, and edit Office files inside the Xpeech shell sandbox."""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

WORD = {"doc", "docx", "odt", "rtf"}
SLIDES = {"ppt", "pptx", "odp"}
SHEETS = {"xls", "xlsx", "ods"}
OFFICE_FORMATS = WORD | SLIDES | SHEETS
EXPORT_FORMATS = {
    "pdf": OFFICE_FORMATS,
    "docx": WORD,
    "odt": WORD,
    "pptx": SLIDES,
    "odp": SLIDES,
    "xlsx": SHEETS,
    "ods": SHEETS,
    "txt": WORD,
    "csv": SHEETS,
}
OOXML_FORMATS = {"docx", "xlsx", "pptx"}
SPREADSHEET_CELL = r"\$?[A-Za-z]{1,3}\$?[1-9][0-9]{0,6}"
CSV_FILTER = 'csv:Text - txt - csv (StarCalc):44,34,76,1,,0,false,true,true,false,false'


def executable(*names):
    for name in names:
        if path := shutil.which(name):
            return path
    raise RuntimeError(f"Required executable not found: {' or '.join(names)}")


def run(command, timeout):
    result = subprocess.run(
        command, check=False, capture_output=True,
        text=True, errors="replace", timeout=timeout, env={**os.environ, "LC_ALL": "C.UTF-8"},
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise RuntimeError(f"{Path(command[0]).name}: {detail}")
    return result


def convert_office(source, target, scratch, *, recalculate=False, export_filter=None):
    renderer = executable("libreoffice", "soffice")
    profile = scratch / "profile"
    if recalculate:
        user = profile / "user"
        user.mkdir(parents=True, exist_ok=True)
        # Calc can otherwise keep stale cached results when opening a workbook.
        (user / "registrymodifications.xcu").write_text(
            '<oor:items xmlns:oor="http://openoffice.org/2001/registry">'
            '<item oor:path="/org.openoffice.Office.Calc/Formula/Load">'
            '<prop oor:name="OOXMLRecalcMode" oor:op="fuse"><value>0</value></prop>'
            '<prop oor:name="ODFRecalcMode" oor:op="fuse"><value>0</value></prop>'
            '</item></oor:items>',
            encoding="utf-8",
        )
    result = run([
        renderer, f"-env:UserInstallation={profile.as_uri()}", "--headless",
        "--convert-to", export_filter or target, "--outdir", str(scratch), str(source),
    ], timeout=90)
    converted = scratch / f"{source.stem}.{target}"
    if target == "csv" and not converted.is_file():
        # Calc adds the worksheet name when the filter selects a numbered sheet.
        csv_outputs = list(scratch.glob("*.csv"))
        if len(csv_outputs) == 1:
            converted = csv_outputs[0]
    if not converted.is_file() or (target not in {"txt", "csv"} and not converted.stat().st_size):
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"LibreOffice did not produce {converted.name}. {detail}")
    return converted


def workbook_copy(source, scratch):
    return source if source.suffix.lower() == ".xlsx" else convert_office(source, "xlsx", scratch)


def csv_sheet_number(workbook, sheet):
    with ZipFile(workbook) as archive:
        if archive.getinfo("xl/workbook.xml").file_size > 32 * 1024 * 1024:
            raise ValueError("Workbook metadata is too large to inspect")
        root = ElementTree.fromstring(archive.read("xl/workbook.xml"))
    sheets = [node.attrib["name"] for node in root.findall("./{*}sheets/{*}sheet")]
    if sheet in sheets:
        return sheets.index(sheet) + 1
    if sheet is None and len(sheets) == 1:
        return 0
    if sheet is None:
        raise ValueError(f"Select a worksheet for CSV export. Available sheets: {', '.join(sheets)}")
    raise ValueError(f"Worksheet {sheet!r} not found. Available sheets: {', '.join(sheets)}")


def spreadsheet_range(value):
    from openpyxl.utils.cell import range_boundaries

    if not re.fullmatch(rf"{SPREADSHEET_CELL}(?::{SPREADSHEET_CELL})?", value):
        raise ValueError("Use an A1 cell or a rectangular range such as A1:D20")
    min_col, min_row, max_col, max_row = range_boundaries(value)
    if not (min_col <= max_col <= 16384 and min_row <= max_row <= 1048576):
        raise ValueError(f"Invalid Excel range: {value}")
    return value.upper()


def select_worksheet(source, scratch, sheet, cell_range):
    from openpyxl import load_workbook

    workbook = load_workbook(workbook_copy(source, scratch), rich_text=True)
    try:
        worksheets = {item.title: item for item in workbook.worksheets}
        if sheet not in worksheets:
            raise ValueError(f"Worksheet {sheet!r} not found. Available sheets: {', '.join(worksheets)}")
        selected = worksheets[sheet]
        selected.sheet_state = "visible"
        workbook.active = selected
        for name in workbook.sheetnames:
            if name != sheet:
                workbook[name].sheet_state = "hidden"
        selected.print_area = spreadsheet_range(cell_range) if cell_range else selected.calculate_dimension()
        if cell_range:
            # The openpyxl property setters ignore None instead of clearing titles.
            selected._print_cols = None
            selected._print_rows = None
        output = scratch / "selected-sheet.xlsx"
        workbook.save(output)
        return output
    finally:
        workbook.close()


def missing_fonts(source):
    """Report explicit font families in Office packages using the sandbox's fontconfig."""
    extension = source.suffix.lower()[1:]
    if extension not in OOXML_FORMATS | {"odt", "ods", "odp"} or not (fc_list := shutil.which("fc-list")):
        return None
    prefixes = {"docx": "word/", "xlsx": "xl/", "pptx": "ppt/"}
    fonts = set()
    remaining_bytes = 32 * 1024 * 1024
    try:
        with ZipFile(source) as archive:
            for member in archive.infolist():
                if extension in prefixes:
                    relevant = member.filename.startswith(prefixes[extension]) and member.filename.endswith(".xml")
                else:
                    relevant = member.filename in {"styles.xml", "content.xml"}
                if not relevant:
                    continue
                remaining_bytes -= member.file_size
                if remaining_bytes < 0:
                    return None
                for node in ElementTree.fromstring(archive.read(member)).iter():
                    namespace, _, tag = node.tag.rpartition("}")
                    attributes = {name.rsplit("}", 1)[-1]: value for name, value in node.attrib.items()}
                    if tag == "rFonts" and "wordprocessingml" in namespace:
                        fonts.update(attributes[key] for key in ("ascii", "hAnsi", "eastAsia", "cs") if key in attributes)
                    elif tag in {"latin", "ea", "cs", "sym"} and "drawingml" in namespace:
                        fonts.add(attributes.get("typeface", ""))
                    elif tag in {"name", "rFont"} and "spreadsheetml" in namespace:
                        fonts.add(attributes.get("val", ""))
                    elif tag == "font-face" and extension not in prefixes:
                        fonts.update(attributes.get("font-family", "").split(","))
        names = {font.strip(" \t\"'") for font in fonts}
        names = {name for name in names if name and not name.startswith("+")}
        if not names:
            return []
        families = run([fc_list, "--format=%{family}\\n"], timeout=10).stdout
    except (BadZipFile, ElementTree.ParseError, OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    installed = {family.strip().casefold() for line in families.splitlines() for family in line.split(",")}
    return sorted((name for name in names if name.casefold() not in installed), key=str.casefold)


def parse_pages(value):
    match = re.fullmatch(r"([1-9][0-9]*)(?:-([1-9][0-9]*))?", value)
    if not match:
        raise argparse.ArgumentTypeError("use a 1-based page number or range, e.g. 2 or 2-5")
    first, last = int(match[1]), int(match[2] or match[1])
    if first > last:
        raise argparse.ArgumentTypeError("the last page must be at least the first page")
    return first, last


def report_result(report, json_output):
    if json_output:
        print(json.dumps(report, ensure_ascii=False))
        return
    if "images" in report:
        print(f"Rendered pages {report['first']}-{report['last']} of {report['total']} from {report['source']}")
        for image in report["images"]:
            print(f"Page {image['page']}: {image['path']}")
    else:
        print(report["output"])
    if report.get("missing_fonts"):
        print(f"Missing fonts: {', '.join(report['missing_fonts'])}")


def render(source, pages, output_parent, *, sheet=None, cell_range=None, max_pages=None, json_output=False):
    extension = source.suffix.lower()[1:]
    if extension not in OFFICE_FORMATS | {"pdf"}:
        raise ValueError(f"Rendering does not support: {source.suffix}")
    if sheet is not None and extension not in SHEETS:
        raise ValueError("Worksheet selection requires a spreadsheet")
    if cell_range is not None and sheet is None:
        raise ValueError("Specify a worksheet when rendering a cell range")
    pdfinfo, pdftoppm = executable("pdfinfo"), executable("pdftoppm")
    with tempfile.TemporaryDirectory(prefix="office-render-") as temp:
        scratch = Path(temp).resolve()
        selected = select_worksheet(source, scratch, sheet, cell_range) if sheet is not None else source
        if extension == "pdf":
            pdf = source
        elif sheet is not None:
            # Saving the temporary workbook with openpyxl discards cached formula results.
            pdf = convert_office(selected, "pdf", scratch, recalculate=True)
        else:
            pdf = convert_office(source, "pdf", scratch)
        info = run([pdfinfo, str(pdf)], timeout=15).stdout
        counts = re.findall(r"^Pages:[ \t]+([1-9][0-9]*)[ \t]*$", info, re.MULTILINE)
        if not counts:
            raise RuntimeError("pdfinfo did not report a positive page count")
        total = int(counts[-1])
        first, last = pages or (1, total)
        if last > total:
            raise ValueError(f"Requested pages {first}-{last}, but the PDF has {total} page(s)")
        if max_pages is not None and last - first + 1 > max_pages:
            raise ValueError(f"There are {total} pages. Select up to {max_pages} pages per render.")

        prefix = scratch / "page"
        run([
            pdftoppm, "-f", str(first), "-l", str(last), "-scale-to", "1800", "-png",
            str(pdf), str(prefix),
        ], timeout=90)
        images = {int(path.stem.split("-")[-1]): path for path in scratch.glob("page-*.png")}
        if set(images) != set(range(first, last + 1)) or any(not p.stat().st_size for p in images.values()):
            raise RuntimeError(f"Poppler did not produce all requested pages ({first}-{last})")

        output_parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="review-", dir=output_parent))
        try:
            for image in images.values():
                shutil.move(image, output / image.name)
        except OSError:
            shutil.rmtree(output)
            raise
        report_result({
            "source": source.name, "first": first, "last": last, "total": total,
            "sheet": sheet, "range": cell_range, "missing_fonts": missing_fonts(source),
            "images": [{"page": page, "path": str(output / image.name)} for page, image in sorted(images.items())],
        }, json_output)


def export(source, output, *, recalculate, sheet=None, json_output=False):
    target = output.suffix.lower()[1:]
    allowed_sources = {"xlsx": SHEETS, "ods": SHEETS} if recalculate else EXPORT_FORMATS
    if source.suffix.lower()[1:] not in allowed_sources.get(target, set()):
        operation = "recalculate" if recalculate else "convert"
        raise ValueError(f"Cannot {operation} {source.suffix} to {output.suffix}")
    if sheet is not None and target != "csv":
        raise ValueError("Specify a worksheet only for CSV export")
    if os.path.lexists(output):
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="office-export-", dir=output.parent) as temp:
        scratch = Path(temp)
        render_source = source
        export_filter = None
        if target == "csv":
            render_source = workbook_copy(source, scratch)
            export_filter = f"{CSV_FILTER},{csv_sheet_number(render_source, sheet)}"
        elif target == "txt":
            export_filter = "txt:Text (encoded):UTF8"
        if export_filter:
            converted = convert_office(render_source, target, scratch, recalculate=target == "csv",
                                       export_filter=export_filter)
        else:
            converted = convert_office(render_source, target, scratch, recalculate=recalculate)
        # Publish the complete file atomically without replacing an existing path.
        os.link(converted, output)
    report_result({"output": str(output), "missing_fonts": missing_fonts(source)}, json_output)


def word_text_groups(document):
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph
    from docx.text.run import Run

    simple_children = {qn("w:rPr"), qn("w:t")}
    for element in document.element.body.xpath(".//w:p"):
        paragraph = Paragraph(element, document)
        group = []
        for node in element:
            if node.tag == qn("w:r") and all(child.tag in simple_children for child in node):
                group.append(Run(node, paragraph))
            elif node.tag != qn("w:pPr") and group:
                yield group
                group = []
        if group:
            yield group


def slide_text_groups(shapes):
    for shape in shapes:
        if shape.has_text_frame:
            yield from slide_paragraph_text_groups(shape.text_frame)
        if shape.has_table:
            for cell in shape.table.iter_cells():
                if not cell.is_spanned:
                    yield from slide_paragraph_text_groups(cell.text_frame)
        if hasattr(shape, "shapes"):
            yield from slide_text_groups(shape.shapes)


def slide_paragraph_text_groups(text_frame):
    from pptx.oxml.ns import qn
    from pptx.text.text import _Run

    run_tag = qn("a:r")
    for paragraph in text_frame.paragraphs:
        group = []
        # paragraph.runs omits line breaks and fields, which must split a text match.
        for node in paragraph._element.content_children:
            if node.tag == run_tag:
                group.append(_Run(node, paragraph))
            elif group:
                yield group
                group = []
        if group:
            yield group


def replace_text(groups, change):
    old, new = change["old_text"], change["new_text"]
    matches = []
    for group in groups:
        spans = []
        position = 0
        for item in group:
            length = len(item.text)
            if length:
                spans.append((position, position + length, item))
                position += length
        text = "".join(item.text for _, _, item in spans)
        for match in re.finditer(re.escape(old), text):
            matches.append((match.start(), match.end(), spans))
    if not matches:
        raise ValueError(f"Found 0 matches for {old!r}. Check the exact text and document scope.")
    if len(matches) > 1 and not change.get("replace_all"):
        raise ValueError(f"Found {len(matches)} matches for {old!r}. Use a unique match or set replace_all.")
    for start, end, spans in reversed(matches):
        affected = [(left, right, item) for left, right, item in spans if left < end and right > start]
        for index, (left, _, item) in enumerate(affected):
            before = item.text[:start - left] + new if index == 0 else ""
            after = item.text[end - left:] if index == len(affected) - 1 else ""
            item.text = before + after
    return len(matches)


def validate_changes(changes, extension):
    expected_kind = "set_cell" if extension == ".xlsx" else "replace_text"
    if not isinstance(changes, list) or not changes:
        raise ValueError(f"{extension} requires a nonempty JSON array of {expected_kind} changes")
    for index, change in enumerate(changes, 1):
        if not isinstance(change, dict) or change.get("kind") != expected_kind:
            raise ValueError(f"Change {index}: expected a {expected_kind} object")
        if extension == ".xlsx":
            if not isinstance(change.get("sheet"), str) or not isinstance(change.get("cell"), str):
                raise ValueError(f"Change {index}: sheet and cell must be strings")
            value = change.get("value")
            if "value" not in change or not isinstance(value, (str, int, float, type(None))) or (
                isinstance(value, float) and not math.isfinite(value)
            ):
                raise ValueError(f"Change {index}: value must be text, a finite number, a boolean, or null")
            continue
        old, new = change.get("old_text"), change.get("new_text")
        if not isinstance(old, str) or not old or not isinstance(new, str) or any(c in new for c in "\n\r\v"):
            raise ValueError(f"Change {index}: use a nonempty old_text and a single-line new_text string")
        if type(change.get("replace_all", False)) is not bool:
            raise ValueError(f"Change {index}: replace_all must be a boolean")
        slide = change.get("slide")
        if slide is not None and (extension != ".pptx" or type(slide) is not int or slide < 1):
            raise ValueError(f"Change {index}: slide must be a positive integer for PowerPoint edits")


def edit_document(source, output, changes):
    extension = source.suffix.lower()
    if extension not in {".docx", ".pptx", ".xlsx"} or output.suffix.lower() != extension:
        raise ValueError("Edit a DOCX, PPTX or XLSX and save a new file of the same type")
    if os.path.lexists(output):
        raise FileExistsError(f"Output already exists: {output}")
    validate_changes(changes, extension)
    if extension == ".xlsx":
        from openpyxl import load_workbook

        document = load_workbook(source, rich_text=True)
    elif extension == ".docx":
        from docx import Document

        document = Document(source)
    else:
        from pptx import Presentation

        document = Presentation(source)

    modified = 0
    for change in changes:
        slide = change.get("slide")
        if extension == ".xlsx":
            name, cell, value = change["sheet"], change["cell"], change["value"]
            if name not in {sheet.title for sheet in document.worksheets} or not re.fullmatch(SPREADSHEET_CELL, cell):
                raise ValueError(f"Invalid worksheet or cell: {name!r}!{cell}")
            if isinstance(value, str) and len(value) > 32767:
                raise ValueError(f"Excel cell text exceeds 32767 characters: {name!r}!{cell}")
            document[name][spreadsheet_range(cell).replace("$", "")] = value
            modified += 1
        elif extension == ".docx":
            modified += replace_text(word_text_groups(document), change)
        else:
            if slide is not None and slide > len(document.slides):
                raise ValueError(f"Slide {slide} is out of range")
            slides = document.slides if slide is None else [document.slides[slide - 1]]
            modified += replace_text((group for item in slides for group in slide_text_groups(item.shapes)), change)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="office-edit-", dir=output.parent) as temp:
        edited = Path(temp) / output.name
        document.save(edited)
        os.link(edited, output)
    report_result({"output": str(output), "changes": modified}, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render_parser = commands.add_parser("render", help="Render an Office file or PDF to PNGs")
    render_parser.add_argument("source", type=Path)
    render_parser.add_argument("--pages", type=parse_pages, help="1-based page or range (default: all)")
    render_parser.add_argument("--out-dir", type=Path, default=Path("office-review"),
                               help="Parent for a fresh directory of page PNGs (default: office-review)")
    render_parser.add_argument("--sheet", help="Worksheet to render")
    render_parser.add_argument("--range", dest="cell_range", help="Cell or rectangular A1 range on that worksheet")
    render_parser.add_argument("--max-pages", type=int, help="Reject renders exceeding this page count")
    render_parser.add_argument("--json", action="store_true")
    for name, help_text in (
        ("convert", "Convert an Office file to PDF or another format from the same document family"),
        ("recalculate", "Refresh Calc formula results and save a new XLSX or ODS"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("source", type=Path)
        command.add_argument("output", type=Path, help="New output path; its extension selects the format")
        command.add_argument("--json", action="store_true")
        if name == "convert":
            command.add_argument("--sheet", help="Worksheet to export to CSV")
    edit_parser = commands.add_parser("edit", help="Apply targeted OOXML text or cell edits and save a copy")
    edit_parser.add_argument("source", type=Path)
    edit_parser.add_argument("output", type=Path)
    edit_input = edit_parser.add_mutually_exclusive_group(required=True)
    edit_input.add_argument("--changes", type=json.loads, help="Inline JSON list of edits")
    edit_input.add_argument("--changes-file", type=Path, help="UTF-8 JSON file containing the list of edits")
    args = parser.parse_args()

    try:
        source = args.source.absolute()
        if not source.is_file():
            raise ValueError(f"Input is not a file: {source}")
        if args.command == "render":
            render(source, args.pages, args.out_dir.resolve(), sheet=args.sheet, cell_range=args.cell_range,
                   max_pages=args.max_pages, json_output=args.json)
        else:
            output = args.output.parent.resolve() / args.output.name
            if args.command == "edit":
                changes = args.changes
                if args.changes_file is not None:
                    changes = json.loads(args.changes_file.read_text(encoding="utf-8"))
                edit_document(source, output, changes)
            else:
                export(source, output, recalculate=args.command == "recalculate", sheet=getattr(args, "sheet", None),
                       json_output=args.json)
    except (OSError, ValueError, RuntimeError, ImportError, BadZipFile, ElementTree.ParseError,
            subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
