import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from xpeech.agent.skills.buildin.office.scripts import office


@pytest.mark.parametrize("extension", ["pdf", "pptx"])
def test_review_only_publishes_complete_selected_pages(extension, tmp_path, monkeypatch, capsys):
    source = tmp_path / f"提案.{extension}"
    source.write_bytes(b"source document")
    output_parent = tmp_path / "review"
    monkeypatch.setattr(office, "executable", lambda *names: names[0])
    missing_page = True

    def run_renderer(command, timeout):
        if command[0] == "libreoffice":
            assert extension == "pptx"
            assert command[-1] == str(source)
            assert command[command.index("--convert-to") + 1] == "pdf"
            scratch = Path(command[command.index("--outdir") + 1])
            (scratch / "提案.pdf").write_bytes(b"converted PDF")
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[0] == "pdfinfo":
            expected = b"converted PDF" if extension == "pptx" else b"source document"
            assert Path(command[-1]).read_bytes() == expected
            return subprocess.CompletedProcess(command, 0, "Pages:          10\n", "")
        assert command[:5] == ["pdftoppm", "-f", "9", "-l", "10"]
        prefix = Path(command[-1])
        prefix.with_name("page-09.png").write_bytes(b"page 9")
        if not missing_page:
            prefix.with_name("page-10.png").write_bytes(b"page 10")

    monkeypatch.setattr(office, "run", run_renderer)
    with pytest.raises(RuntimeError, match="did not produce all requested pages"):
        office.render(source, (9, 10), output_parent)
    assert not output_parent.exists()

    missing_page = False
    office.render(source, (9, 10), output_parent)
    office.render(source, (9, 10), output_parent)
    batches = list(output_parent.iterdir())
    assert len(batches) == 2
    for batch in batches:
        assert sorted(image.name for image in batch.iterdir()) == ["page-09.png", "page-10.png"]
    report = capsys.readouterr().out
    assert "Rendered pages 9-10 of 10" in report
    assert report.index("Page 9:") < report.index("Page 10:")


def test_recalculation_uses_private_profile_and_preserves_source_and_existing_output(tmp_path, monkeypatch):
    source = tmp_path / "source.xlsx"
    source.write_bytes(b"original workbook")
    output = tmp_path / "checked.xlsx"
    monkeypatch.setattr(office, "executable", lambda *names: names[0])

    def run_converter(command, timeout):
        scratch = Path(command[command.index("--outdir") + 1])
        assert command[1] == f"-env:UserInstallation={(scratch / 'profile').as_uri()}"
        profile = scratch / "profile" / "user" / "registrymodifications.xcu"
        assert 'oor:name="OOXMLRecalcMode" oor:op="fuse"><value>0</value>' in profile.read_text()
        (scratch / source.name).write_bytes(b"recalculated workbook")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(office, "run", run_converter)
    office.export(source, output, recalculate=True)
    with pytest.raises(FileExistsError, match="Output already exists"):
        office.export(source, output, recalculate=True)
    assert source.read_bytes() == b"original workbook"
    assert output.read_bytes() == b"recalculated workbook"


def test_render_rejects_invalid_range_before_running_external_tools(tmp_path):
    result = subprocess.run(
        [sys.executable, office.__file__, "render", "report.pptx", "--pages", "3-1"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert "the last page must be at least the first page" in result.stderr


def test_selected_sheet_and_range_preserve_formula_dependencies(tmp_path):
    openpyxl = pytest.importorskip("openpyxl", minversion="3.1.5")
    source = tmp_path / "budget.xlsx"
    workbook = openpyxl.Workbook()
    workbook.active.title = "Inputs"
    workbook.active["B2"] = 3
    picked = workbook.create_sheet("Q4's Budget")
    picked["A2"] = "=Inputs!B2*2"
    picked.print_title_rows = "1:1"
    workbook.save(source)

    revision = office.select_worksheet(source, tmp_path, picked.title, "A2:B3")
    staged = openpyxl.load_workbook(revision)
    assert staged.active.title == picked.title
    assert staged.active.print_area == "'Q4''s Budget'!$A$2:$B$3"
    assert staged.active.print_title_rows is None
    assert staged.active["A2"].value == "=Inputs!B2*2"
    assert staged["Inputs"].sheet_state == "hidden"
    assert openpyxl.load_workbook(source)["Inputs"].sheet_state == "visible"
    assert office.csv_sheet_number(source, picked.title) == 2
    with pytest.raises(ValueError, match="Select a worksheet"):
        office.csv_sheet_number(source, None)


def test_txt_and_named_csv_exports_select_utf8_filters(tmp_path, monkeypatch):
    source = tmp_path / "report.docx"
    source.touch()
    workbook = tmp_path / "budget.xlsx"
    with ZipFile(workbook, "w") as archive:
        archive.writestr("xl/workbook.xml", '<workbook><sheets><sheet name="A"/><sheet name="B"/></sheets></workbook>')
    monkeypatch.setattr(office, "executable", lambda *names: names[0])
    filters = []

    def run_converter(command, timeout):
        export_filter = command[command.index("--convert-to") + 1]
        filters.append(export_filter)
        folder = Path(command[command.index("--outdir") + 1])
        name = "report.txt" if export_filter.startswith("txt:") else "budget-B.csv"
        (folder / name).write_text("费用", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(office, "run", run_converter)
    for path, extension, sheet in [(source, "txt", None), (workbook, "csv", "B")]:
        output = tmp_path / f"output.{extension}"
        office.export(path, output, recalculate=False, sheet=sheet)
        assert output.read_text(encoding="utf-8") == "费用"
    assert filters == ["txt:Text (encoded):UTF8", f"{office.CSV_FILTER},2"]


def test_reports_missing_ooxml_font_families(tmp_path, monkeypatch):
    source = tmp_path / "slides.pptx"
    with ZipFile(source, "w") as archive:
        archive.writestr("ppt/slides/slide1.xml", '''
            <a:rPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
               <a:latin typeface="  Test Arial  "/><a:ea typeface="Missing CJK"/><a:cs typeface="+mj-cs"/>
            </a:rPr>''')
    monkeypatch.setattr(office.shutil, "which", lambda name: name)
    monkeypatch.setattr(office, "run", lambda command, timeout:
                        subprocess.CompletedProcess(command, 0, "test arial, Alternate name\n", ""))
    assert office.missing_fonts(source) == ["Missing CJK"]


def test_edit_presentation_leaves_other_slides_and_text_formatting(tmp_path):
    pptx = pytest.importorskip("pptx", minversion="1.0.2")
    from pptx.util import Inches

    deck = pptx.Presentation()
    for _ in range(2):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        paragraph = slide.shapes.add_textbox(0, 0, Inches(4), Inches(1)).text_frame.paragraphs[0]
        first = paragraph.add_run()
        first.font.bold = True
        first.text = "Year 20"
        paragraph.add_run().text = "25 target"
    source, output = tmp_path / "source.pptx", tmp_path / "result.pptx"
    deck.save(source)

    office.edit_document(source, output, [{"kind": "replace_text", "old_text": "2025", "new_text": "2026", "slide": 2}])
    edited = pptx.Presentation(output)
    assert edited.slides[0].shapes[0].text == "Year 2025 target"
    paragraph = edited.slides[1].shapes[0].text_frame.paragraphs[0]
    assert paragraph.text == "Year 2026 target"
    assert paragraph.runs[0].font.bold
    assert pptx.Presentation(source).slides[1].shapes[0].text == "Year 2025 target"


def test_edit_presentation_does_not_match_across_soft_breaks(tmp_path):
    pptx = pytest.importorskip("pptx", minversion="1.0.2")
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    paragraph = slide.shapes.add_textbox(0, 0, 100, 100).text_frame.paragraphs[0]
    paragraph.add_run().text = "Year 20"
    paragraph.add_line_break()
    paragraph.add_run().text = "25 target"
    source, output = tmp_path / "source.pptx", tmp_path / "revised.pptx"
    deck.save(source)

    change = {"kind": "replace_text", "old_text": "2025", "new_text": "2026"}
    with pytest.raises(ValueError, match="Found 0 matches"):
        office.edit_document(source, output, [change])
    assert not output.exists()

    office.edit_document(source, output, [{**change, "old_text": "25 target", "new_text": "26 target"}])
    assert pptx.Presentation(output).slides[0].shapes[0].text == "Year 20\v26 target"


@pytest.mark.parametrize(("extension", "change", "message"), [
    ("xlsx", {"kind": "set_cell", "sheet": "Balance", "cell": "A1"}, "value must be"),
    ("pptx", {"kind": "replace_text", "old_text": "old", "new_text": "new", "slide": True}, "positive integer"),
    ("docx", {"kind": "replace_text", "old_text": "old", "new_text": "new", "replace_all": "false"}, "a boolean"),
])
def test_edit_cli_reports_invalid_changes_before_opening_document(tmp_path, extension, change, message):
    source = tmp_path / f"source.{extension}"
    source.touch()
    output = tmp_path / f"revised.{extension}"
    result = subprocess.run(
        [sys.executable, office.__file__, "edit", str(source), str(output), "--changes", json.dumps([change])],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert result.stderr.startswith("Change 1:")
    assert message in result.stderr
    assert not output.exists()


def test_edit_word_keeps_run_formatting_and_requires_unique_text(tmp_path):
    docx = pytest.importorskip("docx", minversion="1.2")
    document = docx.Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("Title: ").italic = True
    paragraph.add_run("Old")
    paragraph.add_run(" heading").bold = True
    document.add_paragraph("Old heading")
    source, output = tmp_path / "source.docx", tmp_path / "revised.docx"
    document.save(source)
    change = {"kind": "replace_text", "old_text": "Old heading", "new_text": "New heading"}

    with pytest.raises(ValueError, match="Found 2 matches"):
        office.edit_document(source, output, [change])
    assert not output.exists()
    office.edit_document(source, output, [{**change, "replace_all": True}])
    revised = docx.Document(output)
    assert [p.text for p in revised.paragraphs] == ["Title: New heading", "New heading"]
    assert revised.paragraphs[0].runs[0].italic
    assert docx.Document(source).paragraphs[0].text == "Title: Old heading"


def test_edit_script_reads_json_changes_and_preserves_original(tmp_path):
    openpyxl = pytest.importorskip("openpyxl", minversion="3.1.5")
    source, output = tmp_path / "source.xlsx", tmp_path / "edited.xlsx"
    workbook = openpyxl.Workbook()
    workbook.active.title = "Balance"
    workbook.active["A1"] = 7
    workbook.active["A2"] = "=A1*2"
    workbook.save(source)
    changes = tmp_path / "changes.json"
    changes.write_text(json.dumps([
        {"kind": "set_cell", "sheet": "Balance", "cell": "$A$1", "value": 9},
        {"kind": "set_cell", "sheet": "Balance", "cell": "B1", "value": "=A2+1"},
    ]), encoding="utf-8")
    subprocess.run(
        [sys.executable, office.__file__, "edit", source.name, output.name, "--changes-file", changes.name],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    edited = openpyxl.load_workbook(output)["Balance"]
    assert [edited[cell].value for cell in ("A1", "A2", "B1")] == [9, "=A1*2", "=A2+1"]
    assert openpyxl.load_workbook(source)["Balance"]["A1"].value == 7
