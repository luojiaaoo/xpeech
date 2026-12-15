---
name: shell-command-reference
description: Look up concrete Xpeech sandbox commands and workflows for text, archives, structured data, documents, PDF and OCR, images, audio, and video.
internal: true
---

# Sandbox command-line reference

Choose the example that matches the input format and intended output. Replace example paths, field names, patterns, and page ranges with values from the task. Quote paths with spaces and keep data expressions such as jq filters and SQL queries quoted as shown. Run only the commands needed for the task.

Use `file` when the format is uncertain, `command -v TOOL` to check availability, and the installed command's help when a flag is unfamiliar. Write conversions to a separate output path and inspect the result before delivery. When piping commands that all must succeed, use `set -o pipefail` so a failure earlier in the pipeline also fails the shell call.

## Text, files, and archives

| Task | Command and options |
| --- | --- |
| Find known text | `rg -n -F -- 'literal text' directory/`. `-n` shows line numbers, `-F` treats the pattern literally, and `-m 10` caps the matches per file. Use `rg -n -g '*.md' -- 'pattern' directory/` for a regex restricted to Markdown. Exit code 1 means no matches. |
| Find files by extension | `fdfind -t f -e md . directory/`. Debian exposes fd as `fdfind`. Add `--hidden` when hidden files are in scope and `--no-ignore` when ignored files also need to be searched. |
| Read a range of lines | `sed -n -e '10,20p' -e '20q' input.txt` prints lines 10 to 20 and stops reading at line 20. `head -n 20 input.txt` and `tail -n 20 input.txt` read the first or last 20 lines. |
| Select fields from simple text | `cut -f 1,3 input.tsv` selects tab-delimited fields. Use Miller for CSV/TSV with quoting or multiline records. |
| Count or compare lines | `wc -l input.txt` counts newlines. `diff -u old.txt new.txt` shows a unified diff, with exit code 1 for differences. |
| Identify a file or convert encoding | `file -b --mime-type input` reports the detected MIME type. Once the source encoding is known, use `iconv -f GB18030 -t UTF-8 input.txt > output.txt`, replacing `GB18030` with the actual encoding. |

For pipe-delimited text, the first command prints fields 1 and 2 when field 3 is `ok`. The second command counts repeated lines and ranks them by frequency.

```bash
awk -F '[|]' '$3 == "ok" { print $1, $2 }' input.txt
sort input.txt | uniq -c | sort -nr
```

For a new archive, pick a fresh output filename so the archiver creates a new archive. List the members before extracting or sending it.

```bash
zip -r output.zip directory/
unzip -l output.zip
unzip -n input.zip -d extracted/
7z a output.7z directory/
7z l output.7z
```

`unzip -n` skips existing destinations. To extract a local MIME email's parts and attachments into a fresh directory, run `mkdir attachments && ripmime -i message.eml -d attachments`. Check the filenames and types in `attachments/` to distinguish the requested attachments from any extracted message body.

## CSV and TSV with Miller

Use column names from the file header. In the examples, `status` and `amount` come from `input.csv`, and both join files have an `id` column.

```bash
mlr --csv head -n 5 input.csv
mlr --csv filter '$status == "ok"' then cut -f id,amount input.csv > filtered.csv
mlr --csv stats1 -a count,sum,mean -f amount -g status input.csv > summary.csv
mlr --csv join -j id -f lookup.csv input.csv > joined.csv
mlr --icsv --otsv cat input.csv > output.tsv
```

`then` chains Miller verbs with one header-aware parser. `stats1` groups by `status` and computes statistics over `amount`, so check that amounts are numeric. `join -j id -f lookup.csv` emits matched rows. Use `--ur` when the output must include unmatched rows from `input.csv`. Inspect duplicate keys in the lookup table if each input row is expected to produce at most one match. Preview the resulting header and records with `mlr --csv head -n 5 joined.csv`.

## JSON, XML, and SQLite

Use explicit field names in jq filters and quote the whole filter so the shell passes it unchanged. The CSV example expects a top-level object with an `items` array.

```bash
jq -e '(.items | type) == "array"' input.json
jq -r '(["id", "name"], (.items[] | select(.status == "ok") | [.id, .name])) | @csv' input.json > output.csv
jq -c 'select(.status == "ok")' events.jsonl > filtered.jsonl
```

`-e` exposes a false check as a nonzero exit code. `@csv` escapes fields and `-r` writes the resulting CSV rows directly. `-c` keeps one JSON result per line for JSONL.

Use XPath with XMLStarlet. If the document declares a default namespace, bind its URI to a prefix and use that prefix in the XPath.

```bash
xmlstarlet sel -t -m '/root/item' -v '@id' -n input.xml
xmlstarlet sel -N d=urn:example -t -m '/d:root/d:item' -v '@id' -n input.xml
xmlstarlet ed -u '/root/item[@id="42"]/@status' -v done input.xml > output.xml
```

For SQLite, check the tables and schema before querying. Pass the query directly in batch mode and keep inspection read-only.

```bash
sqlite3 -readonly -batch input.db '.tables'
sqlite3 -readonly -batch input.db '.schema items'
sqlite3 -readonly -batch -header -csv input.db \
  'SELECT status, COUNT(*) AS records FROM items GROUP BY status ORDER BY records DESC LIMIT 20;' > summary.csv
```

## Office, Markdown, and HTML

For Office conversion, create the output directory and look for the generated file with the same basename as the input. The headless LibreOffice converter supports Writer, Calc, Impress, and Draw files. Change the target format and input path to match the task.

```bash
mkdir -p converted && libreoffice --headless --convert-to pdf --outdir converted input.docx
mkdir -p converted && libreoffice --headless --convert-to xlsx --outdir converted input.ods
pandoc input.md --reference-doc=template.docx -o output.docx
pandoc input.md -t html --pdf-engine=weasyprint --css print.css -o output.pdf
pandoc input.md --pdf-engine=xelatex -V CJKmainfont="Noto Serif CJK SC" -o output.pdf
```

Use `--reference-doc` when there is a Word template for styles. Use the WeasyPrint route for an HTML/CSS print stylesheet. For Chinese text in XeLaTeX, check that `fc-match 'Noto Serif CJK SC'` resolves to a suitable font. Run `xelatex -interaction=nonstopmode -halt-on-error input.tex` for an existing LaTeX source file.

- Convert existing HTML with a print stylesheet using `weasyprint -s print.css input.html output.pdf`. For a workflow that needs wkhtmltopdf, use `QT_QPA_PLATFORM=offscreen wkhtmltopdf input.html output.pdf`.
- Build a Markdown handbook with `mdbook build path/to/book`. Chapter files and their order come from `src/SUMMARY.md`. The default output is `path/to/book/book/index.html` along with its assets. Use `create_browser_preview` when the user needs to preview the generated HTML.
- Open or render a sample of a converted document to check the page layout. For PDF output, use `pdfinfo` for the page count and `pdftoppm` for a visual check.

## PDF and OCR

First inspect the pages the user cares about. `pdftotext -f 1 -l 1 -layout input.pdf -` samples the first page on stdout. Adjust the range for other pages. If the sample has no usable text, render the page and decide whether OCR is needed. A PDF can contain both digital text pages and scans.

| Task | Command and options |
| --- | --- |
| Find text or extract specific pages as text | `pdfgrep -in -- 'pattern' input.pdf` reports matching pages. `pdftotext -f 2 -l 4 -layout input.pdf excerpt.txt` extracts text from pages 2 through 4 with approximate layout. |
| Render a preview | `pdftoppm -f 2 -l 2 -r 150 -png input.pdf page` renders page 2 using `page` as the filename prefix. `pdftocairo -png -f 2 -l 2 -singlefile input.pdf preview` writes `preview.png`. |
| Select or rotate pages | `qpdf input.pdf --pages . 2,5-7 -- excerpt.pdf` selects pages 2 and 5 through 7 in that order. `qpdf input.pdf --rotate=+90:2-4 rotated.pdf` rotates pages 2 to 4 clockwise relative to their current orientation. |
| Merge or split | `pdfunite first.pdf second.pdf combined.pdf` merges files in order. `pdfseparate -f 2 -l 4 input.pdf 'page-%d.pdf'` writes one file per selected page. |
| Turn images into a PDF | `img2pdf page-1.jpg page-2.jpg -o output.pdf` takes images in the specified order. It embeds compatible images without lossy recompression. |

For a single scanned image, read legible text directly if you can see the image. Use Tesseract for batch transcription or to cross-check uncertain text. Check installed languages with `tesseract --list-langs`. `--psm 6` is suitable for a cropped image with one uniform block of text. Keep automatic layout detection for a full page with multiple columns or sections.

```bash
tesseract block.png stdout -l eng+chi_sim --psm 6
tesseract page.png stdout -l eng+chi_sim tsv
ocrmypdf -l eng+chi_sim --skip-text --rotate-pages --deskew input.pdf searchable.pdf
```

The TSV output includes recognized words, bounding boxes, and confidence scores. Use `eng` or `chi_sim` alone when the document is in one language. `--skip-text` skips OCR on pages that already have text. After OCR, extract a known scanned page with `pdftotext` and compare it with the image, especially numbers and names. Flag unreadable text. Use `qpdf --check searchable.pdf` for structural checks and `pdfinfo` for page counts.

## Images, audio, and video

The image ships ImageMagick 6, with `identify`, `convert`, and `montage` on PATH. For HEIC conversion, select JPEG or PNG through the output extension. For SVG rendering, select the format with `-f`.

```bash
identify -format '%f %wx%h\n' input.jpg
convert input.jpg -auto-orient -resize '1200x1200>' resized.jpg
convert input.jpg -crop 640x480+20+30 +repage cropped.jpg
montage first.jpg second.jpg -thumbnail 240x160 -tile 2x -geometry +8+8 contact.jpg
exiftool -s -ImageWidth -ImageHeight -Orientation input.jpg
heif-convert input.heic output.jpg
rsvg-convert -w 800 -o output.png input.svg
rsvg-convert -f pdf -o output.pdf input.svg
```

Quote `1200x1200>` so the shell passes it intact. This geometry fits an image into the specified bounds and only shrinks it. For cropping, `640x480+20+30` sets the size and the left/top offsets.

Use ffprobe to identify streams before selecting them. The extraction example explicitly maps the first audio stream and writes 16 kHz mono WAV. The clip example seeks to 1:30, limits the clip to 15 seconds, and resizes to width 1280 while preserving aspect ratio and using an even height.

```bash
ffprobe -v error -show_format -show_streams -of json input.mp4
ffmpeg -nostdin -n -i input.mp4 -map 0:a:0 -vn -ac 1 -ar 16000 audio.wav
ffmpeg -nostdin -n -ss 00:01:30 -i input.mp4 -t 15 -vf 'scale=1280:-2' \
  -c:v libx264 -crf 23 -c:a aac clip.mp4
ffmpeg -nostdin -n -ss 00:00:05 -i input.mp4 -frames:v 1 -update 1 frame.png
```

`-nostdin` keeps FFmpeg non-interactive and `-n` stops it from overwriting an existing output. If there are several audio streams, choose the requested language or track using the ffprobe stream information. Run ffprobe on the output to verify its duration, streams, or sample rate before delivering it.
