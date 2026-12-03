"""Render Table 4.14 (Sensor blind-spots) as a Word table into v3 docx.

Spec: thesis/notes/handoffs/table_4_14_render_handoff.md
Source data verified 2026-05-20 from:
  - memory/guunra_lofo_complete.md
  - memory/sougolock_lofo_failure.md
  - memory/akira_fn_root_cause_setup_d.md
  - results/family_encryption_strategy.json
  - ML_Pipeline/logs/lofo_merged/{Akira,Guunra,SougoLock}.json
  - dataset_final_for_ai/<family>/RUN_*/process_tree.parquet (hash provenance)
"""
import io
import os
import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

DOCX_PATH = Path("thesis/chapters/Final Version/mahidol_drive/thesis_ch1-4_final_styled_v3.docx")
BACKUP_PATH = DOCX_PATH.with_suffix(".docx.bak_pre_table_4_14_render")

# Row data verified against source memory + process_tree.parquet (2026-05-20).
# Hash = first 16 hex chars of the SHA-256 binary fingerprint.
TBL_14_DATA = [
    ("Family", "Hash (first 16 hex)", "Run ID", "Event-mix profile"),
    (
        "Akira",
        "0ee1d284ed663073",
        "RUN_Akira_Set1_104107 (+22 more)",
        "Log-spam dilution: top path >97% of events, 99% writes, 0.27% renames; 23 LOFO FN procs match this profile",
    ),
    (
        "Guunra",
        "75cb7eb79a5fa0d3",
        "RUN_Guunra_Set1_074142 (29 runs)",
        "100% RENAME, 0% WRITE; sensor captures no byte-level encryption signal — LOFO still recovers via rename-only token pattern",
    ),
    (
        "SougoLock",
        "7ea20f9e9f3f4bce",
        "RUN_MIXED_SougoLock_Set1_192641 (10 runs)",
        "Large-offset writes outside 4 KB tokeniser grid; 64% of writes leave --path scope; LOFO MDR=100% (probs ~1e-6)",
    ),
]
TBL_14_WIDTHS = [1200, 2000, 2000, 3162]
assert sum(TBL_14_WIDTHS) == 8362, sum(TBL_14_WIDTHS)


def _qn(tag: str):
    return qn(f"w:{tag}")


def _set_attrs(el, **kwargs):
    for k, v in kwargs.items():
        el.set(_qn(k), str(v))
    return el


def _border(side, sz=4, val="single", color="auto"):
    b = OxmlElement(f"w:{side}")
    _set_attrs(b, val=val, sz=sz, space=0, color=color)
    return b


def _make_tbl_pr(total_w: int) -> OxmlElement:
    tblPr = OxmlElement("w:tblPr")
    tblW = OxmlElement("w:tblW")
    _set_attrs(tblW, w=total_w, type="dxa")
    tblPr.append(tblW)

    jc = OxmlElement("w:jc"); _set_attrs(jc, val="center"); tblPr.append(jc)

    tblBorders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tblBorders.append(_border(side, sz=4, val="single", color="auto"))
    tblPr.append(tblBorders)

    tblCellMar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        m = OxmlElement(f"w:{side}")
        _set_attrs(m, w=10, type="dxa")
        tblCellMar.append(m)
    tblPr.append(tblCellMar)

    tblLook = OxmlElement("w:tblLook")
    _set_attrs(
        tblLook, val="04A0", firstRow=1, lastRow=0,
        firstColumn=1, lastColumn=0, noHBand=0, noVBand=1,
    )
    tblPr.append(tblLook)
    return tblPr


def _make_tbl_grid(widths) -> OxmlElement:
    tblGrid = OxmlElement("w:tblGrid")
    for w in widths:
        gc = OxmlElement("w:gridCol")
        _set_attrs(gc, w=w)
        tblGrid.append(gc)
    return tblGrid


def _make_cell(text: str, width: int, *, header: bool) -> OxmlElement:
    tc = OxmlElement("w:tc")
    tcPr = OxmlElement("w:tcPr")
    tcW = OxmlElement("w:tcW"); _set_attrs(tcW, w=width, type="dxa"); tcPr.append(tcW)

    if header:
        tcBorders = OxmlElement("w:tcBorders")
        # top/bottom = sz=3 single, left/right = none (academic header line)
        top = OxmlElement("w:top"); _set_attrs(top, val="single", sz=3, space=0, color="000000"); tcBorders.append(top)
        left = OxmlElement("w:left"); _set_attrs(left, val="none", sz=0, space=0, color="FFFFFF"); tcBorders.append(left)
        bottom = OxmlElement("w:bottom"); _set_attrs(bottom, val="single", sz=3, space=0, color="000000"); tcBorders.append(bottom)
        right = OxmlElement("w:right"); _set_attrs(right, val="none", sz=0, space=0, color="FFFFFF"); tcBorders.append(right)
        tcPr.append(tcBorders)

    tcMar = OxmlElement("w:tcMar")
    for side, w in (("top", 60), ("left", 100), ("bottom", 60), ("right", 100)):
        m = OxmlElement(f"w:{side}"); _set_attrs(m, w=w, type="dxa"); tcMar.append(m)
    tcPr.append(tcMar)
    tc.append(tcPr)

    p = OxmlElement("w:p")
    pPr = OxmlElement("w:pPr")
    spacing = OxmlElement("w:spacing"); _set_attrs(spacing, line=276, lineRule="auto"); pPr.append(spacing)
    jc = OxmlElement("w:jc"); _set_attrs(jc, val="center"); pPr.append(jc)
    p.append(pPr)

    r = OxmlElement("w:r")
    if header:
        rPr = OxmlElement("w:rPr")
        rPr.append(OxmlElement("w:b"))
        rPr.append(OxmlElement("w:bCs"))
        r.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    _set_attrs(t, **{"xml:space": "preserve"}) if False else None  # not strictly needed
    r.append(t)
    p.append(r)
    tc.append(p)
    return tc


def make_word_table(col_widths, data, total_w=8362) -> OxmlElement:
    tbl = OxmlElement("w:tbl")
    tbl.append(_make_tbl_pr(total_w))
    tbl.append(_make_tbl_grid(col_widths))
    for ri, row in enumerate(data):
        tr = OxmlElement("w:tr")
        for ci, cell_text in enumerate(row):
            tr.append(_make_cell(cell_text, col_widths[ci], header=(ri == 0)))
        tbl.append(tr)
    return tbl


def render():
    assert DOCX_PATH.exists(), DOCX_PATH

    # Backup
    if not BACKUP_PATH.exists():
        shutil.copy(DOCX_PATH, BACKUP_PATH)
        print(f"[backup] {BACKUP_PATH.name}")
    else:
        print(f"[backup] exists (kept): {BACKUP_PATH.name}")

    doc = Document(str(DOCX_PATH))
    target_caption = None
    target_idx = None
    for i, p in enumerate(doc.paragraphs):
        if p.text.startswith("Table 4.14") and "sensor blind-spot" in p.text.lower():
            target_caption = p
            target_idx = i
            break
    if target_caption is None:
        raise SystemExit("Table 4.14 caption not found")
    print(f"[caption] paragraph[{target_idx}]: {target_caption.text[:90]!r}")

    # Build + insert
    tbl_elem = make_word_table(TBL_14_WIDTHS, TBL_14_DATA)
    target_caption._p.addnext(tbl_elem)
    print(f"[inserted] {len(TBL_14_DATA)-1} body rows + 1 header, total_w={sum(TBL_14_WIDTHS)} dxa")

    # Save: render to bytes first, then atomic-replace.
    # The handoff doc's O_TRUNC + fsync pattern was for FUSE mounts on Linux;
    # on Windows we use python-docx's native save with a tmp+replace dance
    # to avoid partial-write races.
    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()
    tmp_path = DOCX_PATH.with_suffix(".docx.tmp_render")
    with open(tmp_path, "wb") as f:
        f.write(data)
        f.flush()
        try:
            os.fsync(f.fileno())
        except (OSError, AttributeError):
            pass
    os.replace(tmp_path, DOCX_PATH)
    print(f"[saved] {DOCX_PATH.name} ({len(data):,} bytes)")

    # Verify zip integrity
    with zipfile.ZipFile(DOCX_PATH) as z:
        bad = z.testzip()
        assert bad is None, f"corrupted: {bad}"
    print("[verify] zipfile.testzip OK")

    # Verify table appears after caption
    doc2 = Document(str(DOCX_PATH))
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    body = doc2.element.body
    body_list = list(body)
    found_caption = False
    next_tbl = None
    for j, el in enumerate(body_list):
        if el.tag == f"{W}p":
            text = "".join((t.text or "") for t in el.iter(f"{W}t"))
            if text.startswith("Table 4.14") and "sensor blind-spot" in text.lower():
                found_caption = True
                # next sibling that is a table
                for k in range(j + 1, min(j + 5, len(body_list))):
                    if body_list[k].tag == f"{W}tbl":
                        next_tbl = body_list[k]
                        print(f"[verify] table at body[{k}] (caption at body[{j}])")
                        break
                break
    assert found_caption, "caption disappeared post-save"
    assert next_tbl is not None, "table not inserted after caption"
    rows = next_tbl.findall(f"{W}tr")
    cols = rows[0].findall(f"{W}tc") if rows else []
    print(f"[verify] table dims: {len(rows)} rows x {len(cols)} cols")
    assert len(rows) == 4 and len(cols) == 4, (len(rows), len(cols))
    print("[done]")


if __name__ == "__main__":
    render()
