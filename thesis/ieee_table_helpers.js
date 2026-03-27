// ieee_table_helpers.js
// IEEE standard table format helpers for Mahidol thesis
// - No vertical lines
// - Horizontal lines: top, under header, bottom only
// - Caption above table, centered, Roman numerals
// - Times New Roman, no shading

const { BorderStyle, WidthType, ShadingType, AlignmentType, Paragraph, TextRun, TableCell } = require('docx');

const TNR = 'Times New Roman';

// IEEE borders
const bdrThick = { style: BorderStyle.SINGLE, size: 3, color: '000000' };
const bdrThin  = { style: BorderStyle.SINGLE, size: 1, color: '000000' };
const bdrNone  = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
const cellMargins = { top: 60, bottom: 60, left: 100, right: 100 };

// Roman numeral converter
function toRoman(num) {
  const map = [[10,'X'],[9,'IX'],[5,'V'],[4,'IV'],[1,'I']];
  let result = '';
  for (const [val, sym] of map) {
    while (num >= val) { result += sym; num -= val; }
  }
  return result;
}

// IEEE table caption — centered, above table
// Format: "TABLE I.  Title text"
function ieeeCaption(tableNum, text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { line: 360, lineRule: 'auto', before: 240, after: 120 },
    indent: { firstLine: 0 },
    children: [
      new TextRun({ text: `TABLE ${toRoman(tableNum)}.  `, font: TNR, size: 22, bold: true }),
      new TextRun({ text: text.toUpperCase(), font: TNR, size: 22, bold: true }),
    ],
  });
}

// IEEE header cell — thick top + thick bottom, no sides, bold centered
function ieeeHCell(text, w) {
  return new TableCell({
    borders: { top: bdrThick, bottom: bdrThick, left: bdrNone, right: bdrNone },
    margins: cellMargins,
    width: { size: w, type: WidthType.DXA },
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { line: 276 },
      children: [new TextRun({ text, font: TNR, size: 20, bold: true })],
    })],
  });
}

// IEEE data cell — no borders (middle rows), no shading
function ieeeDCell(text, w, center = false, bold = false) {
  return new TableCell({
    borders: { top: bdrNone, bottom: bdrNone, left: bdrNone, right: bdrNone },
    margins: cellMargins,
    width: { size: w, type: WidthType.DXA },
    children: [new Paragraph({
      alignment: center ? AlignmentType.CENTER : AlignmentType.LEFT,
      spacing: { line: 276 },
      children: [new TextRun({ text, font: TNR, size: 20, bold })],
    })],
  });
}

// IEEE last row cell — bottom border thick
function ieeeDCellLast(text, w, center = false, bold = false) {
  return new TableCell({
    borders: { top: bdrNone, bottom: bdrThick, left: bdrNone, right: bdrNone },
    margins: cellMargins,
    width: { size: w, type: WidthType.DXA },
    children: [new Paragraph({
      alignment: center ? AlignmentType.CENTER : AlignmentType.LEFT,
      spacing: { line: 276 },
      children: [new TextRun({ text, font: TNR, size: 20, bold })],
    })],
  });
}

// IEEE footnote — small text below table
function ieeeFootnote(text) {
  return new Paragraph({
    alignment: AlignmentType.LEFT,
    spacing: { line: 276, before: 60, after: 120 },
    indent: { firstLine: 0 },
    children: [new TextRun({ text, font: TNR, size: 18, italics: true })],
  });
}

module.exports = {
  toRoman, ieeeCaption, ieeeHCell, ieeeDCell, ieeeDCellLast, ieeeFootnote,
  bdrThick, bdrThin, bdrNone, cellMargins,
};
