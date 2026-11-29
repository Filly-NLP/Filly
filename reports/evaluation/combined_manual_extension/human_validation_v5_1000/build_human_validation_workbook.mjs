import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const [inputPath, outputPath, previewPath] = process.argv.slice(2);
if (!inputPath || !outputPath || !previewPath) {
  throw new Error("Usage: node build_human_validation_workbook.mjs <rows.json> <output.xlsx> <preview.png>");
}

const input = JSON.parse(await fs.readFile(inputPath, "utf8"));
const sourceRows = Array.isArray(input) ? input : input.rows;
if (!Array.isArray(sourceRows) || sourceRows.length !== 1000) {
  throw new Error(`Expected exactly 1,000 audit rows; got ${sourceRows?.length ?? "none"}`);
}

const required = ["raw_sentence", "target_sentence", "error_type", "noise_type", "output"];
const matrix = sourceRows.map((row, i) => {
  for (const key of required) {
    if (typeof row[key] !== "string" || !row[key].trim()) {
      throw new Error(`Row ${i + 1} has missing/empty ${key}`);
    }
  }
  return [row.raw_sentence, row.target_sentence, row.error_type, row.noise_type, row.output, null, null];
});

const workbook = Workbook.create();
const review = workbook.worksheets.add("FILLY System Validation");
const instructions = workbook.worksheets.add("Instructions");
review.showGridLines = false;
instructions.showGridLines = false;

const headers = ["Raw Sentence", "Target Sentence", "Error Type", "Noise Type", "Output", "Reasonable?", "Notes"];
review.getRange("A1:G1").values = [headers];
review.getRange("A2:G1001").values = matrix;

const table = review.tables.add("A1:G1001", true, "ValidationResponses");
table.showFilterButton = true;
table.style = "TableStyleMedium2";

review.getRange("A1:G1001").format.font = { name: "Arial", size: 10, color: "#243247" };
review.getRange("A1:G1").format = {
  fill: "#17365D",
  font: { name: "Arial", size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
  borders: { bottom: { style: "medium", color: "#FFFFFF" }, insideVertical: { style: "thin", color: "#FFFFFF" } },
};
review.getRange("A2:G1001").format = {
  verticalAlignment: "top",
  wrapText: true,
};
review.getRange("A2:E1001").format.verticalAlignment = "top";
review.getRange("F2:G1001").format.verticalAlignment = "top";
review.getRange("F2:F1001").format.horizontalAlignment = "center";

for (const [column, width] of [["A:A", 58], ["B:B", 58], ["C:C", 36], ["D:D", 20], ["E:E", 58], ["F:F", 18], ["G:G", 42]]) {
  review.getRange(column).format.columnWidth = width;
}
review.getRange("A1:G1").format.rowHeight = 32;
review.getRange("A2:G1001").format.autofitRows();
review.freezePanes.freezeRows(1);
review.getRange("F2:F1001").dataValidation = {
  allowBlank: true,
  list: { inCellDropDown: true, source: ["Yes", "No"] },
};

instructions.getRange("A1:B1").values = [["FILLY System Validation Instructions", null]];
instructions.getRange("A2:B2").values = [["Purpose", "Review whether FILLY's final output is linguistically acceptable and preserves the intended meaning."]];
instructions.getRange("A3:B3").values = [["Field", "What to review"]];
instructions.getRange("A4:B10").values = [
  ["Raw Sentence", "The original informal or errorful sentence supplied to FILLY."],
  ["Target Sentence", "A reference grammatically corrected sentence. It is a guide, not necessarily the only acceptable wording."],
  ["Error Type", "The GEC error family or families identified for the sentence."],
  ["Noise Type", "The category of informal input: Slang, Abbreviation, or Spelling Variation."],
  ["Output", "FILLY's final normalized and corrected sentence. Judge this output as written."],
  ["Reasonable?", "Choose Yes or No based on linguistic acceptability. Leave blank only if you cannot complete the judgment."],
  ["Notes", "Explain a No rating or describe an acceptable alternative or relevant issue."],
];
instructions.getRange("A12:B12").values = [["How to judge", "Guidance"]];
instructions.getRange("A13:B16").values = [
  ["Yes", "The output is grammatically acceptable Filipino, preserves the intended meaning, normalizes appropriately, reads naturally, and avoids harmful unnecessary correction."],
  ["No", "The output remains grammatically wrong, changes the intended meaning, creates new errors, deletes required content, adds inappropriate content, or is otherwise linguistically unacceptable."],
  ["Meaning", "Compare the Raw Sentence and Output to check that the intended meaning is retained."],
  ["Target", "Do not require an exact match to the Target Sentence. A different sentence may still be a reasonable correction."],
];
instructions.getRange("A1:B1").format = {
  font: { name: "Arial", size: 14, bold: true, color: "#17365D" },
  verticalAlignment: "center",
};
instructions.getRange("A2:B2").format.wrapText = true;
instructions.getRange("A2:B2").format.verticalAlignment = "top";
instructions.getRange("A2").format.font = { name: "Arial", size: 10, bold: true, color: "#243247" };
instructions.getRange("A3:B3").format = {
  fill: "#17365D",
  font: { name: "Arial", size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  borders: { bottom: { style: "medium", color: "#FFFFFF" }, insideVertical: { style: "thin", color: "#FFFFFF" } },
};
instructions.getRange("A12:B12").format = {
  fill: "#17365D",
  font: { name: "Arial", size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  borders: { bottom: { style: "medium", color: "#FFFFFF" }, insideVertical: { style: "thin", color: "#FFFFFF" } },
};
instructions.getRange("A3:B16").format.font = { name: "Arial", size: 10, color: "#243247" };
instructions.getRange("A3:B3").format.font = { name: "Arial", size: 10, bold: true, color: "#FFFFFF" };
instructions.getRange("A12:B12").format.font = { name: "Arial", size: 10, bold: true, color: "#FFFFFF" };
instructions.getRange("A4:B10").format.wrapText = true;
instructions.getRange("A13:B16").format.wrapText = true;
instructions.getRange("A4:A10").format.font = { name: "Arial", size: 10, bold: true, color: "#243247" };
instructions.getRange("A13:A16").format.font = { name: "Arial", size: 10, bold: true, color: "#243247" };
instructions.getRange("A4:B10").format.verticalAlignment = "top";
instructions.getRange("A13:B16").format.verticalAlignment = "top";
instructions.getRange("A:A").format.columnWidth = 26;
instructions.getRange("B:B").format.columnWidth = 110;
instructions.getRange("A1:B1").format.rowHeight = 28;
instructions.getRange("A2:B16").format.autofitRows();

workbook.recalculate();
const preview = await workbook.render({ sheetName: "FILLY System Validation", range: "A1:G8", scale: 1, format: "png" });
await fs.mkdir(path.dirname(outputPath), { recursive: true });
await fs.writeFile(previewPath, new Uint8Array(await preview.arrayBuffer()));
const instructionsPreview = await workbook.render({ sheetName: "Instructions", range: "A1:B16", scale: 1, format: "png" });
await fs.writeFile(previewPath.replace(/\.png$/i, "-instructions.png"), new Uint8Array(await instructionsPreview.arrayBuffer()));
const exported = await SpreadsheetFile.exportXlsx(workbook);
await exported.save(outputPath);

const savedWorkbook = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
const savedReview = savedWorkbook.worksheets.getItem("FILLY System Validation");
const savedValues = savedReview.getRange("A1:G1001").values;
if (savedValues.length !== 1001 || savedValues[0].length !== 7) {
  throw new Error("Saved workbook does not read back as 1,000 rows and seven columns");
}
if (JSON.stringify(savedValues[0]) !== JSON.stringify(headers)) {
  throw new Error("Saved workbook headers do not match the required seven fields");
}
const dataMatches = matrix.every((row, i) => row.every((value, j) => (savedValues[i + 1][j] ?? null) === (value ?? null)));
if (!dataMatches) throw new Error("Saved validator fields differ from the final audit rows");
if (savedValues.slice(1).some(row => row[5] != null && row[5] !== "" || row[6] != null && row[6] !== "")) {
  throw new Error("Saved human judgment or notes are not all blank");
}
const inspection = await savedWorkbook.inspect({ kind: "sheet", include: "id,name", maxChars: 1000 });
console.log(JSON.stringify({ rows: matrix.length, headers, worksheets: [review.name, instructions.name], dataValidation: "Yes/No", dataMatchesAudit: true, judgmentsBlank: true, inspectionChars: inspection.ndjson.length, previewPath, outputPath }));
