
from pathlib import Path
from dataclasses import dataclass
from typing import List
import csv

import pymupdf
from docx import Document
from pptx import Presentation
from openpyxl import load_workbook


@dataclass
class TextUnit:
    """
    A logical unit of extracted document text.

    locator examples:
    PDF: page 3
    PPTX: slide 4
    XLSX: Sheet 'Sales', rows 1-100
    """
    locator: str
    text: str


@dataclass
class LoadedDocument:
    filename: str
    file_path: str
    file_type: str
    units: List[TextUnit]


class DocumentLoader:

    SUPPORTED_FORMATS = {
        ".pdf",
        ".docx",
        ".txt",
        ".csv",
        ".xlsx",
        ".pptx",
        ".xls"
    }

    def load(self, file_path):

        path = Path(file_path).expanduser()

        if not path.exists():
            raise FileNotFoundError(
                f"File not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Expected a file, received: {path}"
            )

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: {extension}"
            )

        if extension == ".pdf":
            units = self._load_pdf(path)

        elif extension == ".docx":
            units = self._load_docx(path)

        elif extension == ".txt":
            units = self._load_txt(path)

        elif extension == ".csv":
            units = self._load_csv(path)

        elif extension == ".xlsx":
            units = self._load_xlsx(path)

        elif extension == ".pptx":
            units = self._load_pptx(path)

        elif extension == ".xls":
            units = self._load_xls(path)

        units = [
            TextUnit(
                locator=unit.locator,
                text=self.clean_text(unit.text)
            )
            for unit in units
            if unit.text.strip()
        ]

        if not units:
            raise ValueError(
                "No extractable text found in document."
            )

        return LoadedDocument(
            filename=path.name,
            file_path=str(path.resolve()),
            file_type=extension,
            units=units
        )

    # ---------------------------------------
    # TEXT CLEANING
    # ---------------------------------------

    @staticmethod
    def clean_text(text):

        text = str(text)
        text = text.replace("\x00", " ")
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        lines = [
            " ".join(line.split())
            for line in text.split("\n")
        ]

        return "\n".join(
            line for line in lines if line
        ).strip()

    # ---------------------------------------
    # PDF EXTRACTION
    # ---------------------------------------

    def _load_pdf(self, path):

        units = []

        with pymupdf.open(path) as pdf:

            for page_number, page in enumerate(
                pdf, start=1
            ):

                text = page.get_text("text")

                units.append(
                    TextUnit(
                        locator=f"page {page_number}",
                        text=text
                    )
                )

        return units

    # ---------------------------------------
    # WORD EXTRACTION
    # ---------------------------------------

    def _load_docx(self, path):

        doc = Document(path)

        sections = []

        for paragraph in doc.paragraphs:

            if paragraph.text.strip():
                sections.append(paragraph.text)

        # Extract tables separately.
        for table_number, table in enumerate(
            doc.tables, start=1
        ):

            table_lines = [
                f"Table {table_number}:"
            ]

            for row in table.rows:

                values = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                table_lines.append(
                    " | ".join(values)
                )

            sections.append(
                "\n".join(table_lines)
            )

        return [
            TextUnit(
                locator="document",
                text="\n".join(sections)
            )
        ]

    # ---------------------------------------
    # TEXT FILE EXTRACTION
    # ---------------------------------------

    def _load_txt(self, path):

        text = path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        return [
            TextUnit(
                locator="document",
                text=text
            )
        ]

    # ---------------------------------------
    # CSV EXTRACTION
    # ---------------------------------------

    def _load_csv(self, path):

        units = []
        batch_size = 100

        with path.open(
            "r",
            encoding="utf-8-sig",
            errors="replace",
            newline=""
        ) as file:

            sample = file.read(8192)
            file.seek(0)

            try:
                dialect = csv.Sniffer().sniff(
                    sample,
                    delimiters=",;\t|"
                )
            except csv.Error:
                dialect = csv.excel

            reader = csv.reader(file, dialect)

            headers = next(reader, None)

            if not headers:
                return units

            row_batch = []
            start_row = 2

            for row_number, row in enumerate(
                reader, start=2
            ):

                row_batch.append(row)

                if len(row_batch) >= batch_size:

                    units.append(
                        self._format_csv_batch(
                            headers,
                            row_batch,
                            start_row,
                            row_number
                        )
                    )

                    row_batch = []
                    start_row = row_number + 1

            if row_batch:

                units.append(
                    self._format_csv_batch(
                        headers,
                        row_batch,
                        start_row,
                        start_row + len(row_batch) - 1
                    )
                )

        return units

    def _format_csv_batch(
        self,
        headers,
        rows,
        start_row,
        end_row
    ):

        lines = []

        for row in rows:

            fields = []

            for index, value in enumerate(row):

                column = (
                    str(headers[index])
                    if index < len(headers)
                    else f"Column {index + 1}"
                )

                fields.append(
                    f"{column}: {value}"
                )

            lines.append(" | ".join(fields))

        return TextUnit(
            locator=f"rows {start_row}-{end_row}",
            text="\n".join(lines)
        )

    # ---------------------------------------
    # XLSX EXTRACTION
    # ---------------------------------------

    def _load_xlsx(self, path):

        units = []

        workbook = load_workbook(
            filename=path,
            read_only=True,
            data_only=True
        )

        try:

            for sheet in workbook.worksheets:

                rows = sheet.iter_rows(
                    values_only=True
                )

                headers = next(rows, None)

                if not headers:
                    continue

                row_batch = []
                start_row = 2

                for row_number, row in enumerate(
                    rows, start=2
                ):

                    row_batch.append(row)

                    if len(row_batch) >= 100:

                        units.append(
                            self._format_sheet_batch(
                                sheet.title,
                                headers,
                                row_batch,
                                start_row,
                                row_number
                            )
                        )

                        row_batch = []
                        start_row = row_number + 1

                if row_batch:

                    units.append(
                        self._format_sheet_batch(
                            sheet.title,
                            headers,
                            row_batch,
                            start_row,
                            start_row + len(row_batch) - 1
                        )
                    )

        finally:
            workbook.close()

        return units

    def _format_sheet_batch(
        self,
        sheet_name,
        headers,
        rows,
        start_row,
        end_row
    ):

        lines = []

        for row in rows:

            fields = []

            for index, value in enumerate(row):

                if value is None:
                    continue

                column = (
                    str(headers[index])
                    if index < len(headers)
                    else f"Column {index + 1}"
                )

                fields.append(
                    f"{column}: {value}"
                )

            if fields:
                lines.append(" | ".join(fields))

        return TextUnit(
            locator=(
                f"sheet '{sheet_name}', "
                f"rows {start_row}-{end_row}"
            ),
            text="\n".join(lines)
        )

    # ---------------------------------------
    # LEGACY XLS EXTRACTION
    # ---------------------------------------

    def _load_xls(self, path):

        import pandas as pd

        workbook = pd.ExcelFile(
            path,
            engine="xlrd"
        )

        units = []

        for sheet_name in workbook.sheet_names:

            df = pd.read_excel(
                workbook,
                sheet_name=sheet_name,
                dtype=str
            )

            for start in range(0, len(df), 100):

                batch = df.iloc[start:start + 100]

                lines = []

                for row in batch.to_dict(
                    orient="records"
                ):

                    lines.append(
                        " | ".join(
                            f"{key}: {value}"
                            for key, value in row.items()
                            if pd.notna(value)
                        )
                    )

                units.append(
                    TextUnit(
                        locator=(
                            f"sheet '{sheet_name}', "
                            f"data rows {start + 1}-"
                            f"{start + len(batch)}"
                        ),
                        text="\n".join(lines)
                    )
                )

        return units

    # ---------------------------------------
    # POWERPOINT EXTRACTION
    # ---------------------------------------

    def _load_pptx(self, path):

        presentation = Presentation(path)

        units = []

        for slide_number, slide in enumerate(
            presentation.slides, start=1
        ):

            contents = []

            for shape in slide.shapes:

                if shape.has_text_frame:

                    if shape.text.strip():
                        contents.append(shape.text)

                if shape.has_table:

                    for row in shape.table.rows:

                        contents.append(
                            " | ".join(
                                cell.text.strip()
                                for cell in row.cells
                            )
                        )

            units.append(
                TextUnit(
                    locator=f"slide {slide_number}",
                    text="\n".join(contents)
                )
            )

        return units

if __name__ == "__main__":

    import sys

    if len(sys.argv) != 2:
        print(
            "Usage: python src/document_loader.py <file_path>"
        )
        sys.exit(1)

    file_path = sys.argv[1]

    loader = DocumentLoader()

    try:
        document = loader.load(file_path)

        print("\nDOCUMENT LOADED SUCCESSFULLY")
        print("-----------------------------")

        print("Filename:", document.filename)
        print("File type:", document.file_type)
        print("Total extracted units:", len(document.units))

        for unit in document.units:

            print("\nLocation:", unit.locator)
            print("Content:")
            print(unit.text[:1000])

    except Exception as error:
        print("ERROR:", error)
        sys.exit(1)

