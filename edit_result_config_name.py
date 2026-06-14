from openpyxl import load_workbook


START_ROW = 27
END_ROW = 34
REMOVE_TEXT = ""
APPEND_TEXT = "_mean"

WORKBOOK_PATH = "result.xlsx"
P_COLUMN = 16


wb = load_workbook(WORKBOOK_PATH)
ws = wb.active

for row in range(START_ROW, END_ROW + 1):
    cell = ws.cell(row=row, column=P_COLUMN)
    if isinstance(cell.value, str):
        text = cell.value
        if REMOVE_TEXT:
            text = text.replace(REMOVE_TEXT, "")
        cell.value = text + APPEND_TEXT

wb.save(WORKBOOK_PATH)
