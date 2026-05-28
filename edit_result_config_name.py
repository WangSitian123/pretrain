from openpyxl import load_workbook


START_ROW = 75
END_ROW = 87
REMOVE_TEXT = ""
APPEND_TEXT = "_mean_csub"

WORKBOOK_PATH = "result_local.xlsx"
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
