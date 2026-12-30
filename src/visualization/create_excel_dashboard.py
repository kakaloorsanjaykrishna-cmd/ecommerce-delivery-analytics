
import logging
from pathlib import Path

import pandas as pd

from openpyxl import Workbook, load_workbook
from openpyxl.styles import (
    Font,
    PatternFill,
    Border,
    Side,
    Alignment,
)
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter

from config.config import (
    PROCESSED_DATA_DIR,
    REPORT_DIR,
    create_project_directories,
)


# =========================================================
# CONFIGURATION
# =========================================================

INPUT_FILE = PROCESSED_DATA_DIR / "delivery_features.csv"

OUTPUT_DIR = REPORT_DIR / "excel"
OUTPUT_FILE = OUTPUT_DIR / "Ecommerce_Delivery_Analytics.xlsx"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# =========================================================
# DESIGN COLORS
# =========================================================

NAVY = "14213D"
DARK_BLUE = "1D3557"
CYAN = "00B4D8"
LIGHT_BLUE = "EAF4F8"
WHITE = "FFFFFF"
GREY = "64748B"
LIGHT_GREY = "F1F5F9"
GREEN = "2A9D8F"
RED = "E63946"
YELLOW = "F4A261"

THIN_BORDER = Border(
    bottom=Side(
        style="thin",
        color="D9E2EC",
    )
)


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Processed dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False,
    )

    if df.empty:
        raise ValueError("The processed dataset is empty.")

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    logger.info(
        "Dataset loaded: %s rows, %s columns",
        df.shape[0],
        df.shape[1],
    )

    return df


# =========================================================
# GENERAL HELPERS
# =========================================================

def find_column(df, candidates):

    lookup = {
        column.lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def excel_safe_value(value):

    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def write_dataframe(ws, dataframe, start_row=1, start_col=1):

    for col_index, column in enumerate(
        dataframe.columns,
        start=start_col,
    ):

        cell = ws.cell(
            row=start_row,
            column=col_index,
            value=str(column),
        )

        cell.font = Font(
            bold=True,
            color=WHITE,
        )

        cell.fill = PatternFill(
            "solid",
            fgColor=DARK_BLUE,
        )

        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
        )

    for row_index, row in enumerate(
        dataframe.itertuples(index=False, name=None),
        start=start_row + 1,
    ):

        for col_index, value in enumerate(
            row,
            start=start_col,
        ):

            cell = ws.cell(
                row=row_index,
                column=col_index,
                value=excel_safe_value(value),
            )

            cell.border = THIN_BORDER

    ws.freeze_panes = f"A{start_row + 1}"

    ws.auto_filter.ref = (
        f"{get_column_letter(start_col)}{start_row}:"
        f"{get_column_letter(start_col + len(dataframe.columns) - 1)}"
        f"{start_row + len(dataframe)}"
    )

    for col_index, column in enumerate(
        dataframe.columns,
        start=start_col,
    ):

        values = dataframe[column].head(500).astype(str)

        max_length = max(
            [len(str(column))]
            + [len(value) for value in values]
        )

        ws.column_dimensions[
            get_column_letter(col_index)
        ].width = min(max(max_length + 3, 13), 35)

    ws.row_dimensions[start_row].height = 25


def add_excel_table(ws, table_name):

    if ws.max_row < 2 or ws.max_column < 1:
        return

    table = Table(
        displayName=table_name,
        ref=f"A1:{get_column_letter(ws.max_column)}{ws.max_row}",
    )

    style = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False,
    )

    table.tableStyleInfo = style

    ws.add_table(table)


def style_title(ws, title, last_column=8):

    ws.merge_cells(
        start_row=1,
        start_column=1,
        end_row=1,
        end_column=last_column,
    )

    cell = ws.cell(
        row=1,
        column=1,
        value=title,
    )

    cell.font = Font(
        size=18,
        bold=True,
        color=WHITE,
    )

    cell.fill = PatternFill(
        "solid",
        fgColor=NAVY,
    )

    cell.alignment = Alignment(
        horizontal="center",
        vertical="center",
    )

    ws.row_dimensions[1].height = 38


# =========================================================
# DATA PREPARATION
# =========================================================

def prepare_data(df):

    date_column = find_column(
        df,
        ["order_purchase_timestamp"],
    )

    if date_column:

        df[date_column] = pd.to_datetime(
            df[date_column],
            errors="coerce",
        )

    numeric_candidates = [
        "actual_delivery_days",
        "estimated_delivery_days",
        "delivery_variance_days",
        "is_delayed",
        "total_price",
        "total_freight_value",
        "total_payment_value",
        "order_item_count",
        "payment_installments",
    ]

    for column in numeric_candidates:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    return df


# =========================================================
# ANALYTICAL SUMMARIES
# =========================================================

def build_summaries(df):

    summaries = {}

    state_column = find_column(
        df,
        ["customer_state"],
    )

    date_column = find_column(
        df,
        ["order_purchase_timestamp"],
    )

    delay_column = find_column(
        df,
        ["is_delayed"],
    )

    actual_column = find_column(
        df,
        ["actual_delivery_days"],
    )

    estimated_column = find_column(
        df,
        ["estimated_delivery_days"],
    )

    variance_column = find_column(
        df,
        ["delivery_variance_days"],
    )

    category_column = find_column(
        df,
        ["product_category", "product_category_name"],
    )

    payment_column = find_column(
        df,
        ["payment_type"],
    )

    # Overall summary.
    overall = []

    overall.append(
        ["Total Orders", len(df)]
    )

    if delay_column:

        delayed = int(
            df[delay_column].fillna(0).sum()
        )

        overall.extend([
            ["Delayed Orders", delayed],
            [
                "Delay Rate (%)",
                delayed / len(df) * 100 if len(df) else 0,
            ],
            [
                "On-Time Rate (%)",
                (len(df) - delayed) / len(df) * 100
                if len(df) else 0,
            ],
        ])

    if actual_column:

        overall.append([
            "Average Actual Delivery Days",
            df[actual_column].mean(),
        ])

    if estimated_column:

        overall.append([
            "Average Estimated Delivery Days",
            df[estimated_column].mean(),
        ])

    if variance_column:

        overall.append([
            "Average Delivery Variance Days",
            df[variance_column].mean(),
        ])

    summaries["overall"] = pd.DataFrame(
        overall,
        columns=["Metric", "Value"],
    )

    # Monthly summary.
    if date_column:

        monthly_df = df.dropna(
            subset=[date_column]
        ).copy()

        monthly_df["Purchase Month"] = (
            monthly_df[date_column]
            .dt.to_period("M")
            .astype(str)
        )

        aggregations = {}

        if delay_column:
            aggregations["Total Orders"] = (
                delay_column,
                "size",
            )

            aggregations["Delayed Orders"] = (
                delay_column,
                "sum",
            )

        if actual_column:
            aggregations["Average Delivery Days"] = (
                actual_column,
                "mean",
            )

        if aggregations:

            monthly = (
                monthly_df.groupby("Purchase Month")
                .agg(**aggregations)
                .reset_index()
            )

            if (
                "Total Orders" in monthly.columns
                and "Delayed Orders" in monthly.columns
            ):

                monthly["Delay Rate (%)"] = (
                    monthly["Delayed Orders"]
                    / monthly["Total Orders"]
                    * 100
                )

            summaries["monthly"] = monthly

    # State summary.
    if state_column:

        aggregations = {}

        if delay_column:

            aggregations["Total Orders"] = (
                delay_column,
                "size",
            )

            aggregations["Delayed Orders"] = (
                delay_column,
                "sum",
            )

        if actual_column:

            aggregations["Average Delivery Days"] = (
                actual_column,
                "mean",
            )

        if aggregations:

            state = (
                df.groupby(state_column)
                .agg(**aggregations)
                .reset_index()
                .rename(columns={
                    state_column: "Customer State"
                })
            )

            if (
                "Total Orders" in state.columns
                and "Delayed Orders" in state.columns
            ):

                state["Delay Rate (%)"] = (
                    state["Delayed Orders"]
                    / state["Total Orders"]
                    * 100
                )

            state = state.sort_values(
                "Total Orders",
                ascending=False,
            )

            summaries["state"] = state

    # Product summary.
    if category_column:

        aggregations = {
            "Order Count": (category_column, "size")
        }

        if actual_column:

            aggregations["Average Delivery Days"] = (
                actual_column,
                "mean",
            )

        if delay_column:

            aggregations["Delayed Orders"] = (
                delay_column,
                "sum",
            )

        product = (
            df.groupby(category_column)
            .agg(**aggregations)
            .reset_index()
            .rename(columns={
                category_column: "Product Category"
            })
            .sort_values(
                "Order Count",
                ascending=False,
            )
        )

        summaries["product"] = product

    # Payment summary.
    if payment_column:

        payment = (
            df.groupby(payment_column)
            .size()
            .reset_index(name="Payment Count")
            .rename(columns={
                payment_column: "Payment Type"
            })
            .sort_values(
                "Payment Count",
                ascending=False,
            )
        )

        summaries["payment"] = payment

    # Customer state distribution.
    if state_column:

        customer = (
            df.groupby(state_column)
            .size()
            .reset_index(name="Order Count")
            .rename(columns={
                state_column: "Customer State"
            })
            .sort_values(
                "Order Count",
                ascending=False,
            )
        )

        summaries["customer"] = customer

    # Delay analysis.
    if variance_column:

        delay_data = df[
            [variance_column]
        ].dropna().copy()

        delay_data["Delay Category"] = "On Time or Early"

        delay_data.loc[
            delay_data[variance_column] > 0,
            "Delay Category",
        ] = "Delayed 1-3 Days"

        delay_data.loc[
            delay_data[variance_column] > 3,
            "Delay Category",
        ] = "Delayed 3-7 Days"

        delay_data.loc[
            delay_data[variance_column] > 7,
            "Delay Category",
        ] = "Delayed More Than 7 Days"

        delay_summary = (
            delay_data["Delay Category"]
            .value_counts()
            .reset_index()
        )

        delay_summary.columns = [
            "Delay Category",
            "Order Count",
        ]

        delay_summary["Percentage (%)"] = (
            delay_summary["Order Count"]
            / len(delay_data)
            * 100
        )

        summaries["delay"] = delay_summary

    return summaries


# =========================================================
# RAW DATA SHEET
# =========================================================

def create_raw_data_sheet(wb, df):

    ws = wb.create_sheet("Raw Data")

    write_dataframe(
        ws,
        df,
    )

    add_excel_table(
        ws,
        "DeliveryData",
    )

    ws.sheet_view.showGridLines = False

    logger.info("Raw Data sheet created.")


# =========================================================
# SUMMARY SHEETS
# =========================================================

def create_summary_sheet(wb, sheet_name, title, dataframe):

    if dataframe is None:
        return None

    ws = wb.create_sheet(sheet_name)

    style_title(
        ws,
        title,
        max(3, len(dataframe.columns)),
    )

    write_dataframe(
        ws,
        dataframe,
        start_row=3,
    )

    ws.sheet_view.showGridLines = False

    return ws


def create_analysis_sheets(wb, summaries):

    sheet_map = [
        ("Delivery Overview", "overall", "Delivery Overview"),
        ("Monthly Analysis", "monthly", "Monthly Delivery Analysis"),
        ("State Analysis", "state", "State-Wise Delivery Analysis"),
        ("Product Analysis", "product", "Product Category Analysis"),
        ("Payment Analysis", "payment", "Payment Analysis"),
        ("Customer Analysis", "customer", "Customer Distribution"),
        ("Delay Analysis", "delay", "Delivery Delay Analysis"),
    ]

    for sheet_name, key, title in sheet_map:

        if key not in summaries:
            continue

        create_summary_sheet(
            wb,
            sheet_name,
            title,
            summaries[key],
        )


# =========================================================
# EXECUTIVE DASHBOARD
# =========================================================

def create_dashboard(wb, df, summaries):

    ws = wb.create_sheet(
        "Executive Dashboard",
        0,
    )

    ws.sheet_view.showGridLines = False

    style_title(
        ws,
        "E-COMMERCE DELIVERY ANALYTICS",
        12,
    )

    ws["A2"] = "Business Intelligence Executive Dashboard"
    ws["A2"].font = Font(
        italic=True,
        color=GREY,
        size=11,
    )

    delay_column = find_column(
        df,
        ["is_delayed"],
    )

    actual_column = find_column(
        df,
        ["actual_delivery_days"],
    )

    estimated_column = find_column(
        df,
        ["estimated_delivery_days"],
    )

    data_sheet = "'Raw Data'"

    last_row = len(df) + 1

    headers = {
        column: index + 1
        for index, column in enumerate(df.columns)
    }

    def column_range(column):

        letter = get_column_letter(
            headers[column]
        )

        return f"{data_sheet}!${letter}$2:${letter}${last_row}"

    metrics = []

    metrics.append(
        (
            "TOTAL ORDERS",
            f"=COUNTA({column_range(df.columns[0])})",
            "#,##0",
        )
    )

    if delay_column:

        delay_range = column_range(delay_column)

        metrics.append(
            (
                "DELAYED ORDERS",
                f"=COUNTIF({delay_range},1)",
                "#,##0",
            )
        )

        metrics.append(
            (
                "DELAY RATE",
                f"=IFERROR(COUNTIF({delay_range},1)/COUNTA({delay_range}),0)",
                "0.00%",
            )
        )

        metrics.append(
            (
                "ON-TIME RATE",
                f"=IFERROR(1-COUNTIF({delay_range},1)/COUNTA({delay_range}),0)",
                "0.00%",
            )
        )

    if actual_column:

        metrics.append(
            (
                "AVERAGE DELIVERY",
                f"=AVERAGE({column_range(actual_column)})",
                '0.00 "days"',
            )
        )

    if estimated_column:

        metrics.append(
            (
                "ESTIMATED DELIVERY",
                f"=AVERAGE({column_range(estimated_column)})",
                '0.00 "days"',
            )
        )

    # KPI cards in two rows.
    positions = [
        ("A4", "B4"),
        ("D4", "E4"),
        ("G4", "H4"),
        ("J4", "K4"),
        ("A8", "B8"),
        ("D8", "E8"),
    ]

    for metric, position in zip(metrics, positions):

        label, formula, number_format = metric

        label_cell, value_cell = position

        ws[label_cell] = label
        ws[label_cell].font = Font(
            bold=True,
            color=WHITE,
            size=10,
        )
        ws[label_cell].fill = PatternFill(
            "solid",
            fgColor=DARK_BLUE,
        )
        ws[label_cell].alignment = Alignment(
            horizontal="center",
        )

        ws[value_cell] = formula
        ws[value_cell].font = Font(
            bold=True,
            size=17,
            color=NAVY,
        )
        ws[value_cell].fill = PatternFill(
            "solid",
            fgColor=LIGHT_BLUE,
        )
        ws[value_cell].alignment = Alignment(
            horizontal="center",
        )
        ws[value_cell].number_format = number_format

    # Monthly chart.
    if "monthly" in summaries:

        monthly = summaries["monthly"]

        ws_monthly = wb["Monthly Analysis"]

        chart = LineChart()

        chart.title = "Monthly Delivery Performance"
        chart.style = 13
        chart.y_axis.title = "Orders"
        chart.x_axis.title = "Purchase Month"

        data_column = (
            list(monthly.columns).index("Total Orders") + 1
            if "Total Orders" in monthly.columns
            else None
        )

        if data_column:

            data = Reference(
                ws_monthly,
                min_col=data_column,
                min_row=3,
                max_row=3 + len(monthly),
            )

            categories = Reference(
                ws_monthly,
                min_col=1,
                min_row=4,
                max_row=3 + len(monthly),
            )

            chart.add_data(
                data,
                titles_from_data=True,
            )

            chart.set_categories(categories)

            chart.height = 8
            chart.width = 16

            ws.add_chart(
                chart,
                "A13",
            )

    # State chart.
    if "state" in summaries:

        state = summaries["state"]

        if "Delay Rate (%)" in state.columns:

            ws_state = wb["State Analysis"]

            delay_col = (
                list(state.columns).index("Delay Rate (%)") + 1
            )

            chart = BarChart()

            chart.type = "bar"
            chart.style = 10
            chart.title = "State-Wise Delay Rate"
            chart.x_axis.title = "Delay Rate (%)"
            chart.y_axis.title = "State"

            data = Reference(
                ws_state,
                min_col=delay_col,
                min_row=3,
                max_row=3 + len(state),
            )

            categories = Reference(
                ws_state,
                min_col=1,
                min_row=4,
                max_row=3 + len(state),
            )

            chart.add_data(
                data,
                titles_from_data=True,
            )

            chart.set_categories(categories)

            chart.height = 9
            chart.width = 16

            ws.add_chart(
                chart,
                "G13",
            )

    # Dashboard layout.
    for column in range(1, 13):

        ws.column_dimensions[
            get_column_letter(column)
        ].width = 16

    for row in [4, 8]:
        ws.row_dimensions[row].height = 25

    ws.freeze_panes = "A4"

    logger.info("Executive Dashboard created.")


# =========================================================
# ML PERFORMANCE SHEET
# =========================================================

def create_ml_sheet(wb):

    ws = wb.create_sheet(
        "ML Performance"
    )

    style_title(
        ws,
        "MACHINE LEARNING PERFORMANCE",
        8,
    )

    classification_file = (
        REPORT_DIR
        / "delivery_delay_model_comparison.csv"
    )

    regression_file = (
        REPORT_DIR
        / "delivery_time_model_comparison.csv"
    )

    row = 3

    if classification_file.exists():

        classification = pd.read_csv(
            classification_file
        )

        ws.cell(
            row=row,
            column=1,
            value="CLASSIFICATION MODEL COMPARISON",
        ).font = Font(
            bold=True,
            color=CYAN,
            size=13,
        )

        row += 1

        write_dataframe(
            ws,
            classification,
            start_row=row,
        )

        row += len(classification) + 4

    else:

        ws.cell(
            row=row,
            column=1,
            value="Classification report not available yet.",
        )

        row += 3

    if regression_file.exists():

        regression = pd.read_csv(
            regression_file
        )

        ws.cell(
            row=row,
            column=1,
            value="REGRESSION MODEL COMPARISON",
        ).font = Font(
            bold=True,
            color=CYAN,
            size=13,
        )

        row += 1

        write_dataframe(
            ws,
            regression,
            start_row=row,
        )

    else:

        ws.cell(
            row=row,
            column=1,
            value="Regression report not available yet.",
        )

    ws.sheet_view.showGridLines = False


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 75)
    print("EXCEL DASHBOARD GENERATOR")
    print("=" * 75)

    create_project_directories()

    df = load_data()

    df = prepare_data(df)

    summaries = build_summaries(df)

    wb = Workbook()

    # Remove default worksheet.
    default_sheet = wb.active

    wb.remove(default_sheet)

    # Create worksheets.
    create_raw_data_sheet(
        wb,
        df,
    )

    create_analysis_sheets(
        wb,
        summaries,
    )

    create_ml_sheet(
        wb,
    )

    create_dashboard(
        wb,
        df,
        summaries,
    )

    # Reorder worksheets.
    preferred_order = [
        "Executive Dashboard",
        "Delivery Overview",
        "Monthly Analysis",
        "State Analysis",
        "Product Analysis",
        "Payment Analysis",
        "Customer Analysis",
        "Delay Analysis",
        "ML Performance",
        "Raw Data",
    ]

    wb._sheets = [
        wb[sheet]
        for sheet in preferred_order
        if sheet in wb.sheetnames
    ]

    # Workbook metadata.
    wb.properties.title = (
        "E-Commerce Delivery Analytics"
    )

    wb.properties.subject = (
        "Delivery performance and business intelligence"
    )

    wb.properties.creator = (
        "E-Commerce Delivery Analytics Project"
    )

    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    wb.calculation.calcMode = "auto"

    wb.save(
        OUTPUT_FILE
    )

    # Verify the workbook can be reopened.
    verification = load_workbook(
        OUTPUT_FILE,
        read_only=True,
    )

    print("\nWORKBOOK CREATED SUCCESSFULLY")
    print("-" * 75)

    print("Output:", OUTPUT_FILE)
    print("Dataset records:", len(df))
    print("Dataset columns:", len(df.columns))

    print("\nWorksheets:")

    for sheet in verification.sheetnames:
        print("-", sheet)

    verification.close()

    print("\nEXCEL DASHBOARD GENERATION COMPLETED")


if __name__ == "__main__":

    main()
