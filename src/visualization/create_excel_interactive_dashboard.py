
"""
E-Commerce Delivery Analytics
Excel Interactive Dashboard Generator

Features:
- Native Excel PivotTables
- State-wise delivery analysis
- Monthly delivery analysis
- Delay status analysis
- Product category analysis
- Customer analysis
- Excel charts (best effort)
- Report filter dropdowns
- Separate output workbook
- Logging and error handling

Compatible with Excel 2007 and later.
Native slicers require Excel 2010 or later.
"""

import logging
import sys
import pythoncom
import win32com.client as win32

from pathlib import Path


# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT_DIR
    / "reports"
    / "excel"
    / "Ecommerce_Delivery_Analytics.xlsx"
)

OUTPUT_FILE = (
    ROOT_DIR
    / "reports"
    / "excel"
    / "Ecommerce_Delivery_Analytics_Interactive.xlsx"
)

LOG_FILE = (
    ROOT_DIR
    / "logs"
    / "excel_interactive_dashboard.log"
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOGGING CONFIGURATION
# =========================================================

logger = logging.getLogger("ExcelInteractiveDashboard")
logger.setLevel(logging.INFO)
logger.handlers.clear()

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

file_handler = logging.FileHandler(
    LOG_FILE,
    encoding="utf-8",
)

console_handler = logging.StreamHandler(sys.stdout)

file_handler.setFormatter(formatter)
console_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(console_handler)


# =========================================================
# 3. EXCEL CONSTANTS
# =========================================================

XL_DATABASE = 1

XL_ROW_FIELD = 1
XL_COLUMN_FIELD = 2
XL_PAGE_FIELD = 3

XL_COUNT = -4112
XL_SUM = -4157
XL_AVERAGE = -4106

XL_COLUMN_CLUSTERED = 51
XL_LINE = 4
XL_PIE = 5

XL_OPEN_XML_WORKBOOK = 51

XL_TABULAR_ROW = 1

# Excel chart placement
CHART_WIDTH = 520
CHART_HEIGHT = 300


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def get_or_create_sheet(workbook, sheet_name):
    """
    Get an existing worksheet or create a new one.
    """

    for index in range(
        1,
        workbook.Worksheets.Count + 1,
    ):

        sheet = workbook.Worksheets(index)

        if sheet.Name == sheet_name:

            # Remove old charts before rebuilding the sheet.
            try:
                for chart_index in range(
                    sheet.ChartObjects().Count,
                    0,
                    -1,
                ):
                    sheet.ChartObjects(chart_index).Delete()

            except Exception:
                pass

            # Remove old cell contents.
            sheet.Cells.Clear()

            return sheet

    sheet = workbook.Worksheets.Add()
    sheet.Name = sheet_name

    return sheet


def configure_pivot_field(
    pivot_table,
    field_name,
    orientation,
    position=1,
):
    """
    Configure PivotTable row, column or report-filter fields.
    """

    field = pivot_table.PivotFields(field_name)

    field.Orientation = orientation
    field.Position = position

    return field


def add_pivot_value(
    pivot_table,
    source_field,
    caption,
    aggregation,
    number_format="#,##0.00",
):
    """
    Add a value field to a PivotTable.
    """

    field = pivot_table.AddDataField(
        pivot_table.PivotFields(source_field),
        caption,
        aggregation,
    )

    field.NumberFormat = number_format

    return field


def apply_pivot_layout(pivot_table):
    """
    Apply a readable PivotTable layout.
    """

    try:
        pivot_table.RowAxisLayout(XL_TABULAR_ROW)
    except Exception:
        logger.warning(
            "Could not apply tabular layout to PivotTable."
        )

    try:
        pivot_table.ShowTableStyleRowStripes = True
    except Exception:
        pass


# =========================================================
# 5. PIVOTTABLE CREATION
# =========================================================

def create_pivot(
    workbook,
    pivot_cache,
    sheet_name,
    pivot_name,
    row_fields,
    data_fields,
    page_fields=None,
    column_fields=None,
):
    """
    Create a native Excel PivotTable.
    """

    logger.info("Creating PivotTable: %s", pivot_name)

    sheet = get_or_create_sheet(
        workbook,
        sheet_name,
    )

    # Title
    sheet.Range("A1").Value = (
        pivot_name.replace("_", " ")
    )

    sheet.Range("A1").Font.Bold = True
    sheet.Range("A1").Font.Size = 18

    sheet.Range("A1:H1").Interior.Color = 15198183

    destination = sheet.Range("A3")

    # Create PivotTable
    pivot_table = pivot_cache.CreatePivotTable(
        TableDestination=destination,
        TableName=pivot_name,
    )

    # -----------------------------------------------------
    # REPORT FILTER FIELDS
    # -----------------------------------------------------

    if page_fields:

        for position, field_name in enumerate(
            page_fields,
            start=1,
        ):

            configure_pivot_field(
                pivot_table,
                field_name,
                XL_PAGE_FIELD,
                position,
            )

    # -----------------------------------------------------
    # ROW FIELDS
    # -----------------------------------------------------

    for position, field_name in enumerate(
        row_fields,
        start=1,
    ):

        configure_pivot_field(
            pivot_table,
            field_name,
            XL_ROW_FIELD,
            position,
        )

    # -----------------------------------------------------
    # COLUMN FIELDS
    # -----------------------------------------------------

    if column_fields:

        for position, field_name in enumerate(
            column_fields,
            start=1,
        ):

            configure_pivot_field(
                pivot_table,
                field_name,
                XL_COLUMN_FIELD,
                position,
            )

    # -----------------------------------------------------
    # VALUE FIELDS
    # -----------------------------------------------------

    for (
        source_field,
        caption,
        aggregation,
    ) in data_fields:

        add_pivot_value(
            pivot_table,
            source_field,
            caption,
            aggregation,
        )

    # Refresh PivotTable
    pivot_table.RefreshTable()

    apply_pivot_layout(pivot_table)

    sheet.Columns.AutoFit()

    logger.info(
        "PivotTable created successfully: %s",
        pivot_name,
    )

    return sheet, pivot_table


# =========================================================
# 6. CHART CREATION
# =========================================================

def add_pivot_chart(
    worksheet,
    pivot_table,
    chart_title,
    chart_type,
    left,
    top,
    width=CHART_WIDTH,
    height=CHART_HEIGHT,
):
    """
    Attempt to create an Excel chart using PivotTable data.

    Chart creation is optional. A chart error will not stop
    the remaining PivotTable generation.
    """

    chart_object = None

    try:

        source_range = pivot_table.TableRange1

        chart_object = worksheet.ChartObjects().Add(
            left,
            top,
            width,
            height,
        )

        chart = chart_object.Chart

        chart.SetSourceData(
            Source=source_range,
        )

        chart.ChartType = chart_type

        chart.HasTitle = True
        chart.ChartTitle.Text = chart_title

        chart.HasLegend = True

        logger.info(
            "Chart created successfully: %s",
            chart_title,
        )

        return chart_object

    except Exception as error:

        logger.warning(
            "Chart creation skipped: %s",
            chart_title,
        )

        logger.warning(
            "Excel chart error: %s",
            error,
        )

        # Remove incomplete chart object.
        if chart_object is not None:

            try:
                chart_object.Delete()
            except Exception:
                pass

        return None


# =========================================================
# 7. EXECUTIVE DASHBOARD FORMATTING
# =========================================================

def format_dashboard(workbook):
    """
    Improve the existing Executive Dashboard appearance.
    """

    sheet = workbook.Worksheets(
        "Executive Dashboard"
    )

    sheet.Activate()

    sheet.Range("A1:L1").Font.Bold = True
    sheet.Range("A1:L1").Font.Size = 18

    sheet.Range("A1:L1").Interior.Color = 15198183

    sheet.Columns.AutoFit()

    try:
        sheet.Application.ActiveWindow.DisplayGridlines = False
    except Exception:
        pass

    logger.info(
        "Executive Dashboard formatting completed."
    )


def format_analysis_sheet(workbook, sheet_names):
    """
    Format PivotTable worksheets.
    """

    for sheet_name in sheet_names:

        sheet = workbook.Worksheets(sheet_name)

        sheet.Columns.AutoFit()

        sheet.Range("A1:H1").Font.Bold = True
        sheet.Range("A1:H1").Font.Size = 16

        try:
            sheet.Application.ActiveWindow.DisplayGridlines = False
        except Exception:
            pass


# =========================================================
# 8. MAIN DASHBOARD GENERATOR
# =========================================================

def generate_dashboard():

    logger.info("=" * 75)
    logger.info("EXCEL INTERACTIVE DASHBOARD GENERATOR")
    logger.info("=" * 75)

    # -----------------------------------------------------
    # CHECK INPUT FILE
    # -----------------------------------------------------

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input workbook not found: {INPUT_FILE}"
        )

    logger.info(
        "Input workbook: %s",
        INPUT_FILE,
    )

    logger.info(
        "Output workbook: %s",
        OUTPUT_FILE,
    )

    excel = None
    workbook = None

    com_initialized = False
    save_completed = False

    try:

        # -------------------------------------------------
        # INITIALIZE COM
        # -------------------------------------------------

        pythoncom.CoInitialize()
        com_initialized = True

        logger.info("Starting Microsoft Excel...")

        excel = win32.DispatchEx(
            "Excel.Application"
        )

        excel.Visible = False
        excel.DisplayAlerts = False
        excel.ScreenUpdating = False
        excel.EnableEvents = False

        logger.info(
            "Excel version: %s",
            excel.Version,
        )

        # -------------------------------------------------
        # OPEN SOURCE WORKBOOK
        # -------------------------------------------------

        workbook = excel.Workbooks.Open(
            str(INPUT_FILE.resolve())
        )

        logger.info("Source workbook opened.")

        # -------------------------------------------------
        # GET RAW DATA
        # -------------------------------------------------

        source_sheet = workbook.Worksheets(
            "Raw Data"
        )

        source_range = source_sheet.UsedRange

        source_rows = source_range.Rows.Count
        source_columns = source_range.Columns.Count

        logger.info(
            "Source dataset: %s rows x %s columns",
            source_rows,
            source_columns,
        )

        if source_rows < 2:

            raise ValueError(
                "Raw Data sheet contains no records."
            )

        # -------------------------------------------------
        # CREATE PIVOT CACHE
        # -------------------------------------------------

        logger.info("Creating PivotCache...")

        pivot_cache = workbook.PivotCaches().Create(
            SourceType=XL_DATABASE,
            SourceData=source_range,
        )

        logger.info("PivotCache created successfully.")

        # =================================================
        # PIVOT TABLE 1 — STATE PERFORMANCE
        # =================================================

        state_sheet, state_pivot = create_pivot(
            workbook=workbook,
            pivot_cache=pivot_cache,
            sheet_name="State Pivot",
            pivot_name="StateDeliveryPivot",
            row_fields=[
                "customer_state",
            ],
            data_fields=[
                (
                    "order_id",
                    "Total Orders",
                    XL_COUNT,
                ),
                (
                    "is_delayed",
                    "Delayed Orders",
                    XL_SUM,
                ),
                (
                    "actual_delivery_days",
                    "Average Delivery Days",
                    XL_AVERAGE,
                ),
                (
                    "total_price",
                    "Total Revenue",
                    XL_SUM,
                ),
            ],
        )

        add_pivot_chart(
            state_sheet,
            state_pivot,
            "State-wise Delivery Performance",
            XL_COLUMN_CLUSTERED,
            550,
            40,
        )

        # =================================================
        # PIVOT TABLE 2 — MONTHLY PERFORMANCE
        # =================================================

        monthly_sheet, monthly_pivot = create_pivot(
            workbook=workbook,
            pivot_cache=pivot_cache,
            sheet_name="Monthly Pivot",
            pivot_name="MonthlyDeliveryPivot",
            row_fields=[
                "purchase_month",
            ],
            data_fields=[
                (
                    "order_id",
                    "Total Orders",
                    XL_COUNT,
                ),
                (
                    "is_delayed",
                    "Delayed Orders",
                    XL_SUM,
                ),
                (
                    "actual_delivery_days",
                    "Average Delivery Days",
                    XL_AVERAGE,
                ),
                (
                    "total_price",
                    "Total Revenue",
                    XL_SUM,
                ),
            ],
            page_fields=[
                "purchase_year",
            ],
        )

        add_pivot_chart(
            monthly_sheet,
            monthly_pivot,
            "Monthly Delivery Performance",
            XL_LINE,
            550,
            40,
        )

        # =================================================
        # PIVOT TABLE 3 — DELAY STATUS
        # =================================================

        delay_sheet, delay_pivot = create_pivot(
            workbook=workbook,
            pivot_cache=pivot_cache,
            sheet_name="Delay Pivot",
            pivot_name="DelayStatusPivot",
            row_fields=[
                "is_delayed",
            ],
            data_fields=[
                (
                    "order_id",
                    "Total Orders",
                    XL_COUNT,
                ),
                (
                    "actual_delivery_days",
                    "Average Delivery Days",
                    XL_AVERAGE,
                ),
                (
                    "total_freight_value",
                    "Total Freight Value",
                    XL_SUM,
                ),
            ],
            page_fields=[
                "customer_state",
            ],
        )

        add_pivot_chart(
            delay_sheet,
            delay_pivot,
            "Delayed vs Non-delayed Orders",
            XL_PIE,
            550,
            40,
        )

        # =================================================
        # PIVOT TABLE 4 — PRODUCT CATEGORY
        # =================================================

        product_sheet, product_pivot = create_pivot(
            workbook=workbook,
            pivot_cache=pivot_cache,
            sheet_name="Product Pivot",
            pivot_name="ProductCategoryPivot",
            row_fields=[
                "dominant_category",
            ],
            data_fields=[
                (
                    "order_id",
                    "Total Orders",
                    XL_COUNT,
                ),
                (
                    "total_price",
                    "Total Revenue",
                    XL_SUM,
                ),
                (
                    "actual_delivery_days",
                    "Average Delivery Days",
                    XL_AVERAGE,
                ),
            ],
            page_fields=[
                "customer_state",
            ],
        )

        add_pivot_chart(
            product_sheet,
            product_pivot,
            "Product Category Revenue",
            XL_COLUMN_CLUSTERED,
            550,
            40,
        )

        # =================================================
        # PIVOT TABLE 5 — CUSTOMER ANALYSIS
        # =================================================

        customer_sheet, customer_pivot = create_pivot(
            workbook=workbook,
            pivot_cache=pivot_cache,
            sheet_name="Customer Pivot",
            pivot_name="CustomerDeliveryPivot",
            row_fields=[
                "customer_state",
            ],
            data_fields=[
                (
                    "customer_unique_id",
                    "Customer Records",
                    XL_COUNT,
                ),
                (
                    "total_price",
                    "Total Customer Revenue",
                    XL_SUM,
                ),
                (
                    "payment_installments",
                    "Average Installments",
                    XL_AVERAGE,
                ),
            ],
        )

        # Note: Excel 2007 does not support distinct-count
        # aggregation in a standard PivotTable.
        # Customer Records is therefore a record count.

        # =================================================
        # FORMAT WORKSHEETS
        # =================================================

        logger.info("Formatting dashboard worksheets...")

        format_dashboard(workbook)

        pivot_sheets = [
            "State Pivot",
            "Monthly Pivot",
            "Delay Pivot",
            "Product Pivot",
            "Customer Pivot",
        ]

        format_analysis_sheet(
            workbook,
            pivot_sheets,
        )

        # =================================================
        # REFRESH PIVOTTABLES
        # =================================================

        logger.info("Refreshing PivotTables...")

        for sheet_name in pivot_sheets:

            sheet = workbook.Worksheets(
                sheet_name
            )

            pivot_count = sheet.PivotTables().Count

            for index in range(
                1,
                pivot_count + 1,
            ):

                pivot_table = sheet.PivotTables(
                    index
                )

                pivot_table.RefreshTable()

            logger.info(
                "Refreshed: %s",
                sheet_name,
            )

        # =================================================
        # SAVE OUTPUT WORKBOOK
        # =================================================

        logger.info("Saving enhanced workbook...")

        workbook.SaveAs(
            str(OUTPUT_FILE.resolve()),
            FileFormat=XL_OPEN_XML_WORKBOOK,
        )

        save_completed = True

        logger.info("=" * 75)
        logger.info("WORKBOOK CREATED SUCCESSFULLY")
        logger.info("=" * 75)

        logger.info(
            "Output: %s",
            OUTPUT_FILE,
        )

        logger.info(
            "Dataset records: %s",
            source_rows - 1,
        )

        logger.info(
            "Dataset columns: %s",
            source_columns,
        )

        logger.info("PivotTable worksheets:")

        for sheet_name in pivot_sheets:
            logger.info("- %s", sheet_name)

        logger.info(
            "Excel interactive dashboard generation completed."
        )

    except Exception:

        logger.exception(
            "Dashboard generation failed."
        )

        raise

    finally:

        # -------------------------------------------------
        # CLOSE WORKBOOK
        # -------------------------------------------------

        if workbook is not None:

            try:
                workbook.Close(
                    SaveChanges=False
                )

            except Exception as error:

                logger.warning(
                    "Workbook close warning: %s",
                    error,
                )

        # -------------------------------------------------
        # CLOSE EXCEL
        # -------------------------------------------------

        if excel is not None:

            try:

                excel.DisplayAlerts = True
                excel.ScreenUpdating = True
                excel.EnableEvents = True

                excel.Quit()

            except Exception as error:

                logger.warning(
                    "Excel shutdown warning: %s",
                    error,
                )

        # -------------------------------------------------
        # RELEASE COM
        # -------------------------------------------------

        if com_initialized:

            pythoncom.CoUninitialize()

        if save_completed and OUTPUT_FILE.exists():

            logger.info(
                "Verified output file exists: %s",
                OUTPUT_FILE,
            )


# =========================================================
# 9. ENTRY POINT
# =========================================================

if __name__ == "__main__":

    generate_dashboard()
