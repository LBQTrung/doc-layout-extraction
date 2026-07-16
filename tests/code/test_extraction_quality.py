"""End-to-end extraction-quality guard against ground-truth keywords.

188 facts were read off the four photos by hand (invoice numbers, addresses,
every money amount). A config change that silently breaks extraction (the
docling layout model is very sensitive to input geometry) shows up here as
a drop below the floor established by the current configuration:
egret-medium layout + RapidOCR english + hybrid rotation = 179/188 (95.2%).

The normalization module no longer runs OCR itself, so the measured docling
configuration lives HERE (_build_converter) - it is the reference config
for any downstream extraction step, and the numbers quoted in
step_2_normalization.py's comments were produced with it.

Slow (~2 min, loads all docling models) - skipped unless RUN_E2E=1:
    RUN_E2E=1 pytest tests/code/test_extraction_quality.py -v
"""

import io
import os
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_E2E") != "1", reason="e2e extraction test; set RUN_E2E=1"
)

IMAGE_DIR = Path(__file__).parent.parent / "images"

# Measured against the ground truth below: the default heron layout model
# scored 75.5% because it kept classifying dense bill columns as pictures
# and dropping their text; egret-medium scored 93-94% at a quarter of
# heron-101's download size. English OCR models lifted digit/letter
# accuracy over the default Chinese set ("$O.00" -> "$0.00"); use
# ["latin"] for Vietnamese or other accented-Latin documents.
DOCLING_OCR_LANGUAGES = ["english"]


def _build_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.layout_model_specs import DOCLING_LAYOUT_EGRET_MEDIUM
    from docling.datamodel.pipeline_options import (
        LayoutOptions,
        PdfPipelineOptions,
        RapidOcrOptions,
    )
    from docling.document_converter import DocumentConverter, ImageFormatOption

    pipeline_options = PdfPipelineOptions(
        layout_options=LayoutOptions(model_spec=DOCLING_LAYOUT_EGRET_MEDIUM),
        ocr_options=RapidOcrOptions(backend="torch", lang=DOCLING_OCR_LANGUAGES),
    )
    return DocumentConverter(
        format_options={
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_options)
        }
    )

# Per-image score floors: current measured score minus a 2-keyword margin
# for benign OCR jitter. A real layout regression drops 10+ at once.
GROUND_TRUTH = {
    "test_1": (58, [
        "LSHR1487250", "00400026", "99999997", "NET10EOM",
        "ALLASORANCHMAINTENANCE", "2450NHIGHWAY121", "ACCOUNTSPAYABLE",
        "GRAPEVINE", "76051", "ALLASORANCH", "2302PRIVATEROAD",
        "HAWKINS", "75765", "972-471-6663",
        "2045-LL", "COMFORTFLOWMAT", "3.7301", "18.65",
        "296148", "48DUSTMOP", "2.6089",
        "9637", "WETMOPHANDLE", "0.2723",
        "963501", "DUSTMOPHANDLE",
        "29100", "WETMOP", "2.0602", "20.60",
        "240505", "3X4LOGOMAT", "1823244", "6.2355", "24.94",
        "240520", "4X6ALLASORANCH", "1819719", "62.36",
        "9925", "SPECIALDELIVERYCHARGE", "25.5000",
        "SVCCHG", "SERVICECHARGE", "10.51",
        "EVENEXCHANGE", "84.90", "154.00",
        "THANKSGIVING", "NOVEMBER24,2022", "NOVEMBER25,2022",
        "NSF", "HYGIENICALLY", "BONAPPETIT",
        "674.21", "519.26",
        "SUBTOTAL", "TAXEXEMPT", "INVOICETOTAL", "141.85",
    ]),
    "test_2": (41, [
        "3923485-1", "10/18/2022", "800-422-4012", "11/08/2022", "1.23",
        "ANTONIORSIMON", "ELPIDIASIMON", "373WOLIVEST", "NEWPORT", "97365",
        "USAGESUMMARY", "1134016", "2336", "2325", "1.090", "32DAYS",
        "ACCOUNTSUMMARY", "PREVIOUSBALANCE", "20.92", "41.84",
        "SUBTOTALBALANCEFORWARD", "CURRENTCHARGES",
        "MONTHLYSERVICECHARGE", "8.00", "GASUSAGE", "1.04637", "12.56",
        "NEWPORTFRANCHISEFEE", "PUBLICPURPOSECHARGE", "1.18",
        "SUBTOTALCURRENTCHARGES", "22.15", "NEWBALANCE",
        "WARMPROGRAM", "THANKYOUFORYOURPAYMENT",
        "OCT22", "55.7", "OCT21", "53.3", "THERMS",
        "EQUALPAY", "PAYMENTASSISTANCE",
        "PLEASEDETACH", "POBOX6017", "PORTLANDOREGON", "97228-6017",
        "CHECKBOX", "ACCOUNTNUMBER", "DUEDATE", "PLEASEPAY", "NWNATURAL",
    ]),
    "test_3": (51, [
        "ERICAS.GILMORE", "DAVIDSONCOUNTY", "196358", "615-862-6330",
        "REALPROPERTYTAXSTATEMENT", "RETAINTHISPORTION",
        "930GRACELANDCT", "RESIDENTIAL", "1.7400", "COUNCIL",
        "LOT80GRIZZARDMANOR",
        "LANDVALUE", "91,800", "IMPROVEMENTVALUE", "320,000",
        "TOTALVALUE", "411,800", "ASSESSEDVALUE", "102,950",
        "TAXRATE", "2.9220", "3,008.21",
        "CURRENTPAYMENTDUE", "ORIGINALTAXDUE", "INTERESTACCRUED", "BALANCEDUE",
        "PRIORPAYMENTDUE", "TAXYEAR", "BASEAMOUNT", "INTERESTTODATE",
        "GSDFIRE", "51.48", "GSDGENERALFUND", "1,327.03",
        "GSDDEBTSERVICES", "486.95", "GSDSCHOOL", "127.66", "1,015.09",
        "FEBRUARY29,2024", "CHANCERYCOURT", "67-5-2101",
        "01202000500", "2023-33191", "NASHVILLE.GOV/TRUSTEE",
        "601.64", "10/14/2023", "ENTERAMOUNTPAID",
        "MURPHY", "GOODLETTSVILLE", "37072",
        "METROPOLITANTRUSTEE", "305012", "37230-5012",
    ]),
    "test_4": (21, [
        "PLEASEPLACEEACHCARD", "INSUREDVEHICLE",
        "COLORADOINSURANCECARD", "POLICYINFORMATION",
        "AOS-291-574837-40", "01/11/2019", "01/11/2020",
        "CHARLESREAD", "VEHICLEINFORMATION", "2007", "FORD", "EXPLORER",
        "1FMEU74837UA89161", "CONTACTUS",
        "1-800-2CLAIMS", "1-800-225-2467", "1-720-489-8400", "1-800-426-9898",
        "CARDEFFECTIVEDATE", "CARDEXPIRATIONDATE",
        "LMGENERALINSURANCECOMPANY", "36447", "PMKT",
    ]),
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).upper()


@pytest.fixture(scope="module")
def converter():
    return _build_converter()


@pytest.mark.parametrize("stem", sorted(GROUND_TRUTH), ids=str)
def test_extraction_keeps_ground_truth_floor(stem, converter):
    from docling.datamodel.base_models import DocumentStream

    import step_2_normalization as norm

    processed = norm.process_document_photo(IMAGE_DIR / f"{stem}.jpg")
    buffer = io.BytesIO()
    processed.save(buffer, format="PNG")
    buffer.seek(0)
    document = converter.convert(
        DocumentStream(name=f"{stem}.png", stream=buffer)
    ).document
    flat = _normalize(document.export_to_markdown())

    floor, keywords = GROUND_TRUTH[stem]
    misses = [k for k in keywords if _normalize(k) not in flat]
    found = len(keywords) - len(misses)
    assert found >= floor, (
        f"{stem}: only {found}/{len(keywords)} ground-truth facts extracted "
        f"(floor {floor}); missing: {misses}"
    )
