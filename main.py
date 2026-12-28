import asyncio
import io
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Optional
import httpx
import pymupdf
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI(
    title="CiteEU — ECJ Case Law Extractor & CELLAR Resolver",
    description="Extracts ECJ/CJEU case numbers and ECLIs from PhD dissertations and resolves them via EU CELLAR.",
    version="0.6.0",
)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_CANDIDATES = [
    BASE_DIR / "templates" / "index.html",
    Path.cwd() / "templates" / "index.html",
]
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"

# --- Full Subdomain Hosts (concatenated so subdomains stay intact) ---
CELLAR_HOST = "publications" + ".europa.eu"
EURLEX_HOST = "eur-lex" + ".europa.eu"
XML_NS_LANG = "{http://www." + "w3.org/XML/1998/namespace}lang"

# --- Regex Patterns ---
ECLI_PATTERN = re.compile(r"\bECLI:EU:[CTF]:\d{4}:\d+\b", re.IGNORECASE)
CASE_NUM_PATTERN = re.compile(
    r"\b([CTF])\s*[-–—]?\s*(\d{1,4})\s*/\s*(\d{2,4})(?:\s*(PPU|INT|DEP|REV|AJ|P|R))?\b",
    re.IGNORECASE,
)

# --- Pydantic Models ---
class ExtractedCase(BaseModel):
    identifier: str
    id_type: str
    court: str
    pages: List[int]
    mentions: int

class ParseResponse(BaseModel):
    filename: str
    total_pages: int
    scanned_range: str
    total_unique_references: int
    eclis: List[ExtractedCase]
    case_numbers: List[ExtractedCase]

class CaseLookupItem(BaseModel):
    identifier: str
    id_type: str  # "ECLI" or "CASE_NUMBER"

class FetchCasesRequest(BaseModel):
    items: List[CaseLookupItem]
    language: str = "ENG"  # ENG, NLD, FRA, DEU

class ResolvedCase(BaseModel):
    identifier: str
    id_type: str
    found: bool
    celex: Optional[str] = None
    ecli: Optional[str] = None
    title: Optional[str] = None
    date: Optional[str] = None
    eurlex_html_url: Optional[str] = None
    eurlex_pdf_url: Optional[str] = None
    error: Optional[str] = None

class ZipCaseItem(BaseModel):
    identifier: str
    title: Optional[str] = None
    eurlex_pdf_url: str

class DownloadZipRequest(BaseModel):
    items: List[ZipCaseItem]
    language: str = "ENG"

# --- Constants & Cache ---
COURT_MAP = {
    "C": "Court of Justice",
    "T": "General Court",
    "F": "Civil Service Tribunal",
}

LANG_2_LETTER = {
    "ENG": "EN",
    "NLD": "NL",
    "FRA": "FR",
    "DEU": "DE",
}

LANG_3_LOWER = {
    "ENG": "eng",
    "NLD": "nld",
    "FRA": "fra",
    "DEU": "deu",
}

CELLAR_CACHE: Dict[str, ResolvedCase] = {}

# --- PDF Parsing Helpers ---
def clean_page_text(raw_text: str) -> str:
    text = re.sub(r"([-–—:/])\s*\n\s*", r"\1", raw_text)
    text = re.sub(r"\s+", " ", text)
    return text

def normalize_case_number(match: re.Match) -> tuple[str, str]:
    court_code = match.group(1).upper()
    number = match.group(2)
    year = match.group(3)
    suffix = match.group(4).upper() if match.group(4) else None

    canonical = f"{court_code}-{number}/{year}"
    if suffix:
        canonical = f"{canonical} {suffix}"

    return canonical, court_code

def extract_references_from_pdf(
    pdf_bytes: bytes,
    start_page: int,
    end_page: Optional[int] = None,
) -> tuple[int, int, int, List[ExtractedCase], List[ExtractedCase]]:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    resolved_end = end_page if end_page is not None else total_pages

    if start_page < 1 or start_page > total_pages:
        doc.close()
        raise ValueError(f"start_page ({start_page}) must be between 1 and {total_pages}.")
    if resolved_end < start_page or resolved_end > total_pages:
        doc.close()
        raise ValueError(f"end_page ({resolved_end}) must be between {start_page} and {total_pages}.")

    ecli_registry: Dict[str, dict] = {}
    case_registry: Dict[str, dict] = {}

    for page_idx in range(start_page - 1, resolved_end):
        page_num = page_idx + 1
        cleaned_text = clean_page_text(doc[page_idx].get_text("text"))

        for match in ECLI_PATTERN.finditer(cleaned_text):
            ecli = match.group(0).upper()
            court_code = ecli.split(":")[2]
            if ecli not in ecli_registry:
                ecli_registry[ecli] = {
                    "court": COURT_MAP.get(court_code, "Unknown"),
                    "pages": set(),
                    "mentions": 0,
                }
            ecli_registry[ecli]["pages"].add(page_num)
            ecli_registry[ecli]["mentions"] += 1

        for match in CASE_NUM_PATTERN.finditer(cleaned_text):
            canonical_id, court_code = normalize_case_number(match)
            if canonical_id not in case_registry:
                case_registry[canonical_id] = {
                    "court": COURT_MAP.get(court_code, "Unknown"),
                    "pages": set(),
                    "mentions": 0,
                }
            case_registry[canonical_id]["pages"].add(page_num)
            case_registry[canonical_id]["mentions"] += 1

    doc.close()

    eclis = [
        ExtractedCase(
            identifier=k,
            id_type="ECLI",
            court=v["court"],
            pages=sorted(list(v["pages"])),
            mentions=v["mentions"],
        )
        for k, v in sorted(ecli_registry.items())
    ]
    case_numbers = [
        ExtractedCase(
            identifier=k,
            id_type="CASE_NUMBER",
            court=v["court"],
            pages=sorted(list(v["pages"])),
            mentions=v["mentions"],
        )
        for k, v in sorted(case_registry.items())
    ]
    return total_pages, start_page, resolved_end, eclis, case_numbers

# --- Direct CELLAR REST Metadata Resolution ---
def expand_candidate_celex_ids(case_id: str) -> List[str]:
    """
    Converts 'C-1/93' -> ['61993CJ0001', '61993CO0001', '61993CC0001']
    """
    match = re.match(r"^([CTF])-(\d{1,4})/(\d{2,4})", case_id.strip(), re.IGNORECASE)
    if not match:
        return []

    court = match.group(1).upper()
    num_padded = match.group(2).zfill(4)
    raw_year = match.group(3)

    if len(raw_year) == 2:
        year_int = int(raw_year)
        full_year = f"19{raw_year}" if year_int >= 50 else f"20{raw_year}"
    else:
        full_year = raw_year

    return [f"6{full_year}{court}{doc_type}{num_padded}" for doc_type in ("J", "O", "C")]

def parse_cellar_rdf_xml(xml_text: str, lang_2: str) -> dict:
    """Extracts CELEX, ECLI, date, and localized title from CELLAR RDF/XML."""
    root = ET.fromstring(xml_text)
    data = {"celex": None, "ecli": None, "date": None, "title": None}

    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        text = (elem.text or "").strip()
        if not text:
            continue

        if tag == "resource_legal_id_celex" and not data["celex"]:
            data["celex"] = text
        elif tag == "case-law_ecli" and not data["ecli"]:
            data["ecli"] = text
        elif tag == "work_date_document" and not data["date"]:
            data["date"] = text
        elif tag == "expression_title":
            xml_lang = elem.attrib.get(XML_NS_LANG, "").lower()
            if xml_lang == lang_2.lower():
                data["title"] = text
            elif not data["title"]:
                data["title"] = text

    return data

async def resolve_single_item_rest(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    item: CaseLookupItem,
    lang_3: str,
) -> ResolvedCase:
    lang_2 = LANG_2_LETTER.get(lang_3, "EN")
    cache_key = f"{lang_3}:{item.identifier}"
    if cache_key in CELLAR_CACHE:
        return CELLAR_CACHE[cache_key]

    headers = {
        "Accept": "application/rdf+xml;notice=object, application/rdf+xml;q=0.9, application/xml;q=0.8",
        "Accept-Language": LANG_3_LOWER.get(lang_3, "eng"),
        "User-Agent": "CiteEU-AcademicResearchTool/1.0",
    }

    if item.id_type == "ECLI":
        candidate_urls = [(None, f"https://{CELLAR_HOST}/resource/ecli/{item.identifier}")]
    else:
        candidate_urls = [
            (celex, f"https://{CELLAR_HOST}/resource/celex/{celex}")
            for celex in expand_candidate_celex_ids(item.identifier)
        ]

    async with semaphore:
        for fallback_celex, url in candidate_urls:
            try:
                resp = await client.get(url, headers=headers, timeout=15.0)
                print(f"[CELLAR REST] {url} -> {resp.status_code} ({resp.headers.get('content-type')})")
                if resp.status_code == 200 and "<" in resp.text[:200]:
                    parsed = parse_cellar_rdf_xml(resp.text, lang_2)
                    celex = parsed["celex"] or fallback_celex
                    res = ResolvedCase(
                        identifier=item.identifier,
                        id_type=item.id_type,
                        found=True,
                        celex=celex,
                        ecli=parsed["ecli"] or (item.identifier if item.id_type == "ECLI" else None),
                        title=parsed["title"] or f"Case {item.identifier}",
                        date=parsed["date"],
                        eurlex_html_url=f"https://{EURLEX_HOST}/legal-content/{lang_2}/TXT/?uri=CELEX:{celex}" if celex else None,
                        eurlex_pdf_url=f"https://{EURLEX_HOST}/legal-content/{lang_2}/TXT/PDF/?uri=CELEX:{celex}" if celex else None,
                    )
                    CELLAR_CACHE[cache_key] = res
                    return res
            except Exception as exc:
                print(f"[CELLAR REST ERROR] {url}: {exc}")
                continue

    return ResolvedCase(
        identifier=item.identifier,
        id_type=item.id_type,
        found=False,
        error="Not found in CELLAR",
    )


# --- ZIP Packaging Helpers ---
def sanitize_filename(identifier: str, title: Optional[str]) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", identifier).strip("-")
    if not title:
        return f"{safe_id}.pdf"
    short_title = re.sub(r"[^A-Za-z0-9_-]+", "-", title[:50]).strip("-")
    return f"{safe_id}_{short_title}.pdf" if short_title else f"{safe_id}.pdf"

async def fetch_pdf_bytes(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    item: ZipCaseItem,
    lang_3: str = "ENG",
) -> tuple[str, Optional[bytes]]:
    filename = sanitize_filename(item.identifier, item.title)
    lang_header = LANG_3_LOWER.get(lang_3.upper(), "eng")

    celex_match = re.search(r"CELEX:([A-Z0-9()]+)", item.eurlex_pdf_url, re.IGNORECASE)
    celex = celex_match.group(1) if celex_match else None

    async with semaphore:
        # Attempt 1: CELLAR Direct Content Negotiation
        if celex:
            cellar_url = f"https://{CELLAR_HOST}/resource/celex/{celex}"
            try:
                resp = await client.get(
                    cellar_url,
                    headers={
                        "Accept": "application/pdf",
                        "Accept-Language": lang_header,
                        "User-Agent": "CiteEU-AcademicResearchTool/1.0",
                    },
                    timeout=30.0,
                )
                if resp.status_code == 200 and b"%PDF" in resp.content[:1024]:
                    return filename, resp.content
            except Exception:
                pass

        # Attempt 2: EUR-Lex PDF Endpoint Fallback
        try:
            resp = await client.get(
                item.eurlex_pdf_url,
                headers={
                    "Accept": "application/pdf,*/*",
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CiteEU/1.0",
                },
                timeout=30.0,
            )
            if resp.status_code == 200 and b"%PDF" in resp.content[:1024]:
                return filename, resp.content
        except Exception:
            pass

    return filename, None

# --- FastAPI Routes ---
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/parse", response_class=HTMLResponse)
async def get_parse_modal():
    if not TEMPLATE_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Template not found at {TEMPLATE_PATH} (cwd: {Path.cwd()})",
        )
    return HTMLResponse(content=TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.post("/parse", response_model=ParseResponse)
async def parse_pdf(
    file: UploadFile = File(...),
    start_page: int = Form(..., ge=1),
    end_page: int = Form(..., ge=1),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        total_pages, start_p, end_p, eclis, case_numbers = extract_references_from_pdf(
            pdf_bytes, start_page=start_page, end_page=end_page
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to parse PDF: {str(e)}")

    return ParseResponse(
        filename=file.filename,
        total_pages=total_pages,
        scanned_range=f"{start_p}-{end_p}",
        total_unique_references=len(eclis) + len(case_numbers),
        eclis=eclis,
        case_numbers=case_numbers,
    )

@app.post("/fetch-cases", response_model=List[ResolvedCase])
async def fetch_cases_from_cellar(payload: FetchCasesRequest):
    if not payload.items:
        raise HTTPException(status_code=400, detail="No cases selected for lookup.")

    lang_3 = payload.language.upper()
    semaphore = asyncio.Semaphore(8)
    async with httpx.AsyncClient(verify=False, follow_redirects=True) as client:
        tasks = [
            resolve_single_item_rest(client, semaphore, item, lang_3)
            for item in payload.items
        ]
        results = await asyncio.gather(*tasks)

    return results

@app.post("/download-zip")
async def download_cases_zip(payload: DownloadZipRequest):
    if not payload.items:
        raise HTTPException(status_code=400, detail="No resolved PDFs available to zip.")

    semaphore = asyncio.Semaphore(4)
    async with httpx.AsyncClient(verify=False, follow_redirects=True) as client:
        tasks = [
            fetch_pdf_bytes(client, semaphore, item, payload.language)
            for item in payload.items
        ]
        downloaded = await asyncio.gather(*tasks)

    zip_buffer = io.BytesIO()
    added_count = 0
    seen_names = set()

    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for filename, pdf_bytes in downloaded:
            if not pdf_bytes:
                continue
            unique_name = filename
            counter = 2
            while unique_name in seen_names:
                unique_name = filename.replace(".pdf", f"_{counter}.pdf")
                counter += 1
            seen_names.add(unique_name)

            zf.writestr(unique_name, pdf_bytes)
            added_count += 1

    if added_count == 0:
        raise HTTPException(
            status_code=502,
            detail="Could not retrieve any PDF binaries from EUR-Lex for the selected cases.",
        )

    zip_buffer.seek(0)
    archive_name = f"ECJ_Case_Law_{payload.language.upper()}.zip"

    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{archive_name}"'},
    )
