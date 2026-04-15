import os
import json
import time
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel
from google import genai
from google.genai import types
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Invoice Extractor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

SUPPORTED_TYPES = {
    "application/pdf", "image/jpeg", "image/jpg", 
    "image/png", "image/tiff", "image/webp",
}

# --- SCHEMA DEFINITION ---
class Vendor(BaseModel):
    name: Optional[str] = None
    address: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    gstin: Optional[str] = None

class Customer(BaseModel):
    name: Optional[str] = None
    address: Optional[str] = None
    email: Optional[str] = None
    gstin: Optional[str] = None

class LineItem(BaseModel):
    description: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    tax_rate: Optional[float] = None
    total: Optional[float] = None

class BankDetails(BaseModel):
    bank_name: Optional[str] = None
    account_number: Optional[str] = None
    ifsc: Optional[str] = None

class InvoiceSchema(BaseModel):
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    due_date: Optional[str] = None
    vendor: Optional[Vendor] = None
    customer: Optional[Customer] = None
    line_items: Optional[List[LineItem]] = None
    subtotal: Optional[float] = None
    tax_amount: Optional[float] = None
    total_amount: Optional[float] = None
    currency: Optional[str] = None
    payment_terms: Optional[str] = None
    po_number: Optional[str] = None
    gstin: Optional[str] = None
    bank_details: Optional[BankDetails] = None


EXTRACT_PROMPT = """You are an expert OCR and invoice reader.
Analyze this invoice and extract the data directly into the requested schema.
CRITICAL INSTRUCTIONS:
1. Pay extremely close attention to the LINE ITEMS table. 
2. Do NOT skip any rows. Extract every single line item visible.
3. Ensure numbers are accurate and dates are YYYY-MM-DD."""


@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html", "r") as f:
        return f.read()

@app.post("/extract")
async def extract_invoice(
    file: UploadFile = File(...),
    fields: str = Form(...),
    api_key: str = Form(...),
):
    content_type = file.content_type
    if content_type == "image/jpg": content_type = "image/jpeg"

    if content_type not in SUPPORTED_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported file type.")

    file_bytes = await file.read()
    selected_fields = json.loads(fields)
    client = genai.Client(api_key=api_key)
    
    file_part = types.Part.from_bytes(data=file_bytes, mime_type=content_type)
    
    # Configure Structured Outputs
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=InvoiceSchema,
        temperature=0.1,
    )

    def generate_with_retry(max_retries=4):
        for attempt in range(max_retries):
            try:
                return client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[file_part, EXTRACT_PROMPT],
                    config=config
                )
            except Exception as e:
                error_str = str(e)
                if ("503" in error_str or "429" in error_str) and attempt < max_retries - 1:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise e

    try:
        response = generate_with_retry()
        extracted_all = json.loads(response.text)
        
        # Filter the output down to only what the user selected in the UI
        extracted = {k: v for k, v in extracted_all.items() if k in selected_fields}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    stem = Path(file.filename).stem
    out_path = OUTPUT_DIR / f"{stem}_extracted.json"
    with open(out_path, "w") as f:
        json.dump(extracted, f, indent=2)

    tokens_used = response.usage_metadata.total_token_count if response.usage_metadata else 0

    return JSONResponse(
        content={
            "success": True,
            "data": extracted,
            "raw_extraction": "Replaced by Single-Stage Pipeline",
            "saved_to": str(out_path),
            "tokens_used": tokens_used,
        }
    )

@app.get("/outputs")
async def list_outputs():
    files = list(OUTPUT_DIR.glob("*.json"))
    results = []
    for f in sorted(files, key=lambda x: x.stat().st_mtime, reverse=True):
        with open(f) as fp:
            results.append({"filename": f.name, "data": json.load(fp)})
    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="localhost", port=8000, reload=True)