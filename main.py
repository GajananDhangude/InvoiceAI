import os
import json
import re
from pathlib import Path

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
    "application/pdf",
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/tiff",
    "image/webp",
}

FIELD_SCHEMA = """
{
  "invoice_number": "string or null",
  "invoice_date": "YYYY-MM-DD or null",
  "due_date": "YYYY-MM-DD or null",
  "vendor": {
    "name": "string",
    "address": "string",
    "email": "string or null",
    "phone": "string or null",
    "gstin": "string or null"
  },
  "customer": {
    "name": "string",
    "address": "string",
    "email": "string or null",
    "gstin": "string or null"
  },
  "line_items": [
    {
      "description": "string",
      "quantity": "number",
      "unit_price": "number",
      "tax_rate": "number",
      "total": "number"
    }
  ],
  "subtotal": "number or null",
  "tax_amount": "number or null",
  "total_amount": "number or null",
  "currency": "string (e.g. INR, USD)",
  "payment_terms": "string or null",
  "po_number": "string or null",
  "gstin": "string or null",
  "bank_details": {
    "bank_name": "string or null",
    "account_number": "string or null",
    "ifsc": "string or null"
  }
}
"""

EXTRACT_PROMPT = """You are an expert OCR and invoice reader.
Read this invoice carefully and extract ALL visible text and data.
List everything you can see: dates, amounts, names, addresses, line items, tax details, bank info.
Be thorough and detailed. Do not skip any numbers or fields."""

STRUCTURE_PROMPT_TEMPLATE = """Here is raw extracted text from an invoice:

{raw_text}

Convert this into a clean JSON object with ONLY these fields: {fields}.

Rules:
- Return ONLY valid JSON, no markdown, no explanation, no backticks
- Use null for missing fields
- Dates must be in YYYY-MM-DD format
- Numbers must be numeric (not strings)
- Only include the requested fields in output

JSON schema:
{schema}

Return ONLY the JSON object."""


def build_gemini_client(api_key: str):
    return genai.Client(api_key=api_key)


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
    if content_type == "image/jpg":
        content_type = "image/jpeg"

    if content_type not in SUPPORTED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {content_type}. Use PDF or image.",
        )

    file_bytes = await file.read()

    save_path = UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        f.write(file_bytes)

    selected_fields = json.loads(fields)
    
    client = build_gemini_client(api_key)
    
    # --- THIS IS THE CRITICAL FIX FOR MAIN.PY ---
    model_name = "gemini-3-flash-preview"

    file_part = types.Part.from_bytes(data=file_bytes, mime_type=content_type)

    stage1_response = client.models.generate_content(
        model=model_name,
        contents=[file_part, EXTRACT_PROMPT]
    )
    raw_text = stage1_response.text.strip()

    structure_prompt = STRUCTURE_PROMPT_TEMPLATE.format(
        raw_text=raw_text,
        fields=", ".join(selected_fields),
        schema=FIELD_SCHEMA,
    )
    
    stage2_response = client.models.generate_content(
        model=model_name,
        contents=structure_prompt
    )
    
    raw_json = stage2_response.text.strip()
    clean_json = re.sub(r"```json|```", "", raw_json).strip()

    try:
        extracted = json.loads(clean_json)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini returned non-JSON response: {raw_json[:300]}",
        )

    stem = Path(file.filename).stem
    out_path = OUTPUT_DIR / f"{stem}_extracted.json"
    with open(out_path, "w") as f:
        json.dump(extracted, f, indent=2)

    tokens_stage1 = stage1_response.usage_metadata.total_token_count if stage1_response.usage_metadata else 0
    tokens_stage2 = stage2_response.usage_metadata.total_token_count if stage2_response.usage_metadata else 0

    return JSONResponse(
        content={
            "success": True,
            "data": extracted,
            "raw_extraction": raw_text,
            "saved_to": str(out_path),
            "tokens_used": tokens_stage1 + tokens_stage2,
        }
    )


@app.get("/outputs")
async def list_outputs():
    files = list(OUTPUT_DIR.glob("*.json"))
    results = []
    for f in sorted(files, key=lambda x: x.stat().st_mtime, reverse=True):
        with open(f) as fp:
            data = json.load(fp)
        results.append({"filename": f.name, "data": data})
    return results


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="localhost", port=8000, reload=True)