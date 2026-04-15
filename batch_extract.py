"""
batch_extract.py — Single-Stage Native Structured Output Extraction
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel
from google import genai
from google.genai import types

SUPPORTED_TYPES = {
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

# --- 1. DEFINE THE STRICT SCHEMA USING PYDANTIC ---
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


def extract_invoice(client: genai.Client, file_path: Path) -> dict:
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported file type: {suffix}")

    file_bytes = file_path.read_bytes()
    file_part = types.Part.from_bytes(data=file_bytes, mime_type=SUPPORTED_TYPES[suffix])

    model_name = "gemini-2.5-flash"

    # --- 2. TELL GEMINI TO USE OUR SCHEMA DIRECTLY ---
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=InvoiceSchema,
        temperature=0.1, # Low temperature for factual extraction
    )

    def generate_with_retry(max_retries=4):
        for attempt in range(max_retries):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=[file_part, EXTRACT_PROMPT],
                    config=config
                )
            except Exception as e:
                error_str = str(e)
                if ("503" in error_str or "429" in error_str) and attempt < max_retries - 1:
                    wait_time = 3 * (attempt + 1)
                    print(f" (Busy, waiting {wait_time}s...) ", end="", flush=True)
                    time.sleep(wait_time)
                    continue
                raise e

    response = generate_with_retry()
    
    # Because of response_mime_type="application/json", we don't need regex anymore!
    return json.loads(response.text)


def main():
    parser = argparse.ArgumentParser(description="Batch invoice extractor")
    parser.add_argument("--input", "-i", required=True, help="Input folder")
    parser.add_argument("--output", "-o", default="./outputs", help="Output folder")
    parser.add_argument("--key", "-k", required=True, help="Google API key")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = [f for f in input_dir.iterdir() if f.suffix.lower() in SUPPORTED_TYPES]
    client = genai.Client(api_key=args.key)

    print(f"\n  Model   : gemini-2.5-flash (Single-Stage Structured Output)")
    print(f"  Files   : {len(files)} invoice(s)\n")

    success, failed = 0, 0

    for i, f in enumerate(sorted(files), 1):
        print(f"[{i}/{len(files)}] {f.name} ... ", end="", flush=True)
        try:
            time.sleep(1.5)
            result = extract_invoice(client, f)

            out_path = output_dir / f"{f.stem}_extracted.json"
            out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))

            total = result.get("total_amount", "?")
            currency = result.get("currency", "")
            vendor = result.get("vendor", {})
            vendor_name = vendor.get("name", "") if isinstance(vendor, dict) else ""
            
            # Print how many line items were found!
            items_count = len(result.get("line_items", []))
            print(f"✓  {currency} {total}  |  {vendor_name} ({items_count} items) → {out_path.name}")
            success += 1

        except Exception as e:
            print(f"✗  Failed: {e}")
            failed += 1

    print(f"\n  Done : {success} succeeded, {failed} failed\n")

if __name__ == "__main__":
    main()