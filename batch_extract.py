"""
batch_extract.py — Run invoice extraction on a folder of files using Gemini.

Usage:
  python batch_extract.py --input ./invoices --output ./outputs --key AIza...

Supports: PDF, JPG, JPEG, PNG, WEBP
Two-stage pipeline:
  Stage 1 — Gemini reads and extracts raw text from the invoice
  Stage 2 — Gemini structures the raw text into clean JSON
"""

import argparse
import json
import re
import sys
from pathlib import Path

from google import genai
from google.genai import types

SUPPORTED_TYPES = {
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

SCHEMA = """{
  "invoice_number": "string or null",
  "invoice_date": "YYYY-MM-DD or null",
  "due_date": "YYYY-MM-DD or null",
  "vendor": {"name": "", "address": "", "email": null, "phone": null, "gstin": null},
  "customer": {"name": "", "address": "", "email": null, "gstin": null},
  "line_items": [{"description": "", "quantity": 0, "unit_price": 0, "tax_rate": 0, "total": 0}],
  "subtotal": 0,
  "tax_amount": 0,
  "total_amount": 0,
  "currency": "INR",
  "payment_terms": null,
  "po_number": null,
  "gstin": null,
  "bank_details": {"bank_name": null, "account_number": null, "ifsc": null}
}"""

EXTRACT_PROMPT = """You are an expert OCR and invoice reader.
Read this invoice carefully and extract ALL visible text and data.
List everything: dates, amounts, names, addresses, line items, tax details, bank info.
Be thorough. Do not skip any numbers or fields."""

STRUCTURE_PROMPT = """Here is raw extracted text from an invoice:

{raw_text}

Convert this into a clean JSON object following this schema:
{schema}

Rules:
- Return ONLY valid JSON, no markdown, no backticks, no explanation
- Use null for missing fields
- Dates in YYYY-MM-DD format
- Numbers must be numeric (not strings)

Return ONLY the JSON object."""


def extract_invoice(client: genai.Client, file_path: Path) -> tuple[dict, str]:
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported file type: {suffix}")

    mime_type = SUPPORTED_TYPES[suffix]
    
    file_bytes = file_path.read_bytes()
    file_part = types.Part.from_bytes(data=file_bytes, mime_type=mime_type)

    # --- THIS IS THE CRITICAL FIX FOR BATCH_EXTRACT.PY ---
    model_name = "gemini-3-flash-preview"

    stage1 = client.models.generate_content(
        model=model_name,
        contents=[file_part, EXTRACT_PROMPT]
    )
    raw_text = stage1.text.strip()

    stage2 = client.models.generate_content(
        model=model_name,
        contents=STRUCTURE_PROMPT.format(raw_text=raw_text, schema=SCHEMA)
    )
    
    raw_json = stage2.text.strip()
    clean_json = re.sub(r"```json|```", "", raw_json).strip()
    extracted = json.loads(clean_json)

    return extracted, raw_text


def main():
    parser = argparse.ArgumentParser(
        description="Batch invoice extractor — two-stage Gemini pipeline"
    )
    parser.add_argument("--input", "-i", required=True, help="Input folder with invoice files")
    parser.add_argument("--output", "-o", default="./outputs", help="Output folder for JSON files")
    parser.add_argument("--key", "-k", required=True, help="Google Gemini API key (AIza...)")
    parser.add_argument("--save-raw", action="store_true", help="Also save Stage 1 raw extraction as .txt")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        print(f"[ERROR] Input folder not found: {input_dir}")
        sys.exit(1)

    files = [f for f in input_dir.iterdir() if f.suffix.lower() in SUPPORTED_TYPES]
    if not files:
        print(f"[ERROR] No supported files found in {input_dir}")
        print(f"        Supported: {', '.join(SUPPORTED_TYPES.keys())}")
        sys.exit(1)

    client = genai.Client(api_key=args.key)

    print(f"\n  Model   : gemini-2.5-flash (2-stage pipeline)")
    print(f"  Input   : {input_dir.resolve()}")
    print(f"  Output  : {output_dir.resolve()}")
    print(f"  Files   : {len(files)} invoice(s)\n")

    success, failed = 0, 0

    for i, f in enumerate(sorted(files), 1):
        print(f"[{i}/{len(files)}] {f.name} ... ", end="", flush=True)
        try:
            result, raw_text = extract_invoice(client, f)

            out_path = output_dir / f"{f.stem}_extracted.json"
            out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))

            if args.save_raw:
                raw_path = output_dir / f"{f.stem}_raw.txt"
                raw_path.write_text(raw_text, encoding="utf-8")

            total = result.get("total_amount", "?")
            currency = result.get("currency", "")
            vendor = result.get("vendor", {})
            vendor_name = vendor.get("name", "") if isinstance(vendor, dict) else ""
            print(f"✓  {currency} {total}  |  {vendor_name}  →  {out_path.name}")
            success += 1

        except json.JSONDecodeError as e:
            print(f"✗  JSON parse error: {e}")
            failed += 1
        except Exception as e:
            print(f"✗  {e}")
            failed += 1

    print(f"\n  Done : {success} succeeded, {failed} failed")
    print(f"  Output saved to: {output_dir.resolve()}\n")


if __name__ == "__main__":
    main()