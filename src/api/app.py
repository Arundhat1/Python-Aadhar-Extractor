"""FastAPI application for Aadhaar document evidence extraction."""

from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.config import AppConfig, DEFAULT_CONFIG
from src.pipeline import extract_from_bytes

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/tiff",
    "image/bmp",
    "image/webp",
    "application/octet-stream",
}


class FieldResponse(BaseModel):
    value: str | None
    confidence: float
    status: str
    reason: str = ""
    line_index: int | None = None
    verhoeff_valid: bool | None = None


class QualityResponse(BaseModel):
    width: int
    height: int
    laplacian_variance: float
    mean_brightness: float
    contrast_std: float
    skew_angle_deg: float
    is_low_sharpness: bool


class ExtractionResponse(BaseModel):
    filename: str
    status: str
    needs_manual_review: bool
    review_reasons: list[str]
    fields: dict[str, FieldResponse]
    quality: QualityResponse | None = None
    warnings: list[str]
    error: str | None = None


def create_app(config: AppConfig = DEFAULT_CONFIG) -> FastAPI:
    app = FastAPI(
        title="Aadhaar Evidence Extractor API",
        version="1.0.0",
        description="Deterministic OCR + Verhoeff validation extraction API.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "env": config.app_env,
            "tesseract_configured": str(bool(config.tesseract_cmd)).lower(),
        }

    @app.get("/", response_class=HTMLResponse)
    def upload_form() -> str:
        return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Aadhaar Evidence Extractor</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }
    .card { border: 1px solid #d1d5db; border-radius: 8px; padding: 1.25rem; margin-top: 1rem; }
    button { background: #1d4ed8; color: #fff; border: 0; padding: 0.6rem 1.2rem; border-radius: 6px; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    table { width: 100%; border-collapse: collapse; margin-top: 0.75rem; }
    th, td { text-align: left; padding: 0.55rem 0.5rem; border-bottom: 1px solid #e5e7eb; font-size: 0.95rem; }
    .badge { display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
    .ok { background: #dcfce7; color: #166534; }
    .warn { background: #fef3c7; color: #92400e; }
    .err { background: #fee2e2; color: #991b1b; }
    .muted { background: #f3f4f6; color: #374151; }
    pre { background: #f3f4f6; padding: 1rem; border-radius: 6px; overflow-x: auto; font-size: 0.85rem; }
    .note { font-size: 0.9rem; color: #4b5563; }
  </style>
</head>
<body>
  <h1>Aadhaar Evidence Extractor</h1>
  <p class="note">Upload an Aadhaar or synthetic test image. All OCR and validation runs locally; nothing is sent externally or retained on disk.</p>
  <div class="card">
    <form id="uploadForm">
      <input type="file" id="fileInput" name="file" accept="image/*" required />
      <button type="submit" id="submitBtn">Extract Fields</button>
    </form>
  </div>
  <div class="card" id="summaryCard" style="display:none;">
    <div id="statusBanner"></div>
    <table>
      <thead>
        <tr>
          <th>Field</th>
          <th>Value</th>
          <th>Status</th>
          <th>OCR Confidence</th>
          <th>Checksum</th>
        </tr>
      </thead>
      <tbody id="fieldsBody"></tbody>
    </table>
    <details style="margin-top:1rem;">
      <summary>Raw JSON Response</summary>
      <pre id="output"></pre>
    </details>
  </div>
  <script>
    const form = document.getElementById("uploadForm");
    const output = document.getElementById("output");
    const summaryCard = document.getElementById("summaryCard");
    const statusBanner = document.getElementById("statusBanner");
    const fieldsBody = document.getElementById("fieldsBody");
    const btn = document.getElementById("submitBtn");

    function badge(text, cls) {
      const span = document.createElement("span");
      span.className = "badge " + cls;
      span.textContent = text;
      return span;
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const file = document.getElementById("fileInput").files[0];
      if (!file) return;
      btn.disabled = true;
      summaryCard.style.display = "block";
      statusBanner.textContent = "Processing...";
      fieldsBody.innerHTML = "";
      output.textContent = "";
      try {
        const body = new FormData();
        body.append("file", file);
        const res = await fetch("/extract", { method: "POST", body });
        const data = await res.json();
        output.textContent = JSON.stringify(data, null, 2);
        if (!res.ok) {
          statusBanner.innerHTML = "";
          statusBanner.appendChild(badge("Error " + res.status, "err"));
          const msg = document.createElement("span");
          msg.textContent = " " + (data.detail || "Extraction failed");
          statusBanner.appendChild(msg);
          return;
        }
        statusBanner.innerHTML = "";
        statusBanner.appendChild(badge(data.needs_manual_review ? "Needs Manual Review" : "Verified / Complete", data.needs_manual_review ? "warn" : "ok"));
        if (data.review_reasons && data.review_reasons.length) {
          const info = document.createElement("span");
          info.className = "note";
          info.textContent = " Reasons: " + data.review_reasons.join(", ");
          statusBanner.appendChild(info);
        }
        for (const [key, fld] of Object.entries(data.fields)) {
          const tr = document.createElement("tr");
          const tdName = document.createElement("td"); tdName.textContent = key.toUpperCase();
          const tdVal = document.createElement("td"); tdVal.textContent = fld.value || "—";
          const tdSt = document.createElement("td");
          const stCls = fld.status === "extracted" ? "ok" : (fld.status === "rejected_checksum" ? "err" : "warn");
          tdSt.appendChild(badge(fld.status, stCls));
          const tdConf = document.createElement("td");
          const confCls = fld.confidence >= 70 ? "ok" : (fld.confidence >= 40 ? "warn" : "muted");
          tdConf.appendChild(badge(fld.confidence.toFixed(1) + "%", confCls));
          const tdChk = document.createElement("td");
          if (fld.verhoeff_valid === true) tdChk.appendChild(badge("Verhoeff Valid", "ok"));
          else if (fld.verhoeff_valid === false) tdChk.appendChild(badge("Verhoeff Invalid", "err"));
          else tdChk.textContent = "N/A";
          tr.append(tdName, tdVal, tdSt, tdConf, tdChk);
          fieldsBody.appendChild(tr);
        }
      } catch (err) {
        statusBanner.textContent = "Request failed: " + err;
      } finally {
        btn.disabled = false;
      }
    });
  </script>
</body>
</html>"""

    @app.post("/extract", response_model=ExtractionResponse)
    async def extract_endpoint(file: UploadFile = File(...)) -> ExtractionResponse:
        if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported content type: {file.content_type}",
            )

        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(payload) > config.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds max size of {config.max_upload_bytes} bytes.",
            )

        result = extract_from_bytes(payload, config=config)
        if result.status == "invalid_image":
            raise HTTPException(status_code=422, detail=result.error or "Invalid image.")

        data = result.to_dict()
        return ExtractionResponse(
            filename=file.filename or "uploaded_image",
            status=str(data["status"]),
            needs_manual_review=bool(data["needs_manual_review"]),
            review_reasons=list(data["review_reasons"]),
            fields={k: FieldResponse(**v) for k, v in data["fields"].items()},
            quality=QualityResponse(**data["quality"]) if data["quality"] else None,
            warnings=list(data["warnings"]),
            error=data["error"],
        )

    return app


app = create_app()
