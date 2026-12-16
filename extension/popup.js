(() => {
  "use strict";

  const DEFAULT_PORT = "8008";
  const TOKEN_STORAGE_KEY = "local_doc_ai_api_token";
  const PORT_STORAGE_KEY = "local_doc_ai_port";
  const ALLOWED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".pdf"];
  const MAX_CLIENT_BYTES = 10 * 1024 * 1024;

  const apiTokenInput = document.getElementById("apiTokenInput");
  const portInput = document.getElementById("portInput");
  const subtitlePort = document.getElementById("subtitlePort");
  const toggleTokenBtn = document.getElementById("toggleTokenBtn");
  const fileInput = document.getElementById("fileInput");
  const extractBtn = document.getElementById("extractBtn");
  const selectedFileLabel = document.getElementById("selectedFileLabel");
  const processingStatus = document.getElementById("processingStatus");
  const extensionOriginTip = document.getElementById("extensionOriginTip");
  const errorCard = document.getElementById("errorCard");
  const errorMessage = document.getElementById("errorMessage");
  const resultsCard = document.getElementById("resultsCard");
  const glinerAlert = document.getElementById("glinerAlert");
  const reviewAlert = document.getElementById("reviewAlert");
  const metaDocType = document.getElementById("metaDocType");
  const metaMethod = document.getElementById("metaMethod");
  const metaStatus = document.getElementById("metaStatus");
  const metaReview = document.getElementById("metaReview");
  const fieldsBody = document.getElementById("fieldsBody");
  const editSummary = document.getElementById("editSummary");
  const downloadJsonBtn = document.getElementById("downloadJsonBtn");
  const exportPreview = document.getElementById("exportPreview");

  let latestResponse = null;
  const editedValues = {};

  function getConfiguredPort() {
    const raw = (portInput ? portInput.value : DEFAULT_PORT).trim();
    const num = Number(raw);
    if (Number.isInteger(num) && num >= 1 && num <= 65535) return String(num);
    return null;
  }

  function getBackendUrl() {
    const port = getConfiguredPort() || DEFAULT_PORT;
    return "http://127.0.0.1:" + port + "/extract-document";
  }

  function loadStoredSettings() {
    try {
      const saved = window.localStorage.getItem(TOKEN_STORAGE_KEY);
      if (saved) apiTokenInput.value = saved;
      const savedPort = window.localStorage.getItem(PORT_STORAGE_KEY);
      if (savedPort && portInput) portInput.value = savedPort;
    } catch (_) {
      // Ignore storage access errors in restricted contexts.
    }
    if (subtitlePort) subtitlePort.textContent = getConfiguredPort() || DEFAULT_PORT;
  }

  function savePort(val) {
    try {
      if (val) window.localStorage.setItem(PORT_STORAGE_KEY, val);
    } catch (_) {
      // Ignore storage errors.
    }
    if (subtitlePort) subtitlePort.textContent = val || DEFAULT_PORT;
  }

  function saveToken(val) {
    try {
      if (val) window.localStorage.setItem(TOKEN_STORAGE_KEY, val);
      else window.localStorage.removeItem(TOKEN_STORAGE_KEY);
    } catch (_) {
      // Ignore storage errors.
    }
  }

  function initExtensionTip() {
    const extId =
      typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.id
        ? chrome.runtime.id
        : "";
    const endpoint = "http://127.0.0.1:" + (getConfiguredPort() || DEFAULT_PORT);
    if (extId) {
      extensionOriginTip.textContent =
        "Target: " + endpoint + " | Extension ID: " + extId + " (pin via ALLOWED_EXTENSION_IDS=" + extId + ")";
    } else {
      extensionOriginTip.textContent = "Target backend: " + endpoint;
    }
  }

  function makeBadge(text, cls) {
    const span = document.createElement("span");
    span.className = "badge " + cls;
    span.textContent = text;
    return span;
  }

  function statusClass(fieldStatus) {
    if (fieldStatus === "extracted") return "b-extracted";
    if (fieldStatus === "uncertain") return "b-uncertain";
    if (fieldStatus === "invalid") return "b-invalid";
    return "b-missing";
  }

  function statusLabel(fieldStatus) {
    if (fieldStatus === "extracted") return "Extracted";
    if (fieldStatus === "uncertain") return "Uncertain";
    if (fieldStatus === "invalid") return "Invalid";
    return "Missing";
  }

  function showError(msg, statusText) {
    errorCard.classList.remove("hidden");
    errorMessage.textContent = msg;
    processingStatus.textContent = statusText;
  }

  function clearError() {
    errorCard.classList.add("hidden");
    errorMessage.textContent = "";
  }

  function buildExportPayload() {
    if (!latestResponse) return null;
    const fieldsOut = {};
    const valuesOut = {};
    let editCount = 0;

    for (const [key, fld] of Object.entries(latestResponse.fields || {})) {
      const orig =
        fld.value === null || fld.value === undefined ? "" : String(fld.value);
      const curRaw = Object.prototype.hasOwnProperty.call(editedValues, key)
        ? editedValues[key]
        : orig;
      const curVal = curRaw.trim() === "" ? null : curRaw;
      const origNorm = orig.trim() === "" ? null : orig;
      const wasEdited = curVal !== origNorm;
      if (wasEdited) editCount += 1;

      fieldsOut[key] = {
        label: fld.label,
        value: curVal,
        original_value: origNorm,
        edited: wasEdited,
        field_status: fld.field_status,
        validation_status: wasEdited ? "user_corrected" : fld.validation_status,
        original_validation_status: fld.validation_status,
        manual_review_required: wasEdited ? false : fld.manual_review_required,
        confidence: fld.confidence,
        confidence_scale: fld.confidence_scale,
        verhoeff_valid: fld.verhoeff_valid,
        reason: fld.reason,
      };
      valuesOut[key] = curVal;
    }

    editSummary.textContent =
      editCount > 0
        ? editCount + " field(s) edited by user (export reflects corrected values)."
        : "No manual edits made yet.";

    return {
      filename: latestResponse.filename,
      document_type: latestResponse.document_type,
      extraction_method: latestResponse.extraction_method,
      validation_status: {
        pipeline_status: latestResponse.status,
        gliner_status: latestResponse.gliner_status,
        gliner_error: latestResponse.gliner_error,
        user_edited_field_count: editCount,
      },
      manual_review_status: {
        needs_manual_review: latestResponse.needs_manual_review,
        review_reasons: latestResponse.review_reasons || [],
        reviewed_or_edited_by_user: editCount > 0,
      },
      fields: fieldsOut,
      extracted_values: valuesOut,
    };
  }

  function refreshPreview() {
    const payload = buildExportPayload();
    exportPreview.textContent = payload ? JSON.stringify(payload, null, 2) : "";
  }

  function renderResults(data) {
    latestResponse = data;
    resultsCard.classList.remove("hidden");
    processingStatus.textContent =
      "Status: Completed (" + String(data.document_type || "unknown").toUpperCase() + ")";

    metaDocType.textContent = "";
    metaDocType.appendChild(
      makeBadge(String(data.document_type || "unknown").toUpperCase(), "b-doc")
    );
    metaMethod.textContent = data.extraction_method || "-";
    metaStatus.textContent = data.status || "-";

    metaReview.textContent = "";
    metaReview.appendChild(
      makeBadge(
        data.needs_manual_review ? "Required" : "Clear",
        data.needs_manual_review ? "b-uncertain" : "b-extracted"
      )
    );

    if (data.gliner_status === "unavailable") {
      glinerAlert.classList.remove("hidden");
      glinerAlert.textContent =
        "GLiNER Semantic Extractor Unavailable: " +
        (data.gliner_error || "Semantic model could not be loaded locally.") +
        " Only deterministic fallback values are shown.";
    } else {
      glinerAlert.classList.add("hidden");
    }

    if (data.needs_manual_review) {
      reviewAlert.classList.remove("hidden");
      const reasons = (data.review_reasons || []).join(", ");
      reviewAlert.textContent =
        "Manual Review Required: inspect highlighted rows before exporting." +
        (reasons ? " (" + reasons + ")" : "");
    } else {
      reviewAlert.classList.add("hidden");
    }

    fieldsBody.textContent = "";
    const entries = Object.entries(data.fields || {});
    if (entries.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.textContent =
        "No fields extracted (" + (data.error || data.status || "empty") + ").";
      tr.appendChild(td);
      fieldsBody.appendChild(tr);
      refreshPreview();
      return;
    }

    for (const [key, fld] of entries) {
      const tr = document.createElement("tr");
      if (fld.field_status === "invalid") {
        tr.classList.add("row-invalid");
      } else if (fld.manual_review_required || fld.field_status === "uncertain") {
        tr.classList.add("row-review");
      }

      const tdName = document.createElement("td");
      const labelEl = document.createElement("strong");
      labelEl.textContent = fld.label || key;
      const keyEl = document.createElement("span");
      keyEl.className = "field-key";
      keyEl.textContent = key;
      tdName.append(labelEl, keyEl);

      const tdInput = document.createElement("td");
      const input = document.createElement("input");
      input.type = "text";
      input.className = "field-input";
      input.dataset.field = key;
      const origVal =
        fld.value === null || fld.value === undefined ? "" : String(fld.value);
      input.value = origVal;
      input.placeholder =
        fld.field_status === "missing" ? "Missing - enter value" : "";
      const editedTag = makeBadge("Edited", "b-edited");
      editedTag.classList.add("hidden");

      input.addEventListener("input", () => {
        editedValues[key] = input.value;
        const changed = input.value.trim() !== origVal.trim();
        input.classList.toggle("edited", changed);
        editedTag.classList.toggle("hidden", !changed);
        if (changed) tr.classList.remove("row-review");
        refreshPreview();
      });
      tdInput.append(input, editedTag);

      const tdStatus = document.createElement("td");
      tdStatus.appendChild(
        makeBadge(statusLabel(fld.field_status), statusClass(fld.field_status))
      );

      const tdMeta = document.createElement("td");
      const valCls =
        fld.field_status === "invalid"
          ? "b-invalid"
          : fld.manual_review_required
          ? "b-uncertain"
          : "b-extracted";
      tdMeta.appendChild(makeBadge(fld.validation_status, valCls));
      if (fld.verhoeff_valid === true) {
        tdMeta.appendChild(document.createTextNode(" "));
        tdMeta.appendChild(makeBadge("Verhoeff Valid", "b-extracted"));
      } else if (fld.verhoeff_valid === false) {
        tdMeta.appendChild(document.createTextNode(" "));
        tdMeta.appendChild(makeBadge("Verhoeff Invalid", "b-invalid"));
      }
      const noteDiv = document.createElement("div");
      noteDiv.className = "note";
      noteDiv.textContent = fld.confidence_note || fld.reason || "";
      tdMeta.appendChild(noteDiv);

      tr.append(tdName, tdInput, tdStatus, tdMeta);
      fieldsBody.appendChild(tr);
    }

    refreshPreview();
  }

  toggleTokenBtn.addEventListener("click", () => {
    const isHidden = apiTokenInput.type === "password";
    apiTokenInput.type = isHidden ? "text" : "password";
    toggleTokenBtn.textContent = isHidden ? "Hide" : "Show";
  });

  apiTokenInput.addEventListener("input", () => {
    saveToken(apiTokenInput.value.trim());
  });

  if (portInput) {
    portInput.addEventListener("input", () => {
      const validPort = getConfiguredPort();
      if (validPort) savePort(validPort);
      initExtensionTip();
    });
  }

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    clearError();
    if (!file) {
      selectedFileLabel.textContent = "No file selected (PNG, JPG, JPEG, PDF; max 10 MB)";
      return;
    }
    const kb = (file.size / 1024).toFixed(1);
    selectedFileLabel.textContent = "Selected: " + file.name + " (" + kb + " KB)";
    processingStatus.textContent = "Status: Ready";
  });

  extractBtn.addEventListener("click", async () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) {
      showError("Please choose a PNG, JPG, JPEG, or PDF file first.", "Status: No file selected");
      return;
    }

    const token = apiTokenInput.value.trim();
    if (!token) {
      showError(
        "Enter the LOCAL_API_TOKEN matching your running backend environment variable.",
        "Status: Missing token"
      );
      return;
    }
    const port = getConfiguredPort();
    if (!port) {
      showError("Invalid port number (must be 1-65535).", "Status: Invalid port");
      return;
    }
    saveToken(token);
    savePort(port);

    const lowName = file.name.toLowerCase();
    if (!ALLOWED_EXTENSIONS.some((ext) => lowName.endsWith(ext))) {
      showError(
        "Unsupported file format. Only PNG, JPG, JPEG, and PDF files are accepted.",
        "Status: Rejected format"
      );
      return;
    }
    if (file.size === 0 || file.size > MAX_CLIENT_BYTES) {
      showError(
        file.size === 0 ? "Selected file is empty." : "File exceeds 10 MB upload limit.",
        "Status: Rejected size"
      );
      return;
    }

    extractBtn.disabled = true;
    clearError();
    resultsCard.classList.add("hidden");
    processingStatus.textContent = "Status: Running local OCR & extraction...";
    latestResponse = null;
    for (const k of Object.keys(editedValues)) delete editedValues[k];

    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch(getBackendUrl(), {
        method: "POST",
        headers: { "X-Local-Token": token },
        body: formData,
      });

      let data = null;
      try {
        data = await res.json();
      } catch (_) {
        data = null;
      }

      if (!res.ok) {
        const detail = data && data.detail ? data.detail : "HTTP " + res.status;
        if (res.status === 401) {
          showError(
            "Authentication failed (401): check X-Local-Token matches your running backend.",
            "Status: Unauthorized (401)"
          );
        } else if (res.status === 403) {
          showError(
            "Origin or Host rejected (403): " + detail,
            "Status: Forbidden (403)"
          );
        } else {
          showError("Extraction failed (" + res.status + "): " + detail, "Status: Error " + res.status);
        }
        return;
      }

      renderResults(data);
    } catch (err) {
      const curPort = getConfiguredPort() || DEFAULT_PORT;
      showError(
        "Local backend unavailable at http://127.0.0.1:" +
          curPort +
          ". Start it with python -m src.server or docker compose up --build (" +
          err +
          ")",
        "Status: Backend unavailable"
      );
    } finally {
      extractBtn.disabled = false;
    }
  });

  downloadJsonBtn.addEventListener("click", () => {
    const payload = buildExportPayload();
    if (!payload) return;
    const jsonText = JSON.stringify(payload, null, 2);
    exportPreview.textContent = jsonText;
    const blob = new Blob([jsonText], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const base = (payload.filename || "document").replace(/\.[^.]+$/, "");
    a.href = url;
    a.download = base + "_extracted.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  });

  loadStoredSettings();
  initExtensionTip();
})();
