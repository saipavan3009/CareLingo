# CareLingo Medical Report Translator

CareLingo is a college-project prototype that extracts selectable English text from PDFs, translates it to Telugu using either the local CPU model, an explicitly opted-in Gemini API provider, or the earlier Google Cloud Translation provider, and can create a patient-copy PDF after genuine Telugu output exists. This is not a clinically validated medical product. Machine translations can be wrong; confirm all clinical details and decisions with a qualified doctor.

## Current features

- Responsive upload page with PDF, JPG, JPEG, and PNG selection and a 10 MB upload limit.
- Flask validates PDF signature, upload size (10 MB), password status and page count (1–500), then extracts selectable text and page text-block positions in one in-memory pass with PyMuPDF. The original PDF is held in a bounded, short-lived process-memory cache (up to three reports for 15 minutes) only so the Telugu PDF can retain the uploaded page design. It is never permanently saved by this workflow. Extraction does not run OCR or load the local translation model. Scanned PDFs and image OCR are not supported yet.
- The public IndicTrans2 distilled 200M INT8 ONNX bundle is present and all required graph, sidecar, tokenizer, and generation files were checked. The user reports about 588 MiB free RAM and a 95°C GPU temperature after restarting. Local inference was not attempted on this run, and the 700 MiB RAM guard remains in place.
- An optional Google Cloud Translation Basic v2 provider is implemented. It is not configured in the current environment. When explicitly selected and configured, the browser requires per-report consent and the Flask server checks consent again before sending extracted English text. The PDF is not sent to Google.
- A Gemini provider now reads `GEMINI_API_KEY` from the Flask process environment using `google-genai`. When that key exists and no provider is explicitly selected, Gemini is selected, but no report text is sent until the user checks the per-report consent box. It accepts only an allowlist of models currently documented as Free Tier (`gemini-3.8-flash` and `gemini-3.1-flash-lite`), checks the selected model against the API key's live model list before sending report text, and never falls back to a paid model. AI Studio Free Tier content may be used by Google to improve products, so this integration is for fictional demo text only.
- Numeric measurements, dates, units, and a medicine name after common prescription labels are protected when the model recognizes its placeholder markers. Common duration units are translated into Telugu while the source quantity remains protected; whole-number durations from 1 to 20 are rendered with a Telugu number word only when the translated unit is present. This does not guarantee clinical correctness or preserve every drug name.
- Gemini calls use a 30-second SDK timeout and at most one retry for transient server/timeout responses. Quota/rate-limit responses are not retried. Approved-model discovery is cached in each Flask worker for ten minutes. Safe logs contain only error category, SDK exception type, HTTP/API status, stage, elapsed time, page count and character count—not report text or credentials.
- Gemini accepts up to three chunks (about 4,500 source characters per chunk). Longer reports are rejected before any provider request, with no silent truncation. This keeps the demo's worst-case request count bounded; use a shorter fictional report for testing.
- The browser uses separate extraction and translation requests. It keeps signed extracted text in page memory after an API failure, reuses it on retry, and retains consent for the same selected report. Selecting/removing a report resets the extracted text and consent. The server validates consent again for every external translation request.
- A licensed Noto Sans Telugu Regular TrueType font is bundled at `assets/fonts/NotoSansTelugu-Regular.ttf` with its `OFL.txt` license. PyMuPDF's HTML shaping path was not used for export because it produced incorrect text-to-Unicode extraction mappings. The exporter instead uses PyMuPDF's Unicode text-box path, embeds the bundled Noto font, and checks glyph coverage plus an NFC-normalized Unicode text round trip. The original PDF remains the page base: only selectable text is replaced; page dimensions, images, vector drawings, borders, logos and signatures remain in place. Text extraction now separates same-line table columns and rows, and export uses table borders to size each replacement to its original cell while paragraphs use their text column rather than the old English glyph width. Translation is requested per source text block so headings and section locations stay mapped. Long translations can expand into available vertical whitespace and shrink only to a readable 8 pt minimum; the current exporter does not reflow table rows or add continuation pages, so a section that still does not fit fails clearly and no clipped PDF is returned. PDF generation reuses the translation already shown in the preview and does not call Gemini again. A translated file is returned only after embedded-font and extracted-text verification.
- Difficult-term explanations are not implemented; no invented explanations or translations are displayed.

## Model choice and access

The official `ai4bharat/indictrans2-en-indic-dist-200M` Hugging Face checkpoint is gated and demonstrates `trust_remote_code=True` in its normal setup. This project does not download it or enable remote code. Instead it uses the public, MIT-labelled community ONNX INT8 conversion `hari31416/indictrans2-en-indic-dist-200M-ONNX-int8`, pinned to revision `1eaa43a`. The ONNX runner is local project code and opens only model files from the configured local directory. It does not execute downloaded Python files. Do not attempt local inference on this laptop while it is low on available RAM and reporting a high GPU temperature.

The converted model card reports small fixture results, not medical accuracy. It reports 74.36% text exact-match parity against its FP32 oracle overall and 88% for Telugu on 50 fixtures. Its benchmark table lists 452.9 MB for the INT8 variant; the downloadable repository bundle is about 318 MB. Treat these as model-card figures, not CareLingo evaluation results. The model may be slow on CPU and may change or omit clinical meaning.

The ONNX model helper was reviewed before implementation. This app does not download or execute that helper, the model tokenizer Python file, or any other remote Python code. It uses only the model's ONNX graphs and tokenizer JSON files with a local inference module. The official IndicTransToolkit is not installed because its current package notes that Windows is not a tested platform and its Cython extension requires a compiler; lightweight English tokenization and Indic-script conversion packages are used instead.

## Optional Google Cloud API fallback

The project audit found no translation API key or provider setting in the current process environment, and no `.env` file exists. Google Cloud Translation Basic v2 is the practical online fallback because its REST API accepts an API key and supports Telugu (`te`). It requires a Google Cloud project, billing enabled, and the Cloud Translation API enabled. Its text API has a 100 KB request maximum; this project sends smaller chunks of up to about 4,500 characters. See Google's [language support](https://docs.cloud.google.com/translate/docs/languages), [Basic v2 translate method](https://docs.cloud.google.com/translate/docs/reference/rest/v2/translate), [setup guide](https://docs.cloud.google.com/translate/docs/setup), and [quotas and limits](https://docs.cloud.google.com/translate/quotas). Billing may apply, so set usage limits and review current pricing before using it.

To configure it, create/select a Google Cloud project, enable billing, enable **Cloud Translation API**, create an API key, and restrict that key to Cloud Translation API. Do not paste the key into source files or the browser. In the same PowerShell window where Flask will run, choose Google mode and enter the key through a hidden prompt:

```powershell
$env:CARELINGO_TRANSLATION_PROVIDER = "google_v2"
$secureGoogleKey = Read-Host "Paste Google API key" -AsSecureString
$googleKeyPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureGoogleKey)
try {
    $env:GOOGLE_CLOUD_TRANSLATE_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($googleKeyPointer)
}
finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($googleKeyPointer)
}
python app.py
```

The browser then shows an unchecked consent box. Translation is blocked until it is checked. The server also rejects requests without consent. After consent, only the extracted English text is sent over HTTPS to Google; the uploaded PDF itself is not sent. Use only fictional synthetic text for the class demo unless you have permission and have reviewed the provider's applicable terms. No external request is sent simply by starting the app or selecting a file. Google API keys are sent in the `X-Goog-Api-Key` header, not placed in the URL. Numeric values, units, dates, and medicine names after common prescription labels are temporarily masked; if the provider changes or drops a marker, the translation is withheld. This cannot guarantee clinical meaning or translation quality.

To keep the project on the local option later, set `$env:CARELINGO_TRANSLATION_PROVIDER = "local"` in the PowerShell session. The app does not silently fall back from an external provider to the local model after a request fails.

## Gemini API Free Tier option

The current Google AI for Developers pricing page lists `gemini-3.8-flash` and `gemini-3.1-flash-lite` with free text input and output on the Free Tier. It also says Free Tier content may be used to improve Google products. Model availability can vary by API key/project, so the app checks `models.list()` and requires the selected allow-listed model to appear with `generateContent` support before sending report text. The configured default is `gemini-3.8-flash`; set `CARELINGO_GEMINI_MODEL` to `gemini-3.1-flash-lite` if the live list shows only that approved option. There is no automatic switch to another or paid model. Check Google's [current model list](https://ai.google.dev/gemini-api/docs/models), [pricing and data-use table](https://ai.google.dev/gemini-api/docs/pricing), and [Python SDK quickstart](https://ai.google.dev/gemini-api/docs/quickstart).

The Gemini SDK is `google-genai` and is listed in `requirements.txt`. It is installed in the existing `.venv-stage3`; the older `.venv` points to a Python install that is not available in this workspace. The key is read only from the running process's `GEMINI_API_KEY`; it is never placed in HTML or sent in a URL. Starting Flask and opening the page do not send text. In the PowerShell terminal where the key is already configured, run:

```powershell
Set-Location "E:\medical-report-telugu-app"
\.venv-stage3\Scripts\Activate.ps1
$env:CARELINGO_TRANSLATION_PROVIDER = "gemini"
python app.py
```

To check the key-specific Free Tier model list and run the live synthetic Flask-route workflow (PDF upload, one English extraction, explicit consent, genuine Gemini response, Telugu preview payload, and PDF download), use a PowerShell window with the same `GEMINI_API_KEY` configured:

```powershell
Set-Location "E:\medical-report-telugu-app"
\.venv-stage3\Scripts\Activate.ps1
python scripts\gemini_e2e_test.py
```

This test uses a one-page, multi-section fictional clinic report and processes the upload in memory. With a key available, it prints the actual Telugu service response, checks the report values, downloads the Telugu PDF through the Flask route, and saves the source/translated PDFs and page images when `CARELINGO_E2E_ARTIFACT_DIR` is set. Never put actual patient reports into the Gemini Free Tier demo: submitted Free Tier content may be used to improve provider products. The script checks the live model list for the specific key and never silently selects a paid model.

## Windows setup

The existing `.venv` points to a Python install that is no longer available from this workspace. Keep it intact; use the already working `.venv-stage3` instead. Do not recreate either environment. In PowerShell:

```powershell
Set-Location "E:\medical-report-telugu-app"
\.venv-stage3\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The application uses the already present public ONNX model only if you explicitly select local mode and the RAM safety guard passes. Do not run the model download or local inference as part of the Gemini demo. If PowerShell blocks environment activation, run this in the current window and try activation again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
\.venv-stage3\Scripts\Activate.ps1
```

The local app checks free RAM before loading the model and blocks loading below about 700 MiB. Given the currently reported 588 MiB free RAM and 95°C GPU temperature, do not try local inference on this laptop now. Use the explicitly configured Google mode for the fictional demo instead. The local model files are stored in `models\` and that folder is ignored by Git.

## Run and try the app

```powershell
Set-Location "E:\medical-report-telugu-app"
\.venv-stage3\Scripts\Activate.ps1
python app.py
```

Open <http://127.0.0.1:5000>. Use a short, non-sensitive, selectable-text PDF for the first test. Do not use a real patient's report for a classroom demo unless you have permission and understand the privacy implications. Stop Flask with `Ctrl+C`.

If Nirmala UI is installed at a different path, set the Telugu PDF font path before running Flask:

```powershell
$env:CARELINGO_TELUGU_FONT = "C:\Windows\Fonts\Nirmala.ttf"
python app.py
```

## Checks and current verification

The latest local run in `.venv-stage3` passed 47 Python tests, Python compilation, `pip check`, JavaScript syntax, and the Node consent/workflow test. Python route tests mock Gemini output and do not load IndicTrans2. The multi-section route test checks all 36 translated blocks, original page dimensions/vector drawings, embedded Noto font, exact extracted Telugu text, signed PDF download, and that download does not make another Gemini request. These route tests use fixture output; they do not count as a live translation.

The renderer QA command below creates a separate fictional multi-section English source PDF, a test-only Telugu layout PDF, page images and a short report under a unique `outputs/pdf_qa/layout_preservation_final_*` folder. Its hand-authored text verifies layout mechanics only; it is not Gemini output or language/medical validation.

```powershell
python scripts\pdf_layout_visual_qa.py
```

In the latest multi-section route test, the 909-character fictional PDF took 1 ms to open and 41 ms to extract selectable text. This is one synthetic measurement, not a guarantee for other PDFs.

```powershell
python -m unittest discover -s tests -v
node --check static\app.js
node tests\consent_ui_test.js
```

The prior project history records a successful live Gemini check using a short fictional report, but during this run the coding-tool process did not contain `GEMINI_API_KEY`, and no Flask server was reachable at `127.0.0.1:5000`. The updated multi-section live Gemini check therefore stopped before making an API request. Browser behavior with live translation and its downloaded PDF remain to be verified in the PowerShell session that has the key configured. Do not run the local ONNX smoke test while the laptop has low RAM or a high temperature.

## Files

- `app.py` — Flask homepage, PDF extraction, translation, and download endpoints.
- `translation_service.py` — local ONNX model loading, report chunking, and value-preservation checks.
- `translation_api.py` — opt-in Google Translation v2 and Gemini clients, both requiring configured provider selection and per-report consent before report text is sent.
- `pdf_export.py` — creates a Telugu-capable report PDF in memory.
- `scripts\download_indictrans_onnx.py` — downloads the allow-listed public model files.
- `scripts\translate_synthetic_smoke_test.py` — runs one non-sensitive local translation.
- `scripts\gemini_e2e_test.py` — checks the Gemini model list and tests a fictional PDF through live translation and PDF download.
- `templates\index.html`, `static\styles.css`, `static\app.js` — existing responsive UI and browser workflow.
- `Medical_Report_NLP_Cleaned_Final.xlsx` and audit/review files under `outputs\` — source/evaluation materials, not changed by the application work.

## Dataset caveat

The existing academic dataset and its train/validation/test labels were not changed. Earlier audit work identified possible template leakage across splits, including 36 candidate cross-split pairs. Do not report a dataset score as independent or leakage-free until a human-reviewed group-aware split is built and checked.

## GitHub and Render preparation

The project now includes a Dockerfile, Docker ignore rules, and a Render Blueprint. The container installs a Telugu font so PDF generation does not depend on Windows fonts. It does not include the local model bundle, workbook, candidate manifests, or `outputs/` review files. The `.gitignore` excludes those dataset/review assets and local environments too. This folder is not currently an initialized Git repository, and no GitHub repository or Render service has been created.

1. Create a **private, empty** GitHub repository. In PowerShell, check that you are in the project root and review what Git will track before adding files:

   ```powershell
   Set-Location "E:\medical-report-telugu-app"
   git init
   git status --short --ignored
   git add .
   git status --short
   ```

   Confirm the workbook, `outputs/`, model binaries, `.env`, and virtual environments are ignored. If anything private appears under `git status --short`, stop and remove that path from the Git index before committing. Then commit and connect the private repository:

   ```powershell
   git commit -m "Prepare CareLingo demo deployment"
   git branch -M main
   git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_PRIVATE_REPOSITORY.git
   git push -u origin main
   ```

2. In Render, choose **New → Blueprint**, connect that private GitHub repository, and apply `render.yaml`. The Blueprint selects the Free plan and Docker runtime. In the service environment settings, add `GEMINI_API_KEY` as a secret without putting it in Git. Keep `CARELINGO_TRANSLATION_PROVIDER=gemini`, and only use the configured model if the live model-list check accepts it for your key. `SECRET_KEY` is generated by the Blueprint. No Google Cloud billing or paid Gemini model is configured here.

3. Wait for Render's build and health check, open the actual `onrender.com` URL, and test only with a short fictional report. Verify upload, extracted text, consent, actual Telugu output and PDF opening/download. A public URL should not be described as live until this browser check succeeds. Free Render services can sleep when idle; a first visit may take longer. Uploaded content uses ephemeral memory and is not stored as a permanent app file, but consented extracted text goes to the external translation provider.

Render's Flask guide documents a Python/Gunicorn start command and Git-connected deployment workflow: [Deploy a Flask App on Render](https://render.com/docs/deploy-flask). Render uses the same bundled Telugu font as Windows; no machine-installed font is required. Noto Telugu is distributed under the SIL Open Font License by the [official Noto Telugu project](https://github.com/notofonts/telugu), and the license is included beside the font.
