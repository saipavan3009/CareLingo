const fileInput = document.querySelector('#report-file');
const dropZone = document.querySelector('#drop-zone');
const selectedFile = document.querySelector('#selected-file');
const fileName = document.querySelector('#file-name');
const fileSize = document.querySelector('#file-size');
const statusMessage = document.querySelector('#status-message');
const translateButton = document.querySelector('#translate-button');
const translateButtonLabel = document.querySelector('#translate-button-label');
const translateSpinner = document.querySelector('#translate-spinner');
const removeFileButton = document.querySelector('#remove-file');
const originalReportEmpty = document.querySelector('#original-report-empty');
const originalReportText = document.querySelector('#original-report-text');
const originalReportState = document.querySelector('#original-report-state');
const teluguReportPlaceholder = document.querySelector('#telugu-report-placeholder');
const teluguReportText = document.querySelector('#telugu-report-text');
const teluguReportState = document.querySelector('#telugu-report-state');
const downloadButton = document.querySelector('#download-button');
const downloadNote = document.querySelector('#download-note');
const previewPlaceholder = document.querySelector('#preview-placeholder');
const patientPreviewText = document.querySelector('#patient-preview-text');
const externalConsent = document.querySelector('#external-consent');
const externalConsentWrap = document.querySelector('#external-consent-wrap');
const externalConsentDetails = document.querySelector('#external-consent-details');
const externalConsentConfirmation = document.querySelector('#external-consent-confirmation');
const externalConsentChange = document.querySelector('#external-consent-change');
const translationSettings = JSON.parse(document.querySelector('#translation-settings').textContent);

const allowedExtensions = new Set(['pdf', 'jpg', 'jpeg', 'png']);
const maxFileBytes = 10 * 1024 * 1024;
let currentFile = null;
let currentResult = null;
let currentExtraction = null;
let isLoading = false;
let isDownloading = false;
let consentCollapsed = false;

function syncConsentPresentation(focusTarget = '') {
  if (!externalConsent) return;
  const consentGiven = externalConsent.checked;
  const isCollapsed = consentGiven && consentCollapsed;
  externalConsentWrap?.classList.toggle('is-collapsed', isCollapsed);
  if (externalConsentDetails) {
    externalConsentDetails.setAttribute('aria-hidden', String(isCollapsed));
    externalConsentDetails.inert = isCollapsed;
  }
  if (externalConsentConfirmation) externalConsentConfirmation.hidden = !isCollapsed;
  if (externalConsentChange) externalConsentChange.setAttribute('aria-expanded', String(!isCollapsed));
  if (focusTarget === 'change' && isCollapsed) externalConsentChange?.focus();
  if (focusTarget === 'checkbox') externalConsent.focus();
}

function syncTranslateButton() {
  const consentRequired = translationSettings.external && translationSettings.ready;
  const missingConsent = consentRequired && !externalConsent?.checked;
  translateButton.disabled = isLoading || !currentFile || Boolean(currentResult) || missingConsent;
}

function showMessage(message, kind = '') {
  statusMessage.textContent = message;
  statusMessage.className = `status-message ${kind}`.trim();
  statusMessage.hidden = false;
}

function clearMessage() {
  statusMessage.textContent = '';
  statusMessage.className = 'status-message';
  statusMessage.hidden = true;
}

function formatFileSize(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function resetResults() {
  originalReportText.textContent = '';
  originalReportText.hidden = true;
  originalReportEmpty.hidden = false;
  originalReportState.textContent = 'Waiting for report';
  teluguReportPlaceholder.hidden = false;
  teluguReportText.textContent = '';
  teluguReportText.hidden = true;
  teluguReportState.textContent = 'Translation pending';
  patientPreviewText.textContent = '';
  patientPreviewText.hidden = true;
  previewPlaceholder.hidden = false;
  currentResult = null;
  currentExtraction = null;
  downloadButton.disabled = true;
  downloadNote.textContent = 'Translate a report successfully before downloading a Telugu PDF.';
}

function setLoading(loading) {
  isLoading = Boolean(loading);
  syncTranslateButton();
  translateButton.setAttribute('aria-busy', String(isLoading));
  translateButtonLabel.textContent = isLoading ? 'Translating…' : 'Translate Report';
  translateSpinner.hidden = !isLoading;
  translateButton.querySelector('svg').hidden = isLoading;
  removeFileButton.disabled = isLoading;
}

function resetSelection() {
  currentFile = null;
  fileInput.value = '';
  fileName.textContent = '';
  fileSize.textContent = '';
  selectedFile.hidden = true;
  dropZone.hidden = false;
  translateButton.disabled = true;
  setLoading(false);
  resetResults();
  clearMessage();
  if (externalConsent) {
    externalConsent.checked = false;
    consentCollapsed = false;
    syncConsentPresentation();
  }
}

function reportBlocksForDisplay(blocks, field) {
  const source = Array.isArray(blocks) ? blocks : [];
  const tokens = [];
  let activeRow = null;
  const flushRow = () => {
    if (!activeRow) return;
    activeRow.cells = [...activeRow.cells.values()].sort((a, b) => a.x0 - b.x0);
    tokens.push(activeRow);
    activeRow = null;
  };

  for (const block of source) {
    const text = typeof block?.[field] === 'string' ? block[field] : '';
    if (!text.trim()) continue;
    const cell = Array.isArray(block.table_cell) && block.table_cell.length === 4 ? block.table_cell.map(Number) : null;
    if (!cell) {
      flushRow();
      const english = String(block.english || block.text || '');
      const normalized = english.trim();
      const heading = normalized.length <= 64 && /[A-Za-z]/.test(normalized) && normalized === normalized.toUpperCase();
      tokens.push({ kind: heading ? 'heading' : 'paragraph', text });
      continue;
    }
    const [x0, y0, x1, y1] = cell;
    if (!activeRow || activeRow.page !== block.page || Math.abs(activeRow.y0 - y0) > 1.5 || Math.abs(activeRow.y1 - y1) > 1.5) {
      flushRow();
      activeRow = { kind: 'row', page: block.page, y0, y1, cells: new Map() };
    }
    const cellKey = `${Math.round(x0)}:${Math.round(x1)}`;
    const current = activeRow.cells.get(cellKey) || { x0, x1, text: '' };
    current.text = current.text ? `${current.text}\n${text}` : text;
    activeRow.cells.set(cellKey, current);
  }
  flushRow();

  // Combine nearby rows that share the same columns into one real HTML table.
  const grouped = [];
  for (const token of tokens) {
    if (token.kind !== 'row') {
      grouped.push(token);
      continue;
    }
    const columns = token.cells.map((cell) => `${Math.round(cell.x0)}:${Math.round(cell.x1)}`).join('|');
    const last = grouped[grouped.length - 1];
    if (last?.kind === 'table' && last.page === token.page && last.columns === columns && token.y0 - last.lastY <= 70) {
      last.rows.push(token.cells);
      last.lastY = token.y1;
    } else {
      grouped.push({ kind: 'table', page: token.page, columns, lastY: token.y1, rows: [token.cells] });
    }
  }
  return grouped;
}

function renderStructuredReport(container, blocks, field, fallbackText) {
  container.replaceChildren();
  const tokens = reportBlocksForDisplay(blocks, field);
  if (!tokens.length) {
    container.textContent = fallbackText;
    return;
  }
  const fragment = document.createDocumentFragment();
  for (const token of tokens) {
    if (token.kind === 'table') {
      const table = document.createElement('table');
      table.className = 'report-data-table';
      const body = document.createElement('tbody');
      const firstRow = token.rows[0] || [];
      const tableLeft = firstRow.length ? Math.min(...firstRow.map((cell) => cell.x0)) : 0;
      const tableRight = firstRow.length ? Math.max(...firstRow.map((cell) => cell.x1)) : 0;
      const tableWidth = Math.max(1, tableRight - tableLeft);
      for (const row of token.rows) {
        const tr = document.createElement('tr');
        for (const cell of row) {
          const td = document.createElement('td');
          td.style.width = `${Math.max(1, (cell.x1 - cell.x0) / tableWidth * 100)}%`;
          td.textContent = cell.text;
          tr.appendChild(td);
        }
        body.appendChild(tr);
      }
      table.appendChild(body);
      fragment.appendChild(table);
      continue;
    }
    const element = document.createElement(token.kind === 'heading' ? 'h4' : 'p');
    element.className = token.kind === 'heading' ? 'report-block-heading' : 'report-block-paragraph';
    element.textContent = token.text;
    fragment.appendChild(element);
  }
  container.appendChild(fragment);
}

function showExtractedEnglish(text, pages, layoutBlocks = []) {
  renderStructuredReport(originalReportText, layoutBlocks.map((block) => ({ ...block, english: block.text })), 'english', text);
  originalReportText.hidden = false;
  originalReportEmpty.hidden = true;
  originalReportState.textContent = `Extracted · ${pages} page${pages === 1 ? '' : 's'}`;
}

function selectFile(file) {
  if (!file) return;

  const extension = file.name.includes('.') ? file.name.split('.').pop().toLowerCase() : '';
  if (!allowedExtensions.has(extension)) {
    resetSelection();
    showMessage('Please choose a PDF, JPG, JPEG, or PNG file.', 'error');
    return;
  }

  if (file.size > maxFileBytes) {
    resetSelection();
    showMessage('This file is larger than 10 MB. Please choose a smaller report.', 'error');
    return;
  }

  if (file.size === 0) {
    resetSelection();
    showMessage('This file is empty. Please choose a report with content.', 'error');
    return;
  }

  resetResults();
  clearMessage();
  if (externalConsent) {
    externalConsent.checked = false;
    consentCollapsed = false;
    syncConsentPresentation();
  }
  currentFile = file;
  fileName.textContent = file.name;
  fileSize.textContent = `${formatFileSize(file.size)} · Ready to check`;
  selectedFile.hidden = false;
  dropZone.hidden = true;
  syncTranslateButton();
  showMessage('File checks passed. Review the privacy notice before continuing.', 'success');
}

fileInput.addEventListener('change', () => selectFile(fileInput.files[0]));

dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    fileInput.click();
  }
});

for (const eventName of ['dragenter', 'dragover']) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add('is-dragging');
  });
}

for (const eventName of ['dragleave', 'drop']) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove('is-dragging');
  });
}

dropZone.addEventListener('drop', (event) => {
  selectFile(event.dataTransfer.files[0]);
});

removeFileButton.addEventListener('click', resetSelection);

if (externalConsent) {
  externalConsent.addEventListener('change', () => {
    consentCollapsed = externalConsent.checked;
    syncConsentPresentation(externalConsent.checked ? 'change' : '');
    syncTranslateButton();
  });
}

externalConsentChange?.addEventListener('click', () => {
  if (!externalConsent) return;
  consentCollapsed = false;
  syncConsentPresentation('checkbox');
  syncTranslateButton();
});

async function uploadAndTranslate() {
  if (isLoading || !currentFile) return;

  if (translationSettings.external) {
    if (!translationSettings.ready) {
      showMessage(`${translationSettings.label} is selected but not configured. Check its environment settings, then restart Flask.`, 'error');
      return;
    }
    if (!externalConsent?.checked) {
      showMessage('Please check the Translation consent box before sending extracted English text to the external AI translation service.', 'error');
      return;
    }
  }
  if (translationSettings.provider_valid === false) {
    showMessage('The Translation Service is not configured correctly. Please check the app setup.', 'error');
    return;
  }

  const extension = currentFile.name.includes('.') ? currentFile.name.split('.').pop().toLowerCase() : '';
  if (['jpg', 'jpeg', 'png'].includes(extension)) {
    showMessage('Image OCR is not implemented yet. Please choose a text-based PDF; OCR for image files will be added in a later stage.', 'error');
    return;
  }
  if (extension !== 'pdf') {
    showMessage('Please choose a PDF file for text extraction.', 'error');
    return;
  }

  setLoading(true);
  clearMessage();

  try {
    if (!currentExtraction) {
      const formData = new FormData();
      formData.append('file', currentFile, currentFile.name);
      showMessage('Extracting English text…');
      const extractResponse = await fetch('/api/extract', { method: 'POST', body: formData });
      const extraction = await extractResponse.json().catch(() => null);
      if (!extractResponse.ok) {
        throw new Error(extraction?.error || 'We could not extract text from this PDF. Please try another file.');
      }
      if (!extraction || typeof extraction.text !== 'string' || !extraction.text.trim() ||
          !Number.isInteger(extraction.pages) || typeof extraction.extraction_token !== 'string' ||
          typeof extraction.layout_token !== 'string' || !extraction.layout_token) {
        throw new Error('The app did not return verified English text. No translation was requested.');
      }
      currentExtraction = extraction;
      showExtractedEnglish(extraction.text, extraction.pages, extraction.layout_blocks);
    }

    showMessage('Preparing translation…');
    await new Promise((resolve) => window.setTimeout(resolve, 0));
    showMessage('Translating report…');
    const translationPayload = {
      text: currentExtraction.text,
      pages: currentExtraction.pages,
      extraction_token: currentExtraction.extraction_token,
      layout_token: currentExtraction.layout_token,
    };
    if (translationSettings.external && externalConsent?.checked) {
      translationPayload.external_consent = 'yes';
    }
    const response = await fetch('/api/translate-extracted', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(translationPayload),
    });
    const result = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error(result?.error || 'The Translation Service could not complete this report. Please try again.');
    }
    if (!result || result.translation_available !== true || typeof result.text !== 'string' ||
        !result.text.length || typeof result.telugu_text !== 'string' || !result.telugu_text.length ||
        typeof result.download_token !== 'string' || !result.download_token ||
        typeof result.layout_token !== 'string' || !result.layout_token ||
        result.layout_token !== currentExtraction.layout_token || result.text !== currentExtraction.text ||
        Number(result.pages) !== currentExtraction.pages) {
      throw new Error('The app did not return a verified translation. No Telugu result was displayed.');
    }

    showExtractedEnglish(result.text, result.pages, currentExtraction.layout_blocks);
    renderStructuredReport(teluguReportText, result.preview_blocks, 'telugu', result.telugu_text);
    teluguReportText.hidden = false;
    teluguReportPlaceholder.hidden = true;
    teluguReportState.textContent = 'Translation Service output · review carefully';
    renderStructuredReport(patientPreviewText, result.preview_blocks, 'telugu', result.telugu_text);
    patientPreviewText.hidden = false;
    previewPlaceholder.hidden = true;
    currentResult = result;
    downloadButton.disabled = false;
    downloadNote.textContent = 'Check the Telugu against the English, especially numbers, dates, medicine names and dosages.';
    syncTranslateButton();
    showMessage('Translation completed. ' + (result.message || 'Please check the Telugu result carefully.'), 'success');
  } catch (error) {
    if (error instanceof TypeError) {
      showMessage('We could not reach the app. Check that Flask is running, then try again.', 'error');
    } else {
      showMessage(error.message || 'We could not translate this PDF. Please try again.', 'error');
    }
  } finally {
    setLoading(false);
  }
}

async function downloadTeluguPdf() {
  if (!currentResult || isDownloading) return;
  isDownloading = true;
  downloadButton.disabled = true;
  downloadButton.setAttribute('aria-busy', 'true');
  showMessage('Preparing Telugu PDF…');
  try {
    const response = await fetch('/api/download-pdf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        english_text: currentResult.text,
        telugu_text: currentResult.telugu_text,
        download_token: currentResult.download_token,
        layout_token: currentResult.layout_token,
      }),
    });
    if (!response.ok) {
      const result = await response.json().catch(() => null);
      throw new Error(result?.error || 'We could not create the PDF. Please try again.');
    }
    if (!(response.headers.get('Content-Type') || '').toLowerCase().includes('application/pdf')) {
      throw new Error('The download service did not return a PDF. Please try again.');
    }
    const pdfBlob = await response.blob();
    if (!pdfBlob.size) throw new Error('The downloaded PDF was empty. Please retry the download.');
    const downloadUrl = URL.createObjectURL(pdfBlob);
    const link = document.createElement('a');
    link.href = downloadUrl;
    link.download = 'CareLingo_Telugu_Report.pdf';
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
    showMessage('Translation completed. Your Telugu PDF has been downloaded. Please review it with your doctor.', 'success');
  } catch (error) {
    showMessage(error.message || 'We could not create the PDF. Please try again.', 'error');
  } finally {
    isDownloading = false;
    downloadButton.disabled = !currentResult;
    downloadButton.setAttribute('aria-busy', 'false');
  }
}

translateButton.addEventListener('click', uploadAndTranslate);
downloadButton.addEventListener('click', downloadTeluguPdf);
syncConsentPresentation();
syncTranslateButton();
