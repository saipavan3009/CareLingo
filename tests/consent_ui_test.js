"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

class FakeClassList {
  constructor() { this.values = new Set(); }
  toggle(name, force) {
    const shouldAdd = force === undefined ? !this.values.has(name) : Boolean(force);
    if (shouldAdd) this.values.add(name);
    else this.values.delete(name);
    return shouldAdd;
  }
  contains(name) { return this.values.has(name); }
  add(name) { this.values.add(name); }
  remove(name) { this.values.delete(name); }
}

class FakeElement {
  constructor(id) {
    this.id = id;
    this.listeners = new Map();
    this.attributes = {};
    this.classList = new FakeClassList();
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.files = [];
    this.textContent = "";
    this.value = "";
    this.inert = false;
    this.svg = { hidden: false };
  }
  addEventListener(type, callback) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(callback);
  }
  replaceChildren() { this.textContent = ""; }
  dispatch(type, event = {}) {
    const callbacks = this.listeners.get(type) || [];
    const results = callbacks.map((callback) => callback({ preventDefault() {}, ...event }));
    return results.length === 1 ? results[0] : results;
  }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  querySelector(selector) { return selector === "svg" ? this.svg : null; }
  focus() { documentState.activeElement = this; }
  click() { this.clicked = true; }
}

class FakeFormData {
  constructor() { this.entries = []; }
  append(...entry) { this.entries.push(entry); }
  get(name) { return this.entries.find(([key]) => key === name)?.[1] ?? null; }
}

const ids = [
  "report-file", "drop-zone", "selected-file", "file-name", "file-size", "status-message",
  "translate-button", "translate-button-label", "translate-spinner", "remove-file",
  "original-report-empty", "original-report-text", "original-report-state", "telugu-report-placeholder",
  "telugu-report-text", "telugu-report-state", "download-button", "download-note", "preview-placeholder",
  "patient-preview-text", "external-consent", "external-consent-wrap", "external-consent-details",
  "external-consent-confirmation", "external-consent-change", "translation-settings",
];
const elements = Object.fromEntries(ids.map((id) => [id, new FakeElement(id)]));
elements["translation-settings"].textContent = JSON.stringify({
  external: true,
  ready: true,
  provider_valid: true,
  label: "External AI Translation Service",
});

const documentState = { activeElement: null };
const document = {
  body: { appendChild() {} },
  querySelector(selector) { return elements[selector.replace(/^#/, "")] || null; },
  createElement() { return new FakeElement("created-link"); },
};
const pendingFetchResolvers = [];
const fetchCalls = [];
const context = {
  document,
  window: { setTimeout(callback) { callback(); } },
  FormData: FakeFormData,
  URL: { createObjectURL() {}, revokeObjectURL() {} },
  fetch(url, options) {
    fetchCalls.push({ url, options });
    return new Promise((resolve) => { pendingFetchResolvers.push(resolve); });
  },
};

vm.runInNewContext(fs.readFileSync("static/app.js", "utf8"), context, { filename: "static/app.js" });

async function main() {
  const structuredPreview = context.reportBlocksForDisplay([
    { page: 0, english: "VITAL SIGNS", telugu: "శరీర ముఖ్య సూచనలు", table_cell: null },
    { page: 0, english: "Temperature", telugu: "ఉష్ణోగ్రత", table_cell: [0, 10, 100, 30] },
    { page: 0, english: "Pulse", telugu: "నాడి", table_cell: [100, 10, 200, 30] },
    { page: 0, english: "Pressure", telugu: "రక్తపోటు", table_cell: [0, 40, 100, 60] },
    { page: 0, english: "Value", telugu: "విలువ", table_cell: [100, 40, 200, 60] },
  ], "telugu");
  assert.equal(structuredPreview[0].kind, "heading", "section headings remain distinguishable in preview data");
  assert.equal(structuredPreview[1].kind, "table", "source table cells remain grouped as a table");
  assert.equal(structuredPreview[1].rows.length, 2, "adjacent source rows stay together");
  assert.equal(structuredPreview[1].rows[0].length, 2, "table columns remain separate");

  const consent = elements["external-consent"];
  const details = elements["external-consent-details"];
  const wrapper = elements["external-consent-wrap"];
  const confirmation = elements["external-consent-confirmation"];
  const change = elements["external-consent-change"];
  const translate = elements["translate-button"];

  assert.equal(consent.checked, false, "consent must start unchecked");
  assert.equal(details.getAttribute("aria-hidden"), "false", "full disclosure starts available");
  assert.equal(details.inert, false, "full disclosure starts accessible");
  assert.equal(wrapper.classList.contains("is-collapsed"), false);
  assert.equal(confirmation.hidden, true, "confirmation starts hidden");

  elements["report-file"].files = [{ name: "fictional_report.pdf", size: 2048 }];
  elements["report-file"].dispatch("change");
  assert.equal(translate.disabled, true, "upload alone must not enable an external translation");
  await translate.dispatch("click");
  assert.equal(fetchCalls.length, 0, "the client guard must refuse an unconsented request");

  consent.checked = true;
  consent.dispatch("change");
  assert.equal(wrapper.classList.contains("is-collapsed"), true, "checking consent collapses the notice");
  assert.equal(details.getAttribute("aria-hidden"), "true");
  assert.equal(details.inert, true, "collapsed disclosure is removed from keyboard navigation");
  assert.equal(confirmation.hidden, false, "compact confirmation appears after checking");
  assert.equal(change.getAttribute("aria-expanded"), "false");
  assert.equal(translate.disabled, false, "consent enables translation for the selected report");

  change.dispatch("click");
  assert.equal(consent.checked, true, "Change reopens the notice without silently changing the user's choice");
  assert.equal(wrapper.classList.contains("is-collapsed"), false, "Change reopens the disclosure");
  assert.equal(details.getAttribute("aria-hidden"), "false");
  assert.equal(details.inert, false);
  assert.equal(confirmation.hidden, true);
  assert.equal(documentState.activeElement, consent, "focus returns to the checkbox when reopened");

  consent.checked = false;
  consent.dispatch("change");
  assert.equal(consent.checked, false, "the user can explicitly uncheck the reopened box");
  assert.equal(wrapper.classList.contains("is-collapsed"), false, "unchecking keeps the full notice open");
  assert.equal(translate.disabled, true, "removing consent blocks translation again");

  consent.checked = true;
  consent.dispatch("change");
  const request = translate.dispatch("click");
  assert.equal(fetchCalls.length, 1, "the selected PDF is extracted once");
  assert.equal(fetchCalls[0].url, "/api/extract");
  await translate.dispatch("click");
  assert.equal(fetchCalls.length, 1, "rapid repeated clicks must not submit duplicate requests");
  assert.equal(consent.checked, true, "consent remains checked while this request is pending");
  assert.equal(wrapper.classList.contains("is-collapsed"), true);

  pendingFetchResolvers.shift()({
    ok: true,
    json: async () => ({ text: "Fictional report text.", pages: 1, extraction_token: "synthetic-signed-token", layout_token: "synthetic-layout-token" }),
  });
  await new Promise(setImmediate);
  assert.equal(fetchCalls.length, 2);
  assert.equal(fetchCalls[1].url, "/api/translate-extracted");
  const submitted = JSON.parse(fetchCalls[1].options.body);
  assert.equal(submitted.external_consent, "yes", "the collapsed checkbox value is submitted");
  assert.equal(submitted.extraction_token, "synthetic-signed-token");
  assert.equal(submitted.layout_token, "synthetic-layout-token");

  pendingFetchResolvers.shift()({
    ok: false,
    json: async () => ({ error: "Synthetic quota error.", error_category: "quota_exhausted" }),
  });
  await request;
  assert.equal(consent.checked, true, "consent remains for retry of the same selected report");
  assert.equal(wrapper.classList.contains("is-collapsed"), true);
  assert.equal(translate.disabled, false, "a failed request can be retried without losing consent");
  assert.equal(elements["original-report-text"].textContent, "Fictional report text.");

  const retry = translate.dispatch("click");
  await new Promise(setImmediate);
  assert.equal(fetchCalls.length, 3, "retry reuses extracted text instead of uploading the PDF again");
  assert.equal(fetchCalls[2].url, "/api/translate-extracted");
  pendingFetchResolvers.shift()({
    ok: true,
    json: async () => ({
      translation_available: true,
      text: "Fictional report text.",
      pages: 1,
      telugu_text: "కల్పిత నివేదిక.",
      download_token: "synthetic-download-token",
      layout_token: "synthetic-layout-token",
      message: "Translation completed.",
    }),
  });
  await retry;
  assert.equal(elements["telugu-report-text"].textContent, "కల్పిత నివేదిక.");
  assert.equal(elements["telugu-report-text"].hidden, false);
  assert.equal(elements["download-button"].disabled, false);
  assert.equal(consent.checked, true);

  const download = elements["download-button"].dispatch("click");
  assert.equal(fetchCalls.length, 4);
  assert.equal(fetchCalls[3].url, "/api/download-pdf");
  const downloadBody = JSON.parse(fetchCalls[3].options.body);
  assert.equal(downloadBody.telugu_text, "కల్పిత నివేదిక.");
  assert.equal(downloadBody.download_token, "synthetic-download-token");
  assert.equal(downloadBody.layout_token, "synthetic-layout-token");
  pendingFetchResolvers.shift()({
    ok: true,
    headers: { get: (name) => name.toLowerCase() === "content-type" ? "application/pdf" : null },
    blob: async () => new Blob(["%PDF-"]),
  });
  await download;
  console.log("PASS: staged extraction, one-time consent per report, safe retry, preview, and PDF download request.");
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
