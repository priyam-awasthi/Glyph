"""Glyph — Local interactive web demo for personalized handwriting recognition.

Run:
    .venv/bin/python -B demo.py
Then open http://127.0.0.1:8765 in your browser.

Self-contained, zero external packages, zero network requests, zero uploads.
Works with real IAM validation-2 writers if data/adaptation.{csv,u8} is present,
or seamlessly in canvas-only mode on a fresh clone.
"""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import time
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from glyph_core import (
    ALPHABET,
    DEFAULT_RULE,
    GlyphEngine,
    LocalCorpus,
    ROOT,
    build_model,
    decode,
    discover_models,
    strip,
    torch,
    trim_margin,
)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Glyph — Adaptive Handwriting Recognition</title>
<style>
  :root {
    --paper: #f5f2eb;
    --sheet: #fffefb;
    --tint: #ede8dc;
    --ink: #171512;
    --ink-2: #575148;
    --ink-3: #6e675c;
    --rule: #cfc7b8;
    --rule-soft: #dfd8ca;
    --rule-strong: #171512;
    --accent: #b43426;
    --accent-wash: rgba(180, 52, 38, 0.08);
    --ok: #1f5a38;
    --ok-wash: rgba(31, 90, 56, 0.08);
    --serif: "Iowan Old Style", "Palatino Linotype", Palatino, "Book Antiqua", Georgia, serif;
    --sans: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  }

  * { box-sizing: border-box; }
  html, body { min-height: 100%; }
  body {
    margin: 0;
    background-color: var(--paper);
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.82' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='160' height='160' filter='url(%23n)' opacity='0.032'/%3E%3C/svg%3E");
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
    padding: 22px 28px 30px;
  }

  :focus-visible {
    outline: 2px solid var(--ink);
    outline-offset: 2px;
  }

  .shell {
    max-width: 1200px;
    margin: 0 auto;
  }

  /* Masthead */
  header.masthead {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 20px;
    flex-wrap: wrap;
    padding-bottom: 16px;
    border-bottom: 2px solid var(--rule-strong);
  }
  .brand h1 {
    margin: 0;
    font-family: var(--serif);
    font-size: 2.3rem;
    font-weight: 700;
    letter-spacing: -0.028em;
    line-height: 0.96;
  }
  .brand p {
    margin: 5px 0 0;
    font-size: 0.84rem;
    color: var(--ink-2);
    letter-spacing: 0.005em;
  }
  .masthead-meta {
    display: flex;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
  }
  .meta-line {
    font-family: var(--mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-3);
    white-space: nowrap;
  }

  /* Form controls — crisp, flat, zero-radius */
  select, input[type="text"], button {
    font: inherit;
    color: var(--ink);
    border-radius: 0;
    background: transparent;
    transition: background-color 0.12s ease, border-color 0.12s ease, color 0.12s ease;
  }
  select {
    font-family: var(--mono);
    font-size: 0.76rem;
    padding: 6px 10px;
    border: 1px solid var(--rule-strong);
    background-color: var(--sheet);
    cursor: pointer;
    max-width: 100%;
  }
  select:hover { background-color: var(--tint); }

  input[type="text"] {
    width: 100%;
    padding: 9px 11px;
    border: 1px solid var(--rule-strong);
    background: var(--sheet);
    font-family: var(--mono);
    font-size: 0.96rem;
  }
  input[type="text"]::placeholder {
    font-family: var(--sans);
    font-size: 0.84rem;
    color: var(--ink-3);
  }
  input[type="text"]:focus {
    outline: none;
    border-color: var(--accent);
    box-shadow: inset 0 -1px 0 var(--accent);
  }

  button {
    border: 1px solid var(--rule);
    padding: 6px 12px;
    font-size: 0.8rem;
    font-weight: 500;
    cursor: pointer;
    background: var(--sheet);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    white-space: nowrap;
  }
  button:hover { border-color: var(--rule-strong); background: var(--tint); }
  button:active { transform: translateY(1px); }
  button:disabled { opacity: 0.4; cursor: not-allowed; }

  button.primary {
    background: var(--ink);
    color: var(--sheet);
    border-color: var(--ink);
    font-weight: 600;
    padding: 8px 16px;
  }
  button.primary:hover { background: #2d2924; border-color: #2d2924; }

  button.commit {
    background: var(--accent);
    color: var(--sheet);
    border-color: var(--accent);
    font-weight: 600;
    padding: 9px 18px;
  }
  button.commit:hover { background: #96281c; border-color: #96281c; }

  button.link-btn {
    border: none;
    background: transparent;
    padding: 4px 2px;
    color: var(--ink-2);
    font-size: 0.78rem;
    text-decoration: underline;
    text-decoration-color: var(--rule);
    text-underline-offset: 3px;
  }
  button.link-btn:hover { color: var(--ink); text-decoration-color: var(--ink); background: transparent; }

  button.danger-link {
    border: none;
    background: transparent;
    padding: 2px 4px;
    color: var(--ink-3);
    font-family: var(--mono);
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  button.danger-link:hover { color: var(--accent); background: transparent; }

  /* Two-column hairline workbench */
  .workbench {
    display: grid;
    grid-template-columns: minmax(0, 1.72fr) minmax(300px, 1fr);
    align-items: start;
  }
  .bench-main {
    padding: 14px 28px 14px 0;
    border-right: 1px solid var(--rule);
  }
  .bench-ledger {
    padding: 14px 0 14px 28px;
  }
  @media (max-width: 900px) {
    body { padding: 18px 16px 32px; }
    .workbench { grid-template-columns: 1fr; }
    .bench-main { padding: 16px 0 24px; border-right: none; border-bottom: 1px solid var(--rule-strong); }
    .bench-ledger { padding: 20px 0 12px; }
  }

  /* Underline tabs */
  .mode-bar {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 14px;
    min-height: 36px;
    border-bottom: 1px solid var(--rule);
    margin-bottom: 14px;
  }
  .mode-bar > div:last-child { padding-bottom: 7px; }
  .tabs {
    display: flex;
    gap: 20px;
  }
  .tabs button {
    border: none;
    border-bottom: 2px solid transparent;
    margin-bottom: -1px;
    padding: 0 0 8px;
    background: transparent;
    color: var(--ink-3);
    font-size: 0.84rem;
    font-weight: 500;
  }
  .tabs button:hover { color: var(--ink); background: transparent; }
  .tabs button.active {
    color: var(--ink);
    font-weight: 600;
    border-bottom-color: var(--accent);
  }
  .tab-idx {
    font-family: var(--mono);
    font-size: 0.7rem;
    color: var(--ink-3);
    margin-right: 4px;
  }
  .tabs button.active .tab-idx { color: var(--accent); }

  /* Real-writer strip */
  .writer-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    padding-bottom: 12px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--rule-soft);
  }
  .writer-bar select { flex: 1; min-width: 180px; }
  .counter-read {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.78rem;
    color: var(--ink-2);
    padding: 0 4px;
    min-width: 58px;
    text-align: center;
  }

  /* Writing sheet */
  .canvas-frame {
    position: relative;
    background: var(--sheet);
    border: 1px solid var(--rule-strong);
    overflow: hidden;
  }
  .canvas-frame.drag {
    border-color: var(--accent);
    outline: 2px dashed var(--accent);
    outline-offset: -7px;
  }
  canvas {
    display: block;
    width: 100%;
    height: 156px;
    cursor: crosshair;
    touch-action: none;
  }
  /* Pure CSS penmanship guides (never rendered into canvas pixels) */
  .guide-line {
    position: absolute;
    left: 24px;
    right: 24px;
    height: 0;
    pointer-events: none;
  }
  .guide-asc  { top: 24%; border-top: 1px solid rgba(23, 21, 18, 0.055); }
  .guide-mid  { top: 47%; border-top: 1px dashed rgba(23, 21, 18, 0.11); }
  .guide-base { top: 72%; border-top: 1px solid rgba(180, 52, 38, 0.22); }
  .canvas-placeholder {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    pointer-events: none;
    color: #8f8778;
    font-family: var(--serif);
    font-style: italic;
    font-size: 0.98rem;
    transition: opacity 0.15s ease;
  }
  .canvas-placeholder.hidden { opacity: 0; }

  /* Toolbar under paper */
  .canvas-tools {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    padding: 10px 0 16px;
    border-bottom: 1px solid var(--rule);
  }
  .tool-group {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .brush-seg {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding-right: 10px;
    border-right: 1px solid var(--rule);
  }
  .brush-btn {
    border: none;
    border-bottom: 1.5px solid transparent;
    background: transparent;
    padding: 3px 6px;
    font-family: var(--mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-3);
  }
  .brush-btn:hover { background: transparent; color: var(--ink); }
  .brush-btn.active { color: var(--ink); font-weight: 700; border-bottom-color: var(--ink); }

  .check-opt {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.78rem;
    color: var(--ink-2);
    cursor: pointer;
    user-select: none;
  }
  .check-opt input {
    accent-color: var(--ink);
    margin: 0;
    cursor: pointer;
  }

  /* Comparison strip (hairline-divided, zero floating cards) */
  .comparison {
    display: grid;
    grid-template-columns: 1fr 1fr;
    border-bottom: 1px solid var(--rule);
  }
  @media (max-width: 560px) {
    .comparison { grid-template-columns: 1fr; }
    .comp-col:first-child { border-right: none; border-bottom: 1px solid var(--rule-soft); padding-right: 0; }
    .comp-col:last-child { padding-left: 0; }
  }
  .comp-col {
    padding: 14px 20px 14px 0;
    min-width: 0;
  }
  .comp-col:first-child { border-right: 1px solid var(--rule); }
  .comp-col:last-child { padding: 14px 0 14px 20px; }
  .comp-col.adapted {
    box-shadow: inset 0 2px 0 var(--accent);
  }
  .comp-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .eyebrow {
    font-family: var(--mono);
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--ink-3);
  }
  .stamp {
    font-family: var(--mono);
    font-size: 0.66rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 1px 5px;
    border: 1px solid var(--rule);
    color: var(--ink-2);
    line-height: 1.4;
  }
  .stamp.ok { border-color: var(--ok); color: var(--ok); background: var(--ok-wash); }
  .stamp.miss, .stamp.changed { border-color: var(--accent); color: var(--accent); background: var(--accent-wash); }

  .readout {
    margin-top: 10px;
    font-family: var(--mono);
    font-size: 2rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    line-height: 1.15;
    min-height: 2.3rem;
    word-break: break-word;
  }
  .readout.empty { color: #aba394; font-weight: 400; }
  .diff-chg {
    color: var(--accent);
    background: var(--accent-wash);
    border-bottom: 2px solid var(--accent);
    padding: 0 1px;
  }

  /* Truth line */
  .truth-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 9px 0;
    border-bottom: 1px solid var(--rule-soft);
    font-size: 0.82rem;
    color: var(--ink-2);
  }
  .truth-val {
    font-family: var(--mono);
    color: var(--ink);
    font-weight: 600;
    margin-left: 4px;
  }

  /* Confirmation bar */
  .learn-bar {
    display: flex;
    gap: 8px;
    padding: 14px 0;
    border-bottom: 1px solid var(--rule);
  }
  .learn-bar input { flex: 1; min-width: 0; }

  /* Collapsible technical readout */
  details.inspector {
    margin-top: 2px;
    border-bottom: 1px solid var(--rule);
  }
  details.inspector summary {
    padding: 10px 0;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    list-style: none;
    user-select: none;
    font-family: var(--mono);
    font-size: 0.73rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-2);
  }
  details.inspector summary::-webkit-details-marker { display: none; }
  details.inspector summary .sum-left { flex: 1; }
  details.inspector summary .sum-left::before {
    content: "+ ";
    color: var(--accent);
    font-weight: 700;
  }
  details.inspector[open] summary .sum-left::before { content: "− "; }
  details.inspector summary:hover { color: var(--ink); }
  .latency-read {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.72rem;
    color: var(--ink-3);
  }
  .inspector-body {
    padding: 8px 0 16px;
    border-top: 1px solid var(--rule-soft);
  }
  .strip-box {
    display: inline-block;
    background: var(--sheet);
    border: 1px solid var(--rule);
    padding: 8px 12px;
    margin-bottom: 12px;
    max-width: 100%;
  }
  .strip-box img {
    display: block;
    max-width: 100%;
    height: 44px;
    image-rendering: pixelated;
  }
  .slices {
    display: flex;
    gap: 2px;
    overflow-x: auto;
    padding-bottom: 6px;
  }
  .slice {
    min-width: 24px;
    text-align: center;
    padding: 4px 2px;
    font-family: var(--mono);
    font-size: 0.76rem;
    border: 1px solid var(--rule-soft);
    background: var(--sheet);
  }
  .slice.blank { color: #9c9486; }
  .slice.char {
    color: var(--ink);
    font-weight: 700;
    border-color: var(--rule-strong);
    background: var(--tint);
  }
  .slice .bar {
    height: 2px;
    background: var(--rule-soft);
    margin: 4px 2px 3px;
  }
  .slice .bar > i {
    display: block;
    height: 100%;
    background: var(--accent);
  }
  .slice.blank .bar > i { background: #b5ad9f; }
  .slice .p {
    font-size: 0.58rem;
    font-variant-numeric: tabular-nums;
    color: var(--ink-3);
    font-weight: 400;
  }

  /* Right ledger column */
  .ledger-head {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 10px;
    min-height: 36px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--rule);
    margin-bottom: 14px;
  }
  .ledger-head h2 {
    margin: 0;
    font-family: var(--serif);
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.01em;
  }

  /* 5-slot discrete calibration meter */
  .calib-wrap { margin-bottom: 16px; }
  .calib-slots {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 5px;
  }
  .calib-slot {
    height: 8px;
    border: 1px solid var(--rule-strong);
    background: transparent;
  }
  .calib-slot.filled { background: var(--accent); border-color: var(--accent); }
  .calib-slot.active { background: var(--ink); border-color: var(--ink); }
  .calib-meta {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    margin-top: 7px;
    font-size: 0.76rem;
    color: var(--ink-2);
    font-variant-numeric: tabular-nums;
  }
  .calib-meta .mono { font-family: var(--mono); color: var(--ink-3); }

  /* Two-column flat metrics */
  .metrics-strip {
    display: grid;
    grid-template-columns: 1fr 1fr;
    border-top: 1px solid var(--rule);
    border-bottom: 1px solid var(--rule);
    margin-bottom: 14px;
  }
  .metric {
    padding: 11px 0;
  }
  .metric:first-child { border-right: 1px solid var(--rule); padding-right: 14px; }
  .metric:last-child { padding-left: 14px; }
  .metric .v {
    margin-top: 3px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.32rem;
    font-weight: 600;
    letter-spacing: -0.02em;
  }

  /* Specimen history ledger */
  .history-list {
    max-height: 332px;
    overflow-y: auto;
  }
  .empty-state {
    padding: 14px 0 18px;
    color: var(--ink-2);
    font-size: 0.82rem;
    line-height: 1.55;
    border-bottom: 1px solid var(--rule-soft);
  }
  .ex-row {
    display: grid;
    grid-template-columns: 24px auto minmax(0, 1fr) 24px;
    align-items: center;
    gap: 10px;
    padding: 7px 0;
    border-bottom: 1px solid var(--rule-soft);
  }
  .ex-idx {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.7rem;
    color: var(--ink-3);
  }
  .ex-row img {
    height: 24px;
    max-width: 82px;
    object-fit: contain;
    background: var(--sheet);
    border: 1px solid var(--rule-soft);
    padding: 2px 3px;
  }
  .ex-row .word {
    font-family: var(--mono);
    font-size: 0.86rem;
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .ex-del {
    border: none;
    background: transparent;
    padding: 2px;
    color: var(--ink-3);
    font-family: var(--mono);
    font-size: 1rem;
    line-height: 1;
  }
  .ex-del:hover { background: transparent; color: var(--accent); }

  /* Session scoreboard */
  .scoreboard {
    margin-top: 16px;
    padding: 12px 0;
    border-top: 1px solid var(--rule-strong);
    border-bottom: 1px solid var(--rule);
  }
  .score-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    margin-top: 8px;
    gap: 8px;
  }
  .score-grid .n {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.15rem;
    font-weight: 600;
  }
  .score-grid .n.accent { color: var(--ok); }
  .score-grid .l {
    font-family: var(--mono);
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-3);
  }

  .ledger-footer {
    margin-top: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--ink-3);
    font-variant-numeric: tabular-nums;
  }

  footer.colophon {
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--rule);
    display: flex;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    font-family: var(--mono);
    font-size: 0.69rem;
    letter-spacing: 0.03em;
    color: var(--ink-3);
  }

  .notice-strip {
    margin-top: 12px;
    padding: 8px 12px;
    border: 1px solid var(--accent);
    background: var(--accent-wash);
    color: var(--ink);
    font-family: var(--mono);
    font-size: 0.72rem;
    line-height: 1.45;
  }

  /* Flat proofreader toast */
  .toast {
    position: fixed;
    left: 24px;
    bottom: 20px;
    max-width: calc(100vw - 32px);
    background: var(--ink);
    color: var(--sheet);
    border-left: 3px solid var(--accent);
    padding: 9px 14px;
    font-family: var(--mono);
    font-size: 0.76rem;
    opacity: 0;
    transform: translateY(8px);
    pointer-events: none;
    transition: opacity 0.16s ease, transform 0.16s ease;
    z-index: 40;
  }
  @media (max-width: 780px) {
    .toast { left: 16px; right: 16px; bottom: 16px; }
  }
  .toast.show { opacity: 1; transform: translateY(0); }
  .toast.err { background: var(--accent); border-left-color: var(--ink); }
</style>
</head>
<body>
<div class="shell">
  <header class="masthead">
    <div class="brand">
      <h1>Glyph</h1>
      <p>Handwriting recognition that adapts to your writing</p>
    </div>
    <div class="masthead-meta">
      <select id="modelSel" aria-label="Recognition mode"></select>
      <span class="meta-line" id="deviceLabel">ON-DEVICE · PRIVATE</span>
    </div>
  </header>

  <div class="notice-strip" id="untrainedNotice" style="display:none;">
    No model file found in <code>artifacts/</code> — running in preview mode so you can explore the interface. Follow the README to add model weights for real handwriting recognition.
  </div>

  <main class="workbench">
    <section class="bench-main">
      <div class="mode-bar">
        <div class="tabs" role="tablist">
          <button id="tabDraw" class="active" role="tab" aria-selected="true"><span class="tab-idx">01</span> Draw</button>
          <button id="tabWriter" role="tab" aria-selected="false" style="display:none;"><span class="tab-idx">02</span> Sample Writers</button>
        </div>
        <div>
          <button class="link-btn" id="uploadBtn" title="Load a local image file">Upload image</button>
          <input type="file" id="fileInput" accept="image/*" style="display:none;" />
        </div>
      </div>

      <div id="writerBar" class="writer-bar" style="display:none;">
        <select id="writerSel" aria-label="Sample writer"></select>
        <button id="prevBtn" title="Previous word (←)">←</button>
        <span class="counter-read" id="sampleInfo">0 / 0</span>
        <button id="nextBtn" title="Next word (→)">→</button>
        <button id="randBtn">Random</button>
      </div>

      <div class="canvas-frame" id="canvasFrame">
        <canvas id="pad" width="900" height="220"></canvas>
        <div class="guide-line guide-asc"></div>
        <div class="guide-line guide-mid"></div>
        <div class="guide-line guide-base"></div>
        <div class="canvas-placeholder" id="placeholder">Write a single word, or drop an image file</div>
      </div>

      <div class="canvas-tools">
        <div class="tool-group" id="drawTools">
          <div class="brush-seg" aria-label="Pen weight">
            <button class="brush-btn" data-w="5">Fine</button>
            <button class="brush-btn active" data-w="9">Med</button>
            <button class="brush-btn" data-w="14">Bold</button>
          </div>
          <button class="link-btn" id="undoBtn" title="Undo stroke (⌘Z / Ctrl+Z)">Undo</button>
          <button class="link-btn" id="clearBtn">Clear</button>
        </div>
        <span class="meta-line" id="writerHint" style="display:none;">Held-out sample handwriting</span>
        <div class="tool-group">
          <label class="check-opt" id="autoWrap"><input type="checkbox" id="autoChk" checked /> Live</label>
          <label class="check-opt" id="trimWrap"><input type="checkbox" id="trimChk" checked /> Trim</label>
          <button class="primary" id="predictBtn">Read</button>
        </div>
      </div>

      <div class="comparison">
        <div class="comp-col" id="baseCard">
          <div class="comp-head">
            <span class="eyebrow">Default</span>
            <span class="stamp" id="baseTag">Standard</span>
          </div>
          <div class="readout empty" id="basePred">—</div>
        </div>
        <div class="comp-col" id="persCard">
          <div class="comp-head">
            <span class="eyebrow">Personalized</span>
            <span class="stamp" id="persTag">Learning</span>
          </div>
          <div class="readout empty" id="persPred">—</div>
        </div>
      </div>

      <div class="truth-row" id="truthRow" style="display:none;">
        <div>Actual word<span class="truth-val" id="truthVal">—</span></div>
        <button class="link-btn" id="revealBtn">Hide answer</button>
      </div>

      <form class="learn-bar" id="confirmForm">
        <input type="text" id="confirmText" placeholder="Type the correct word to teach Glyph" autocomplete="off" />
        <button type="submit" class="commit">Save &amp; learn</button>
      </form>

      <details class="inspector" id="inspector">
        <summary>
          <span class="sum-left">How it read this word</span>
          <span class="latency-read" id="latencyBadge"></span>
        </summary>
        <div class="inspector-body">
          <div class="eyebrow" style="margin-bottom:6px;">Cleaned image</div>
          <div class="strip-box" id="stripWrap" style="display:none;"><img id="stripImg" alt="cleaned word image" /></div>
          <div class="eyebrow" style="margin:4px 0 6px;">Letter-by-letter confidence</div>
          <div class="slices" id="slices"></div>
        </div>
      </details>
    </section>

    <aside class="bench-ledger">
      <div class="ledger-head">
        <h2>Your profile</h2>
        <span class="stamp" id="statusPill">Learning</span>
      </div>

      <div class="calib-wrap">
        <div class="calib-slots" id="calibSlots" aria-hidden="true"></div>
        <div class="calib-meta">
          <span id="progressText">0 of 5 words learned</span>
          <span class="mono" id="typeCount">0 unique</span>
        </div>
      </div>

      <div class="metrics-strip">
        <div class="metric" title="Confirmed words currently saved in your profile">
          <div class="eyebrow">Saved words</div>
          <div class="v" id="stCount">0</div>
        </div>
        <div class="metric" title="How strongly Glyph adjusts to your handwriting style (0.000 until 5 words are saved)">
          <div class="eyebrow">Style shift</div>
          <div class="v" id="stNorm">0.000</div>
        </div>
      </div>

      <div class="history-list" id="history">
        <div class="empty-state">
          Save <strong>5 words</strong> from one writer to personalize recognition. Remove any word anytime to completely undo its effect.
        </div>
      </div>

      <div class="scoreboard" id="scoreboard" style="display:none;">
        <div class="eyebrow">Session accuracy</div>
        <div class="score-grid">
          <div><div class="n" id="scBase">—</div><div class="l">Default</div></div>
          <div><div class="n accent" id="scPers">—</div><div class="l">Personal</div></div>
          <div><div class="n" id="scTested">0</div><div class="l">Words</div></div>
        </div>
      </div>

      <div class="ledger-footer">
        <span id="frameInfo">Saved on this device</span>
        <button class="danger-link" id="resetBtn">Reset profile</button>
      </div>
    </aside>
  </main>

  <footer class="colophon">
    <span>Visual recognition only · no autocorrect · zero uploads</span>
    <span>Keys: ⌘Z undo · ← / → next word · Enter save</span>
  </footer>
</div>

<div class="toast" id="toast"></div>

<script>
const pad = document.getElementById('pad');
const ctx = pad.getContext('2d');
const placeholder = document.getElementById('placeholder');
const canvasFrame = document.getElementById('canvasFrame');

let mode = 'draw';
let brushWidth = 9;
let strokes = [];
let activeStroke = null;
let loadedImgUrl = null;
let hasContent = false;
let currentSampleIdx = null, currentPos = 0, currentTotal = 0;
let currentTruth = null, showTruth = true;
let lastPred = { base: '', pers: '', changed: false, active: false };
let predictTimer = null, toastTimer = null;
let sessionStats = new Map(); // sample_idx -> {baseOk, persOk}
let hasWriters = false;

const PREF_KEY = 'glyph.prefs.v1';
function loadPrefs() {
  try { return JSON.parse(localStorage.getItem(PREF_KEY) || '{}') || {}; }
  catch (_) { return {}; }
}
function savePrefs(patch) {
  try {
    const next = Object.assign(loadPrefs(), patch);
    localStorage.setItem(PREF_KEY, JSON.stringify(next));
  } catch (_) {}
}

function toast(msg, isErr = false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = isErr ? 'toast show err' : 'toast show';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.className = 'toast'; }, 2600);
}

function sizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = pad.getBoundingClientRect();
  const w = Math.max(320, Math.round(rect.width * dpr));
  const h = Math.max(150, Math.round(rect.height * dpr));
  if (pad.width !== w || pad.height !== h) {
    pad.width = w; pad.height = h;
    redrawCanvas();
  }
}

function redrawCanvas() {
  ctx.fillStyle = '#fffefb';
  ctx.fillRect(0, 0, pad.width, pad.height);
  if (loadedImgUrl) {
    const im = loadedImgUrl;
    const scale = Math.min((pad.width - 64) / im.width, (pad.height - 44) / im.height);
    const dw = im.width * scale, dh = im.height * scale;
    ctx.drawImage(im, (pad.width - dw) / 2, (pad.height - dh) / 2, dw, dh);
  }
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  ctx.strokeStyle = '#171512';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  for (const s of strokes) {
    if (!s.pts.length) continue;
    ctx.lineWidth = s.w * dpr;
    ctx.beginPath();
    ctx.moveTo(s.pts[0][0] * pad.width, s.pts[0][1] * pad.height);
    if (s.pts.length === 1) {
      ctx.lineTo(s.pts[0][0] * pad.width + 0.01, s.pts[0][1] * pad.height);
    } else {
      for (let i = 1; i < s.pts.length; i++) ctx.lineTo(s.pts[i][0] * pad.width, s.pts[i][1] * pad.height);
    }
    ctx.stroke();
  }
  hasContent = Boolean(loadedImgUrl) || strokes.length > 0;
  placeholder.classList.toggle('hidden', hasContent);
}

function normPt(e) {
  const r = pad.getBoundingClientRect();
  return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
}

function scheduleRead() {
  if (!document.getElementById('autoChk').checked) return;
  clearTimeout(predictTimer);
  predictTimer = setTimeout(() => { if (hasContent) predictCurrent(); }, 280);
}

pad.addEventListener('pointerdown', e => {
  if (mode === 'writer') setMode('draw', false);
  currentSampleIdx = null; currentTruth = null;
  document.getElementById('truthRow').style.display = 'none';
  pad.setPointerCapture(e.pointerId);
  activeStroke = { w: brushWidth, pts: [normPt(e)] };
  strokes.push(activeStroke);
  redrawCanvas();
});
pad.addEventListener('pointermove', e => {
  if (!activeStroke) return;
  activeStroke.pts.push(normPt(e));
  redrawCanvas();
});
window.addEventListener('pointerup', () => {
  if (!activeStroke) return;
  activeStroke = null;
  scheduleRead();
});

// Drag & drop / local image upload (never leaves browser until local POST to 127.0.0.1)
function loadLocalFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const reader = new FileReader();
  reader.onload = () => {
    const im = new Image();
    im.onload = () => {
      setMode('draw', false);
      strokes = []; loadedImgUrl = im; currentSampleIdx = null; currentTruth = null;
      document.getElementById('truthRow').style.display = 'none';
      redrawCanvas();
      predictCurrent();
    };
    im.src = reader.result;
  };
  reader.readAsDataURL(file);
}
canvasFrame.addEventListener('dragover', e => { e.preventDefault(); canvasFrame.classList.add('drag'); });
canvasFrame.addEventListener('dragleave', () => canvasFrame.classList.remove('drag'));
canvasFrame.addEventListener('drop', e => {
  e.preventDefault(); canvasFrame.classList.remove('drag');
  if (e.dataTransfer.files.length) loadLocalFile(e.dataTransfer.files[0]);
});
document.getElementById('uploadBtn').onclick = () => document.getElementById('fileInput').click();
document.getElementById('fileInput').onchange = e => { if (e.target.files.length) loadLocalFile(e.target.files[0]); e.target.value = ''; };

function resetPredictionUI() {
  lastPred = { base: '', pers: '', changed: false, active: false };
  document.getElementById('truthRow').style.display = 'none';
  document.getElementById('basePred').textContent = '—'; document.getElementById('basePred').classList.add('empty');
  document.getElementById('persPred').textContent = '—'; document.getElementById('persPred').classList.add('empty');
  document.getElementById('baseTag').textContent = 'Standard'; document.getElementById('baseTag').className = 'stamp';
  document.getElementById('persTag').textContent = 'Learning'; document.getElementById('persTag').className = 'stamp';
  document.getElementById('persCard').classList.remove('adapted');
  document.getElementById('stripWrap').style.display = 'none';
  document.getElementById('latencyBadge').textContent = '';
  document.getElementById('slices').innerHTML = '';
  document.getElementById('inspector').open = false;
}

// Mode switch
function setMode(next, shouldLoad = true) {
  mode = next;
  const tabDraw = document.getElementById('tabDraw');
  const tabWriter = document.getElementById('tabWriter');
  tabDraw.classList.toggle('active', next === 'draw');
  tabWriter.classList.toggle('active', next === 'writer');
  tabDraw.setAttribute('aria-selected', next === 'draw' ? 'true' : 'false');
  tabWriter.setAttribute('aria-selected', next === 'writer' ? 'true' : 'false');
  document.getElementById('writerBar').style.display = next === 'writer' ? 'flex' : 'none';
  document.getElementById('drawTools').style.display = next === 'draw' ? 'flex' : 'none';
  document.getElementById('writerHint').style.display = next === 'writer' ? 'inline' : 'none';
  document.getElementById('autoWrap').style.display = next === 'draw' ? 'inline-flex' : 'none';
  document.getElementById('trimWrap').style.display = next === 'draw' ? 'inline-flex' : 'none';
  document.getElementById('scoreboard').style.display = (next === 'writer' && sessionStats.size > 0) ? 'block' : 'none';
  if (next === 'draw' && shouldLoad) {
    strokes = []; loadedImgUrl = null; currentSampleIdx = null; currentTruth = null;
    document.getElementById('confirmText').value = '';
    resetPredictionUI();
    redrawCanvas();
  } else if (next === 'writer' && shouldLoad && hasWriters) {
    loadSample(currentPos || 0);
  }
  savePrefs({ mode: next });
}
document.getElementById('tabDraw').onclick = () => setMode('draw');
document.getElementById('tabWriter').onclick = () => setMode('writer');

// Brushes, Undo, Clear
function setBrushWidth(w) {
  brushWidth = Number(w);
  document.querySelectorAll('.brush-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.w) === brushWidth));
}
document.querySelectorAll('.brush-btn').forEach(btn => {
  btn.onclick = () => {
    setBrushWidth(btn.dataset.w);
    savePrefs({ brushWidth });
  };
});
document.getElementById('autoChk').onchange = e => savePrefs({ autoRead: e.target.checked });
document.getElementById('trimChk').onchange = e => savePrefs({ autoTrim: e.target.checked });
function undoStroke() {
  if (!strokes.length) return;
  strokes.pop(); redrawCanvas();
  if (hasContent) scheduleRead();
  else resetPredictionUI();
}
document.getElementById('undoBtn').onclick = undoStroke;
document.getElementById('clearBtn').onclick = () => {
  strokes = []; loadedImgUrl = null; currentSampleIdx = null; currentTruth = null;
  document.getElementById('confirmText').value = '';
  resetPredictionUI();
  redrawCanvas();
};

function renderScoreboard() {
  const el = document.getElementById('scoreboard');
  if (mode !== 'writer' || !sessionStats.size) { el.style.display = 'none'; return; }
  el.style.display = 'block';
  let b = 0, p = 0;
  for (const v of sessionStats.values()) { b += v.baseOk; p += v.persOk; }
  const n = sessionStats.size;
  document.getElementById('scBase').textContent = `${Math.round(100 * b / n)}%`;
  document.getElementById('scPers').textContent = `${Math.round(100 * p / n)}%`;
  document.getElementById('scTested').textContent = String(n);
}

function renderDiffWord(el, baseStr, persStr) {
  el.textContent = '';
  if (!persStr) {
    el.textContent = '∅';
    el.classList.add('empty');
    return;
  }
  el.classList.remove('empty');
  if (!baseStr || baseStr === persStr) {
    el.textContent = persStr;
    return;
  }
  const m = baseStr.length, n = persStr.length;
  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      dp[i][j] = baseStr[i] === persStr[j] ? 1 + dp[i + 1][j + 1] : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  let i = 0, j = 0;
  while (j < n) {
    if (i < m && baseStr[i] === persStr[j]) {
      el.appendChild(document.createTextNode(persStr[j]));
      i++; j++;
    } else if (i < m && dp[i + 1][j] >= dp[i][j + 1]) {
      i++;
    } else {
      const sp = document.createElement('span');
      sp.className = 'diff-chg';
      sp.textContent = persStr[j];
      el.appendChild(sp);
      j++;
    }
  }
}

function renderProfile(p) {
  const pill = document.getElementById('statusPill');
  pill.textContent = p.active ? 'Active' : 'Learning';
  pill.className = p.active ? 'stamp ok' : 'stamp';

  const slots = document.getElementById('calibSlots');
  const minN = Math.max(1, p.minimum || 5);
  slots.style.gridTemplateColumns = `repeat(${minN}, 1fr)`;
  slots.innerHTML = '';
  for (let i = 0; i < minN; i++) {
    const cell = document.createElement('div');
    cell.className = i < p.count ? (p.active ? 'calib-slot active' : 'calib-slot filled') : 'calib-slot';
    slots.appendChild(cell);
  }

  document.getElementById('progressText').textContent = p.active
    ? `Personalized (${p.count} saved)`
    : `${p.count} of ${minN} words learned`;
  document.getElementById('typeCount').textContent = `${p.unique_types} unique`;
  document.getElementById('stCount').textContent = String(p.count);
  document.getElementById('stNorm').textContent = p.film_norm.toFixed(3);
  document.getElementById('frameInfo').textContent = p.persistent ? 'Saved on this device' : 'Temporary session';
  document.getElementById('deviceLabel').textContent = 'ON-DEVICE · PRIVATE';
  document.getElementById('untrainedNotice').style.display = p.untrained ? 'block' : 'none';

  const h = document.getElementById('history');
  h.innerHTML = '';
  if (!p.examples.length) {
    h.innerHTML = '<div class="empty-state">Save <strong>5 words</strong> from one writer to personalize recognition. Remove any word anytime to completely undo its effect.</div>';
    return;
  }
  p.examples.forEach((ex, i) => {
    const row = document.createElement('div');
    row.className = 'ex-row';
    const idx = document.createElement('span'); idx.className = 'ex-idx'; idx.textContent = String(i + 1).padStart(2, '0');
    const img = document.createElement('img'); img.src = ex.png; img.alt = ex.text;
    const word = document.createElement('div'); word.className = 'word'; word.textContent = ex.text;
    const del = document.createElement('button'); del.className = 'ex-del'; del.textContent = '×'; del.title = 'Remove this word and undo its effect';
    del.setAttribute('aria-label', `Remove ${ex.text}`);
    del.onclick = async () => {
      const res = await fetch('/api/remove', {
        method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({id: ex.id})
      }).then(r => r.json());
      if (res.error) return toast(res.error, true);
      renderProfile(res.profile);
      toast(`Removed "${ex.text}"`);
      if (hasContent) predictCurrent();
    };
    row.append(idx, img, word, del);
    h.appendChild(row);
  });
}

function applyPersStatusTag() {
  const persTag = document.getElementById('persTag');
  if (lastPred.changed) { persTag.textContent = 'Changed'; persTag.className = 'stamp changed'; }
  else if (lastPred.active) { persTag.textContent = 'Active'; persTag.className = 'stamp ok'; }
  else { persTag.textContent = 'Learning'; persTag.className = 'stamp'; }
}

function renderTruth(truth, baseText, persText) {
  const row = document.getElementById('truthRow');
  const baseTag = document.getElementById('baseTag');
  const persTag = document.getElementById('persTag');
  if (truth === null) {
    row.style.display = 'none';
    baseTag.textContent = 'Standard'; baseTag.className = 'stamp';
    applyPersStatusTag();
    return;
  }
  row.style.display = 'flex';
  document.getElementById('truthVal').textContent = showTruth ? truth : '•••••';
  document.getElementById('revealBtn').textContent = showTruth ? 'Hide answer' : 'Show answer';
  if (showTruth) {
    const bOk = baseText === truth, pOk = persText === truth;
    baseTag.textContent = bOk ? 'Exact' : 'Miss'; baseTag.className = bOk ? 'stamp ok' : 'stamp miss';
    persTag.textContent = pOk ? (bOk ? 'Exact' : 'Fixed') : 'Miss'; persTag.className = pOk ? 'stamp ok' : 'stamp miss';
  } else {
    baseTag.textContent = 'Standard'; baseTag.className = 'stamp';
    applyPersStatusTag();
  }
}

async function predictCurrent() {
  if (!hasContent) return toast('Draw a word or select a sample first.');
  const payload = currentSampleIdx !== null
    ? { sample_idx: currentSampleIdx }
    : { image: pad.toDataURL('image/png'), trim_margin: document.getElementById('trimChk').checked };
  const res = await fetch('/api/predict', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
  }).then(r => r.json());
  if (res.error) return toast(res.error, true);

  const bEl = document.getElementById('basePred');
  const pEl = document.getElementById('persPred');
  bEl.textContent = res.base_text || '∅'; bEl.classList.toggle('empty', !res.base_text);
  renderDiffWord(pEl, res.base_text, res.personal_text);

  const persCard = document.getElementById('persCard');
  lastPred = { base: res.base_text, pers: res.personal_text, changed: Boolean(res.changed), active: Boolean(res.profile.active) };
  persCard.classList.toggle('adapted', lastPred.changed);
  applyPersStatusTag();

  document.getElementById('stripImg').src = res.strip_png;
  document.getElementById('stripWrap').style.display = 'block';
  document.getElementById('latencyBadge').textContent = res.latency_ms ? `${res.latency_ms} ms` : '';

  const sl = document.getElementById('slices'); sl.innerHTML = '';
  for (const s of res.slices) {
    const d = document.createElement('div');
    d.className = s.blank ? 'slice blank' : 'slice char';
    const pct = Math.round(s.prob * 100);
    const ch = document.createElement('div'); ch.textContent = s.char;
    const bar = document.createElement('div'); bar.className = 'bar';
    const fill = document.createElement('i'); fill.style.width = `${pct}%`;
    bar.appendChild(fill);
    const pv = document.createElement('div'); pv.className = 'p'; pv.textContent = String(pct);
    d.append(ch, bar, pv);
    sl.appendChild(d);
  }

  currentTruth = res.truth;
  if (currentTruth !== null) {
    document.getElementById('confirmText').value = showTruth ? currentTruth : '';
    if (res.profile.active) {
      sessionStats.set(currentSampleIdx, {
        baseOk: res.base_text === currentTruth ? 1 : 0,
        persOk: res.personal_text === currentTruth ? 1 : 0,
      });
      renderScoreboard();
    }
  } else if (!document.activeElement || document.activeElement.id !== 'confirmText') {
    document.getElementById('confirmText').value = res.personal_text;
  }
  renderTruth(currentTruth, res.base_text, res.personal_text);
  renderProfile(res.profile);
}

async function loadSample(pos) {
  const w = document.getElementById('writerSel').value;
  const res = await fetch(`/api/sample?writer=${encodeURIComponent(w)}&pos=${pos}`).then(r => r.json());
  if (res.error) return toast(res.error, true);
  currentSampleIdx = res.sample_idx; currentPos = res.pos; currentTotal = res.total;
  strokes = [];
  const im = new Image();
  im.onload = () => {
    loadedImgUrl = im;
    redrawCanvas();
    document.getElementById('sampleInfo').textContent = `${res.pos + 1} / ${res.total}`;
    predictCurrent();
  };
  im.src = res.png;
}

document.getElementById('predictBtn').onclick = predictCurrent;
document.getElementById('prevBtn').onclick = () => loadSample(currentPos - 1 + currentTotal);
document.getElementById('nextBtn').onclick = () => loadSample(currentPos + 1);
document.getElementById('randBtn').onclick = () => loadSample(Math.floor(Math.random() * Math.max(1, currentTotal)));
document.getElementById('writerSel').onchange = () => {
  savePrefs({ writer: document.getElementById('writerSel').value });
  sessionStats.clear(); renderScoreboard(); loadSample(0);
};
document.getElementById('revealBtn').onclick = () => {
  showTruth = !showTruth;
  savePrefs({ showTruth });
  if (currentTruth !== null) {
    document.getElementById('confirmText').value = showTruth ? currentTruth : '';
  }
  renderTruth(currentTruth, lastPred.base, lastPred.pers);
};

document.getElementById('confirmForm').onsubmit = async e => {
  e.preventDefault();
  if (!hasContent) return toast('Draw a word or select a sample first.', true);
  const text = document.getElementById('confirmText').value.trim();
  if (!text) return toast('Enter the confirmed word first.', true);
  const payload = currentSampleIdx !== null
    ? { sample_idx: currentSampleIdx, text }
    : { image: pad.toDataURL('image/png'), text, trim_margin: document.getElementById('trimChk').checked };
  const res = await fetch('/api/confirm', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
  }).then(r => r.json());
  if (res.error) return toast(res.error, true);
  const justActivated = res.profile.active && res.profile.count === res.profile.minimum;
  renderProfile(res.profile);
  toast(justActivated ? `Personalization active (${res.profile.count} words)` : `Saved "${text}"`);
  if (currentSampleIdx !== null) predictCurrent();
};

document.getElementById('resetBtn').onclick = async () => {
  const res = await fetch('/api/reset', { method: 'POST' }).then(r => r.json());
  sessionStats.clear(); renderScoreboard();
  renderProfile(res.profile);
  toast('Profile cleared');
  if (hasContent) predictCurrent();
};

async function switchModel(model, silent = false) {
  const res = await fetch('/api/model', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ model })
  }).then(r => r.json());
  if (res.error) { if (!silent) toast(res.error, true); return false; }
  sessionStats.clear(); renderScoreboard();
  renderProfile(res.profile);
  savePrefs({ model: res.profile.model });
  if (!silent) {
    const label = document.getElementById('modelSel').selectedOptions[0]?.textContent || 'model';
    toast(`Switched to ${label}`);
    if (hasContent) predictCurrent();
  }
  return true;
}

document.getElementById('modelSel').onchange = async () => {
  await switchModel(document.getElementById('modelSel').value, false);
};

window.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z' && mode === 'draw') { e.preventDefault(); undoStroke(); }
  if (mode === 'writer' && e.key === 'ArrowRight') loadSample(currentPos + 1);
  if (mode === 'writer' && e.key === 'ArrowLeft') loadSample(currentPos - 1 + currentTotal);
});
window.addEventListener('resize', sizeCanvas);

(async () => {
  sizeCanvas();
  const prefs = loadPrefs();
  if ([5, 9, 14].includes(Number(prefs.brushWidth))) setBrushWidth(prefs.brushWidth);
  if (typeof prefs.autoRead === 'boolean') document.getElementById('autoChk').checked = prefs.autoRead;
  if (typeof prefs.autoTrim === 'boolean') document.getElementById('trimChk').checked = prefs.autoTrim;
  if (typeof prefs.showTruth === 'boolean') showTruth = prefs.showTruth;

  const init = await fetch('/api/writers').then(r => r.json());
  const msel = document.getElementById('modelSel');
  const modelIds = init.profile.models.map(m => m.id);
  for (const m of init.profile.models) {
    const o = document.createElement('option');
    o.value = m.id; o.textContent = m.label;
    if (m.id === init.profile.model) o.selected = true;
    msel.appendChild(o);
  }
  renderProfile(init.profile);
  if (prefs.model && prefs.model !== init.profile.model && modelIds.includes(prefs.model)) {
    msel.value = prefs.model;
    await switchModel(prefs.model, true);
  }
  if (init.writers.length) {
    hasWriters = true;
    document.getElementById('tabWriter').style.display = 'inline-flex';
    const sel = document.getElementById('writerSel');
    for (const w of init.writers) {
      const o = document.createElement('option');
      o.value = w.id; o.textContent = `Writer ${w.id} (${w.count} words)`;
      sel.appendChild(o);
    }
    if (prefs.writer && init.writers.some(w => w.id === prefs.writer)) {
      sel.value = prefs.writer;
    }
    if (prefs.mode === 'writer') setMode('writer', true);
  }
})();
</script>
</body>
</html>
"""


def _strip_to_png_b64(arr: np.ndarray) -> str:
    buf = BytesIO()
    Image.fromarray((255 - arr).astype(np.uint8), mode="L").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_data_url(data_url: str) -> Image.Image:
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    with Image.open(BytesIO(base64.b64decode(payload))) as im:
        return im.copy()


def _slice_summary(logits: torch.Tensor) -> list[dict]:
    top_p, top_i = logits.softmax(-1).max(-1)
    return [
        dict(char="_" if i == 0 else ALPHABET[i - 1], prob=round(float(p), 3), blank=i == 0)
        for p, i in zip(top_p.tolist(), top_i.tolist())
    ]


class DemoState:
    def __init__(
        self,
        device: str | None = None,
        model_name: str | None = None,
        checkpoint: str | Path | None = None,
        root: Path | None = None,
        *,
        persistent: bool = True,
    ):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.rule = DEFAULT_RULE
        self.persistent = persistent
        self.base_root = Path(root) if root is not None else ROOT
        self.available: dict[str, tuple[str, Path | None]] = {}
        if checkpoint is not None:
            cp = Path(checkpoint)
            if not cp.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {cp}")
            self.available[cp.stem] = (f"{cp.stem} (custom checkpoint)", cp)
        for key, val in discover_models(self.base_root).items():
            if key not in self.available:
                self.available[key] = val
        if not self.available:
            self.available["preview"] = (
                "Preview mode (no model loaded)",
                None,
            )
        self.corpus = None
        self.writers: dict[str, list[int]] = {}
        corpus_prefix = self.base_root / "data" / "adaptation"
        if corpus_prefix.with_suffix(".csv").is_file() and corpus_prefix.with_suffix(".u8").is_file():
            self.corpus = LocalCorpus(corpus_prefix)
            self.writers = self.corpus.by_writer(min_words=20)
        self.writer_list = [dict(id=w, count=len(ids)) for w, ids in self.writers.items()]
        self._saved_pairs: list[tuple[np.ndarray, str]] = []
        default_name = model_name or next(iter(self.available))
        self.set_model(default_name)

    def _open_profile(self):
        if not self.persistent:
            return self.engine.create_profile("local_demo_user", limit=100, persistent=False)
        try:
            return self.engine.load_profile("local_demo_user")
        except FileNotFoundError:
            return self.engine.create_profile("local_demo_user", limit=100, persistent=True)

    def set_model(self, name: str) -> dict:
        if name not in self.available:
            raise ValueError(f"Unknown model: {name}")
        is_switch = hasattr(self, "profile")
        if is_switch:
            self._saved_pairs = [(e.image, e.text) for e in self.profile._examples.values()]
        self.model_name = name
        _, path = self.available[name]
        pdir = self.base_root / "profiles" / "demo" / name
        if path is None:
            self.untrained = True
            model, cfg = build_model("crnn_v2", seed=0)
            self.engine = GlyphEngine.from_model(
                model, arch="crnn_v2", model_config=cfg, identity="untrained_demo_crnn_v2_seed0",
                profile_dir=pdir, rule=self.rule, device=self.device,
            )
        else:
            self.untrained = False
            self.engine = GlyphEngine.load(path, profile_dir=pdir, rule=self.rule, device=self.device)
        self.profile = self._open_profile()
        if is_switch and self._saved_pairs and not self.profile._examples:
            for arr, text in self._saved_pairs:
                self.engine.learn_strip(self.profile, arr, text)
        return self.profile_info()

    def profile_info(self) -> dict:
        st = self.engine.statistics(self.profile)
        return dict(
            count=st["examples"],
            minimum=st["minimum"],
            active=st["active"],
            film_norm=round(st["film_norm"], 4),
            active_frames=st["active_frames"],
            unique_types=st["unique_types"],
            examples=[
                dict(id=eid, text=ex.text, width=int(ex.image.shape[1]), png=_strip_to_png_b64(ex.image))
                for eid, ex in self.profile._examples.items()
            ],
            device=self.device,
            model=self.model_name,
            untrained=self.untrained,
            persistent=self.persistent,
            models=[dict(id=k, label=v[0]) for k, v in self.available.items()],
        )

    def _prepare(self, payload: dict) -> tuple[np.ndarray, int | None]:
        idx = payload.get("sample_idx")
        if idx is not None:
            if self.corpus is None:
                raise ValueError("No local validation corpus installed")
            i = int(idx)
            return self.corpus.image(i), i
        im = _decode_data_url(payload["image"])
        if payload.get("trim_margin", False):
            im = trim_margin(im)
        return strip(im), None

    def predict(self, payload: dict) -> dict:
        t0 = time.perf_counter()
        arr, idx = self._prepare(payload)
        base_z = self.engine.recognizer.score([arr], None)[0]
        base_text = decode(base_z.argmax(-1).tolist())
        if self.profile._state.kind != "fixed":
            pers_z = self.engine.recognizer.score([arr], [self.profile._state])[0]
            pers_text = decode(pers_z.argmax(-1).tolist())
            slices = _slice_summary(pers_z)
        else:
            pers_text = base_text
            slices = _slice_summary(base_z)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return dict(
            base_text=base_text,
            personal_text=pers_text,
            changed=base_text != pers_text,
            strip_png=_strip_to_png_b64(arr),
            slices=slices,
            latency_ms=latency_ms,
            truth=self.corpus.rows[idx].text if (idx is not None and self.corpus is not None) else None,
            profile=self.profile_info(),
        )

    def confirm(self, payload: dict) -> dict:
        arr, _ = self._prepare(payload)
        eid = self.engine.learn_strip(self.profile, arr, (payload.get("text") or "").strip())
        return dict(id=eid, profile=self.profile_info())

    def remove(self, payload: dict) -> dict:
        self.engine.remove(self.profile, payload["id"])
        return dict(profile=self.profile_info())

    def reset(self) -> dict:
        self.engine.reset(self.profile)
        self._saved_pairs.clear()
        return dict(profile=self.profile_info())

    def sample(self, writer: str, pos: int) -> dict:
        if self.corpus is None:
            raise ValueError("No local validation corpus installed")
        ids = self.writers[writer]
        pos = pos % len(ids)
        idx = ids[pos]
        return dict(
            writer=writer, pos=pos, total=len(ids), sample_idx=idx,
            truth=self.corpus.rows[idx].text, png=_strip_to_png_b64(self.corpus.image(idx)),
        )


def make_handler(state: DemoState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/writers":
                return self._json(200, dict(writers=state.writer_list, profile=state.profile_info()))
            if parsed.path == "/api/sample":
                qs = parse_qs(parsed.query)
                try:
                    w = qs.get("writer", [state.writer_list[0]["id"]])[0]
                    return self._json(200, state.sample(w, int(qs.get("pos", ["0"])[0])))
                except Exception as exc:
                    return self._json(400, dict(error=str(exc)))
            return self._json(404, dict(error="Not found"))

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                if self.path == "/api/predict":
                    return self._json(200, state.predict(payload))
                if self.path == "/api/confirm":
                    return self._json(200, state.confirm(payload))
                if self.path == "/api/remove":
                    return self._json(200, state.remove(payload))
                if self.path == "/api/model":
                    return self._json(200, dict(profile=state.set_model(payload["model"])))
                if self.path == "/api/reset":
                    return self._json(200, state.reset())
                return self._json(404, dict(error="Not found"))
            except Exception as exc:
                return self._json(400, dict(error=str(exc)))

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--checkpoint", default=None, help="Path to a local .pt model checkpoint")
    p.add_argument("--ephemeral", action="store_true", help="Do not persist profile examples to profiles/demo/")
    args = p.parse_args()
    state = DemoState(
        device=args.device, model_name=args.model, checkpoint=args.checkpoint, persistent=not args.ephemeral
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    prof_label = "ephemeral in-memory" if args.ephemeral else "local persistent (profiles/demo/)"
    print(f"Glyph demo running locally at http://127.0.0.1:{args.port}", flush=True)
    print(f"Model: {state.model_name} | Device: {state.device} | Zero uploads | Profile: {prof_label}", flush=True)
    if state.untrained:
        print(
            "Notice: No trained .pt checkpoint found in artifacts/. Running with random weights "
            "(add a .pt to artifacts/, pass --checkpoint, or run `python -B glyph_core.py train`).",
            flush=True,
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
