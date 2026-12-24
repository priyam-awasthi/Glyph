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
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
from threading import RLock
import time
from urllib.parse import parse_qs, urlparse
import urllib.request
import zlib

import numpy as np
from PIL import Image, ImageFilter

from glyph_core import (
    ALPHABET,
    CHAR_INDEX,
    CharRecognizer,
    DEFAULT_RULE,
    GlyphEngine,
    INDEX,
    LocalCorpus,
    ROOT,
    _atomic_write_json,
    _unpack_strip,
    _user_key,
    build_model,
    char_strip,
    ctc_rescore_ensemble,
    decode,
    discover_models,
    fingerprint,
    score_slant_tta,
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
    display: inline-flex;
    align-items: baseline;
    gap: 10px;
  }
  .beta-tag {
    font-family: var(--mono);
    font-size: 0.62rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--accent);
    border: 1px solid var(--accent);
    background: var(--accent-wash);
    padding: 2px 6px;
    transform: translateY(-4px);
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
  canvas {
    display: block;
    width: 100%;
    height: 196px;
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
    flex-wrap: wrap;
    padding: 14px 0;
    border-bottom: 1px solid var(--rule);
  }
  .learn-bar input { flex: 1; min-width: 180px; }
  @media (max-width: 560px) {
    .learn-bar input { flex: 1 1 100%; }
    .learn-bar button { flex: 1 1 0; }
  }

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
  .slices.match-cards {
    gap: 8px;
  }
  .slices.match-cards .slice {
    min-width: 68px;
    padding: 7px 10px;
    font-size: 1rem;
  }
  .slices.match-cards .slice .p {
    font-size: 0.68rem;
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
  .consent-bar {
    margin-top: 12px;
    padding: 9px 12px;
    border: 1px solid var(--rule-strong);
    background: var(--sheet);
    font-size: 0.78rem;
    line-height: 1.45;
    color: var(--ink-2);
  }
  .consent-bar label {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    cursor: pointer;
    user-select: none;
  }
  .consent-bar input {
    accent-color: var(--accent);
    margin: 2px 0 0;
    cursor: pointer;
  }
  .consent-bar.missing {
    border-color: var(--accent);
    background: var(--accent-wash);
    color: var(--ink);
  }

  /* Optional practice prompt row */
  .prompt-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 8px;
    font-size: 0.78rem;
    color: var(--ink-3);
  }
  .prompt-left { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .prompt-word {
    font-family: var(--mono);
    font-weight: 700;
    font-size: 0.86rem;
    color: var(--ink);
    border: 1px solid var(--rule);
    background: var(--sheet);
    padding: 1px 8px;
    cursor: pointer;
  }
  .prompt-word:hover { border-color: var(--ink); background: var(--tint); }

  button.confirm-yes {
    background: var(--ok-wash);
    color: var(--ok);
    border: 1px solid var(--ok);
    font-weight: 600;
    padding: 9px 14px;
  }
  button.confirm-yes:hover { background: var(--ok); color: var(--sheet); }

  /* Progress & attempt history ledger */
  .progress-section {
    margin-top: 24px;
    padding-top: 18px;
    border-top: 2px solid var(--rule-strong);
  }
  .prog-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }
  .prog-head h2 {
    margin: 0;
    font-family: var(--serif);
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.015em;
  }
  .prog-summary {
    display: grid;
    grid-template-columns: 1fr 1.6fr;
    gap: 24px;
    padding: 14px 0;
    border-top: 1px solid var(--rule);
    border-bottom: 1px solid var(--rule);
    align-items: center;
  }
  @media (max-width: 820px) { .prog-summary { grid-template-columns: 1fr; gap: 14px; } }
  .prog-kpis {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
  }
  .prog-kpis .kpi-v {
    margin-top: 2px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 1.28rem;
    font-weight: 600;
  }
  .prog-kpis .kpi-v.ok { color: var(--ok); }
  .prog-kpis .kpi-sub {
    font-family: var(--mono);
    font-size: 0.68rem;
    color: var(--ink-3);
    font-variant-numeric: tabular-nums;
  }
  .chart-wrap {
    position: relative;
    width: 100%;
    background: var(--sheet);
    border: 1px solid var(--rule);
    padding: 10px 12px 6px;
  }
  .chart-wrap svg { display: block; width: 100%; height: 96px; cursor: crosshair; }
  .chart-tip {
    position: absolute;
    top: 8px;
    right: 12px;
    font-family: var(--mono);
    font-size: 0.67rem;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    background: var(--tint);
    border: 1px solid var(--rule);
    padding: 2px 6px;
    pointer-events: none;
    display: none;
  }
  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { transition: none !important; animation: none !important; }
  }
  @media (pointer: coarse) {
    button, select, input[type="text"] { min-height: 40px; }
    .brush-btn, .link-btn { padding: 8px 10px; }
    .check-opt { min-height: 40px; padding: 0 4px; }
  }
  .chart-legend {
    display: flex;
    gap: 16px;
    align-items: center;
    font-family: var(--mono);
    font-size: 0.66rem;
    color: var(--ink-3);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 4px;
  }
  .leg-line { display: inline-block; width: 16px; height: 0; vertical-align: middle; margin-right: 5px; }
  .leg-base { border-top: 1.5px dashed var(--ink-3); }
  .leg-pers { border-top: 2px solid var(--accent); }
  .chart-empty {
    height: 92px;
    display: grid;
    place-items: center;
    font-size: 0.8rem;
    color: var(--ink-3);
    font-family: var(--serif);
    font-style: italic;
  }

  .attempts-wrap { margin-top: 10px; overflow-x: auto; }
  .attempts-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
  }
  .attempts-table th {
    text-align: left;
    font-family: var(--mono);
    font-size: 0.66rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-3);
    padding: 8px 8px 8px 0;
    border-bottom: 1px solid var(--rule-strong);
  }
  .attempts-table td {
    padding: 8px 8px 8px 0;
    border-bottom: 1px solid var(--rule-soft);
    vertical-align: middle;
  }
  .att-thumb {
    display: block;
    height: 26px;
    max-width: 96px;
    object-fit: contain;
    background: var(--sheet);
    border: 1px solid var(--rule-soft);
    padding: 2px 4px;
  }
  .att-mono { font-family: var(--mono); font-size: 0.86rem; }
  .att-empty { padding: 18px 0; color: var(--ink-3); font-size: 0.82rem; }
  .att-actions { display: flex; align-items: center; gap: 8px; justify-content: flex-end; }
  .edit-inline {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .edit-inline input {
    width: 112px;
    padding: 3px 6px;
    font-size: 0.82rem;
  }

  /* Flat proofreader toast */
  .toast {
    position: fixed;
    right: 24px;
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
      <h1>Glyph <span class="beta-tag" title="Actively developing — accuracy and features are still improving">Beta</span></h1>
      <p>Handwriting recognition that adapts to your writing</p>
    </div>
    <div class="masthead-meta">
      <select id="modelSel" aria-label="Recognition mode"></select>
    </div>
  </header>

  <div class="notice-strip" id="untrainedNotice" style="display:none;">
    No model file found in <code>artifacts/</code> — running in preview mode so you can explore the interface. Follow the README to add model weights for real handwriting recognition.
  </div>

  <div class="consent-bar" id="consentBar" style="display:none;">
    <label>
      <input type="checkbox" id="consentChk" />
      <span><strong>Upload permission:</strong> I agree to send my drawings to this demo server for recognition. My profile stays isolated to my browser session, is never logged, and can be deleted anytime.</span>
    </label>
  </div>

  <main class="workbench">
    <section class="bench-main">
      <div class="mode-bar">
        <div class="tabs" role="tablist">
          <button id="tabDraw" class="active" role="tab" aria-selected="true"><span class="tab-idx">01</span> Draw</button>
          <button id="tabWriter" role="tab" aria-selected="false" style="display:none;"><span class="tab-idx">02</span> Sample Writers</button>
        </div>
      </div>

      <div id="writerBar" class="writer-bar" style="display:none;">
        <select id="writerSel" aria-label="Sample writer"></select>
        <button id="prevBtn" title="Previous word (←)">←</button>
        <span class="counter-read" id="sampleInfo">0 / 0</span>
        <button id="nextBtn" title="Next word (→)">→</button>
        <button id="randBtn">Random</button>
      </div>

      <div class="prompt-row" id="promptBar">
        <div class="prompt-left">
          <div class="brush-seg" aria-label="Input type" style="padding-right:8px;">
            <button class="brush-btn active" id="kindWordBtn" type="button">Word</button>
            <button class="brush-btn" id="kindLetterBtn" type="button">Letter</button>
          </div>
          <span>Try:</span>
          <span class="prompt-word" id="promptWord" title="Click to swap practice prompt">hello</span>
          <button class="link-btn" id="shufflePromptBtn" type="button">Shuffle</button>
        </div>
        <span class="meta-line" id="kindHint" style="font-size:0.66rem;">Best on full words — mid-word guesses may look off</span>
      </div>

      <div class="canvas-frame" id="canvasFrame">
        <canvas id="pad" width="900" height="220"></canvas>
        <div class="guide-line guide-asc"></div>
        <div class="guide-line guide-mid"></div>
        <div class="guide-line guide-base"></div>
        <div class="canvas-placeholder" id="placeholder">Draw a word or letter here</div>
      </div>

      <div class="canvas-tools">
        <div class="tool-group" id="drawTools">
          <div class="brush-seg" aria-label="Pen weight">
            <button class="brush-btn" data-w="5">Fine</button>
            <button class="brush-btn active" data-w="7">Med</button>
            <button class="brush-btn" data-w="10.5">Bold</button>
          </div>
          <button class="link-btn" id="undoBtn" title="Undo stroke (⌘Z / Ctrl+Z)">Undo</button>
          <button class="link-btn" id="redoBtn" title="Redo stroke (⌘⇧Z / Ctrl+Y)" disabled>Redo</button>
          <button class="link-btn" id="clearBtn">Clear</button>
          <label class="check-opt" id="penOnlyWrap" style="display:none;" title="Ignore touch/palm events when using a stylus"><input type="checkbox" id="penOnlyChk" /> Pen only</label>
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
        <input type="text" id="confirmText" placeholder="Type the right word to correct Glyph" autocomplete="off" />
        <button type="submit" class="commit" id="submitBtn">Save &amp; learn</button>
      </form>

      <details class="inspector" id="inspector">
        <summary>
          <span class="sum-left" id="inspectorTitle">How it read this word</span>
          <span class="latency-read" id="latencyBadge"></span>
        </summary>
        <div class="inspector-body">
          <div class="eyebrow" style="margin-bottom:6px;">Cleaned image</div>
          <div class="strip-box" id="stripWrap" style="display:none;"><img id="stripImg" alt="cleaned handwriting image" /></div>
          <div class="eyebrow" id="slicesHeading" style="margin:4px 0 6px;">Letter-by-letter confidence</div>
          <div class="slices" id="slices"></div>
        </div>
      </details>
    </section>

    <aside class="bench-ledger">
      <div class="ledger-head">
        <h2 id="profileTitle">Your profile</h2>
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
        <div class="metric" title="Confirmed items currently saved in your profile">
          <div class="eyebrow" id="stCountLabel">Saved words</div>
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

      <div class="ledger-footer" style="justify-content:flex-end;">
        <button class="danger-link" id="resetBtn">Reset profile</button>
      </div>
    </aside>
  </main>

  <section class="progress-section" id="progressSection">
    <div class="prog-head">
      <h2>Previous drawings &amp; accuracy over time</h2>
      <div class="tool-group">
        <span class="meta-line" id="attemptCountMeta">0 recorded</span>
        <button class="danger-link" id="clearLogBtn" type="button">Clear history</button>
      </div>
    </div>

    <div class="prog-summary">
      <div class="prog-kpis">
        <div>
          <div class="eyebrow">Default</div>
          <div class="kpi-v" id="kpiBase">—</div>
          <div class="kpi-sub" id="kpiBaseSub">0 / 0 right</div>
        </div>
        <div>
          <div class="eyebrow">Personal</div>
          <div class="kpi-v ok" id="kpiPers">—</div>
          <div class="kpi-sub" id="kpiPersSub">0 / 0 right</div>
        </div>
        <div>
          <div class="eyebrow">Fixed</div>
          <div class="kpi-v" id="kpiFixed">0</div>
          <div class="kpi-sub">by learning</div>
        </div>
      </div>
      <div class="chart-wrap">
        <div class="chart-tip" id="chartTip"></div>
        <div id="chartArea"><div class="chart-empty">Confirm 2 or more drawings to see your accuracy curve.</div></div>
        <div class="chart-legend">
          <span><i class="leg-line leg-base"></i>Default ■</span>
          <span><i class="leg-line leg-pers"></i>Personalized ●</span>
          <span style="margin-left:auto;">Hover chart for details</span>
        </div>
      </div>
    </div>

    <div class="attempts-wrap" id="attemptsWrap">
      <div class="att-empty">Your previous drawings and predictions will appear here as you confirm or correct them.</div>
    </div>
  </section>

  <div class="sr-only" id="liveAnnounce" aria-live="polite"></div>

  <footer class="colophon">
    <span id="colophonLeft">Visual recognition only · no autocorrect</span>
    <span>Keys: ⌘Z undo · ⌘⇧Z redo · ← / → next · Enter save</span>
  </footer>
</div>

<div class="toast" id="toast"></div>

<script>
const pad = document.getElementById('pad');
const ctx = pad.getContext('2d');
const placeholder = document.getElementById('placeholder');
const canvasFrame = document.getElementById('canvasFrame');

let mode = 'draw';
let inputKind = 'word';
let brushWidth = 7;
let strokes = [];
let redoStack = [];
let activeStroke = null;
let penOnly = false;
let loadedImgUrl = null;
let hasContent = false;
let currentSampleIdx = null, currentPos = 0, currentTotal = 0;
let currentTruth = null, showTruth = true;
let lastPred = { base: '', pers: '', changed: false, active: false, stripPng: '' };
let predictTimer = null, toastTimer = null;
let sessionStats = new Map(); // sample_idx -> {baseOk, persOk}
let hasWriters = false;
let isHosted = false;
let attempts = [];

const WORD_PROMPTS = [
  'hello', 'world', 'water', 'coffee', 'morning', 'school', 'light', 'quick',
  'house', 'paper', 'write', 'music', 'smile', 'clock', 'green', 'night',
  'think', 'learn', 'happy', 'bridge', 'silver', 'garden', 'window', 'orange',
];
const LETTER_PROMPTS = ['A', 'B', 'e', 'g', 'h', 'm', 'q', 'R', 'S', 't', 'W', 'a'];
let promptIdx = 0;

const PREF_KEY = 'glyph.prefs.v1';
const CONSENT_KEY = 'glyph.consent.v1';
const ATTEMPTS_KEY = 'glyph.attempts.v1';
function attemptStore() {
  // Always keep previous drawings & predictions privately in the visitor's own browser.
  return localStorage;
}
function loadAttempts() {
  try {
    const raw = attemptStore().getItem(ATTEMPTS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.slice(-100) : [];
  } catch (_) { return []; }
}
function saveAttempts() {
  try {
    attemptStore().setItem(ATTEMPTS_KEY, JSON.stringify(attempts.slice(-100)));
  } catch (_) {}
}
function loadConsent() {
  try { return sessionStorage.getItem(CONSENT_KEY) === '1'; }
  catch (_) { return false; }
}
function saveConsent(v) {
  try {
    if (v) sessionStorage.setItem(CONSENT_KEY, '1');
    else sessionStorage.removeItem(CONSENT_KEY);
  } catch (_) {}
}
function hasUploadConsent() {
  if (!isHosted) return true;
  const ok = Boolean(document.getElementById('consentChk').checked);
  if (!ok) {
    const bar = document.getElementById('consentBar');
    bar.classList.add('missing');
    toast('Check the upload permission box first.', true);
    document.getElementById('consentChk').focus();
  }
  return ok;
}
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
    const pts = s.pts;
    if (!pts.length) continue;
    ctx.lineWidth = s.w * dpr;
    ctx.beginPath();
    if (pts.length === 1) {
      const x = pts[0][0] * pad.width, y = pts[0][1] * pad.height;
      ctx.moveTo(x, y);
      ctx.lineTo(x + 0.01, y);
    } else if (pts.length === 2) {
      ctx.moveTo(pts[0][0] * pad.width, pts[0][1] * pad.height);
      ctx.lineTo(pts[1][0] * pad.width, pts[1][1] * pad.height);
    } else {
      ctx.moveTo(pts[0][0] * pad.width, pts[0][1] * pad.height);
      for (let i = 1; i < pts.length - 1; i++) {
        const cx = pts[i][0] * pad.width, cy = pts[i][1] * pad.height;
        const nx = (pts[i][0] + pts[i + 1][0]) * 0.5 * pad.width;
        const ny = (pts[i][1] + pts[i + 1][1]) * 0.5 * pad.height;
        ctx.quadraticCurveTo(cx, cy, nx, ny);
      }
      const last = pts[pts.length - 1];
      ctx.lineTo(last[0] * pad.width, last[1] * pad.height);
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
  if (e.pointerType === 'pen') {
    document.getElementById('penOnlyWrap').style.display = 'inline-flex';
  }
  if (penOnly && e.pointerType === 'touch') return;
  if (mode === 'writer') setMode('draw', false);
  currentSampleIdx = null; currentTruth = null;
  document.getElementById('truthRow').style.display = 'none';
  pad.setPointerCapture(e.pointerId);
  redoStack = [];
  activeStroke = { w: brushWidth, pts: [normPt(e)] };
  strokes.push(activeStroke);
  updateUndoRedo();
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

function resetPredictionUI() {
  lastPred = { base: '', pers: '', changed: false, active: false, stripPng: '' };
  document.getElementById('truthRow').style.display = 'none';
  document.getElementById('confirmText').value = '';
  document.getElementById('basePred').textContent = '—'; document.getElementById('basePred').classList.add('empty');
  document.getElementById('persPred').textContent = '—'; document.getElementById('persPred').classList.add('empty');
  const isAct = Boolean(lastProfileObj && lastProfileObj.active);
  document.getElementById('baseTag').textContent = 'Standard'; document.getElementById('baseTag').className = 'stamp';
  document.getElementById('persTag').textContent = isAct ? 'Active' : 'Learning';
  document.getElementById('persTag').className = isAct ? 'stamp ok' : 'stamp';
  document.getElementById('persCard').classList.remove('adapted');
  document.getElementById('stripWrap').style.display = 'none';
  document.getElementById('latencyBadge').textContent = '';
  document.getElementById('slices').innerHTML = '';
  document.getElementById('inspector').open = false;
  updateConfirmButton();
}

function clearCanvasOnly() {
  strokes = []; redoStack = []; loadedImgUrl = null; currentSampleIdx = null; currentTruth = null;
  document.getElementById('confirmText').value = '';
  updateUndoRedo();
  resetPredictionUI();
  redrawCanvas();
}

function activePrompts() {
  return inputKind === 'letter' ? LETTER_PROMPTS : WORD_PROMPTS;
}
function shufflePrompt() {
  const list = activePrompts();
  promptIdx = (promptIdx + 1) % list.length;
  document.getElementById('promptWord').textContent = list[promptIdx];
}
function setInputKind(kind, reread = true) {
  inputKind = kind === 'letter' ? 'letter' : 'word';
  const wBtn = document.getElementById('kindWordBtn');
  const lBtn = document.getElementById('kindLetterBtn');
  wBtn.classList.toggle('active', inputKind === 'word');
  lBtn.classList.toggle('active', inputKind === 'letter');
  wBtn.setAttribute('aria-pressed', inputKind === 'word' ? 'true' : 'false');
  lBtn.setAttribute('aria-pressed', inputKind === 'letter' ? 'true' : 'false');
  document.getElementById('placeholder').textContent = inputKind === 'letter'
    ? 'Draw one letter or digit'
    : 'Draw a word here';
  document.getElementById('kindHint').textContent = inputKind === 'letter'
    ? 'Use Med or Bold for clearest reads'
    : 'Best on full words — mid-word guesses may look off';
  document.getElementById('confirmText').placeholder = (hasContent && lastPred.pers && currentSampleIdx === null)
    ? lastPred.pers
    : defaultConfirmPlaceholder();
  document.getElementById('inspectorTitle').textContent = inputKind === 'letter'
    ? 'How it read this letter'
    : 'How it read this word';
  document.getElementById('slicesHeading').textContent = inputKind === 'letter'
    ? 'Top matches'
    : 'Letter-by-letter confidence';
  promptIdx = 0;
  document.getElementById('promptWord').textContent = activePrompts()[0];
  savePrefs({ inputKind });
  if (lastProfileObj) renderProfile(lastProfileObj);
  if (reread && hasContent && currentSampleIdx === null) predictCurrent();
}
document.getElementById('kindWordBtn').onclick = () => setInputKind('word');
document.getElementById('kindLetterBtn').onclick = () => setInputKind('letter');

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
  document.getElementById('promptBar').style.display = next === 'draw' ? 'flex' : 'none';
  document.getElementById('drawTools').style.display = next === 'draw' ? 'flex' : 'none';
  document.getElementById('writerHint').style.display = next === 'writer' ? 'inline' : 'none';
  document.getElementById('autoWrap').style.display = next === 'draw' ? 'inline-flex' : 'none';
  document.getElementById('trimWrap').style.display = next === 'draw' ? 'inline-flex' : 'none';
  document.getElementById('scoreboard').style.display = (next === 'writer' && sessionStats.size > 0) ? 'block' : 'none';
  if (next === 'draw' && shouldLoad) {
    clearCanvasOnly();
  } else if (next === 'writer' && shouldLoad && hasWriters) {
    loadSample(currentPos || 0);
  }
  if (lastProfileObj) renderProfile(lastProfileObj);
  savePrefs({ mode: next });
}
document.getElementById('tabDraw').onclick = () => setMode('draw');
document.getElementById('tabWriter').onclick = () => setMode('writer');

// Brushes, Cursor preview, Undo/Redo, Clear
function updateBrushCursor() {
  const r = Math.max(2.5, Math.min(12, brushWidth * 0.55));
  const sz = Math.ceil((r + 2) * 2);
  const c = sz / 2;
  const svg = `<svg xmlns='http://www.w3.org/2000/svg' width='${sz}' height='${sz}'><circle cx='${c}' cy='${c}' r='${r}' fill='rgba(23,21,18,0.12)' stroke='%23171512' stroke-width='1.1'/></svg>`;
  pad.style.cursor = `url("data:image/svg+xml,${svg}") ${c} ${c}, crosshair`;
}
function updateUndoRedo() {
  document.getElementById('undoBtn').disabled = strokes.length === 0;
  document.getElementById('redoBtn').disabled = redoStack.length === 0;
}
function setBrushWidth(w) {
  const n = Number(w);
  brushWidth = (Number.isFinite(n) && n > 0) ? n : 7;
  document.querySelectorAll('.brush-btn[data-w]').forEach(b => {
    const on = Number(b.dataset.w) === brushWidth;
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  });
  updateBrushCursor();
}
document.querySelectorAll('.brush-btn[data-w]').forEach(btn => {
  btn.onclick = () => {
    setBrushWidth(btn.dataset.w);
    savePrefs({ brushWidth });
  };
});
document.getElementById('autoChk').onchange = e => savePrefs({ autoRead: e.target.checked });
document.getElementById('trimChk').onchange = e => savePrefs({ autoTrim: e.target.checked });
document.getElementById('penOnlyChk').onchange = e => { penOnly = e.target.checked; savePrefs({ penOnly }); };
function undoStroke() {
  if (!strokes.length) return;
  redoStack.push(strokes.pop());
  updateUndoRedo();
  redrawCanvas();
  if (hasContent) scheduleRead();
  else resetPredictionUI();
}
function redoStroke() {
  if (!redoStack.length) return;
  strokes.push(redoStack.pop());
  updateUndoRedo();
  redrawCanvas();
  if (hasContent) scheduleRead();
}
document.getElementById('undoBtn').onclick = undoStroke;
document.getElementById('redoBtn').onclick = redoStroke;
document.getElementById('clearBtn').onclick = clearCanvasOnly;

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

function editProfileWord(ex, wordEl, rowEl) {
  const inp = document.createElement('input');
  inp.type = 'text';
  inp.value = ex.text;
  inp.style.padding = '2px 5px';
  inp.style.fontSize = '0.82rem';
  const commit = async () => {
    const next = inp.value.trim();
    if (!next || next === ex.text) { renderProfile(lastProfileObj); return; }
    const res = await fetch('/api/correct', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ id: ex.id, text: next })
    }).then(r => r.json());
    if (res.error) { toast(res.error, true); renderProfile(lastProfileObj); return; }
    attempts.forEach(a => {
      if (a.savedExampleId === ex.id) {
        a.truth = next; a.baseOk = a.base === next; a.persOk = a.pers === next;
      }
    });
    saveAttempts();
    renderAttempts();
    renderProfile(res.profile);
    toast(`Corrected to "${next}"`);
    if (hasContent && (!isHosted || currentSampleIdx !== null)) predictCurrent();
  };
  inp.onkeydown = ev => {
    if (ev.key === 'Enter') { ev.preventDefault(); commit(); }
    if (ev.key === 'Escape') renderProfile(lastProfileObj);
  };
  inp.onblur = commit;
  wordEl.replaceWith(inp);
  inp.focus(); inp.select();
}

let lastProfileObj = null;
function activeProfileView(p) {
  if (mode === 'draw' && inputKind === 'letter' && p && p.char_profile && p.char_profile.available) {
    return { view: p.char_profile, noun: 'letter', plural: 'letters' };
  }
  return { view: p, noun: 'word', plural: 'words' };
}
function renderProfile(p) {
  lastProfileObj = p;
  const { view, noun, plural } = activeProfileView(p);
  document.getElementById('profileTitle').textContent = noun === 'letter' ? 'Your letter profile' : 'Your profile';
  document.getElementById('stCountLabel').textContent = `Saved ${plural}`;

  const pill = document.getElementById('statusPill');
  pill.textContent = view.active ? 'Active' : 'Learning';
  pill.className = view.active ? 'stamp ok' : 'stamp';

  const slots = document.getElementById('calibSlots');
  const minN = Math.max(1, view.minimum || (noun === 'letter' ? 3 : 5));
  slots.style.gridTemplateColumns = `repeat(${minN}, 1fr)`;
  slots.innerHTML = '';
  for (let i = 0; i < minN; i++) {
    const cell = document.createElement('div');
    cell.className = i < view.count ? (view.active ? 'calib-slot active' : 'calib-slot filled') : 'calib-slot';
    slots.appendChild(cell);
  }

  document.getElementById('progressText').textContent = view.active
    ? `Personalized (${view.count} saved)`
    : `${view.count} of ${minN} ${plural} learned`;
  document.getElementById('typeCount').textContent = `${view.unique_types} unique`;
  document.getElementById('stCount').textContent = String(view.count);
  document.getElementById('stNorm').textContent = view.film_norm.toFixed(3);
  isHosted = Boolean(p.hosted);
  document.getElementById('consentBar').style.display = isHosted ? 'block' : 'none';
  document.getElementById('resetBtn').textContent = isHosted ? 'Delete profile' : 'Reset profile';
  document.getElementById('colophonLeft').textContent = 'Visual recognition only · no autocorrect';
  document.getElementById('untrainedNotice').style.display = p.untrained ? 'block' : 'none';
  if (!hasContent) {
    document.getElementById('persTag').textContent = view.active ? 'Active' : 'Learning';
    document.getElementById('persTag').className = view.active ? 'stamp ok' : 'stamp';
  }

  const h = document.getElementById('history');
  h.innerHTML = '';
  if (!view.examples.length) {
    h.innerHTML = `<div class="empty-state">Save <strong>${minN} ${plural}</strong> from one writer to personalize recognition. Remove any ${noun} anytime to completely undo its effect.</div>`;
    return;
  }
  view.examples.forEach((ex, i) => {
    const row = document.createElement('div');
    row.className = 'ex-row';
    const idx = document.createElement('span'); idx.className = 'ex-idx'; idx.textContent = String(i + 1).padStart(2, '0');
    const img = document.createElement('img'); img.src = ex.png; img.alt = ex.text;
    const word = document.createElement('div'); word.className = 'word'; word.textContent = ex.text;
    word.title = 'Click to correct label';
    word.style.cursor = 'pointer';
    word.onclick = () => editProfileWord(ex, word, row);
    const del = document.createElement('button'); del.className = 'ex-del'; del.textContent = '×'; del.title = 'Remove this word and undo its effect';
    del.setAttribute('aria-label', `Remove ${ex.text}`);
    del.onclick = async () => {
      const res = await fetch('/api/remove', {
        method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({id: ex.id})
      }).then(r => r.json());
      if (res.error) return toast(res.error, true);
      renderProfile(res.profile);
      attempts.forEach(a => { if (a.savedExampleId === ex.id) a.savedExampleId = null; });
      saveAttempts();
      renderAttempts();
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

document.getElementById('shufflePromptBtn').onclick = shufflePrompt;
document.getElementById('promptWord').onclick = shufflePrompt;

function renderProgressChart() {
  const area = document.getElementById('chartArea');
  const tip = document.getElementById('chartTip');
  tip.style.display = 'none';
  const n = attempts.length;
  if (n < 2) {
    area.innerHTML = '<div class="chart-empty">Confirm 2 or more drawings to see your accuracy curve.</div>';
    return;
  }
  const W = 640, H = 96, pl = 34, pr = 12, pt = 10, pb = 14;
  const cw = W - pl - pr, ch = H - pt - pb;
  let bOk = 0, pOk = 0;
  const bPts = [], pPts = [], series = [];
  for (let i = 0; i < n; i++) {
    bOk += attempts[i].baseOk ? 1 : 0;
    pOk += attempts[i].persOk ? 1 : 0;
    const bp = Math.round(100 * bOk / (i + 1));
    const pp = Math.round(100 * pOk / (i + 1));
    const x = pl + (i / (n - 1)) * cw;
    const yb = pt + (1 - bOk / (i + 1)) * ch;
    const yp = pt + (1 - pOk / (i + 1)) * ch;
    bPts.push(`${x.toFixed(1)},${yb.toFixed(1)}`);
    pPts.push(`${x.toFixed(1)},${yp.toFixed(1)}`);
    series.push({ i: i + 1, x, yb, yp, bp, pp, truth: attempts[i].truth });
  }
  const lastS = series[series.length - 1];
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('role', 'img');
  svg.setAttribute('tabindex', '0');
  svg.setAttribute('aria-label', `Cumulative accuracy over ${n} drawings: Default ${lastS.bp}%, Personalized ${lastS.pp}%`);

  for (const pct of [0, 50, 100]) {
    const y = pt + (1 - pct / 100) * ch;
    const ln = document.createElementNS(ns, 'line');
    ln.setAttribute('x1', pl); ln.setAttribute('x2', W - pr);
    ln.setAttribute('y1', y); ln.setAttribute('y2', y);
    ln.setAttribute('stroke', '#dfd8ca'); ln.setAttribute('stroke-width', '1');
    svg.appendChild(ln);
    const tx = document.createElementNS(ns, 'text');
    tx.setAttribute('x', pl - 6); tx.setAttribute('y', y + 3);
    tx.setAttribute('text-anchor', 'end'); tx.setAttribute('fill', '#6e675c');
    tx.setAttribute('font-size', '9'); tx.setAttribute('font-family', 'ui-monospace, monospace');
    tx.textContent = `${pct}%`;
    svg.appendChild(tx);
  }
  // Dual-encoded lines: dashed + square endpoint (Default) vs solid + circle endpoint (Personalized)
  const bLine = document.createElementNS(ns, 'polyline');
  bLine.setAttribute('points', bPts.join(' '));
  bLine.setAttribute('fill', 'none'); bLine.setAttribute('stroke', '#575148');
  bLine.setAttribute('stroke-width', '1.6'); bLine.setAttribute('stroke-dasharray', '4 3');
  svg.appendChild(bLine);

  const pLine = document.createElementNS(ns, 'polyline');
  pLine.setAttribute('points', pPts.join(' '));
  pLine.setAttribute('fill', 'none'); pLine.setAttribute('stroke', '#b43426');
  pLine.setAttribute('stroke-width', '2.1');
  svg.appendChild(pLine);

  const bEnd = document.createElementNS(ns, 'rect');
  bEnd.setAttribute('x', (lastS.x - 3).toFixed(1)); bEnd.setAttribute('y', (lastS.yb - 3).toFixed(1));
  bEnd.setAttribute('width', '6'); bEnd.setAttribute('height', '6');
  bEnd.setAttribute('fill', '#575148');
  svg.appendChild(bEnd);

  const pEnd = document.createElementNS(ns, 'circle');
  pEnd.setAttribute('cx', lastS.x.toFixed(1)); pEnd.setAttribute('cy', lastS.yp.toFixed(1));
  pEnd.setAttribute('r', '3.6'); pEnd.setAttribute('fill', '#b43426');
  svg.appendChild(pEnd);

  // Interactive hover crosshair + nearest-point snap
  const guide = document.createElementNS(ns, 'line');
  guide.setAttribute('y1', pt); guide.setAttribute('y2', H - pb);
  guide.setAttribute('stroke', '#171512'); guide.setAttribute('stroke-width', '1');
  guide.setAttribute('stroke-opacity', '0.35'); guide.style.display = 'none';
  svg.appendChild(guide);
  const hDot = document.createElementNS(ns, 'circle');
  hDot.setAttribute('r', '4.2'); hDot.setAttribute('fill', '#fffefb');
  hDot.setAttribute('stroke', '#b43426'); hDot.setAttribute('stroke-width', '2');
  hDot.style.display = 'none';
  svg.appendChild(hDot);

  const showIdx = idx => {
    const d = series[Math.max(0, Math.min(n - 1, idx))];
    guide.setAttribute('x1', d.x); guide.setAttribute('x2', d.x); guide.style.display = '';
    hDot.setAttribute('cx', d.x); hDot.setAttribute('cy', d.yp); hDot.style.display = '';
    tip.textContent = `#${String(d.i).padStart(2, '0')} "${d.truth}" · Def ${d.bp}% · Pers ${d.pp}%`;
    tip.style.display = 'block';
  };
  let focusIdx = n - 1;
  svg.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect();
    const vx = ((ev.clientX - r.left) / r.width) * W;
    const ratio = Math.max(0, Math.min(1, (vx - pl) / cw));
    focusIdx = Math.round(ratio * (n - 1));
    showIdx(focusIdx);
  });
  svg.addEventListener('pointerleave', () => { guide.style.display = 'none'; hDot.style.display = 'none'; tip.style.display = 'none'; });
  svg.addEventListener('focus', () => showIdx(focusIdx));
  svg.addEventListener('blur', () => { guide.style.display = 'none'; hDot.style.display = 'none'; tip.style.display = 'none'; });
  svg.addEventListener('keydown', ev => {
    if (ev.key === 'ArrowRight') { ev.preventDefault(); focusIdx = Math.min(n - 1, focusIdx + 1); showIdx(focusIdx); }
    if (ev.key === 'ArrowLeft') { ev.preventDefault(); focusIdx = Math.max(0, focusIdx - 1); showIdx(focusIdx); }
  });

  area.innerHTML = '';
  area.appendChild(svg);
}

function renderAttempts() {
  const n = attempts.length;
  document.getElementById('attemptCountMeta').textContent = `${n} recorded`;
  let bOk = 0, pOk = 0, fixed = 0;
  for (const a of attempts) {
    if (a.baseOk) bOk++;
    if (a.persOk) pOk++;
    if (!a.baseOk && a.persOk) fixed++;
  }
  document.getElementById('kpiBase').textContent = n ? `${Math.round(100 * bOk / n)}%` : '—';
  document.getElementById('kpiBaseSub').textContent = `${bOk} / ${n} right`;
  document.getElementById('kpiPers').textContent = n ? `${Math.round(100 * pOk / n)}%` : '—';
  document.getElementById('kpiPersSub').textContent = `${pOk} / ${n} right`;
  document.getElementById('kpiFixed').textContent = String(fixed);
  renderProgressChart();

  const wrap = document.getElementById('attemptsWrap');
  wrap.innerHTML = '';
  if (!n) {
    wrap.innerHTML = '<div class="att-empty">Your previous drawings and predictions will appear here as you confirm or correct them.</div>';
    return;
  }
  const table = document.createElement('table');
  table.className = 'attempts-table';
  table.innerHTML = '<thead><tr><th>#</th><th>Drawing</th><th>Default</th><th>Personal</th><th>You wrote</th><th>Result</th><th style="text-align:right;">Edit</th></tr></thead>';
  const tbody = document.createElement('tbody');
  // Show newest first while preserving chronological numbering.
  for (let i = n - 1; i >= 0; i--) {
    const a = attempts[i];
    const tr = document.createElement('tr');
    const cIdx = document.createElement('td'); cIdx.className = 'ex-idx'; cIdx.textContent = String(i + 1).padStart(2, '0');
    const cImg = document.createElement('td');
    if (a.png) {
      const im = document.createElement('img'); im.className = 'att-thumb'; im.src = a.png; im.alt = a.truth;
      cImg.appendChild(im);
    }
    const cBase = document.createElement('td'); cBase.className = 'att-mono'; cBase.textContent = a.base || '∅';
    const cPers = document.createElement('td'); cPers.className = 'att-mono'; renderDiffWord(cPers, a.base, a.pers);
    const cTruth = document.createElement('td'); cTruth.className = 'att-mono'; cTruth.style.fontWeight = '600'; cTruth.textContent = a.truth;
    const cRes = document.createElement('td');
    const st = document.createElement('span');
    if (a.persOk && !a.baseOk) { st.className = 'stamp ok'; st.textContent = 'Fixed'; }
    else if (a.persOk) { st.className = 'stamp ok'; st.textContent = 'Exact'; }
    else { st.className = 'stamp miss'; st.textContent = 'Miss'; }
    cRes.appendChild(st);

    const cAct = document.createElement('td');
    const acts = document.createElement('div'); acts.className = 'att-actions';
    const editBtn = document.createElement('button'); editBtn.className = 'link-btn'; editBtn.type = 'button'; editBtn.textContent = 'Edit';
    editBtn.onclick = () => {
      editBtn.style.display = 'none';
      cTruth.innerHTML = '';
      const box = document.createElement('span'); box.className = 'edit-inline';
      const inp = document.createElement('input'); inp.type = 'text'; inp.value = a.truth;
      const saveB = document.createElement('button'); saveB.className = 'primary'; saveB.style.padding = '3px 8px'; saveB.style.fontSize = '0.72rem'; saveB.textContent = 'Save';
      const cancelB = document.createElement('button'); cancelB.className = 'link-btn'; cancelB.textContent = 'Cancel';
      cancelB.onclick = renderAttempts;
      const commitEdit = async () => {
        const next = inp.value.trim();
        if (!next) return;
        if (a.savedExampleId) {
          const r = await fetch('/api/correct', {
            method: 'POST', headers: {'Content-Type':'application/json'},
            body: JSON.stringify({ id: a.savedExampleId, text: next })
          }).then(x => x.json());
          if (r.error) return toast(r.error, true);
          renderProfile(r.profile);
        }
        a.truth = next;
        a.baseOk = a.base === next;
        a.persOk = a.pers === next;
        saveAttempts();
        renderAttempts();
        toast(`Updated to "${next}"`);
      };
      saveB.onclick = commitEdit;
      inp.onkeydown = ev => { if (ev.key === 'Enter') { ev.preventDefault(); commitEdit(); } if (ev.key === 'Escape') renderAttempts(); };
      box.append(inp, saveB, cancelB);
      cTruth.appendChild(box);
      inp.focus(); inp.select();
    };
    const delBtn = document.createElement('button'); delBtn.className = 'ex-del'; delBtn.type = 'button'; delBtn.textContent = '×'; delBtn.title = 'Remove entry and undo its effect';
    delBtn.onclick = async () => {
      if (a.savedExampleId) {
        const r = await fetch('/api/remove', {
          method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ id: a.savedExampleId })
        }).then(x => x.json());
        if (!r.error) renderProfile(r.profile);
      }
      attempts.splice(i, 1);
      saveAttempts();
      renderAttempts();
      toast('Removed entry');
    };
    acts.append(editBtn, delBtn);
    cAct.appendChild(acts);
    tr.append(cIdx, cImg, cBase, cPers, cTruth, cRes, cAct);
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(table);
}

document.getElementById('clearLogBtn').onclick = () => {
  attempts = [];
  saveAttempts();
  renderAttempts();
  toast('History cleared');
};

function defaultConfirmPlaceholder() {
  return inputKind === 'letter' ? 'Type the right letter or digit' : 'Type the right word to correct Glyph';
}
function updateConfirmButton() {
  const inp = document.getElementById('confirmText');
  const btn = document.getElementById('submitBtn');
  const typed = inp.value.trim();
  const hasPred = Boolean(lastPred.pers);
  if (hasContent && hasPred && !typed && currentSampleIdx === null) {
    btn.className = 'confirm-yes';
    btn.textContent = `Yes, "${lastPred.pers}"`;
  } else {
    btn.className = 'commit';
    btn.textContent = 'Save & learn';
  }
  if (currentSampleIdx === null) {
    inp.placeholder = (hasContent && hasPred) ? lastPred.pers : defaultConfirmPlaceholder();
  }
}

async function submitConfirmation(text) {
  if (!hasContent) return toast('Draw a word or select a sample first.', true);
  const clean = (text || '').trim();
  if (!clean) return toast('Enter the correct word first.', true);
  if (currentSampleIdx === null && !hasUploadConsent()) return;

  // Ensure we scored predict-before-confirm if Live read was unchecked.
  if (currentSampleIdx === null && !lastPred.stripPng) {
    await predictCurrent();
  }
  const snapBase = lastPred.base;
  const snapPers = lastPred.pers;
  const snapActive = lastPred.active;
  const snapPng = lastPred.stripPng;

  const payload = currentSampleIdx !== null
    ? { sample_idx: currentSampleIdx, text: clean }
    : {
        image: pad.toDataURL('image/png'),
        text: clean,
        trim_margin: document.getElementById('trimChk').checked,
        single_letter: inputKind === 'letter',
        consent: !isHosted || document.getElementById('consentChk').checked,
      };
  const res = await fetch('/api/confirm', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
  }).then(r => r.json());
  if (res.error) return toast(res.error, true);

  const activeView = (currentSampleIdx === null && inputKind === 'letter' && res.profile.char_profile && res.profile.char_profile.available)
    ? res.profile.char_profile
    : res.profile;
  const justActivated = activeView.active && activeView.count === activeView.minimum;
  if (currentSampleIdx === null) {
    attempts.push({
      ts: Date.now(),
      kind: inputKind,
      png: snapPng,
      base: snapBase,
      pers: snapPers,
      truth: clean,
      baseOk: snapBase === clean,
      persOk: snapPers === clean,
      activeAtPredict: snapActive,
      savedExampleId: res.id,
    });
    if (attempts.length > 100) attempts = attempts.slice(-100);
    saveAttempts();
    renderAttempts();
    clearCanvasOnly();
  }
  renderProfile(res.profile);
  const unitPlural = activeView === res.profile.char_profile ? 'letters' : 'words';
  toast(justActivated ? `Personalization active (${activeView.count} ${unitPlural})` : `Saved "${clean}"`);
  if (currentSampleIdx !== null) predictCurrent();
}

document.getElementById('confirmText').addEventListener('input', updateConfirmButton);
async function predictCurrent() {
  if (!hasContent) return toast('Draw a word or select a sample first.');
  if (currentSampleIdx === null && !hasUploadConsent()) return;
  const payload = currentSampleIdx !== null
    ? { sample_idx: currentSampleIdx }
    : {
        image: pad.toDataURL('image/png'),
        trim_margin: document.getElementById('trimChk').checked,
        single_letter: inputKind === 'letter',
        consent: !isHosted || document.getElementById('consentChk').checked,
      };
  const res = await fetch('/api/predict', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
  }).then(r => r.json());
  if (res.error) return toast(res.error, true);

  const bEl = document.getElementById('basePred');
  const pEl = document.getElementById('persPred');
  bEl.textContent = res.base_text || '∅'; bEl.classList.toggle('empty', !res.base_text);
  renderDiffWord(pEl, res.base_text, res.personal_text);

  const persCard = document.getElementById('persCard');
  const isLetterRes = res.mode_kind === 'letter';
  const activeView = (isLetterRes && res.profile.char_profile && res.profile.char_profile.available)
    ? res.profile.char_profile
    : res.profile;
  lastPred = { base: res.base_text, pers: res.personal_text, changed: Boolean(res.changed), active: Boolean(activeView.active), stripPng: res.strip_png || '' };
  persCard.classList.toggle('adapted', lastPred.changed);
  applyPersStatusTag();
  updateConfirmButton();
  document.getElementById('liveAnnounce').textContent = res.personal_text
    ? `Predicted ${res.personal_text}` : 'No text recognized';

  document.getElementById('stripImg').src = res.strip_png;
  document.getElementById('stripWrap').style.display = 'block';
  document.getElementById('latencyBadge').textContent = res.latency_ms ? `${res.latency_ms} ms` : '';
  document.getElementById('inspectorTitle').textContent = isLetterRes ? 'How it read this letter' : 'How it read this word';
  document.getElementById('slicesHeading').textContent = isLetterRes ? 'Top matches' : 'Letter-by-letter confidence';

  const sl = document.getElementById('slices');
  sl.innerHTML = '';
  sl.classList.toggle('match-cards', isLetterRes);
  for (const s of res.slices) {
    const d = document.createElement('div');
    d.className = s.blank ? 'slice blank' : 'slice char';
    const pct = Math.round(s.prob * 100);
    const ch = document.createElement('div'); ch.textContent = s.char;
    const bar = document.createElement('div'); bar.className = 'bar';
    const fill = document.createElement('i'); fill.style.width = `${pct}%`;
    bar.appendChild(fill);
    const pv = document.createElement('div'); pv.className = 'p'; pv.textContent = isLetterRes ? `${pct}%` : String(pct);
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
    document.getElementById('confirmText').value = '';
  }
  updateConfirmButton();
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
  const typed = document.getElementById('confirmText').value.trim();
  const val = typed || (currentSampleIdx === null ? lastPred.pers : '');
  await submitConfirmation(val);
};

document.getElementById('consentChk').onchange = e => {
  saveConsent(e.target.checked);
  if (e.target.checked) document.getElementById('consentBar').classList.remove('missing');
};

document.getElementById('resetBtn').onclick = async () => {
  const endpoint = isHosted ? '/api/delete_profile' : '/api/reset';
  const res = await fetch(endpoint, { method: 'POST' }).then(r => r.json());
  sessionStats.clear(); renderScoreboard();
  if (isHosted) {
    document.getElementById('consentChk').checked = false;
    saveConsent(false);
    attempts = [];
    saveAttempts();
  } else {
    attempts.forEach(a => { a.savedExampleId = null; });
    saveAttempts();
  }
  renderAttempts();
  renderProfile(res.profile);
  toast(isHosted ? 'Profile deleted' : 'Profile cleared');
  if (hasContent && (!isHosted || currentSampleIdx !== null)) predictCurrent();
  else if (isHosted && currentSampleIdx === null) resetPredictionUI();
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
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z' && mode === 'draw') {
    e.preventDefault();
    if (e.shiftKey) redoStroke();
    else undoStroke();
  }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y' && mode === 'draw') {
    e.preventDefault(); redoStroke();
  }
  if (mode === 'writer' && e.key === 'ArrowRight') loadSample(currentPos + 1);
  if (mode === 'writer' && e.key === 'ArrowLeft') loadSample(currentPos - 1 + currentTotal);
});
window.addEventListener('resize', sizeCanvas);

(async () => {
  sizeCanvas();
  updateBrushCursor();
  updateUndoRedo();
  const prefs = loadPrefs();
  const bw = Number(prefs.brushWidth);
  if ([5, 7, 10.5].includes(bw)) setBrushWidth(bw);
  else if (bw === 4) setBrushWidth(5);
  else if (bw === 6.5 || bw === 9) setBrushWidth(7);
  else if (bw === 10 || bw === 14) setBrushWidth(10.5);
  else setBrushWidth(7);
  if (prefs.inputKind === 'letter') setInputKind('letter', false);
  if (typeof prefs.autoRead === 'boolean') document.getElementById('autoChk').checked = prefs.autoRead;
  if (typeof prefs.autoTrim === 'boolean') document.getElementById('trimChk').checked = prefs.autoTrim;
  if (typeof prefs.penOnly === 'boolean') { penOnly = prefs.penOnly; document.getElementById('penOnlyChk').checked = penOnly; }
  if (typeof prefs.showTruth === 'boolean') showTruth = prefs.showTruth;
  document.getElementById('consentChk').checked = loadConsent();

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
  attempts = loadAttempts();
  renderAttempts();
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


_SINGLE_CHAR_SET = tuple(c for c in ALPHABET if c.isalnum())


def smart_trim(image: Image.Image, *, single_letter: bool = False) -> Image.Image:
    """Trim blank margins, gently thicken ultra-thin strokes, and pad single narrow glyphs."""
    im = image
    t = trim_margin(im)
    arr_chk = strip(t)
    inner = arr_chk[2:30, 4:-4] if arr_chk.shape[1] > 12 else arr_chk
    # Ultra-thin mouse/stylus lines wash out at 28px height; gently thicken only when very sparse.
    if float((inner > 40).mean()) < 0.12:
        t = trim_margin(im.filter(ImageFilter.MinFilter(3)))
    w, h = t.size
    if single_letter:
        px, py = round(h * 0.10), round(h * 0.45)
        out = Image.new("L", (w + 2 * px, h + 2 * py), 255)
        out.paste(t, (px, py))
        return out
    return t


def score_single_char_ctc(logits: torch.Tensor) -> str:
    """Exact single-character CTC log-likelihood ranking over letters and digits (no word hallucination)."""
    log_p = logits.log_softmax(-1).unsqueeze(1)
    t_len = torch.tensor([logits.shape[0]], dtype=torch.long)
    one = torch.tensor([1], dtype=torch.long)
    best_c, best_sc = "", -1e18
    for c in _SINGLE_CHAR_SET:
        sc = -float(torch.nn.functional.ctc_loss(
            log_p, torch.tensor([INDEX[c]], dtype=torch.long), t_len, one, blank=0, zero_infinity=True
        ))
        if sc > best_sc:
            best_sc, best_c = sc, c
    return best_c


def _slice_summary(logits: torch.Tensor) -> list[dict]:
    top_p, top_i = logits.softmax(-1).max(-1)
    return [
        dict(char="_" if i == 0 else ALPHABET[i - 1], prob=round(float(p), 3), blank=i == 0)
        for p, i in zip(top_p.tolist(), top_i.tolist())
    ]


DEFAULT_SID = "local_demo_user"
SESSION_COOKIE = "glyph_sid"
_SID_RE = re.compile(r"^[0-9a-f]{32}$")
MAX_BODY_BYTES = 6 * 1024 * 1024  # 6 MB upload cap

RELEASE_WEIGHTS_URL = "https://github.com/priyam-awasthi/Glyph/releases/download/v1.0/v2_iam_gnhk.pt"
RELEASE_WEIGHTS_SHA256 = "e0eaaf84ba23f078abfb2903c5845562a01c6fecf4cfe8fad2194219ad4c35db"
CHAR_WEIGHTS_URL = "https://github.com/priyam-awasthi/Glyph/releases/download/v1.0/charnet.pt"
CHAR_WEIGHTS_SHA256 = "4a1e7e86d1e654d1d577535a6a24ddfac488db910021afc6e42e1e537077f318"


def _fetch_verified(target: Path, url: str, expected_sha256: str) -> Path:
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    h = hashlib.sha256()
    print(f"Downloading model checkpoint to {target}...", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Glyph/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                out.write(chunk)
        digest = h.hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"Checkpoint SHA-256 mismatch: expected {expected_sha256}, got {digest}")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Verified SHA-256: {digest}", flush=True)
    return target


def ensure_default_checkpoint(
    dest: Path | None = None,
    url: str = RELEASE_WEIGHTS_URL,
    expected_sha256: str = RELEASE_WEIGHTS_SHA256,
) -> Path:
    """Download and SHA-256-verify the v1.0 word checkpoint (called only with --fetch-weights)."""
    target = Path(dest) if dest is not None else (ROOT / "artifacts" / "v2_iam_gnhk.pt")
    return _fetch_verified(target, url, expected_sha256)


def ensure_char_checkpoint(
    dest: Path | None = None,
    url: str = CHAR_WEIGHTS_URL,
    expected_sha256: str = CHAR_WEIGHTS_SHA256,
) -> Path | None:
    """Best-effort download of the v1.0 isolated-character checkpoint (falls back cleanly if absent)."""
    target = Path(dest) if dest is not None else (ROOT / "artifacts" / "charnet.pt")
    if target.is_file():
        return target
    try:
        return _fetch_verified(target, url, expected_sha256)
    except Exception as exc:
        print(f"Notice: optional charnet.pt unavailable ({exc}); Letter mode will use word-model fallback.", flush=True)
        return None


@dataclass
class _Session:
    sid: str
    model_name: str
    profiles: dict[str, object] = field(default_factory=dict)
    char_examples: OrderedDict[str, tuple[str, np.ndarray, torch.Tensor]] = field(default_factory=OrderedDict)
    char_loaded: bool = False


class DemoState:
    def __init__(
        self,
        device: str | None = None,
        model_name: str | None = None,
        checkpoint: str | Path | None = None,
        root: Path | None = None,
        *,
        persistent: bool | None = None,
        hosted: bool = False,
        max_sessions: int = 200,
    ):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.rule = DEFAULT_RULE
        self.hosted = hosted
        self.persistent = (not hosted) if persistent is None else persistent
        self.max_sessions = max(1, int(max_sessions))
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
            self.available["preview"] = ("Preview mode (no model loaded)", None)
        self.corpus = None
        self.writers: dict[str, list[int]] = {}
        corpus_prefix = self.base_root / "data" / "adaptation"
        if corpus_prefix.with_suffix(".csv").is_file() and corpus_prefix.with_suffix(".u8").is_file():
            self.corpus = LocalCorpus(corpus_prefix)
            self.writers = self.corpus.by_writer(min_words=20)
        self.writer_list = [dict(id=w, count=len(ids)) for w, ids in self.writers.items()]
        self.primary_model_name = next(iter(self.available))
        self.best_mode_enabled = self.available[self.primary_model_name][1] is not None
        self._model_weights = {"v2_iam_gnhk": 1.5, "v2_iam_extra": 1.2, "crnn410": 0.8}
        self._slants = (-0.12, 0.0, 0.12)
        if model_name is not None:
            if model_name != "best" and model_name not in self.available:
                raise ValueError(f"Unknown model: {model_name}")
            self.default_model_name = model_name
        else:
            self.default_model_name = "best" if self.best_mode_enabled else self.primary_model_name
        self._lock = RLock()
        self._engines: dict[str, tuple[GlyphEngine, bool]] = {}
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        char_ckpt = self.base_root / "artifacts" / "charnet.pt"
        self.char_rec: CharRecognizer | None = (
            CharRecognizer(char_ckpt, device=self.device) if char_ckpt.is_file() else None
        )
        self.char_profile_dir = self.base_root / "profiles" / "demo" / "charnet"
        self.char_limit = 100
        # Eagerly load default engine(s) so startup catches missing/bad weights immediately.
        if self.default_model_name == "best":
            for m in self.available:
                self._get_engine(m)
        else:
            self._get_engine(self.default_model_name)
        if not self.hosted:
            self._get_session(DEFAULT_SID)

    def _model_choices(self) -> list[dict]:
        choices = [dict(id=k, label=v[0]) for k, v in self.available.items()]
        if self.best_mode_enabled:
            choices.insert(0, dict(id="best", label="Best accuracy (Recommended)"))
        return choices

    def _ensure_session_profile(self, sess: _Session, name: str):
        eng, _ = self._get_engine(name)
        prof = sess.profiles.get(name)
        if prof is None:
            prof = self._open_profile(eng, sess.sid)
            sess.profiles[name] = prof
        return eng, prof

    def _get_engine(self, name: str) -> tuple[GlyphEngine, bool]:
        with self._lock:
            if name in self._engines:
                return self._engines[name]
            if name not in self.available:
                raise ValueError(f"Unknown model: {name}")
            _, path = self.available[name]
            pdir = self.base_root / "profiles" / "demo" / name
            if path is None:
                model, cfg = build_model("crnn_v2", seed=0)
                eng = GlyphEngine.from_model(
                    model, arch="crnn_v2", model_config=cfg, identity="untrained_demo_crnn_v2_seed0",
                    profile_dir=pdir, rule=self.rule, device=self.device,
                )
                entry = (eng, True)
            else:
                eng = GlyphEngine.load(path, profile_dir=pdir, rule=self.rule, device=self.device)
                entry = (eng, False)
            self._engines[name] = entry
            return entry

    def _open_profile(self, eng: GlyphEngine, sid: str):
        if not self.persistent:
            return eng.create_profile(sid, limit=100, persistent=False)
        try:
            return eng.load_profile(sid)
        except FileNotFoundError:
            return eng.create_profile(sid, limit=100, persistent=True)
        except ValueError:
            # Rule/version upgrade: safely migrate verified saved examples to the new rule hash.
            pfile = eng.path / f"{_user_key(sid)}.json"
            doc = json.loads(pfile.read_text())
            if doc.get("format") != GlyphEngine.FORMAT or doc.get("owner") != _user_key(sid):
                raise
            pairs = [(_unpack_strip(it), it["text"]) for it in doc.get("examples", [])]
            pfile.unlink(missing_ok=True)
            prof = eng.create_profile(sid, limit=int(doc.get("limit", 100)), persistent=True)
            for arr, text in pairs:
                eng.learn_strip(prof, arr, text)
            return prof

    def _evict_if_needed(self) -> None:
        while len(self._sessions) > self.max_sessions:
            _, old = self._sessions.popitem(last=False)
            for mname, prof in old.profiles.items():
                eng, _ = self._engines[mname]
                try:
                    eng.delete_profile(prof)
                except Exception:
                    pass

    def _get_session(self, sid: str | None = None) -> _Session:
        key = sid or DEFAULT_SID
        with self._lock:
            sess = self._sessions.get(key)
            if sess is not None:
                self._sessions.move_to_end(key)
                return sess
            sess = _Session(sid=key, model_name=self.default_model_name)
            if sess.model_name == "best":
                for m in self.available:
                    self._ensure_session_profile(sess, m)
            else:
                self._ensure_session_profile(sess, sess.model_name)
            self._sessions[key] = sess
            self._evict_if_needed()
            return sess

    def _active(self, sid: str | None = None) -> tuple[_Session, GlyphEngine, object, bool]:
        with self._lock:
            sess = self._get_session(sid)
            primary = self.primary_model_name if sess.model_name == "best" else sess.model_name
            eng, untrained = self._get_engine(primary)
            _, prof = self._ensure_session_profile(sess, primary)
            return sess, eng, prof, untrained

    # Backward-compatible single-user properties for local mode & existing callers.
    @property
    def model_name(self) -> str:
        return self._get_session(DEFAULT_SID).model_name

    @property
    def engine(self) -> GlyphEngine:
        return self._active(DEFAULT_SID)[1]

    @property
    def profile(self):
        return self._active(DEFAULT_SID)[2]

    @property
    def untrained(self) -> bool:
        return self._active(DEFAULT_SID)[3]

    @property
    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def set_model(self, name: str, sid: str | None = None) -> dict:
        if name != "best" and name not in self.available:
            raise ValueError(f"Unknown model: {name}")
        if name == "best" and not self.best_mode_enabled:
            raise ValueError("Best accuracy mode requires a trained checkpoint")
        with self._lock:
            sess, _, old_prof, _ = self._active(sid)
            old_model_name = sess.model_name
            saved_pairs = [(e.image, e.text) for e in old_prof._examples.values()]
            targets = list(self.available) if name == "best" else [name]
            for m in targets:
                new_eng, new_prof = self._ensure_session_profile(sess, m)
                if name != old_model_name and saved_pairs and not new_prof._examples:
                    for arr, text in saved_pairs:
                        new_eng.learn_strip(new_prof, arr, text)
            sess.model_name = name
            return self.profile_info(sess.sid)

    def _char_file(self, sid: str) -> Path:
        return self.char_profile_dir / f"{_user_key(sid)}.json"

    def _ensure_char_loaded(self, sess: _Session) -> None:
        if sess.char_loaded or self.char_rec is None:
            sess.char_loaded = True
            return
        sess.char_loaded = True
        if not self.persistent:
            return
        pfile = self._char_file(sess.sid)
        if not pfile.is_file() or pfile.is_symlink():
            return
        try:
            doc = json.loads(pfile.read_text())
            if doc.get("format") != "glyph-char-profile-1" or doc.get("owner") != _user_key(sess.sid):
                return
            for rec in doc.get("examples", [])[-self.char_limit :]:
                ch = rec.get("text", "")
                if len(ch) != 1 or ch not in CHAR_INDEX:
                    continue
                raw = zlib.decompress(base64.b64decode(rec["ink"], validate=True))
                if len(raw) != 28 * 28:
                    continue
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(28, 28).copy()
                eid = "ch_" + fingerprint(arr)[:16]
                if rec.get("id") != eid:
                    continue
                d = self.char_rec.char_evidence(arr, ch)
                sess.char_examples[eid] = (ch, arr, d)
        except Exception:
            sess.char_examples.clear()

    def _save_char_examples(self, sess: _Session) -> None:
        if not self.persistent or self.char_rec is None:
            return
        records = [
            dict(
                id=eid,
                text=ch,
                ink=base64.b64encode(zlib.compress(arr.tobytes(), 3)).decode("ascii"),
            )
            for eid, (ch, arr, _) in sess.char_examples.items()
        ]
        _atomic_write_json(
            self._char_file(sess.sid),
            dict(format="glyph-char-profile-1", owner=_user_key(sess.sid), limit=self.char_limit, examples=records),
        )

    def _char_code(self, sess: _Session) -> torch.Tensor | None:
        if self.char_rec is None:
            return None
        self._ensure_char_loaded(sess)
        if not sess.char_examples:
            return None
        return self.char_rec.build_code([d for _, _, d in sess.char_examples.values()])

    def _char_profile_summary(self, sess: _Session) -> dict:
        if self.char_rec is None:
            return dict(available=False, count=0, minimum=3, active=False, film_norm=0.0, unique_types=0, examples=[])
        self._ensure_char_loaded(sess)
        code = self._char_code(sess)
        return dict(
            available=True,
            count=len(sess.char_examples),
            minimum=self.char_rec.minimum,
            active=code is not None,
            film_norm=round(float(code.norm().item()) if code is not None else 0.0, 4),
            unique_types=len({ch for ch, _, _ in sess.char_examples.values()}),
            examples=[
                dict(id=eid, text=ch, width=28, png=_strip_to_png_b64(arr))
                for eid, (ch, arr, _) in sess.char_examples.items()
            ],
        )

    def profile_info(self, sid: str | None = None) -> dict:
        sess, eng, prof, untrained = self._active(sid)
        st = eng.statistics(prof)
        return dict(
            count=st["examples"],
            minimum=st["minimum"],
            active=st["active"],
            film_norm=round(st["film_norm"], 4),
            active_frames=st["active_frames"],
            unique_types=st["unique_types"],
            examples=[
                dict(id=eid, text=ex.text, width=int(ex.image.shape[1]), png=_strip_to_png_b64(ex.image))
                for eid, ex in prof._examples.items()
            ],
            char_profile=self._char_profile_summary(sess),
            device=self.device,
            model=sess.model_name,
            untrained=untrained,
            persistent=self.persistent,
            hosted=self.hosted,
            models=self._model_choices(),
        )

    def _check_consent(self, payload: dict, consent_header: bool = False) -> None:
        if self.hosted and payload.get("sample_idx") is None:
            if not (consent_header or payload.get("consent") is True):
                raise PermissionError("Upload consent required before sending handwriting to this server.")

    def _prepare(self, payload: dict) -> tuple[np.ndarray, int | None]:
        idx = payload.get("sample_idx")
        if idx is not None:
            if self.corpus is None:
                raise ValueError("No local validation corpus installed")
            i = int(idx)
            return self.corpus.image(i), i
        im = _decode_data_url(payload["image"])
        if payload.get("trim_margin", False):
            im = smart_trim(im, single_letter=bool(payload.get("single_letter", False))) if payload.get("smart_trim", True) else trim_margin(im)
        return strip(im), None

    def _score_best(self, sess: _Session, arr: np.ndarray, *, adapted: bool) -> tuple[str, torch.Tensor]:
        """CTC-rescored ensemble + mild slant TTA on primary model + beam-4 candidates on disagreement."""
        views: list[torch.Tensor] = []
        weights: list[float] = []
        primary_center = None
        for m in self.available:
            eng, prof = self._ensure_session_profile(sess, m)
            st = prof._state if (adapted and prof._state.kind != "fixed") else None
            w = self._model_weights.get(m, 1.0)
            if m == self.primary_model_name:
                tta = score_slant_tta(eng.recognizer, arr, st, self._slants)
                primary_center = tta[1]  # slant=0.0
                if len(self.available) > 1:
                    views.extend([tta[1], tta[0], tta[2]])
                    weights.extend([w, 0.4, 0.4])
                else:
                    views.extend([tta[1], tta[0], tta[2]])
                    weights.extend([1.0, 0.6, 0.6])
            else:
                views.append(eng.recognizer.score([arr], [st])[0])
                weights.append(w)
        text = ctc_rescore_ensemble(views, weights, beam_candidates=True, beam_size=4)
        return text, primary_center

    def predict(self, payload: dict, sid: str | None = None, *, consent_header: bool = False) -> dict:
        self._check_consent(payload, consent_header)
        t0 = time.perf_counter()
        idx = payload.get("sample_idx")
        single_letter = bool(payload.get("single_letter", False)) and idx is None
        sess, eng, prof, _ = self._active(sid)
        if single_letter and self.char_rec is not None:
            im = _decode_data_url(payload["image"])
            char_arr = char_strip(im)
            base_top = self.char_rec.predict(char_arr, code=None, topk=3)
            code = self._char_code(sess)
            pers_top = self.char_rec.predict(char_arr, code=code, topk=3) if code is not None else base_top
            base_text = base_top[0][0]
            pers_text = pers_top[0][0]
            slices = [dict(char=ch, prob=round(prob, 3), blank=False) for ch, prob in pers_top]
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return dict(
                base_text=base_text,
                personal_text=pers_text,
                changed=base_text != pers_text,
                strip_png=_strip_to_png_b64(char_arr),
                slices=slices,
                latency_ms=latency_ms,
                truth=None,
                mode_kind="letter",
                profile=self.profile_info(sess.sid),
            )
        arr, idx = self._prepare(payload)
        if single_letter:
            # Fallback when charnet.pt is not installed (fresh clone).
            base_z = eng.recognizer.score([arr], None)[0]
            base_text = score_single_char_ctc(base_z)
            if prof._state.kind != "fixed":
                pers_z = eng.recognizer.score([arr], [prof._state])[0]
                pers_text = score_single_char_ctc(pers_z)
                slices = _slice_summary(pers_z)
            else:
                pers_text = base_text
                slices = _slice_summary(base_z)
        elif sess.model_name == "best":
            base_text, base_z = self._score_best(sess, arr, adapted=False)
            if prof._state.kind != "fixed":
                pers_text, pers_z = self._score_best(sess, arr, adapted=True)
                slices = _slice_summary(pers_z)
            else:
                pers_text = base_text
                slices = _slice_summary(base_z)
        else:
            base_z = eng.recognizer.score([arr], None)[0]
            base_text = decode(base_z.argmax(-1).tolist())
            if prof._state.kind != "fixed":
                pers_z = eng.recognizer.score([arr], [prof._state])[0]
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
            mode_kind="letter" if single_letter else "word",
            profile=self.profile_info(sess.sid),
        )

    def _sync_targets(self, sess: _Session) -> list[str]:
        return list(self.available) if sess.model_name == "best" else [sess.model_name]

    def confirm(self, payload: dict, sid: str | None = None, *, consent_header: bool = False) -> dict:
        self._check_consent(payload, consent_header)
        clean = (payload.get("text") or "").strip()
        single_letter = bool(payload.get("single_letter", False)) and payload.get("sample_idx") is None
        if single_letter and self.char_rec is not None:
            if len(clean) != 1 or clean not in CHAR_INDEX:
                raise ValueError("Enter a single letter or digit (a-z, A-Z, 0-9) in Letter mode.")
            char_arr = char_strip(_decode_data_url(payload["image"]))
            eid = "ch_" + fingerprint(char_arr)[:16]
            with self._lock:
                sess, _, _, _ = self._active(sid)
                self._ensure_char_loaded(sess)
                if eid in sess.char_examples:
                    if sess.char_examples[eid][0] != clean:
                        raise ValueError("Duplicate letter with a different label; edit the saved entry instead.")
                    return dict(id=eid, profile=self.profile_info(sess.sid))
                direction = self.char_rec.char_evidence(char_arr, clean)
                sess.char_examples[eid] = (clean, char_arr, direction)
                while len(sess.char_examples) > self.char_limit:
                    sess.char_examples.popitem(last=False)
                self._save_char_examples(sess)
                return dict(id=eid, profile=self.profile_info(sess.sid))
        arr, _ = self._prepare(payload)
        with self._lock:
            sess, _, _, _ = self._active(sid)
            eid = None
            for m in self._sync_targets(sess):
                eng, prof = self._ensure_session_profile(sess, m)
                cur_id = eng.learn_strip(prof, arr, clean)
                if m == self.primary_model_name or eid is None:
                    eid = cur_id
            return dict(id=eid, profile=self.profile_info(sess.sid))

    def remove(self, payload: dict, sid: str | None = None) -> dict:
        eid = payload["id"]
        with self._lock:
            sess, _, _, _ = self._active(sid)
            if isinstance(eid, str) and eid.startswith("ch_"):
                self._ensure_char_loaded(sess)
                if eid in sess.char_examples:
                    del sess.char_examples[eid]
                    self._save_char_examples(sess)
                return dict(profile=self.profile_info(sess.sid))
            for m in self._sync_targets(sess):
                eng, prof = self._ensure_session_profile(sess, m)
                if eid in prof._examples:
                    eng.remove(prof, eid)
            return dict(profile=self.profile_info(sess.sid))

    def correct(self, payload: dict, sid: str | None = None) -> dict:
        eid = payload["id"]
        new_text = (payload.get("text") or "").strip()
        with self._lock:
            sess, _, _, _ = self._active(sid)
            if isinstance(eid, str) and eid.startswith("ch_"):
                if len(new_text) != 1 or new_text not in CHAR_INDEX:
                    raise ValueError("Enter a single letter or digit (a-z, A-Z, 0-9).")
                self._ensure_char_loaded(sess)
                if eid not in sess.char_examples or self.char_rec is None:
                    raise ValueError("Saved letter not found.")
                _, arr, _ = sess.char_examples[eid]
                sess.char_examples[eid] = (new_text, arr, self.char_rec.char_evidence(arr, new_text))
                self._save_char_examples(sess)
                return dict(id=eid, text=new_text, profile=self.profile_info(sess.sid))
            for m in self._sync_targets(sess):
                eng, prof = self._ensure_session_profile(sess, m)
                if eid in prof._examples:
                    eng.correct(prof, eid, new_text)
            return dict(id=eid, text=new_text, profile=self.profile_info(sess.sid))

    def reset(self, sid: str | None = None) -> dict:
        with self._lock:
            sess, _, _, _ = self._active(sid)
            for m in self._sync_targets(sess):
                eng, prof = self._ensure_session_profile(sess, m)
                eng.reset(prof)
            sess.char_examples.clear()
            sess.char_loaded = True
            self._save_char_examples(sess)
            return dict(profile=self.profile_info(sess.sid))

    def delete_profile(self, sid: str | None = None) -> dict:
        key = sid or DEFAULT_SID
        with self._lock:
            old = self._sessions.pop(key, None)
            if old is not None:
                for mname, prof in old.profiles.items():
                    eng, _ = self._engines[mname]
                    try:
                        eng.delete_profile(prof)
                    except Exception:
                        pass
                old.char_examples.clear()
            if self.persistent:
                self._char_file(key).unlink(missing_ok=True)
            # Return an empty fresh summary without persisting anything.
            _, untrained = self._get_engine(self.primary_model_name)
            return dict(
                profile=dict(
                    count=0, minimum=self.rule.minimum, active=False, film_norm=0.0,
                    active_frames=0, unique_types=0, examples=[],
                    char_profile=dict(
                        available=self.char_rec is not None, count=0,
                        minimum=self.char_rec.minimum if self.char_rec is not None else 3,
                        active=False, film_norm=0.0, unique_types=0, examples=[],
                    ),
                    device=self.device,
                    model=self.default_model_name, untrained=untrained,
                    persistent=self.persistent, hosted=self.hosted,
                    models=self._model_choices(),
                )
            )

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
            pass  # Never log handwriting, inferred text, or session IDs.

        def _security_headers(self, *, api: bool = False):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if api:
                self.send_header("Cache-Control", "no-store")

        def _session_cookie(self, *, clear: bool = False) -> tuple[str | None, str | None]:
            if not state.hosted:
                return DEFAULT_SID, None
            is_https = self.headers.get("X-Forwarded-Proto") == "https"
            cookie_attrs = "HttpOnly; SameSite=None; Secure" if is_https else "HttpOnly; SameSite=Lax"
            if clear:
                return None, f"{SESSION_COOKIE}=; Path=/; {cookie_attrs}; Max-Age=0"
            raw = self.headers.get("Cookie", "")
            sid = None
            if raw:
                jar = SimpleCookie()
                try:
                    jar.load(raw)
                    m = jar.get(SESSION_COOKIE)
                    if m and _SID_RE.match(m.value):
                        sid = m.value
                except Exception:
                    sid = None
            if sid is not None:
                return sid, None
            sid = secrets.token_hex(16)
            return sid, f"{SESSION_COOKIE}={sid}; Path=/; {cookie_attrs}"

        def _json(self, code: int, obj: dict, set_cookie: str | None = None):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._security_headers(api=True)
            if set_cookie:
                self.send_header("Set-Cookie", set_cookie)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                return self._json(200, dict(ok=True, model=state.default_model_name, sessions=state.session_count, hosted=state.hosted))
            if parsed.path in ("/", "/index.html"):
                _, set_cookie = self._session_cookie()
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._security_headers(api=False)
                if set_cookie:
                    self.send_header("Set-Cookie", set_cookie)
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/writers":
                sid, set_cookie = self._session_cookie()
                return self._json(200, dict(writers=state.writer_list, profile=state.profile_info(sid)), set_cookie)
            if parsed.path == "/api/sample":
                qs = parse_qs(parsed.query)
                try:
                    w = qs.get("writer", [state.writer_list[0]["id"]])[0]
                    return self._json(200, state.sample(w, int(qs.get("pos", ["0"])[0])))
                except Exception as exc:
                    return self._json(400, dict(error=str(exc)))
            return self._json(404, dict(error="Not found"))

        def do_POST(self):
            sid, set_cookie = self._session_cookie()
            try:
                raw_len = int(self.headers.get("Content-Length", "0"))
                if raw_len < 0 or raw_len > MAX_BODY_BYTES:
                    return self._json(413, dict(error="Request payload too large (max 6 MB)."), set_cookie)
                payload = json.loads(self.rfile.read(raw_len).decode("utf-8")) if raw_len else {}
                consent_hdr = self.headers.get("X-Glyph-Consent") == "1"
                if self.path == "/api/predict":
                    return self._json(200, state.predict(payload, sid, consent_header=consent_hdr), set_cookie)
                if self.path == "/api/confirm":
                    return self._json(200, state.confirm(payload, sid, consent_header=consent_hdr), set_cookie)
                if self.path == "/api/correct":
                    return self._json(200, state.correct(payload, sid), set_cookie)
                if self.path == "/api/remove":
                    return self._json(200, state.remove(payload, sid), set_cookie)
                if self.path == "/api/model":
                    return self._json(200, dict(profile=state.set_model(payload["model"], sid)), set_cookie)
                if self.path == "/api/reset":
                    return self._json(200, state.reset(sid), set_cookie)
                if self.path == "/api/delete_profile":
                    _, clear_cookie = self._session_cookie(clear=True)
                    return self._json(200, state.delete_profile(sid), clear_cookie)
                return self._json(404, dict(error="Not found"), set_cookie)
            except PermissionError as exc:
                return self._json(403, dict(error=str(exc)), set_cookie)
            except Exception as exc:
                return self._json(400, dict(error=str(exc)), set_cookie)

    return Handler


def main():
    env_hosted = os.environ.get("GLYPH_HOSTED", "") in ("1", "true", "yes")
    env_fetch = os.environ.get("GLYPH_FETCH_WEIGHTS", "") in ("1", "true", "yes")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    p.add_argument("--device", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--checkpoint", default=None, help="Path to a local .pt model checkpoint")
    p.add_argument("--ephemeral", action="store_true", help="Do not persist profile examples to profiles/demo/")
    p.add_argument("--hosted", action="store_true", default=env_hosted, help="Enable isolated per-visitor sessions & opt-in upload consent")
    p.add_argument("--fetch-weights", action="store_true", default=env_fetch, help="Download SHA-256-verified v1.0 weights if artifacts/ is empty")
    p.add_argument("--max-sessions", type=int, default=200)
    args = p.parse_args()
    if args.fetch_weights and args.checkpoint is None:
        if not discover_models():
            ensure_default_checkpoint()
        ensure_char_checkpoint()
    persistent = False if (args.ephemeral or args.hosted) else True
    state = DemoState(
        device=args.device, model_name=args.model, checkpoint=args.checkpoint,
        persistent=persistent, hosted=args.hosted, max_sessions=args.max_sessions,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    mode_label = "hosted (isolated per-visitor sessions, opt-in consent)" if args.hosted else "local (zero uploads)"
    prof_label = "ephemeral in-memory" if not persistent else "local persistent (profiles/demo/)"
    print(f"Glyph demo running at http://{args.host}:{args.port}", flush=True)
    print(f"Mode: {mode_label} | Model: {state.default_model_name} | Device: {state.device} | Profile: {prof_label}", flush=True)
    if state.untrained:
        print(
            "Notice: No trained .pt checkpoint found in artifacts/. Running in preview mode "
            "(add a .pt to artifacts/, pass --checkpoint, or pass --fetch-weights).",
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
