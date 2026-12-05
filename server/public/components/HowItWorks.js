import React, { useEffect, useState } from 'react';
import htm from 'htm';
import { ArrowRight } from 'lucide-react';
import { api } from '../lib/api.js';

const html = htm.bind(React.createElement);

const STEPS = [
  'Upload',
  'Split',
  'Embed',
  'Retrieve',
  'Answer with citations',
  'Check'
];

export function HowItWorks() {
  const [health, setHealth] = useState(null);
  const [evalResults, setEvalResults] = useState(null);

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => {});
    api.getEvalResults().then(d => {
      if (d?.available) setEvalResults(d.results);
    }).catch(() => {});
  }, []);

  return html`
    <div>
      <div class="page-header">
        <h1 class="page-title">How it works</h1>
        <p class="page-subtitle">Pipeline stages, active configuration, and retrieval benchmarks.</p>
      </div>

      <div class="panel" style=${{ marginBottom: '16px' }}>
        <div style=${{ fontWeight: 600, marginBottom: '12px' }}>Pipeline</div>
        <div style=${{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '8px' }}>
          ${STEPS.map((step, i) => html`
            <React.Fragment key=${step}>
              <span class="step-tag" style=${{ fontSize: '14px', padding: '4px 10px', color: 'var(--text-primary)' }}>
                ${step}
              </span>
              ${i < STEPS.length - 1 && html`<${ArrowRight} size=${14} strokeWidth=${1.75} style=${{ color: 'var(--text-secondary)' }} />`}
            </React.Fragment>
          `)}
        </div>
      </div>

      <div class="panel" style=${{ marginBottom: '16px' }}>
        <div style=${{ fontWeight: 600, marginBottom: '12px' }}>Active settings</div>
        <table class="data-table">
          <thead>
            <tr>
              <th>Setting</th>
              <th>Value</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Chunking</td>
              <td>RecursiveCharacterTextSplitter (chunkSize 500, overlap 50)</td>
            </tr>
            <tr>
              <td>Embedding model</td>
              <td>${health?.embeddingModel || 'gemini-embedding-001'} (768-dim)</td>
            </tr>
            <tr>
              <td>Generation model</td>
              <td>${health?.llm || 'gemini-3.5-flash-lite'}</td>
            </tr>
            <tr>
              <td>Upload limits</td>
              <td>Up to ${health?.maxFilesPerBatch ?? 10} files per batch, max ${health?.maxFileSizeMb ?? 20} MB each</td>
            </tr>
            <tr>
              <td>Retrieval</td>
              <td>Hybrid (Cosine vector + Okapi BM25 via RRF k=60, default topK 4)</td>
            </tr>
            <tr>
              <td>Storage backend</td>
              <td>${health?.database || 'loading...'} (${health?.indexedChunks ?? 0} chunks indexed)</td>
            </tr>
          </tbody>
        </table>
      </div>

      ${evalResults && html`
        <div class="panel">
          <div style=${{ fontWeight: 600, marginBottom: '4px' }}>Benchmark results</div>
          <p style=${{ color: 'var(--text-secondary)', fontSize: '14px', marginBottom: '12px' }}>
            Measured on ${evalResults.document} (${evalResults.numPages} pages, ${evalResults.datasetSize} questions, ${evalResults.embeddingProvider}).
          </p>
          <div style=${{ overflowX: 'auto' }}>
            <table class="data-table">
              <thead>
                <tr>
                  <th>Mode</th>
                  <th>Hit@1</th>
                  <th>Hit@5</th>
                  <th>MRR</th>
                  <th>nDCG@5</th>
                  <th>Refusal</th>
                </tr>
              </thead>
              <tbody>
                ${Object.entries(evalResults.modes || {}).map(([mode, m]) => html`
                  <tr key=${mode}>
                    <td style=${{ textTransform: 'capitalize', fontWeight: 500 }}>${mode}</td>
                    <td>${(m.hitAt1 * 100).toFixed(1)}%</td>
                    <td>${(m.hitAt5 * 100).toFixed(1)}%</td>
                    <td>${m.mrr.toFixed(3)}</td>
                    <td>${m.ndcgAt5.toFixed(3)}</td>
                    <td>${(m.refusalAccuracy * 100).toFixed(1)}%</td>
                  </tr>
                `)}
              </tbody>
            </table>
          </div>
        </div>
      `}
    </div>
  `;
}
