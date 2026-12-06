import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const PAGES = [
  { page: 1, title: 'Lab 1: Process Creation and fork()', body: 'In POSIX operating systems, the fork() system call creates a child process by duplicating the calling process. The parent receives the child PID while the child receives 0.' },
  { page: 2, title: 'Lab 2: CPU Scheduling - SJF', body: 'Shortest Job First (SJF) schedules processes in ascending order of CPU burst length. For processes with burst times 6, 8, 7, and 3 ms arriving at t=0, the average waiting time under SJF is 7.0 ms (0 + 3 + 9 + 16) / 4.' },
  { page: 3, title: 'Lab 3: Page Replacement - Belady Anomaly', body: 'Belady\'s anomaly occurs in FIFO page replacement when increasing the number of allocated page frames unexpectedly increases the number of page faults. LRU and Optimal algorithms are stack algorithms and never suffer from Belady\'s anomaly.' },
  { page: 4, title: 'Lab 4: Thread Synchronization', body: 'Mutex locks enforce mutual exclusion on critical sections. Counting semaphores coordinate resource pools and producer-consumer bounded buffers.' },
  { page: 5, title: 'Lab 5: Deadlock Avoidance', body: 'The Banker algorithm checks whether granting a resource request leaves the system in a safe state where all processes can complete.' },
  { page: 6, title: 'Lab 6: Virtual Memory Paging', body: 'Page tables map virtual page numbers to physical frame numbers. A Translation Lookaside Buffer (TLB) caches recent translations in hardware.' },
  { page: 7, title: 'Lab 7: Kernel Error Codes', body: 'Diagnostic reference: ERR-4096 indicates a page-table allocation failure caused by exhausted contiguous kernel DMA memory (4096-byte frame alignment fault).' },
  { page: 8, title: 'Lab 8: File System Inodes', body: 'An inode stores file metadata including permissions, timestamps, size, and direct/indirect block pointers, separate from directory entry names.' }
];

function escapePdfText(str) {
  return str.replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)');
}

function wrapText(text, maxChars = 78) {
  const words = text.split(/\s+/);
  const lines = [];
  let cur = '';
  for (const w of words) {
    if ((cur + ' ' + w).trim().length <= maxChars) cur = (cur + ' ' + w).trim();
    else { if (cur) lines.push(cur); cur = w; }
  }
  if (cur) lines.push(cur);
  return lines;
}

export async function buildFixturePdf(outputPath = path.join(__dirname, 'OS_Lab_Manual_Test.pdf')) {
  const objects = [];
  // 1: Catalog, 2: Pages, 3: Font
  objects.push('1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n');

  const pageObjIds = [];
  const firstPageObjId = 4;
  for (let i = 0; i < PAGES.length; i++) {
    pageObjIds.push(firstPageObjId + i * 2);
  }
  objects.push(`2 0 obj\n<< /Type /Pages /Kids [${pageObjIds.map(id => `${id} 0 R`).join(' ')}] /Count ${PAGES.length} >>\nendobj\n`);
  objects.push('3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n');

  for (let i = 0; i < PAGES.length; i++) {
    const p = PAGES[i];
    const pageId = firstPageObjId + i * 2;
    const contentId = pageId + 1;

    const lines = [
      `OS Lab Manual | Page ${p.page} of ${PAGES.length}`,
      p.title,
      ...wrapText(p.body, 78)
    ];

    let streamBody = 'BT\n/F1 12 Tf\n50 760 Td\n18 TL\n';
    for (const line of lines) {
      streamBody += `(${escapePdfText(line)}) Tj T*\n`;
    }
    streamBody += 'ET\n';

    objects.push(`${pageId} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents ${contentId} 0 R >>\nendobj\n`);
    objects.push(`${contentId} 0 obj\n<< /Length ${Buffer.byteLength(streamBody, 'latin1')} >>\nstream\n${streamBody}endstream\nendobj\n`);
  }

  let pdf = '%PDF-1.4\n';
  const offsets = [0];
  for (const obj of objects) {
    offsets.push(Buffer.byteLength(pdf, 'latin1'));
    pdf += obj;
  }

  const xrefOffset = Buffer.byteLength(pdf, 'latin1');
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += '0000000000 65535 f \n';
  for (let i = 1; i <= objects.length; i++) {
    pdf += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`;
  }
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`;

  fs.writeFileSync(outputPath, pdf, 'latin1');
  return outputPath;
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url))) {
  buildFixturePdf().then(p => console.log('Generated fixture:', p));
}
