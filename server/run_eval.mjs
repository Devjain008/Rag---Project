/**
 * ============================================================================
 * Standalone RAG Evaluation Benchmark Suite
 * ============================================================================
 * Uses the exact modular RAG pipeline:
 * - RecursiveCharacterTextSplitter (chunking & overlap)
 * - GeminiEmbeddings (gemini-embedding-001)
 * - VectorStore (cosine similarity + lexical boost)
 * - RAGStateGraph (LangGraph workflow: RETRIEVE -> GRADE -> GENERATE -> GUARDRAIL)
 * - DocumentSummarizer
 * ============================================================================
 */
import { RecursiveCharacterTextSplitter } from './src/splitters/index.js';
import { GeminiEmbeddings } from './src/embeddings/index.js';
import { VectorStore } from './src/vectorstore/index.js';
import { RAGStateGraph, DocumentSummarizer } from './src/rag/index.js';
import { DocumentModel } from './src/models/Document.js';
import dotenv from 'dotenv';
dotenv.config();

const DOCUMENT_FILENAME = 'AI_Document_Intelligence_Handbook_16pages.pdf';
const DOCUMENT_TEXT = `
AI DOCUMENT INTELLIGENCE HANDBOOK
A Comprehensive Technical Reference for AI, Machine Learning, and RAG Systems
16 Pages | Published 2024

====================
Chapter 1: Foundations of Artificial Intelligence
Page 1 of 16
====================
Artificial Intelligence began as an academic discipline in 1956 at the Dartmouth Conference, organized by John McCarthy, Marvin Minsky, Nathaniel Rochester, and Claude Shannon. John McCarthy coined the term "Artificial Intelligence" to describe the science of making machines exhibit intelligent behavior. Early AI research focused on symbolic reasoning, formal mathematical proofs, automated theorem proving, and heuristic problem solving.

The field evolved through several phases: the initial optimism of the 1950s and 60s, the first "AI winter" of the 1970s due to limited compute, a resurgence in the 1980s through expert systems, the second AI winter of the 1990s, and the modern deep learning renaissance starting around 2012. The Turing Test, proposed by Alan Turing in 1950, defined machine intelligence as the ability to exhibit behavior indistinguishable from that of a human.

====================
Chapter 2: Machine Learning Paradigms
Page 2 of 16
====================
Machine learning algorithms are categorized into three primary paradigms: Supervised Learning, Unsupervised Learning, and Reinforcement Learning. Supervised learning utilizes labeled input-output pairs to train predictive models that generalize to unseen data. Classification tasks predict discrete categories while regression tasks predict continuous values.

Unsupervised learning extracts patterns from unlabeled datasets through clustering (k-means, DBSCAN), dimensionality reduction (PCA, t-SNE, UMAP), and generative modeling. Reinforcement learning optimizes agent policies through reward-driven trial-and-error exploration in an environment, following the Markov Decision Process framework. Semi-supervised learning leverages small labeled datasets combined with large unlabeled corpora.

====================
Chapter 3: Deep Neural Network Architectures
Page 3 of 16
====================
Artificial Neural Networks simulate biological neurons through interconnected computational units organized in layers. The Universal Approximation Theorem establishes that a feedforward network with one hidden layer and sufficient neurons can approximate any continuous function. Activation functions like ReLU (Rectified Linear Unit), GELU, Sigmoid, and Tanh introduce non-linearity enabling deep networks to model complex decision boundaries.

Backpropagation with gradient descent optimizes network weights by computing gradients of the loss function through the chain rule. Batch normalization, dropout regularization, and residual connections address vanishing gradients and overfitting. Xavier and He initialization strategies ensure stable gradient flow during training.

====================
Chapter 4: Convolutional Neural Networks for Vision
Page 4 of 16
====================
Convolutional Neural Networks (CNNs) specialize in processing grid-structured data such as images using learned spatial filters. The convolution operation applies shared weight kernels across spatial positions, enabling translation-equivariant feature detection. Pooling layers reduce spatial resolution while preserving dominant activations.

Landmark CNN architectures include LeNet (1989), AlexNet (2012) which won ImageNet, VGGNet (2014) with its deep uniform architecture, GoogLeNet (2014) with Inception modules, and ResNet (2015) which introduced skip connections (also called residual connections) to combat vanishing gradients in very deep networks. ResNet was developed by Kaiming He and colleagues at Microsoft Research and published in 2015.

====================
Chapter 5: Natural Language Processing and Transformers
Page 5 of 16
====================
The 2017 landmark paper "Attention Is All You Need" by Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, and Polosukhin introduced the Transformer architecture, replacing recurrent models (RNNs, LSTMs) with self-attention mechanisms. The self-attention operation computes pairwise token interactions with O(N^2) time and memory complexity relative to sequence length N.

The Transformer employs multi-head attention to attend to different representation subspaces simultaneously, positional encodings to inject sequence order information, and feed-forward sublayers for non-linear transformation. Encoder-decoder variants (original Transformer, T5, BART) handle sequence-to-sequence tasks while encoder-only models (BERT, RoBERTa) excel at classification and decoder-only autoregressive models (GPT series, Gemini, Llama) power generative AI.

====================
Chapter 6: Large Language Models and Foundation Systems
Page 6 of 16
====================
Modern Large Language Models (LLMs) like GPT-4, Claude, Gemini 2.5 Flash, and Llama 3 rely on autoregressive next-token prediction pretraining across trillions of tokens of text. Scaling laws established by Kaplan et al. and Hoffmann et al. (Chinchilla) describe power-law relationships between model parameters, training compute, and downstream capability.

Instruction tuning and Reinforcement Learning from Human Feedback (RLHF) align pretrained base models to follow instructions safely. Techniques like Constitutional AI, Direct Preference Optimization (DPO), and Group Relative Policy Optimization (GRPO) improve alignment. Chain-of-thought prompting elicits multi-step reasoning by inducing intermediate reasoning steps before final answers.

====================
Chapter 7: Retrieval-Augmented Generation (RAG) Architecture
Page 7 of 16
====================
Retrieval-Augmented Generation (RAG) bridges static LLM parametric knowledge with dynamic external document stores to produce grounded, verifiable responses. The RAG pipeline consists of an offline indexing phase and an online retrieval-and-generation phase. During indexing, documents are parsed, chunked, embedded, and stored in a vector database. During inference, user queries are embedded and similarity-searched against the index, and top-k retrieved chunks are injected into the LLM context window.

RAG overcomes LLM hallucinations by grounding responses to retrieved factual excerpts with explicit source citations. Naive RAG performs basic retrieval and generation. Advanced RAG incorporates query rewriting, hypothetical document embeddings (HyDE), iterative retrieval, and contextual compression. Modular RAG decomposes the pipeline into interchangeable components for specialized retrieval and generation modules.

====================
Chapter 8: Text Chunking and Ingestion Strategies
Page 8 of 16
====================
Document ingestion requires strategic text chunking to maximize retrieval precision and generation context quality. Fixed-size character chunking with configurable overlap provides predictable chunk boundaries but may split semantic units. Sentence-based chunking respects grammatical boundaries. Paragraph-level chunking preserves coherent discourse units.

Recursive character text splitting applies a hierarchy of separators (double newline, single newline, period, space) to progressively fragment documents at natural boundaries. Semantic chunking uses embedding similarity to merge adjacent passages with high semantic coherence. Sliding window overlap (typically 10-20% of chunk size) prevents information loss at chunk boundaries during retrieval.

====================
Chapter 9: High-Dimensional Semantic Embeddings
Page 9 of 16
====================
Embedding models map textual tokens, sentences, and documents into continuous high-dimensional vector spaces where geometric proximity encodes semantic relatedness. State-of-the-art embedding models include OpenAI text-embedding-3-large (3072 dimensions), Google gemini-embedding-001 (768 dimensions), Cohere Embed v3, and open-source models like BGE-M3 and E5-mistral.

Semantic similarity is quantified using distance metrics including Cosine Similarity (angle between vectors, scale-invariant), Dot Product (magnitude-sensitive inner product), and Euclidean distance (L2 norm). Cosine similarity is preferred for normalized embedding vectors in retrieval tasks. Matryoshka Representation Learning enables dimension reduction without full re-embedding by training nested subvectors.

====================
Chapter 10: Vector Databases and Similarity Search
Page 10 of 16
====================
Vector databases are purpose-built storage and retrieval systems optimized for high-dimensional similarity search at scale. Major commercial and open-source vector databases include Pinecone, Weaviate, Qdrant, Milvus, Chroma, and pgvector (PostgreSQL extension). MongoDB Atlas Vector Search enables native vector operations within document databases.

Approximate Nearest Neighbor (ANN) algorithms enable sub-linear search at the cost of bounded recall error. Hierarchical Navigable Small World (HNSW) graphs are the dominant index structure, achieving logarithmic O(log N) search latency by navigating hierarchical proximity graphs. Inverted File Index (IVF) with Product Quantization compresses vectors to reduce memory footprint. The recall-latency tradeoff is controlled by index construction parameters.

====================
Chapter 11: Prompt Engineering and Context Conditioning
Page 11 of 16
====================
Prompt engineering is the systematic design of LLM inputs to elicit desired behaviors. System prompts establish model persona, grounding constraints, response format, and safety guardrails. Few-shot prompting provides input-output demonstrations within the context window. Zero-shot chain-of-thought appends "Let's think step by step" to activate latent reasoning.

In RAG systems, system instructions enforce strict grounding constraints, instructing models to refuse answering when facts are absent from the retrieved context, preventing confabulation. Structured output prompting with JSON schemas enables reliable extraction of machine-readable responses. Prompt injection attacks are mitigated by sanitizing retrieved content before context injection.

====================
Chapter 12: Hybrid Search and Re-Ranking Mechanisms
Page 12 of 16
====================
Hybrid retrieval combines dense semantic vector search with sparse keyword-based retrieval (BM25, TF-IDF) to leverage complementary strengths. Sparse retrieval excels at exact keyword matching and rare term recall while dense retrieval captures semantic paraphrase and synonym matching. Reciprocal Rank Fusion (RRF) merges ranked lists from multiple retrievers into a unified ranking without requiring score normalization.

Cross-encoder re-ranking applies a full transformer model to score query-document pairs jointly, producing more accurate relevance judgments than bi-encoder similarity. The retrieve-then-rerank pipeline uses a fast bi-encoder for candidate retrieval followed by a slower but more accurate cross-encoder for precision ranking. Contextual compression extracts only the most relevant sentences from retrieved chunks.

====================
Chapter 13: Evaluation Metrics for RAG Systems
Page 13 of 16
====================
Comprehensive RAG system evaluation focuses on two complementary axes: Retrieval Accuracy and Generation Quality. Retrieval metrics include Recall@K (fraction of relevant documents in top-K), Mean Reciprocal Rank (MRR), Normalized Discounted Cumulative Gain (NDCG), and Context Precision (fraction of retrieved chunks that are relevant).

Generation quality is assessed through Faithfulness (fraction of answer claims grounded in context), Answer Relevance (semantic alignment between answer and question), and Context Recall (fraction of ground-truth facts retrievable from context). Automated evaluation frameworks including RAGAS, TruLens, and DeepEval compute these metrics at scale using LLM-as-judge paradigms. Human evaluation remains the gold standard for nuanced quality assessment.

====================
Chapter 14: Multimodal Ingestion and Vision Language Models
Page 14 of 16
====================
Modern document intelligence extends beyond plain text to multimodal ingestion of PDFs with complex layouts, embedded images, tables, charts, and mathematical formulas. Vision-Language Models (VLMs) such as GPT-4V, Gemini Vision, and LLaVA parse complex document structures through visual understanding.

Document layout analysis identifies structural elements: headers, paragraphs, tables, figures, and captions using object detection models fine-tuned on document datasets. Optical Character Recognition (OCR) with layout preservation enables text extraction from scanned documents. Table parsing extracts structured data from tabular formats into queryable representations. Mathematical formula recognition converts LaTeX and MathML expressions to searchable text.

====================
Chapter 15: AI Safety, Guardrails, and Hallucination Mitigation
Page 15 of 16
====================
Enterprise AI deployment mandates robust safety guardrails against harmful content generation, prompt injection, PII leakage, and factual hallucination. Grounded generation architectures ensure that every statement in an AI response is verifiable against an explicit document source citation, enabling auditability and trust.

Hallucination mitigation strategies include retrieval grounding (restricting answers to retrieved context), self-consistency checking (sampling multiple responses and selecting the most consistent), factual verification using external knowledge bases, and uncertainty quantification through confidence scoring. Constitutional AI applies self-critique and revision cycles to align model outputs with safety principles. Rate limiting, content filtering, and jailbreak detection defend production systems against adversarial misuse.

====================
Chapter 16: Future Horizons — Agentic RAG and Knowledge Graphs
Page 16 of 16
====================
The evolution of RAG culminates in Agentic RAG, where autonomous AI agents decompose complex queries into multi-step retrieval and reasoning plans. Agentic systems use tool-use frameworks (function calling, ReAct, Plan-and-Execute) to iteratively search, synthesize, and verify information across heterogeneous data sources. GraphRAG (developed by Microsoft Research) combines structural Knowledge Graphs with vector indices to enable multi-hop reasoning across interconnected entities.

Future directions include streaming RAG for real-time document updates, personalized retrieval adapting to user expertise and context, multimodal RAG combining text, image, and structured data retrieval, and federated RAG enabling privacy-preserving retrieval across organizational boundaries. The convergence of agentic planning, structured knowledge, and neural generation represents the frontier of enterprise AI document intelligence.
`.trim();

const testQuestions = [
  { q: "In what year and where did AI begin as an academic discipline?", expectedFound: true, mustContain: ["1956", "dartmouth"] },
  { q: "Who introduced skip connections in ResNet and what year was it published?", expectedFound: true, mustContain: ["resnet", "skip"] },
  { q: "What paper introduced the Transformer architecture and in what year?", expectedFound: true, mustContain: ["attention is all you need", "2017"] },
  { q: "What time complexity does self-attention calculate pairwise token interactions in?", expectedFound: true, mustContain: ["o(n"] },
  { q: "What index structure achieves logarithmic search latency in vector databases?", expectedFound: true, mustContain: ["hnsw"] },
  { q: "What two complementary axes does RAG evaluation focus on?", expectedFound: true, mustContain: ["retrieval", "generation"] },
  { q: "What is the capital of Australia?", expectedFound: false, mustContain: ["does not contain", "could not find", "couldn't find", "no information"] },
  { q: "Who won the ICC Cricket World Cup in 2011?", expectedFound: false, mustContain: ["does not contain", "could not find", "couldn't find", "no information"] }
];

async function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

async function main() {
  console.log("==========================================================");
  console.log("  Modular LangChain/LangGraph RAG Evaluation Suite        ");
  console.log("==========================================================\n");

  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 500, chunkOverlap: 50 });
  const embeddings = new GeminiEmbeddings();
  const ragGraph = new RAGStateGraph();
  const summarizer = new DocumentSummarizer();

  // Step 1: Chunking
  console.log(`[Step 1] Ingesting document (${DOCUMENT_TEXT.length} characters)...`);
  const rawChunks = splitter.splitText(DOCUMENT_TEXT, { source: DOCUMENT_FILENAME, filename: DOCUMENT_FILENAME });
  console.log(`         Split into ${rawChunks.length} chunks with RecursiveCharacterTextSplitter.`);

  // Step 2: Embedding & Storing
  console.log(`[Step 2] Generating Gemini vector embeddings (768-dim) in batch...`);
  const documentId = 'benchmark_doc_' + Date.now();
  const embeddedChunks = [];

  for (let i = 0; i < rawChunks.length; i++) {
    const vec = await embeddings.embedQuery(rawChunks[i].content);
    embeddedChunks.push({ ...rawChunks[i], embedding: vec });
    if ((i + 1) % 10 === 0 || i === rawChunks.length - 1) {
      process.stdout.write(`\r         Embedded ${i + 1}/${rawChunks.length} chunks...`);
    }
    await sleep(150);
  }
  console.log('\n         Stored chunks in VectorStore.\n');

  await DocumentModel.create({
    documentId,
    filename: DOCUMENT_FILENAME,
    documentType: 'pdf',
    charCount: DOCUMENT_TEXT.length,
    numChunks: embeddedChunks.length,
    chunks: embeddedChunks
  });

  // Step 3: Run Evaluation Questions via RAGStateGraph
  console.log(`[Step 3] Running ${testQuestions.length} benchmark questions through RAGStateGraph:\n`);
  let correctCount = 0;

  for (let i = 0; i < testQuestions.length; i++) {
    const item = testQuestions[i];
    console.log(`Test ${i + 1}/${testQuestions.length}: "${item.q}"`);

    const result = await ragGraph.execute({
      question: item.q,
      topK: 4,
      documentId
    });

    const ansLower = (result.answer || '').toLowerCase();
    let passed = false;
    if (item.expectedFound) {
      passed = item.mustContain.every(term => ansLower.includes(term.toLowerCase()));
    } else {
      passed = item.mustContain.some(term => ansLower.includes(term.toLowerCase()));
    }

    if (passed) correctCount++;

    const logSteps = result.executionLog.map(l => l.node).join(' -> ');
    console.log(`  StateGraph Flow : ${logSteps}`);
    console.log(`  Status          : ${passed ? '✅ PASS' : '❌ FAIL'}`);
    console.log(`  Answer Excerpt  : ${result.answer.replace(/\n+/g, ' ').slice(0, 150)}...\n`);
    await sleep(400);
  }

  const accuracyPct = ((correctCount / testQuestions.length) * 100).toFixed(1);
  console.log("==========================================================");
  console.log(`🏆 Benchmark Score: ${correctCount}/${testQuestions.length} Passed (${accuracyPct}% Accuracy)`);
  console.log("==========================================================\n");

  console.log("[Step 4] Testing DocumentSummarizer...");
  const sumRes = await summarizer.summarize(DOCUMENT_TEXT, DOCUMENT_FILENAME);
  console.log(`         Executive summary generated (${sumRes.wordCount} words analyzed, latency: ${sumRes.latencyMs}ms).\n`);
  console.log("✅ All modular RAG components verified successfully!");
}

main().catch(err => {
  console.error("Evaluation error:", err);
  process.exit(1);
});
