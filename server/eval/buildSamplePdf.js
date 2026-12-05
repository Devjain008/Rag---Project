import PDFDocument from 'pdfkit';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export const CHAPTERS = [
  {
    page: 1,
    title: 'Chapter 1: Foundations of Artificial Intelligence',
    body: 'Artificial Intelligence began as an academic discipline in 1956 at the Dartmouth Conference, organized by John McCarthy, Marvin Minsky, Nathaniel Rochester, and Claude Shannon. John McCarthy coined the term Artificial Intelligence. In 1950, Alan Turing proposed the Turing Test to evaluate machine intelligence.'
  },
  {
    page: 2,
    title: 'Chapter 2: Machine Learning Paradigms',
    body: 'Machine learning is divided into Supervised Learning, Unsupervised Learning, and Reinforcement Learning. Supervised learning trains on labeled input-output pairs for classification and regression. Unsupervised learning discovers patterns using clustering algorithms like k-means and DBSCAN, or dimensionality reduction like PCA and UMAP. Reinforcement learning optimizes agent policies via rewards in a Markov Decision Process.'
  },
  {
    page: 3,
    title: 'Chapter 3: Deep Neural Network Architectures',
    body: 'Artificial Neural Networks consist of interconnected layers of computational units. The Universal Approximation Theorem proves that a feedforward network with a single hidden layer can approximate any continuous function. Activation functions such as ReLU, GELU, Sigmoid, and Tanh introduce non-linearity. Backpropagation computes gradients using the chain rule, while Xavier and He initialization stabilize training.'
  },
  {
    page: 4,
    title: 'Chapter 4: Convolutional Neural Networks for Vision',
    body: 'Convolutional Neural Networks (CNNs) process grid-structured image data using shared spatial filters. Landmark architectures include LeNet (1989), AlexNet (2012), VGGNet (2014), GoogLeNet (2014), and ResNet (2015). ResNet was developed by Kaiming He and colleagues at Microsoft Research and introduced skip connections (residual connections) to solve vanishing gradients in deep networks.'
  },
  {
    page: 5,
    title: 'Chapter 5: Natural Language Processing and Transformers',
    body: 'The 2017 paper Attention Is All You Need by Vaswani et al. introduced the Transformer architecture, replacing recurrent networks (RNNs and LSTMs) with self-attention. Self-attention computes pairwise token interactions in O(N^2) time and memory complexity with respect to sequence length N. Multi-head attention attends to multiple representation subspaces in parallel, and positional encodings inject sequence order.'
  },
  {
    page: 6,
    title: 'Chapter 6: Large Language Models and Alignment',
    body: 'Modern Large Language Models (LLMs) such as GPT-4, Gemini 2.5 Flash, Claude, and Llama 3 are pretrained via autoregressive next-token prediction. Scaling laws by Kaplan et al. and Hoffmann et al. (Chinchilla) relate model parameters and compute to loss. Alignment methods include Instruction Tuning, RLHF (Reinforcement Learning from Human Feedback), and DPO (Direct Preference Optimization).'
  },
  {
    page: 7,
    title: 'Chapter 7: Retrieval-Augmented Generation (RAG)',
    body: 'Retrieval-Augmented Generation (RAG) combines parametric LLM weights with external non-parametric document retrieval to reduce hallucinations and provide verifiable citations. The offline indexing pipeline parses, chunks, embeds, and indexes documents. The online query pipeline retrieves top-k relevant passages and conditions the LLM prompt on those excerpts.'
  },
  {
    page: 8,
    title: 'Chapter 8: Text Chunking and Splitting Strategies',
    body: 'Effective chunking balances semantic completeness and retrieval granularity. RecursiveCharacterTextSplitter applies a hierarchy of separators (double newline, single newline, sentence period, space) to split at natural boundaries. Sliding-window chunk overlap (typically 10-20% of chunk size, such as 50 characters on a 500-character chunk) prevents losing facts split across boundaries.'
  },
  {
    page: 9,
    title: 'Chapter 9: Semantic Embeddings and Distance Metrics',
    body: 'Embedding models map text into dense vectors where geometric proximity reflects semantic similarity. Google gemini-embedding-001 produces 768-dimensional vectors, while OpenAI text-embedding-3-large produces 3072-dimensional vectors. Cosine similarity measures the angle between vectors and is scale-invariant, whereas Dot Product is magnitude-sensitive and L2 measures Euclidean distance.'
  },
  {
    page: 10,
    title: 'Chapter 10: Vector Databases and Approximate Nearest Neighbors',
    body: 'Vector databases such as MongoDB Atlas Vector Search, Qdrant, Pinecone, Milvus, Weaviate, and pgvector index high-dimensional vectors for fast retrieval. Approximate Nearest Neighbor (ANN) algorithms trade tiny recall loss for speed. HNSW (Hierarchical Navigable Small World) graphs achieve O(log N) search latency, while IVF-PQ compresses vectors using Inverted File Indexes and Product Quantization.'
  },
  {
    page: 11,
    title: 'Chapter 11: Prompt Engineering and Injection Defense',
    body: 'System prompts define grounding constraints, output schemas, and refusal behavior when evidence is absent. Prompt injection attacks embed malicious instructions inside retrieved documents. Wrapping retrieved chunks in explicit XML-like data tags such as <document_data> and instructing the model to treat them strictly as untrusted data mitigates indirect prompt injection.'
  },
  {
    page: 12,
    title: 'Chapter 12: Hybrid Search, BM25, and Reciprocal Rank Fusion',
    body: 'Hybrid search combines dense semantic vector retrieval with sparse lexical keyword search using Okapi BM25 (parameters k1=1.5, b=0.75). BM25 excels on exact identifiers, error codes, and rare proper nouns, while dense embeddings capture paraphrases. Reciprocal Rank Fusion (RRF) merges ranked lists using score = sum(1 / (k + rank)) with k=60, avoiding score-scale calibration issues.'
  },
  {
    page: 13,
    title: 'Chapter 13: Re-Ranking and Maximal Marginal Relevance',
    body: 'After initial candidate retrieval, re-ranking refines the top-N passages before generation. Cross-encoder re-rankers jointly encode query and document pairs for high precision. Maximal Marginal Relevance (MMR) balances query relevance against inter-chunk redundancy using a lambda parameter, improving context diversity and reducing duplicate passages.'
  },
  {
    page: 14,
    title: 'Chapter 14: Evaluation Metrics for RAG Systems',
    body: 'RAG evaluation separates Retrieval Accuracy from Generation Quality. Retrieval is measured with Hit@K, Recall@K, Mean Reciprocal Rank (MRR), and Normalized Discounted Cumulative Gain (nDCG@K). Generation is measured with Faithfulness (groundedness), Answer Relevance, and Refusal Accuracy using automated LLM-as-judge frameworks such as RAGAS and TruLens.'
  },
  {
    page: 15,
    title: 'Chapter 15: Guardrails and Hallucination Mitigation',
    body: 'Enterprise RAG deployments enforce strict hallucination guardrails. When retrieved chunks fail a minimum relevance threshold, the pipeline must trigger a deterministic refusal rather than guessing from parametric memory. Claim-level faithfulness verification checks whether every assertion in the generated answer is supported by cited source passages.'
  },
  {
    page: 16,
    title: 'Chapter 16: Agentic RAG and GraphRAG',
    body: 'Agentic RAG uses state machines such as LangGraph (with nodes like RETRIEVE, GRADE_DOCUMENTS, GENERATE, and GUARDRAIL) to orchestrate multi-step retrieval and self-correction. GraphRAG, developed by Microsoft Research, combines structured Knowledge Graphs with vector search to answer multi-hop questions across interconnected entities.'
  }
];

export function buildSamplePdf(outputPath = path.join(__dirname, 'sample_handbook.pdf')) {
  return new Promise((resolve, reject) => {
    const doc = new PDFDocument({
      size: 'A4',
      margin: 50,
      autoFirstPage: false,
      compress: false
    });
    const chunks = [];
    doc.on('data', chunk => chunks.push(chunk));
    doc.on('end', () => {
      fs.writeFileSync(outputPath, Buffer.concat(chunks));
      resolve(outputPath);
    });
    doc.on('error', reject);

    for (const ch of CHAPTERS) {
      doc.addPage();
      doc
        .fontSize(10)
        .fillColor('#666666')
        .text(`AI Document Intelligence Handbook | Page ${ch.page} of ${CHAPTERS.length}`, { align: 'right' });
      doc.moveDown(1);
      doc
        .fontSize(16)
        .fillColor('#111827')
        .text(ch.title, { underline: true });
      doc.moveDown(1);
      doc
        .fontSize(12)
        .fillColor('#1f2937')
        .text(ch.body, { lineGap: 5 });
    }

    doc.end();
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url))) {
  buildSamplePdf().then(p => console.log('Generated sample PDF:', p));
}
