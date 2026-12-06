import { z } from 'zod';
import { RAG_CONFIG } from '../config/ragConfig.js';

export const ingestUrlSchema = z.object({
  content: z.string().min(1, 'Content or URL is required').max(500000),
  source_type: z.enum(['url', 'text']).optional(),
  title: z.string().max(200).optional(),
  chunkSize: z.coerce.number().int().min(100).max(4000).default(RAG_CONFIG.chunkSize),
  overlap: z.coerce.number().int().min(0).max(1000).default(RAG_CONFIG.overlap)
});

export const querySchema = z.object({
  question: z.string().trim().min(1, 'Question is required').max(2000),
  mode: z.enum(['semantic', 'keyword', 'hybrid']).optional(),
  fusionMethod: z.enum(['rrf', 'weighted']).optional(),
  alpha: z.coerce.number().min(0).max(1).optional(),
  topK: z.coerce.number().int().min(1).max(20).optional(),
  rerank: z.boolean().optional(),
  style: z.enum(['simple', 'detailed', 'step-by-step', 'exam']).default('simple'),
  marks: z.coerce.number().int().min(2).max(10).default(5),
  language: z.enum(['english', 'hindi', 'hinglish']).default('english'),
  documentIds: z.array(z.string()).optional(),
  pageMin: z.coerce.number().int().min(1).nullable().optional(),
  pageMax: z.coerce.number().int().min(1).nullable().optional(),
  fileTypes: z.array(z.string()).optional(),
  session_id: z.string().default('default'),
  stream: z.boolean().default(false),
  verify: z.boolean().default(false)
});

export const compareSchema = z.object({
  question: z.string().trim().min(1, 'Question is required').max(2000),
  topK: z.coerce.number().int().min(1).max(20).default(4),
  alpha: z.coerce.number().min(0).max(1).default(0.5),
  fusionMethod: z.enum(['rrf', 'weighted']).default('rrf'),
  rerank: z.boolean().default(false),
  documentIds: z.array(z.string()).optional()
});

export const feedbackSchema = z.object({
  sessionId: z.string().default('default'),
  messageId: z.string().min(1),
  question: z.string().optional().default(''),
  rating: z.enum(['up', 'down']),
  comment: z.string().max(1000).optional().default(''),
  mode: z.string().optional().default('hybrid')
});
