import { z } from 'zod';
import dotenv from 'dotenv';

dotenv.config();

const envSchema = z.object({
  NODE_ENV: z.enum(['development', 'production', 'test']).default('development'),
  PORT: z.coerce.number().int().positive().default(8080),
  API_PREFIX: z.string().default('/api'),
  GEMINI_API_KEY: z.string().optional().default(''),
  GEMINI_MODEL: z.string().default('gemini-3.5-flash-lite'),
  GEMINI_EMBED_MODEL: z.string().default('gemini-embedding-001'),
  GEMINI_EMBED_DIM: z.coerce.number().int().positive().default(768),
  MONGODB_URI: z.string().optional().default(''),
  VECTOR_STORE: z.enum(['memory', 'hnsw']).default('memory'),
  ADMIN_TOKEN: z.string().optional().default(''),
  CORS_ORIGIN: z.string().default('http://localhost:8080,http://localhost:5173'),
  MAX_FILE_SIZE_MB: z.coerce.number().positive().default(20),
  MAX_FILES_PER_BATCH: z.coerce.number().int().positive().default(10),
  EMBED_BATCH_SIZE: z.coerce.number().int().positive().default(20),
  RATE_LIMIT_WINDOW_MS: z.coerce.number().int().positive().default(60000),
  RATE_LIMIT_MAX: z.coerce.number().int().positive().default(120),
  QUERY_RATE_LIMIT_MAX: z.coerce.number().int().positive().default(30),
  INGEST_RATE_LIMIT_MAX: z.coerce.number().int().positive().default(20)
});

const parsed = envSchema.safeParse(process.env);

if (!parsed.success) {
  console.error('Invalid environment configuration:', parsed.error.flatten().fieldErrors);
  process.exit(1);
}

export const env = parsed.data;
