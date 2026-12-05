import pino from 'pino';
import { env } from '../config/env.js';

export const logger = pino({
  level: env.NODE_ENV === 'test' ? 'silent' : process.env.LOG_LEVEL || 'info',
  base: { service: 'rag-mern-backend' },
  redact: ['req.headers.authorization', 'apiKey', 'GEMINI_API_KEY']
});
