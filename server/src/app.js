import express from 'express';
import cors from 'cors';
import helmet from 'helmet';
import rateLimit from 'express-rate-limit';
import path from 'path';
import { fileURLToPath } from 'url';
import apiRoutes from './routes/api.js';
import { env } from './config/env.js';
import {
  requestIdMiddleware,
  notFoundMiddleware,
  errorHandlerMiddleware
} from './middleware/errorHandler.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(__dirname, '../public');

export function createApp() {
  const app = express();

  app.use(requestIdMiddleware);
  app.use(
    helmet({
      contentSecurityPolicy: false
    })
  );

  const allowedOrigins = env.CORS_ORIGIN.split(',')
    .map(s => s.trim())
    .filter(Boolean);
  const isWildcardAllowed = env.NODE_ENV !== 'production' && allowedOrigins.includes('*');

  app.use(
    cors({
      origin: isWildcardAllowed ? true : allowedOrigins.filter(o => o !== '*'),
      credentials: true
    })
  );
  app.use(express.json({ limit: '10mb' }));
  app.use(express.urlencoded({ extended: true, limit: '10mb' }));

  const apiLimiter = rateLimit({
    windowMs: env.RATE_LIMIT_WINDOW_MS,
    max: env.RATE_LIMIT_MAX,
    standardHeaders: true,
    legacyHeaders: false,
    message: {
      ok: false,
      error: { code: 'RATE_LIMITED', message: 'Too many requests, please try again later.' }
    }
  });

  // 1. Mount all API routes BEFORE any static/SPA fallback
  app.use(env.API_PREFIX, apiLimiter, apiRoutes);

  // 2. Unknown /api/* always returns JSON 404
  app.use(env.API_PREFIX, notFoundMiddleware);

  // 3. Static assets and SPA fallback skip /api paths
  const staticHandler = express.static(PUBLIC_DIR);
  app.use((req, res, next) => {
    if (req.path.startsWith(env.API_PREFIX)) return next();
    return staticHandler(req, res, next);
  });

  app.get('*', (req, res, next) => {
    if (req.path.startsWith(env.API_PREFIX)) return next();
    return res.sendFile(path.join(PUBLIC_DIR, 'index.html'));
  });

  // 4. Global JSON error middleware (handles Multer, Zod, AppError, and unexpected throws)
  app.use(errorHandlerMiddleware);

  return app;
}
