import crypto from 'crypto';
import multer from 'multer';
import { ZodError } from 'zod';
import { logger } from '../utils/logger.js';
import { env } from '../config/env.js';

export class AppError extends Error {
  constructor(message, statusCode = 500, code = 'INTERNAL_ERROR', details = null) {
    super(message);
    this.statusCode = statusCode;
    this.code = code;
    this.details = details;
  }
}

export function asyncHandler(fn) {
  return (req, res, next) => {
    Promise.resolve(fn(req, res, next)).catch(next);
  };
}

export function requestIdMiddleware(req, res, next) {
  const requestId = req.headers['x-request-id'] || crypto.randomUUID();
  req.requestId = requestId;
  res.setHeader('X-Request-Id', requestId);
  const start = Date.now();
  res.on('finish', () => {
    logger.info({
      requestId,
      method: req.method,
      path: req.originalUrl,
      statusCode: res.statusCode,
      durationMs: Date.now() - start
    }, 'HTTP request completed');
  });
  next();
}

export function notFoundMiddleware(req, _res, next) {
  next(new AppError(`Route not found: ${req.method} ${req.originalUrl}`, 404, 'NOT_FOUND'));
}

export function errorHandlerMiddleware(err, req, res, _next) {
  const requestId = req.requestId || 'unknown';
  res.setHeader('Content-Type', 'application/json; charset=utf-8');

  if (err instanceof ZodError) {
    return res.status(400).json({
      ok: false,
      error: {
        code: 'VALIDATION_ERROR',
        message: err.errors.map(e => `${e.path.join('.') || 'body'}: ${e.message}`).join('; '),
        requestId
      }
    });
  }

  if (err instanceof multer.MulterError) {
    if (err.code === 'LIMIT_FILE_SIZE') {
      return res.status(413).json({
        ok: false,
        error: {
          code: 'LIMIT_FILE_SIZE',
          message: `File too large (max ${env.MAX_FILE_SIZE_MB} MB)`,
          requestId
        }
      });
    }
    if (err.code === 'LIMIT_FILE_COUNT') {
      return res.status(400).json({
        ok: false,
        error: {
          code: 'LIMIT_FILE_COUNT',
          message: `Too many files (max ${env.MAX_FILES_PER_BATCH} per batch)`,
          requestId
        }
      });
    }
    if (err.code === 'LIMIT_UNEXPECTED_FILE') {
      return res.status(400).json({
        ok: false,
        error: {
          code: 'LIMIT_UNEXPECTED_FILE',
          message: `Unexpected file field "${err.field || ''}". Use "file" or "files".`,
          requestId
        }
      });
    }
    return res.status(400).json({
      ok: false,
      error: {
        code: err.code || 'UPLOAD_ERROR',
        message: err.message || 'Upload error',
        requestId
      }
    });
  }

  const statusCode = err.statusCode || 500;
  const message =
    statusCode >= 500 && env.NODE_ENV === 'production'
      ? 'Internal server error'
      : err.message || 'Internal server error';

  logger.error({ requestId, statusCode, code: err.code, err: err.message }, 'Request failed');

  return res.status(statusCode).json({
    ok: false,
    error: {
      code: err.code || 'INTERNAL_ERROR',
      message,
      requestId,
      ...(err.details ? { details: err.details } : {})
    }
  });
}
