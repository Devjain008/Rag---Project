import mongoose from 'mongoose';
import path from 'path';
import { fileURLToPath } from 'url';
import { env } from '../config/env.js';
import { logger } from '../utils/logger.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOWNLOAD_DIR = path.resolve(__dirname, '../../node_modules/.cache/mongodb-binaries');

let devMemoryServer = null;

export const dbState = {
  mode: 'mongodb',
  connected: false
};

export async function connectDatabase(uriOverride = '') {
  const uri = uriOverride || process.env.MONGODB_URI || env.MONGODB_URI;
  if (mongoose.connection.readyState === 1) {
    dbState.connected = true;
    return mongoose.connection;
  }

  try {
    await mongoose.connect(uri, { serverSelectionTimeoutMS: 3000 });
    dbState.mode = 'mongodb';
    dbState.connected = true;
    logger.info({ mode: 'mongodb' }, 'Connected to MongoDB');
    return mongoose.connection;
  } catch (err) {
    const isLocalhost = uri.includes('127.0.0.1') || uri.includes('localhost');
    if (env.NODE_ENV === 'development' && !uriOverride && isLocalhost) {
      logger.warn(
        { uri, err: err.message },
        'Local MongoDB not reachable; starting embedded MongoMemoryServer for development'
      );
      const { MongoMemoryServer } = await import('mongodb-memory-server');
      devMemoryServer = await MongoMemoryServer.create({
        binary: { downloadDir: DOWNLOAD_DIR }
      });
      await mongoose.connect(devMemoryServer.getUri());
      dbState.mode = 'mongodb-memory-dev';
      dbState.connected = true;
      logger.info({ mode: dbState.mode }, 'Connected to embedded MongoMemoryServer');
      return mongoose.connection;
    }
    throw err;
  }
}

export async function disconnectDatabase() {
  if (mongoose.connection.readyState !== 0) {
    await mongoose.disconnect();
  }
  if (devMemoryServer) {
    await devMemoryServer.stop();
    devMemoryServer = null;
  }
  dbState.connected = false;
}
