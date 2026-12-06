import mongoose from 'mongoose';
import { env } from '../config/env.js';
import { logger } from '../utils/logger.js';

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
  await mongoose.connect(uri);
  dbState.mode = 'mongodb';
  dbState.connected = true;
  logger.info({ mode: 'mongodb' }, 'Connected to MongoDB');
  return mongoose.connection;
}

export async function disconnectDatabase() {
  if (mongoose.connection.readyState !== 0) {
    await mongoose.disconnect();
  }
  dbState.connected = false;
}
