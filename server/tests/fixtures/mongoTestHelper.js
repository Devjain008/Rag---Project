import path from 'path';
import { fileURLToPath } from 'url';
import { MongoMemoryServer } from 'mongodb-memory-server';
import { connectDatabase, disconnectDatabase } from '../../src/db/connection.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOWNLOAD_DIR = path.resolve(__dirname, '../../node_modules/.cache/mongodb-binaries');

let mongod = null;

export async function startTestMongo() {
  if (!mongod) {
    mongod = await MongoMemoryServer.create({
      binary: {
        downloadDir: DOWNLOAD_DIR
      }
    });
  }
  await connectDatabase(mongod.getUri());
}

export async function stopTestMongo() {
  await disconnectDatabase();
  if (mongod) {
    await mongod.stop();
    mongod = null;
  }
}
