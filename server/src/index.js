import { createApp } from './app.js';
import { env } from './config/env.js';
import { connectDatabase, disconnectDatabase } from './db/connection.js';
import { vectorStore } from './vectorstore/index.js';
import { logger } from './utils/logger.js';

async function bootstrap() {
  const db = await connectDatabase();
  const indexed = await vectorStore.initFromDatabase();

  const app = createApp();
  const server = app.listen(env.PORT, '0.0.0.0', () => {
    logger.info(
      {
        port: env.PORT,
        dbMode: db.mode,
        documentsLoaded: indexed.documentsLoaded,
        chunksLoaded: indexed.chunksLoaded
      },
      `MERN RAG Server listening on http://localhost:${env.PORT}`
    );
  });

  let shuttingDown = false;
  const shutdown = async signal => {
    if (shuttingDown) return;
    shuttingDown = true;
    logger.info({ signal }, 'Graceful shutdown initiated');
    server.close(async () => {
      try {
        await disconnectDatabase();
        logger.info('Database disconnected; exiting');
        process.exit(0);
      } catch (err) {
        logger.error({ err: err.message }, 'Error during shutdown');
        process.exit(1);
      }
    });
    setTimeout(() => {
      logger.warn('Forced exit after shutdown timeout');
      process.exit(1);
    }, 10000).unref();
  };

  process.on('SIGTERM', () => shutdown('SIGTERM'));
  process.on('SIGINT', () => shutdown('SIGINT'));
}

bootstrap().catch(err => {
  logger.fatal({ err: err.message }, 'Failed to bootstrap server');
  process.exit(1);
});
