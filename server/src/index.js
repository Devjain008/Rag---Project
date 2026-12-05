import { createApp } from './app.js';
import { env } from './config/env.js';
import { connectDatabase } from './db/connection.js';
import { vectorStore } from './vectorstore/index.js';
import { logger } from './utils/logger.js';

async function bootstrap() {
  const db = await connectDatabase();
  const indexed = await vectorStore.initFromDatabase();

  const app = createApp();
  app.listen(env.PORT, '0.0.0.0', () => {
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
}

bootstrap().catch(err => {
  logger.fatal({ err: err.message }, 'Failed to bootstrap server');
  process.exit(1);
});
