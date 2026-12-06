# Stage 1: Build Vite React client
FROM node:20-alpine AS builder
WORKDIR /app/server
COPY server/package.json server/package-lock.json ./
RUN npm ci
COPY server/ ./
RUN npm run build

# Stage 2: Production runtime (non-root, prod dependencies only)
FROM node:20-alpine AS runner
WORKDIR /app/server
ENV NODE_ENV=production
ENV PORT=8080

COPY server/package.json server/package-lock.json ./
RUN npm ci --omit=dev && npm cache clean --force

COPY --from=builder /app/server/src ./src
COPY --from=builder /app/server/public ./public
COPY --from=builder /app/server/eval/results.json ./eval/results.json
COPY --from=builder /app/server/experiments/results.json ./experiments/results.json

RUN chown -R node:node /app/server
USER node

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:8080/api/health').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"

CMD ["node", "src/index.js"]
