FROM node:20-alpine

WORKDIR /app/server

COPY server/package*.json ./
RUN npm ci --omit=dev

COPY server/ ./

EXPOSE 8080

CMD ["node", "src/index.js"]
