// In-memory document store — replaces MongoDB/Mongoose
// No network binding required; data lives in-process RAM.

const documents = new Map(); // documentId => docObject
const chatHistory = new Map(); // sessionId => [messages]

export const DocumentModel = {
  async create(data) {
    documents.set(data.documentId, { ...data, createdAt: new Date() });
    return data;
  },

  async findOne(query) {
    if (query.documentId) return documents.get(query.documentId) ?? null;
    // scan for first match
    for (const doc of documents.values()) {
      const match = Object.entries(query).every(([k, v]) => doc[k] === v);
      if (match) return doc;
    }
    return null;
  },

  async find(query = {}, projection = '') {
    const result = [];
    for (const doc of documents.values()) {
      const match = Object.entries(query).every(([k, v]) => doc[k] === v);
      if (match) result.push(doc);
    }
    return result;
  },

  async deleteOne(query) {
    if (query.documentId) {
      documents.delete(query.documentId);
    }
  },

  async countDocuments() {
    return documents.size;
  }
};

export const ChatHistoryModel = {
  async findOneAndUpdate(filter, update, opts = {}) {
    const sid = filter.sessionId || 'default';
    if (!chatHistory.has(sid)) {
      chatHistory.set(sid, { sessionId: sid, messages: [] });
    }
    const session = chatHistory.get(sid);

    if (update.$push?.messages) {
      const msgs = Array.isArray(update.$push.messages)
        ? update.$push.messages
        : [update.$push.messages];
      session.messages.push(...msgs);
    }
    return session;
  },

  async findOne(filter) {
    const sid = filter.sessionId || 'default';
    return chatHistory.get(sid) ?? null;
  }
};
