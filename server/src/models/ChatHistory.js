import mongoose from 'mongoose';
import { dbState, getFallbackStore, scheduleSave } from '../db/connection.js';

const MAX_MESSAGES_PER_SESSION = 50;

const MessageSchema = new mongoose.Schema({
  messageId: { type: String },
  role: { type: String, enum: ['user', 'assistant'], required: true },
  content: { type: String, required: true },
  sourceRefs: { type: [{ chunkId: String, file: String, page: Number }], default: [] },
  createdAt: { type: Date, default: Date.now }
}, { _id: false });

const ChatHistorySchema = new mongoose.Schema({
  sessionId: { type: String, required: true, index: true },
  ownerId: { type: String, default: 'default', index: true },
  messages: [MessageSchema],
  updatedAt: { type: Date, default: Date.now }
});
ChatHistorySchema.index({ sessionId: 1, ownerId: 1 }, { unique: true });

const MongooseChatHistory = mongoose.models.ChatHistory || mongoose.model('ChatHistory', ChatHistorySchema);

function slimMessages(msgs = []) {
  return msgs.map(m => ({
    messageId: m.messageId,
    role: m.role,
    content: m.content,
    sourceRefs: Array.isArray(m.sourceRefs)
      ? m.sourceRefs.map(s => ({ chunkId: s.chunkId, file: s.file, page: s.page }))
      : Array.isArray(m.sources)
        ? m.sources.map(s => ({ chunkId: s.chunkId, file: s.file || s.source, page: s.page || 1 }))
        : [],
    createdAt: m.createdAt || new Date().toISOString()
  }));
}

export const ChatHistoryModel = {
  async findOneAndUpdate(filter, update) {
    const sid = filter.sessionId || 'default';
    const ownerId = filter.ownerId || 'default';

    if (dbState.mode === 'mongodb') {
      const existing = await MongooseChatHistory.findOne({ sessionId: sid, ownerId }).lean();
      let messages = existing ? [...existing.messages] : [];
      if (update.$push?.messages) {
        const incoming = update.$push.messages.$each || update.$push.messages;
        messages.push(...slimMessages(Array.isArray(incoming) ? incoming : [incoming]));
      }
      if (messages.length > MAX_MESSAGES_PER_SESSION) {
        messages = messages.slice(-MAX_MESSAGES_PER_SESSION);
      }
      return MongooseChatHistory.findOneAndUpdate(
        { sessionId: sid, ownerId },
        { $set: { messages, updatedAt: new Date() } },
        { upsert: true, new: true }
      ).lean();
    }

    const store = getFallbackStore();
    let session = store.chatHistories.find(h => h.sessionId === sid && (h.ownerId || 'default') === ownerId);
    if (!session) {
      session = { sessionId: sid, ownerId, messages: [], updatedAt: new Date().toISOString() };
      store.chatHistories.push(session);
    }

    if (update.$push?.messages) {
      const incoming = update.$push.messages.$each || update.$push.messages;
      session.messages.push(...slimMessages(Array.isArray(incoming) ? incoming : [incoming]));
    }
    if (session.messages.length > MAX_MESSAGES_PER_SESSION) {
      session.messages = session.messages.slice(-MAX_MESSAGES_PER_SESSION);
    }
    session.updatedAt = new Date().toISOString();
    scheduleSave('chatHistories');
    return session;
  },

  async findOne(filter) {
    const sid = filter.sessionId || 'default';
    const ownerId = filter.ownerId || 'default';
    if (dbState.mode === 'mongodb') {
      return MongooseChatHistory.findOne({ sessionId: sid, ownerId }).lean();
    }
    const store = getFallbackStore();
    return store.chatHistories.find(h => h.sessionId === sid && (h.ownerId || 'default') === ownerId) || null;
  },

  async clearSession(sessionId = 'default', ownerId = 'default') {
    if (dbState.mode === 'mongodb') {
      await MongooseChatHistory.deleteOne({ sessionId, ownerId });
      return { cleared: true };
    }
    const store = getFallbackStore();
    store.chatHistories = store.chatHistories.filter(
      h => !(h.sessionId === sessionId && (h.ownerId || 'default') === ownerId)
    );
    scheduleSave('chatHistories');
    return { cleared: true };
  }
};
