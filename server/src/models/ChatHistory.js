import mongoose from 'mongoose';
import { dbState, getFallbackStore, saveFallbackStore } from '../db/connection.js';

const MessageSchema = new mongoose.Schema({
  messageId: { type: String },
  role: { type: String, enum: ['user', 'assistant'], required: true },
  content: { type: String, required: true },
  sources: { type: [mongoose.Schema.Types.Mixed], default: [] },
  metrics: { type: mongoose.Schema.Types.Mixed, default: null },
  executionLog: { type: [mongoose.Schema.Types.Mixed], default: [] },
  createdAt: { type: Date, default: Date.now }
}, { _id: false });

const ChatHistorySchema = new mongoose.Schema({
  sessionId: { type: String, required: true, unique: true, index: true },
  messages: [MessageSchema],
  updatedAt: { type: Date, default: Date.now }
});

const MongooseChatHistory = mongoose.models.ChatHistory || mongoose.model('ChatHistory', ChatHistorySchema);

export const ChatHistoryModel = {
  async findOneAndUpdate(filter, update) {
    const sid = filter.sessionId || 'default';
    if (dbState.mode === 'mongodb') {
      return MongooseChatHistory.findOneAndUpdate(
        { sessionId: sid },
        { ...update, $set: { ...(update.$set || {}), updatedAt: new Date() } },
        { upsert: true, new: true }
      ).lean();
    }

    const store = getFallbackStore();
    let session = store.chatHistories.find(h => h.sessionId === sid);
    if (!session) {
      session = { sessionId: sid, messages: [], updatedAt: new Date().toISOString() };
      store.chatHistories.push(session);
    }

    if (update.$push?.messages) {
      const incoming = update.$push.messages.$each || update.$push.messages;
      const msgs = Array.isArray(incoming) ? incoming : [incoming];
      session.messages.push(...msgs);
    }
    if (update.$set?.messages) {
      session.messages = update.$set.messages;
    }
    session.updatedAt = new Date().toISOString();
    saveFallbackStore();
    return session;
  },

  async findOne(filter) {
    const sid = filter.sessionId || 'default';
    if (dbState.mode === 'mongodb') {
      return MongooseChatHistory.findOne({ sessionId: sid }).lean();
    }
    const store = getFallbackStore();
    return store.chatHistories.find(h => h.sessionId === sid) || null;
  },

  async clearSession(sessionId = 'default') {
    if (dbState.mode === 'mongodb') {
      await MongooseChatHistory.deleteOne({ sessionId });
      return { cleared: true };
    }
    const store = getFallbackStore();
    store.chatHistories = store.chatHistories.filter(h => h.sessionId !== sessionId);
    saveFallbackStore();
    return { cleared: true };
  }
};
