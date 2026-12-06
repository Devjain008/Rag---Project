import mongoose from 'mongoose';
import { dbState, getFallbackStore, scheduleSave } from '../db/connection.js';

const FeedbackSchema = new mongoose.Schema({
  feedbackId: { type: String, required: true, unique: true },
  ownerId: { type: String, default: 'default', index: true },
  sessionId: { type: String, default: 'default' },
  messageId: { type: String, required: true },
  question: { type: String, default: '' },
  rating: { type: String, enum: ['up', 'down'], required: true },
  comment: { type: String, default: '' },
  mode: { type: String, default: 'hybrid' },
  createdAt: { type: Date, default: Date.now }
});

const MongooseFeedback = mongoose.models.Feedback || mongoose.model('Feedback', FeedbackSchema);

export const FeedbackModel = {
  async create(data) {
    const item = { ownerId: 'default', ...data, createdAt: new Date() };
    if (dbState.mode === 'mongodb') {
      const created = await MongooseFeedback.create(item);
      return created.toObject();
    }
    const store = getFallbackStore();
    store.feedbacks.push(item);
    scheduleSave('feedbacks');
    return item;
  },

  async find(query = {}) {
    if (dbState.mode === 'mongodb') {
      return MongooseFeedback.find(query).lean();
    }
    const store = getFallbackStore();
    return store.feedbacks.filter(f =>
      Object.entries(query).every(([k, v]) => (f[k] ?? 'default') === v)
    );
  }
};
