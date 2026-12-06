import mongoose from 'mongoose';

const MAX_MESSAGES_PER_SESSION = 50;

const sourceRefSchema = new mongoose.Schema(
  {
    chunkId: String,
    file: String,
    page: Number
  },
  { _id: false }
);

const messageSchema = new mongoose.Schema(
  {
    messageId: { type: String, required: true },
    role: { type: String, enum: ['user', 'assistant'], required: true },
    content: { type: String, required: true },
    sourceRefs: { type: [sourceRefSchema], default: [] },
    timestamp: { type: Date, default: Date.now }
  },
  { _id: false }
);

const chatHistorySchema = new mongoose.Schema(
  {
    sessionId: { type: String, required: true, index: true },
    ownerId: { type: String, default: 'default', index: true },
    messages: { type: [messageSchema], default: [] }
  },
  { timestamps: true }
);

chatHistorySchema.index({ sessionId: 1, ownerId: 1 }, { unique: true });

const ChatHistoryDoc =
  mongoose.models.ChatHistory || mongoose.model('ChatHistory', chatHistorySchema);

export const ChatHistoryModel = {
  async findOne({ sessionId, ownerId = 'default' }) {
    return ChatHistoryDoc.findOne({ sessionId, ownerId }).lean();
  },

  async appendMessages(sessionId, ownerId = 'default', newMessages = []) {
    return ChatHistoryDoc.findOneAndUpdate(
      { sessionId, ownerId },
      {
        $push: {
          messages: {
            $each: newMessages,
            $slice: -MAX_MESSAGES_PER_SESSION
          }
        }
      },
      { upsert: true, new: true }
    ).lean();
  },

  async clearSession(sessionId, ownerId = 'default') {
    await ChatHistoryDoc.deleteOne({ sessionId, ownerId });
    return { deletedCount: 1 };
  }
};
