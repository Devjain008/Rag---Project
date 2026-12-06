import mongoose from 'mongoose';

const feedbackSchema = new mongoose.Schema(
  {
    feedbackId: { type: String, required: true, unique: true, index: true },
    ownerId: { type: String, default: 'default', index: true },
    sessionId: { type: String, default: 'default', index: true },
    messageId: { type: String, required: true },
    question: { type: String, default: '' },
    rating: { type: String, enum: ['up', 'down'], required: true },
    comment: { type: String, default: '' },
    mode: { type: String, default: 'hybrid' }
  },
  { timestamps: true }
);

export const FeedbackModel =
  mongoose.models.Feedback || mongoose.model('Feedback', feedbackSchema);
