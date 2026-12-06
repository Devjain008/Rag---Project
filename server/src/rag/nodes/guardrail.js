import { REFUSAL_MESSAGE } from '../prompts.js';
import { judgeFaithfulness, judgeAnswerRelevancy } from '../../eval/judges/ragasJudges.js';
import { logger } from '../../utils/logger.js';

export async function runGuardrailNode(state, { apiKey, modelName, generateStrictRetry, verifyOverride } = {}) {
  const start = Date.now();
  const runVerify = verifyOverride ?? Boolean(state.verify);

  let answer = state.answer || REFUSAL_MESSAGE;
  let structuredAnswerable = state.structuredAnswerable;
  let citations = state.citations || [];
  let regeneratedOnce = Boolean(state.regeneratedOnce);
  let replacedAfterStream = Boolean(state.replacedAfterStream);
  let degraded = Boolean(state.degraded);
  const nextReasons = [...(state.degradedReasons || [])];

  const trimmedAnswer = answer.trim();
  const indicatesNotFound =
    structuredAnswerable === false ||
    trimmedAnswer === REFUSAL_MESSAGE ||
    trimmedAnswer.startsWith(REFUSAL_MESSAGE);

  let isFound = !indicatesNotFound && Boolean(state.hasRelevantContext);
  let refused = !isFound;
  let faithfulness = 1.0;
  let answerRelevancy = 1.0;
  let judgeReason = refused ? 'Out-of-scope refusal' : 'Verification skipped (verify=false)';

  if (!refused && runVerify) {
    try {
      const faith = await judgeFaithfulness({
        question: state.question,
        answer,
        chunks: state.gradedDocuments,
        apiKey,
        modelName
      });
      faithfulness = faith.faithfulness;
      judgeReason = faith.reason;

      if (faithfulness < state.faithfulnessThreshold && !regeneratedOnce) {
        regeneratedOnce = true;
        const retryState = await generateStrictRetry({
          ...state,
          answer,
          structuredAnswerable,
          citations,
          regeneratedOnce
        });
        answer = retryState.answer;
        structuredAnswerable = retryState.structuredAnswerable;
        citations = retryState.citations;

        const retryFaith = await judgeFaithfulness({
          question: state.question,
          answer,
          chunks: state.gradedDocuments,
          apiKey,
          modelName
        });
        faithfulness = retryFaith.faithfulness;
        judgeReason = retryFaith.reason;

        if (faithfulness < state.faithfulnessThreshold || structuredAnswerable === false) {
          answer = REFUSAL_MESSAGE;
          isFound = false;
          refused = true;
        }

        if (state.streamedToClient) {
          replacedAfterStream = true;
          state.onReplace?.(answer);
        }
      }

      const rel = await judgeAnswerRelevancy({
        question: state.question,
        answer,
        apiKey,
        modelName
      });
      answerRelevancy = rel.relevancy;
    } catch (err) {
      logger.warn({ err: err.message }, 'Guardrail judge failed; marking response degraded');
      degraded = true;
      nextReasons.push(`judge_failed: ${err.message}`);
    }
  }

  const duration = Date.now() - start;
  return {
    answer,
    structuredAnswerable,
    citations,
    regeneratedOnce,
    replacedAfterStream,
    isFound,
    refused,
    faithfulness,
    answerRelevancy,
    judgeReason,
    followUps: [],
    degraded,
    degradedReasons: nextReasons,
    stageLatency: { ...state.stageLatency, guardrail: duration },
    executionLog: [
      ...(state.executionLog || []),
      {
        node: 'GUARDRAIL',
        description: isFound
          ? runVerify
            ? `Faithfulness ${(faithfulness * 100).toFixed(0)}%, Relevancy ${(answerRelevancy * 100).toFixed(0)}%`
            : 'Structured citation guardrail passed'
          : 'Out-of-scope or low-faithfulness query safely refused',
        isFound,
        durationMs: duration,
        timestamp: Date.now()
      }
    ]
  };
}
