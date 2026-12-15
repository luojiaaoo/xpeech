import { useState } from 'react';
import { Button, Drawer, Form, Space, Typography, message } from 'antd';
import {
  ArrowRightOutlined, ArrowUpOutlined, CheckOutlined, CloseOutlined, EditOutlined,
  ExclamationCircleOutlined, LeftOutlined, RightOutlined,
} from '@ant-design/icons';
import { submitAnswer } from './api';
import type { ToolCallInfo } from './types';

interface QuestionOption {
  label: string;
  description: string;
}

interface ChoiceQuestion {
  question: string;
  header: string;
  multi_select?: boolean;
  options: QuestionOption[];
}

interface ExecutionConfirmation {
  title: string;
  tool_call_id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  timeout_seconds: number;
  description: string;
}

interface QuestionAnswer {
  choices: string[];
  supplement: string;
}

function answerPrefix(question: ChoiceQuestion, number: number): string {
  const marker = `${number}. `;
  const prompt = question.question.split(/\r\n|\r|\n/).join('\n' + ' '.repeat(marker.length));
  return `${marker}${prompt} → `;
}

function formatFormAnswer(questions: ChoiceQuestion[], answers: QuestionAnswer[]): string {
  return questions.flatMap((question, index) => {
    const { choices, supplement: text } = answers[index];
    const supplement = text.trim() ? text : '';
    if (!choices.length && !supplement) return [];
    return [answerPrefix(question, index + 1) + JSON.stringify({ choices, supplement })];
  }).join('\n') || '用户未填写答案。';
}

function restoreFormAnswers(questions: ChoiceQuestion[], answer: string): QuestionAnswer[] {
  const entries = answer.split(/\n(?=\d+\. )/);
  return questions.map((question, index) => {
    const prefix = answerPrefix(question, index + 1);
    for (const entry of entries) {
      if (!entry.startsWith(prefix)) continue;
      try {
        const saved: unknown = JSON.parse(entry.slice(prefix.length));
        if (saved && typeof saved === 'object'
          && 'choices' in saved && Array.isArray(saved.choices) && 'supplement' in saved && typeof saved.supplement === 'string') {
          const labels = new Set(question.options.map(option => option.label));
          const choices = saved.choices.filter((choice): choice is string => typeof choice === 'string' && labels.has(choice));
          return { choices: question.multi_select ? choices : choices.slice(0, 1), supplement: saved.supplement };
        }
      } catch {
        // A result outside the structured format has no saved selection.
      }
    }
    return { choices: [], supplement: '' };
  });
}

function QuestionPages({ questions, sessionId, interactionId, readOnly, savedAnswers }: {
  questions: ChoiceQuestion[];
  sessionId: string;
  interactionId: string;
  readOnly: boolean;
  savedAnswers?: QuestionAnswer[];
}) {
  const [page, setPage] = useState(0);
  const [answers, setAnswers] = useState<QuestionAnswer[]>(() => questions.map(() => ({ choices: [], supplement: '' })));
  const [submitting, setSubmitting] = useState(false);
  const [outcome, setOutcome] = useState<'submitted' | 'cancelled'>();
  const question = questions[page];
  const { choices, supplement } = savedAnswers?.[page] ?? answers[page];
  const lastPage = page === questions.length - 1;
  const locked = readOnly || submitting || Boolean(outcome);

  function choose(label: string) {
    if (locked) return;
    setAnswers(current => current.map((answer, index) => {
      if (index !== page) return answer;
      const selected = answer.choices.includes(label);
      const nextChoices = selected ? answer.choices.filter(choice => choice !== label)
        : question.multi_select ? [...answer.choices, label] : [label];
      return { ...answer, choices: nextChoices };
    }));
    if (!choices.includes(label) && !question.multi_select && !lastPage) setPage(page + 1);
  }

  async function submit(cancelled = false) {
    if (locked) return;
    setSubmitting(true);
    try {
      const answer = cancelled ? '用户取消填写。' : formatFormAnswer(questions, answers);
      await submitAnswer(answer, sessionId, interactionId, 'question');
      setOutcome(cancelled ? 'cancelled' : 'submitted');
    } catch (error) {
      message.error(error instanceof Error ? error.message : '答案提交失败，请重试');
    } finally {
      setSubmitting(false);
    }
  }

  if (outcome === 'cancelled') return <div className="question-pages-status" role="status">已取消填写</div>;

  return (
    <form className="question-pages" onSubmit={(event) => {
      event.preventDefault();
      if (locked) return;
      if (lastPage) void submit();
      else setPage(page + 1);
    }}>
      <div className="question-pages-header">
        <div className="question-pages-prompt">
          {question.header && <span>【{question.header}】</span>}
          {question.question}
          {question.multi_select && <span className="question-pages-mode">可多选</span>}
        </div>
        <div className="question-pages-nav">
          <button type="button" aria-label="上一题" title="上一题" disabled={page === 0 || submitting}
            onClick={() => setPage(page - 1)}><LeftOutlined /></button>
          <span className="question-pages-count" aria-live="polite">{page + 1}/{questions.length}</span>
          <button type="button" aria-label="下一题" title="下一题" disabled={lastPage || submitting}
            onClick={() => setPage(page + 1)}><RightOutlined /></button>
          {!readOnly && !outcome && (
            <button type="button" aria-label="关闭提问" title="关闭提问" disabled={submitting}
              onClick={() => void submit(true)}><CloseOutlined /></button>
          )}
        </div>
      </div>
      <div className="question-pages-options" role="group" aria-label={question.question}>
        {question.options.map((option, index) => {
          const selected = choices.includes(option.label);
          const optionText = (
            <span className="question-pages-option-text">
              <span>{option.label}</span>
              {option.description && <span className="question-pages-option-description">{option.description}</span>}
            </span>
          );
          if (question.multi_select) {
            return (
              <label key={option.label} className="question-pages-option">
                <input type="checkbox" className="question-pages-checkbox" checked={selected}
                  disabled={locked} onChange={() => choose(option.label)} />
                {optionText}
              </label>
            );
          }
          return (
            <button key={option.label} type="button" className="question-pages-option"
              aria-pressed={selected} disabled={locked} onClick={() => choose(option.label)}>
              <span className="question-pages-index" aria-hidden="true">{index + 1}</span>
              {optionText}
              {selected ? <CheckOutlined className="question-pages-indicator" aria-hidden />
                : !locked ? <ArrowRightOutlined className="question-pages-arrow" aria-hidden /> : null}
            </button>
          );
        })}
        {readOnly && supplement ? (
          <div className="question-pages-supplement" role="group" aria-label="其他补充">
            <span className="question-pages-index" aria-hidden="true"><EditOutlined /></span>
            <span className="question-pages-saved-supplement">{supplement}</span>
          </div>
        ) : <label className="question-pages-supplement">
          <span className="question-pages-index" aria-hidden="true"><EditOutlined /></span>
          <input aria-label={'其他补充 ' + question.question} placeholder="其他补充…" value={supplement} disabled={locked}
            onChange={(event) => {
              const value = event.currentTarget.value;
              setAnswers(current => current.map((answer, index) => index === page ? { ...answer, supplement: value } : answer));
            }} />
        </label>}
      </div>
      <div className="question-pages-footer">
        {readOnly || outcome ? (
          <span className="question-pages-status" role="status">{outcome ? '已提交' : '历史提问仅供查看'}</span>
        ) : lastPage ? (
          <button type="submit" className="question-pages-send" aria-label="提交答案" title="提交答案" disabled={submitting}>
            <ArrowUpOutlined />
          </button>
        ) : (
          <button type="submit" className="question-pages-skip">
            {choices.length || supplement.trim() ? '继续' : '跳过'}
          </button>
        )}
      </div>
    </form>
  );
}

function ExecutionConfirmationCard({ prompt, sessionId, interactionId, readOnly, tool }: {
  prompt: ExecutionConfirmation | null;
  sessionId: string;
  interactionId: string;
  readOnly: boolean;
  tool?: ToolCallInfo;
}) {
  const [answered, setAnswered] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [decision, setDecision] = useState<'confirm' | 'cancel'>();
  const [viewing, setViewing] = useState(false);
  const output = tool?.output;
  const resultText = output === undefined ? '已确认，等待执行结果…'
    : typeof output === 'string' ? output : JSON.stringify(output, null, 2);
  const completed = tool?.status === 'completed';
  const background = tool?.status === 'background';
  const skipped = completed && /^(?:用户取消执行，工具未执行。|用户确认超时，工具未执行。|执行确认回复格式异常，工具未执行。)$/.test(resultText);
  const failed = completed && !tool.success;
  const succeeded = completed && tool.success;
  const settled = answered || completed || background || tool?.status === 'interrupted';
  const canView = !skipped && (decision === 'confirm' || completed || background);
  const status = background ? '已转入后台执行' : skipped ? resultText : failed ? '执行失败' : completed ? '执行完成'
    : decision === 'cancel' ? '已取消' : tool?.status === 'interrupted' ? '执行已中断'
      : decision === 'confirm' ? '已确认，执行中…' : '';

  async function submit(value: 'confirm' | 'cancel') {
    if (settled || readOnly || submitting) return;
    setSubmitting(true);
    try {
      await submitAnswer(value, sessionId, interactionId, 'execution_confirmation');
      setAnswered(true);
      setDecision(value);
      message.success('答案已提交');
    } catch (error) {
      message.error(error instanceof Error ? error.message : '答案提交失败，请重试');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Form layout="vertical" size="small"
      className={'interaction-card execution-confirmation' + (failed ? ' execution-confirmation-failed' : succeeded ? ' execution-confirmation-succeeded' : '')}>
      <Typography.Title level={5}>
        <ExclamationCircleOutlined className="execution-confirmation-title-icon" aria-hidden />
        <span>{prompt?.title || (prompt?.tool_name ? '执行确认' : '请确认')}</span>
      </Typography.Title>
      {prompt?.description ? (
        <Typography.Paragraph className="execution-confirmation-description" style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
          {prompt.description}
        </Typography.Paragraph>
      ) : null}
      {prompt?.tool_name ? (
        <details className="execution-confirmation-details">
          <summary>工具与参数</summary>
          <div className="execution-confirmation-tool-name">{prompt.tool_name}</div>
          {prompt.arguments != null ? <pre>{JSON.stringify(prompt.arguments, null, 2)}</pre> : null}
        </details>
      ) : null}
      {prompt?.timeout_seconds != null && !settled && !readOnly ? (
        <Typography.Paragraph type="secondary" className="execution-confirmation-hint">
          请在 {prompt.timeout_seconds} 秒内确认；取消或超时均不会执行。
        </Typography.Paragraph>
      ) : null}
      <div className="execution-confirmation-footer">
        <Space wrap size={8} className="execution-confirmation-actions">
          <Button type="primary" onClick={() => submit('confirm')} disabled={settled || readOnly || submitting}
            loading={submitting}>确认</Button>
          <Button onClick={() => submit('cancel')} disabled={settled || readOnly || submitting}>取消</Button>
          {canView ? <Button danger={failed} onClick={() => setViewing(true)}>{background ? '查看回执' : '查看结果'}</Button> : null}
        </Space>
        {status ? <Typography.Text className={background ? 'execution-background-status' : undefined} type={failed ? 'danger' : succeeded ? 'success' : 'secondary'} role="status">{status}</Typography.Text> : null}
        {readOnly && !status ? <Typography.Text type="secondary">历史提问仅供查看</Typography.Text> : null}
      </div>
      <Drawer placement="right" size="large" title={background ? '后台任务回执' : failed ? '执行异常' : prompt?.tool_name ? '执行结果' : '确认详情'} open={viewing}
        onClose={() => setViewing(false)}>
        <pre className={'execution-confirmation-result' + (failed ? ' execution-confirmation-result-error' : '')}>{resultText}</pre>
      </Drawer>
    </Form>
  );
}

export default function InteractionCard({ context, sessionId, readOnly: inactive = false, tool, confirmation = false }: {
  context: string;
  sessionId: string;
  readOnly?: boolean;
  tool?: ToolCallInfo;
  confirmation?: boolean;
}) {
  let payload: unknown = null;
  try {
    payload = JSON.parse(context);
  } catch {
    // History can contain older or incomplete event data.
  }
  const interactionId = payload && typeof payload === 'object' && 'interaction_id' in payload
    && typeof payload.interaction_id === 'string' ? payload.interaction_id : '';
  const readOnly = inactive || !interactionId;
  if (confirmation) {
    return <ExecutionConfirmationCard prompt={payload as ExecutionConfirmation | null}
      sessionId={sessionId} interactionId={interactionId} readOnly={readOnly} tool={tool} />;
  }

  const form = payload && typeof payload === 'object' ? payload as { questions?: unknown; fields?: unknown } : null;
  const rawQuestions = Array.isArray(form?.questions) ? form.questions
    : readOnly && Array.isArray(form?.fields) ? form.fields : [];
  const questions = rawQuestions.filter(question => typeof question?.question === 'string' && Array.isArray(question.options));
  if (questions.length) {
    const savedAnswers = readOnly && tool?.status === 'completed' && tool.success && typeof tool.output === 'string'
      ? restoreFormAnswers(questions, tool.output) : undefined;
    return <QuestionPages questions={questions} sessionId={sessionId} interactionId={interactionId}
      readOnly={readOnly} savedAnswers={savedAnswers} />;
  }

  const historicalLabels = readOnly ? rawQuestions.flatMap((field: unknown) => field && typeof field === 'object'
    && 'label' in field && typeof field.label === 'string' ? [field.label] : []) : [];
  return (
    <div className="interaction-card">
      {historicalLabels.length > 0 && <ul>{historicalLabels.map((label, index) => <li key={index}>{label}</li>)}</ul>}
      <Typography.Text type="secondary">{readOnly ? '历史提问仅供查看' : '无法显示提问'}</Typography.Text>
    </div>
  );
}
