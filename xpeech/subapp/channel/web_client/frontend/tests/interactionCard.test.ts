import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { createElement, isValidElement, type ReactElement, type ReactNode } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import ts from 'typescript';
import type { InteractionType, ToolCallInfo } from '../src/types.ts';

interface InteractionCardProps {
  context: string;
  sessionId: string;
  tool?: ToolCallInfo;
  readOnly?: boolean;
  confirmation?: boolean;
}

const sessionId = '018f0000-0000-7000-8000-000000000001';

type Interaction = {
  useState: Function;
  submitAnswer: (answer: string, session: string, interactionId: string, interactionType: InteractionType) => Promise<void>;
};

function loadInteractionCard(interaction?: Interaction) {
  return loadCard<InteractionCardProps>('InteractionCard', interaction);
}

async function loadCard<Props>(name: string, interaction?: Interaction) {
  const source = readFileSync(new URL(`../src/${name}.tsx`, import.meta.url), 'utf8');
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, jsx: ts.JsxEmit.ReactJSX },
  });
  const component = new vm.SourceTextModule(outputText);
  await component.link(async (specifier) => {
    let exports = specifier === './api' ? { submitAnswer: interaction?.submitAnswer ?? (async () => {}) } : await import(specifier);
    if (specifier === 'react' && interaction) exports = { ...exports, useState: interaction.useState };
    if (specifier === 'antd' && interaction) exports = { ...exports, message: { success() {}, error() {} } };
    return new vm.SyntheticModule(Object.keys(exports), function () {
      for (const [name, value] of Object.entries(exports)) this.setExport(name, value);
    });
  });
  await component.evaluate();
  return component.namespace.default as (props: Props) => ReactElement;
}

async function renderInteraction(payload: Record<string, unknown>, tool?: ToolCallInfo, readOnly = false, confirmation = false) {
  const InteractionCard = await loadInteractionCard();
  return renderToStaticMarkup(createElement(InteractionCard, {
    context: JSON.stringify({ interaction_id: 'form-1', ...payload }), tool, readOnly, confirmation, sessionId,
  }));
}

function renderConfirmation(prompt: Record<string, unknown>, tool?: ToolCallInfo, readOnly = false) {
  return renderInteraction(prompt, tool, readOnly, true);
}

function findElements(tree: ReactNode, matches: (element: ReactElement<Record<string, any>>) => boolean): ReactElement<Record<string, any>>[] {
  if (Array.isArray(tree)) return tree.flatMap(child => findElements(child, matches));
  if (!isValidElement(tree)) return [];
  const element = tree as ReactElement<Record<string, any>>;
  const children = findElements(element.props.children, matches);
  return matches(element) ? [element, ...children] : children;
}

test('execution confirmation cards render only confirm and cancel buttons', async () => {
  const description = '是否继续？\n\n执行参数：\n{\n  "command": "echo hello"\n}';
  const html = await renderConfirmation({ title: '执行确认', description });
  const text = html.replace(/<[^>]+>/g, '').replace(/\s+/g, '');
  assert.equal((html.match(/<button\b/g) || []).length, 2);
  assert.ok(text.includes('确认'));
  assert.ok(text.includes('取消'));
  assert.ok(html.includes(description.replaceAll('"', '&quot;')));
  assert.ok(html.includes('white-space:pre-wrap'));
  assert.ok(html.includes('overflow-wrap:anywhere'));
  assert.ok(!/<(?:input|textarea|select)\b/.test(html));
});

test('the first page shows one question, its option rows and its supplementary input', async () => {
  const html = await renderInteraction({
    questions: [
      { question: '想选哪些水果？', header: '水果', multi_select: true,
        options: [{ label: '苹果', description: '红色' }, { label: '香蕉', description: '黄色' }] },
      { question: '什么格式？', header: '格式',
        options: [{ label: 'PDF', description: '固定版式' }, { label: 'Markdown', description: '纯文本' }] },
    ],
  });
  assert.equal((html.match(/type="checkbox"/g) || []).length, 2);
  assert.ok(html.includes('想选哪些水果？'));
  assert.ok(html.includes('苹果'));
  assert.ok(html.includes('1/2'));
  assert.ok(!html.includes('什么格式？'));
  assert.equal((html.match(/placeholder="其他补充…"/g) || []).length, 1);
  assert.ok(html.includes('跳过'));
});

test('pagination preserves choices and custom answers and submits them once on the last page', async () => {
  const options = [{ label: '占位一', description: '第一个选项' }, { label: '占位二', description: '第二个选项' }];
  const questions = [
    { question: '选哪种格式？', header: '格式',
      options: [{ label: 'PDF', description: '固定版式' }, { label: 'Markdown', description: '纯文本' }] },
    { question: '要哪些水果？', header: '水果', multi_select: true,
      options: [{ label: '苹果', description: '红色' }, { label: '香蕉', description: '黄色' }] },
    { question: '还有别的吗？', header: '其他', options },
    { question: '还有问题吗？', header: '问题', options },
  ];
  const submissions: string[] = [];
  const states: unknown[] = [];
  let hook = 0;
  const InteractionCard = await loadInteractionCard({
    useState(initial: unknown) {
      const slot = hook++;
      if (!(slot in states)) states[slot] = typeof initial === 'function' ? initial() : initial;
      return [states[slot], (value: unknown) => {
        states[slot] = typeof value === 'function' ? value(states[slot]) : value;
      }];
    },
    submitAnswer: async (answer, session, interactionId, interactionType) => {
      assert.equal(session, sessionId);
      assert.equal(interactionId, 'form-1');
      assert.equal(interactionType, 'question');
      submissions.push(answer);
    },
  });
  const root = InteractionCard({ context: JSON.stringify({ interaction_id: 'form-1', questions }), sessionId });
  const render = () => {
    hook = 0;
    return (root.type as (props: unknown) => ReactElement)(root.props);
  };
  const optionsOnPage = () => findElements(render(), node => node.props.className === 'question-pages-option');
  const checkboxesOnPage = () => findElements(render(), node => node.type === 'input' && node.props.type === 'checkbox');
  const goToPrevious = () => findElements(render(), node => node.props['aria-label'] === '上一题')[0].props.onClick();
  const submitPage = () => render().props.onSubmit({ preventDefault() {} });
  const supplement = (value: string) => {
    const [input] = findElements(render(), node => node.props.placeholder === '其他补充…');
    input.props.onChange({ currentTarget: { value } });
  };

  optionsOnPage()[0].props.onClick();
  assert.ok(renderToStaticMarkup(render()).includes('2/4'));
  checkboxesOnPage()[0].props.onChange();
  assert.equal(checkboxesOnPage()[0].props.checked, true);
  checkboxesOnPage()[0].props.onChange();
  assert.equal(checkboxesOnPage()[0].props.checked, false);
  checkboxesOnPage()[0].props.onChange();
  checkboxesOnPage()[1].props.onChange();
  supplement('第一行\n第二行');
  goToPrevious();
  assert.equal(optionsOnPage()[0].props['aria-pressed'], true);
  submitPage();
  assert.deepEqual(checkboxesOnPage().map(option => option.props.checked), [true, true]);
  submitPage();
  submitPage();
  assert.equal(submissions.length, 0);
  assert.ok(renderToStaticMarkup(render()).includes('4/4'));
  supplement('自定义答案');
  submitPage();
  await Promise.resolve();
  submitPage();
  assert.deepEqual(submissions, [
    [
      '1. 选哪种格式？ → {"choices":["PDF"],"supplement":""}',
      '2. 要哪些水果？ → {"choices":["苹果","香蕉"],"supplement":"第一行\\n第二行"}',
      '4. 还有问题吗？ → {"choices":[],"supplement":"自定义答案"}',
    ].join('\n'),
  ]);
});

test('history restores checkboxes and supplemental text for the original question index', async () => {
  const question = { question: '要选哪些？\n1. 可多选', multi_select: true,
    options: [{ label: 'A, B' }, { label: 'B' }, { label: 'C' }] };
  const tool: ToolCallInfo = {
    id: 'ask-1', name: 'ask_user_question', input: {}, status: 'completed', success: true, durationSeconds: 1,
    output: '2. 要选哪些？\n   1. 可多选 → {"choices":["A, B","C"],"supplement":"第一行\\n- 第二行"}',
  };
  let page: number;
  let hook: number;
  const InteractionCard = await loadInteractionCard({
    useState: (initial: unknown) => [hook++ === 0 ? page : typeof initial === 'function' ? initial() : initial, () => {}],
    submitAnswer: async () => assert.fail('historical forms must stay read-only'),
  });
  const root = InteractionCard({ context: JSON.stringify({ questions: [question, question] }), sessionId, readOnly: true, tool });
  const renderPage = (index: number) => {
    page = index;
    hook = 0;
    return (root.type as (props: unknown) => ReactElement)(root.props);
  };
  const checkboxes = (tree: ReactElement) => findElements(tree, node => node.type === 'input' && node.props.type === 'checkbox');
  assert.deepEqual(checkboxes(renderPage(0)).map(input => input.props.checked), [false, false, false]);
  const restored = renderPage(1);
  assert.deepEqual(checkboxes(restored).map(input => input.props.checked), [true, false, true]);
  assert.ok(checkboxes(restored).every(input => input.props.disabled));
  assert.ok(renderToStaticMarkup(restored).includes('第一行\n- 第二行'));
});

test('archived legacy forms show question labels as read-only text', async () => {
  const html = await renderInteraction({
    type: 'form', title: '历史表单',
    fields: [{ type: 'date', name: 'date', label: '选哪一天？' }],
  }, undefined, true);
  assert.ok(html.includes('<li>选哪一天？</li>'));
  assert.ok(!/<input\b/.test(html));
});

const executionQuestion = {
  interaction_id: 'form-1',
  title: '输出问候语', description: '输出 hello',
  tool_name: 'shell', arguments: { command: 'echo hello' }, timeout_seconds: 300,
};

test('confirmation buttons submit plain text decisions', async () => {
  const submissions: string[] = [];
  const InteractionCard = await loadInteractionCard({
    useState: (initial: unknown) => [initial, () => {}],
    submitAnswer: async (answer, session, interactionId, interactionType) => {
      assert.equal(session, sessionId);
      assert.equal(interactionId, 'form-1');
      assert.equal(interactionType, 'execution_confirmation');
      submissions.push(answer);
    },
  });
  const root = InteractionCard({ context: JSON.stringify(executionQuestion), sessionId, confirmation: true });
  const card = (root.type as (props: unknown) => ReactElement)(root.props);
  const buttons = findElements(card, node => typeof node.props.onClick === 'function');
  for (const button of buttons) await button.props.onClick();
  assert.deepEqual(submissions, ['confirm', 'cancel']);
});

test('execution confirmation emphasizes description and folds tool name and arguments', async () => {
  const html = await renderConfirmation(executionQuestion);
  assert.ok(html.includes('输出 hello'));
  assert.ok(html.includes('输出问候语'));
  assert.ok(/<details class="execution-confirmation-details"><summary>工具与参数<\/summary>/.test(html));
  assert.ok(!/<details[^>]*\bopen/.test(html));
  assert.ok(html.includes('shell'));
  assert.ok(html.includes('echo hello'));
  const body = html.replace(/<details[\s\S]*?<\/details>/g, '');
  assert.ok(!body.includes('shell'));
  assert.ok(!body.includes('echo hello'));
  assert.ok(body.includes('300'));
  assert.ok(!html.includes('查看'));
});

test('structured tool details do not depend on description format or nonempty arguments', async () => {
  for (const description of [undefined, '执行参数：\n这只是说明，不是参数 JSON']) {
    const html = await renderConfirmation({ ...executionQuestion, description, arguments: {} });
    const details = html.match(/<details[\s\S]*?<\/details>/)?.[0] || '';
    assert.ok(details.includes('shell'));
    assert.ok(details.includes('{}'));
    if (description) assert.ok(html.includes(description));
  }
});

test('background tool and confirmation cards show receipts without success styling', async () => {
  const tool: ToolCallInfo = {
    id: '1', name: 'shell', input: {}, status: 'background', durationSeconds: 1,
    output: 'receipt', backgroundTaskId: 'a'.repeat(32),
  };
  const ToolCallCard = await loadCard<{ tool: ToolCallInfo }>('ToolCallCard');
  for (const name of ['shell', 'wait_tool']) {
    const html = renderToStaticMarkup(createElement(ToolCallCard, { tool: { ...tool, name } }));
    assert.ok(html.includes(name === 'shell' ? '已转入后台执行' : '仍在后台执行'));
    assert.ok(html.includes('tool-card-background') && !html.includes('tool-card-succeeded'));
    assert.ok(html.includes('receipt'));
  }
  for (const readOnly of [true, false]) {
    const html = await renderConfirmation(executionQuestion, tool, readOnly);
    assert.ok(html.includes('已转入后台执行') && html.includes('查看回执'));
    assert.ok(!html.includes('执行完成') && !html.includes('execution-confirmation-succeeded'));
    assert.equal((html.match(/<button\b[^>]*disabled/g) || []).length, 2);
  }
});

test('completed confirmations allow viewing results even in read-only history', async () => {
  for (const success of [true, false]) {
    const html = await renderConfirmation(executionQuestion, {
      id: '1', name: 'shell', status: 'completed', success, output: success ? 'hello' : 'RuntimeError: failed',
    }, true);
    assert.equal((html.match(/<button\b/g) || []).length, 3);
    assert.ok(html.replace(/<[^>]+>/g, '').replace(/\s+/g, '').includes('查看'));
    assert.equal(html.includes('execution-confirmation-failed'), !success);
    assert.equal(html.includes('execution-confirmation-succeeded'), success);
    assert.ok(html.includes(success ? '执行完成' : '执行失败'));
  }
});

test('cancelled and timed out confirmations hide results and use the success flag for styling', async () => {
  for (const output of ['用户取消执行，工具未执行。', '用户确认超时，工具未执行。']) {
    const html = await renderConfirmation(executionQuestion, { id: '1', name: 'shell', status: 'completed', success: false, output });
    assert.ok(!html.includes('查看'));
    assert.ok(html.includes('execution-confirmation-failed'));
    assert.ok(html.includes(output));
  }
});


test('custom titles preserve folded details with fixed action labels', async () => {
  const question = { ...executionQuestion, title: '运行测试命令', tool_name: 'shell' };
  for (const success of [true, false]) {
    const html = await renderConfirmation(question, { id: '1', name: 'shell', status: 'completed', success, output: 'hello' });
    const text = html.replace(/<[^>]+>/g, '').replace(/\s+/g, '');
    assert.ok(text.includes('运行测试命令'));
    assert.ok(text.includes('查看结果'));
    const confirmButton = html.match(/<button\b[^>]*>([\s\S]*?)<\/button>/)?.[1] || '';
    assert.equal(confirmButton.replace(/<[^>]+>/g, '').replace(/\s+/g, ''), '确认');
    assert.ok(html.includes('execution-confirmation-details'));
    assert.equal(html.includes('execution-confirmation-failed'), !success);
  }
});
