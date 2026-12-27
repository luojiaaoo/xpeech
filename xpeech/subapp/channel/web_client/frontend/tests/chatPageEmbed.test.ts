import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import test from 'node:test';
import vm from 'node:vm';
import ts from 'typescript';
import { uuidv7 } from '../src/uuidv7.ts';

test('the embedded page notifies the completed reply, fragments and dialog files', async () => {
  const sent: any[] = [];
  const effects: Function[] = [];
  const listeners = new Set<Function>();
  const parent = { postMessage(data: any, origin: string) { sent.push({ data, origin }); } };
  const context = vm.createContext({
    AbortController, File, URLSearchParams,
    window: {
      parent, location: { search: '?parent_origin=https%3A%2F%2Fportal.test' },
      addEventListener(_type: string, listener: Function) { listeners.add(listener); },
      removeEventListener(_type: string, listener: Function) { listeners.delete(listener); },
    },
  });
  const bridge = new vm.SourceTextModule(stripTypeScriptTypes(
    readFileSync(new URL('../src/embedBridge.ts', import.meta.url), 'utf8'),
  ), { context });
  await bridge.link(() => { throw new Error('Only type imports expected'); });
  await bridge.evaluate();
  const Sender = { Header: 'SenderHeader' };
  let receiveStream!: (event: any) => void;
  let finishStream!: () => void;
  let finishHistory!: (history: { events: any[] }) => void;
  let historyLoading = true;
  let stateIndex = 0;
  const streamCalls: { text: string; files: File[]; options: any }[] = [];
  const syncSessionIds: string[] = [];
  const exports: Record<string, Record<string, any>> = {
    react: {
      lazy: () => 'Lazy', Suspense: 'Suspense',
      useEffect(effect: Function) { effects.push(effect); },
      useState(value: any) {
        if (stateIndex++ === 1) return [historyLoading, (next: boolean) => { historyLoading = next; }];
        return [typeof value === 'function' ? value() : value, () => {}];
      },
      useRef(value: any) { return { current: value }; }, useMemo: (factory: Function) => factory(),
    },
    'react/jsx-runtime': { jsx: (type: any, props: any) => ({ type, props }), jsxs: (type: any, props: any) => ({ type, props }) },
    '@ant-design/x': { Attachments: 'Attachments', Bubble: { List: 'BubbleList' }, Prompts: 'Prompts', Sender, Welcome: 'Welcome' },
    antd: { Alert: 'Alert', Button: 'Button', Flex: 'Flex', Popover: 'Popover', Tooltip: 'Tooltip', Typography: { Text: 'Text' }, message: { error() {} } },
    '@ant-design/icons': Object.fromEntries([
      'CheckCircleOutlined', 'CloudUploadOutlined', 'CodeOutlined', 'CopyOutlined', 'DashboardOutlined', 'DownloadOutlined', 'EllipsisOutlined',
      'LoadingOutlined', 'PaperClipOutlined', 'PieChartOutlined', 'DownOutlined', 'RobotOutlined',
    ].map(name => [name, name])),
    './api': {
      getFile() {}, downloadFile() {}, stopChat() {},
      historyApi: { get() { return new Promise(resolve => { finishHistory = resolve; }); } },
      async streamChat(text: string, files: File[], receive: (event: any) => void, options: any) {
        streamCalls.push({ text, files, options });
        receiveStream = receive;
        const turn_id = `turn-${streamCalls.length}`;
        receive({ event: 'assistant', context: '正在准备', turn_id });
        receive({ event: 'assistant_end', context: '', turn_id });
        receive({ event: 'tool_call', context: JSON.stringify([{ name: 'fragment', arguments: { text: '对话片段' } }]), turn_id });
        receive({ event: 'send_file', context: 'reports/对话框.pdf', turn_id });
        await new Promise<void>(resolve => { finishStream = resolve; });
      },
      async chatSync(_text: string, _files: File[], options: { sessionId: string }) {
        syncSessionIds.push(options.sessionId);
        return [
          { event: 'tool_call', context: JSON.stringify([{ name: 'fragment', arguments: { text: '结果片段' } }]) },
          { event: 'assistant', context: '完成' },
          { event: 'send_file', context: 'reports/sync.pdf' },
        ];
      },
    },
    './uuidv7': { uuidv7 },
    './chatState': { appendChatEvent() {}, chatDisplayItems: () => [], chatMessagesFromEvents: () => [], finishChatTurn() {} },
    './ToolCallCard': { default: 'ToolCallCard' },
    './FragmentCard': { default: 'FragmentCard' },
    './ProcessPanel': { default: 'ProcessPanel' },
    './FileCard': { default: 'FileCard' },
    './ChatCommandInput': { default: Sender },
    './pendingUserPrefix': { readPendingUserPrefix: () => null, subscribePendingUserPrefix() {}, takePendingUserPrefix: () => null },
  };
  const { outputText } = ts.transpileModule(readFileSync(new URL('../src/ChatPage.tsx', import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.ESNext, jsx: ts.JsxEmit.ReactJSX },
  });
  const component = new vm.SourceTextModule(outputText, { context });
  await component.link(specifier => {
    if (specifier === './embedBridge') return bridge;
    const values = exports[specifier];
    assert.ok(values, `Unexpected dependency ${specifier}`);
    return new vm.SyntheticModule(Object.keys(values), function () {
      for (const [key, value] of Object.entries(values)) this.setExport(key, value);
    }, { context });
  });
  await component.evaluate();
  let newConversations = 0;
  const switches: string[] = [];
  function render() {
    stateIndex = 0;
    effects.length = 0;
    (component.namespace.default as Function)({
      systemName: '助手', sessionId: 'first', embedded: true,
      onNewConversation() { newConversations++; return 'second'; },
      onSwitchConversation(sessionId: string) { switches.push(sessionId); },
    });
  }
  render();
  assert.equal(effects[0](), undefined);
  const disposeHistory = effects[2]();
  await Promise.resolve();
  assert.equal(sent.some(item => item.data.type === 'xpeech:interaction-ready'), false);
  finishHistory({ events: [] });
  await new Promise<void>(resolve => setImmediate(resolve));
  render();
  const disposeBridge = effects[0]();
  const disposeRequests = effects[1]();
  let commandId = 0;
  async function command(method: string, data: any = {}) {
    const requestId = String(++commandId);
    await Promise.all([...listeners].map(receive => receive({
      source: parent, origin: 'https://portal.test',
      data: { type: 'xpeech:request', method, text: '', request_id: requestId, session_id: 'first', ...data },
    })));
    return sent.find(item => item.data.type === 'xpeech:response' && item.data.request_id === requestId).data;
  }
  assert.match((await command('send')).error, /不能为空/);
  const first = new File(['first'], 'first.txt');
  const second = new File(['second'], 'second.txt');
  await command('addFiles', { files: [first] });
  await command('addFiles', { files: [second] });
  await command('setInput', { text: '生成对话框文件' });
  assert.equal((await command('send')).result.session_id, 'first');
  assert.equal(streamCalls.length, 1);
  assert.equal(streamCalls[0].text, '生成对话框文件');
  assert.deepEqual(Array.from(streamCalls[0].files), [first, second]);
  assert.equal(streamCalls[0].options.sessionId, 'first');
  assert.match((await command('send')).error, /不能为空/);
  await Promise.all([...listeners].map(receive => receive({
    source: parent, origin: 'https://portal.test',
    data: { type: 'xpeech:request', method: 'chatSync', text: '生成 sync 文件', request_id: 'sync-1', session_id: 'first' },
  })));
  const files = sent.filter(item => item.data.type === 'xpeech:file');
  assert.deepEqual(structuredClone(files.map(item => item.data)), [
    { type: 'xpeech:file', session_id: 'first', path: 'reports/对话框.pdf' },
  ]);
  const sync = sent.find(item => item.data.type === 'xpeech:response' && item.data.request_id === 'sync-1');
  assert.deepEqual(structuredClone(sync.data.result), {
    session_id: 'first', text: '完成', fragments: ['结果片段'], files: ['reports/sync.pdf'],
  });
  const fragments = sent.filter(item => item.data.type === 'xpeech:fragment-call');
  assert.deepEqual(structuredClone(fragments.map(item => item.data)), [
    { type: 'xpeech:fragment-call', session_id: 'first', text: '对话片段' },
    { type: 'xpeech:fragment-call', session_id: 'first', text: '结果片段' },
  ]);
  assert.ok(files.every(item => item.data.session_id === 'first' && item.origin === 'https://portal.test'));
  await command('chatSync', { text: '第二次同步调用' });
  assert.equal(syncSessionIds.length, 2);
  assert.notEqual(syncSessionIds[0], syncSessionIds[1]);
  for (const id of syncSessionIds) {
    assert.match(id, /^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
  }
  const finalReplies = () => sent.filter(item => item.data.type === 'xpeech:reply');
  receiveStream({ event: 'assistant', context: '  报告', turn_id: 'turn-1' });
  receiveStream({ event: 'assistant', context: '已生成\n', turn_id: 'turn-1' });
  receiveStream({ event: 'assistant_end', context: '', turn_id: 'turn-1' });
  receiveStream({ event: 'token_usage', context: '{}', turn_id: 'turn-1' });
  assert.deepEqual(finalReplies(), []);
  finishStream();
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.deepEqual(structuredClone(finalReplies()), [{
    data: { type: 'xpeech:reply', session_id: 'first', turn_id: 'turn-1', text: '  报告已生成\n' },
    origin: 'https://portal.test',
  }]);
  await command('setInput', { text: '模拟服务端停止' });
  await command('send');
  finishStream();
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(finalReplies().length, 1);
  assert.match((await command('send')).error, /不能为空/);
  await command('addFiles', { files: [first] });
  await command('send');
  assert.equal(streamCalls[2].text, '');
  assert.deepEqual(Array.from(streamCalls[2].files), [first]);
  assert.equal((await command('newConversation')).result.session_id, 'second');
  assert.equal(newConversations, 1);
  const targetId = '018f0000-0000-7000-8000-000000000002';
  assert.equal((await command('switchConversation', { text: targetId })).result.session_id, targetId);
  assert.deepEqual(switches, [targetId]);
  disposeRequests();
  receiveStream({ event: 'send_file', context: 'stale.pdf' });
  receiveStream({ event: 'tool_call', context: JSON.stringify([{ name: 'fragment', arguments: { text: 'stale' } }]) });
  assert.equal(sent.filter(item => item.data.type === 'xpeech:file').length, 3);
  assert.equal(sent.filter(item => item.data.type === 'xpeech:fragment-call').length, 5);
  finishStream();
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(finalReplies().length, 1);
  disposeBridge();
  disposeHistory();
});
