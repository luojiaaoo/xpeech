import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import ts from 'typescript';

async function createLoginHarness(options: {
  search?: string;
  oauth2: Record<string, { provider_name: string; display_type: 'qrcode' | 'link'; device_authorization: boolean }>;
  createQr: (providerKey: string, state?: string, channel?: string) => Promise<any>;
  poll: (loginId: string, pollToken: string) => Promise<any>;
  initialNow?: number;
}) {
  let now = options.initialNow ?? 1_700_000_000_000;
  let nextTimerId = 1;
  const timeouts = new Map<number, { fn: () => void; dueAt: number }>();
  const intervals = new Map<number, { fn: () => void; interval: number; nextAt: number }>();
  const visibilityListeners = new Set<() => void>();
  const onLoginCalls: any[] = [];
  const qrCalls: any[] = [];
  const pollCalls: any[] = [];
  const cleanups: (() => void)[] = [];
  let slots: any[] = [];
  let slotCursor = 0;
  let pendingEffects: (() => (() => void) | void)[] = [];
  let pendingStateUpdates: (() => void)[] = [];
  let renderedTree: any;

  class FakeApiError extends Error {
    readonly status: number;
    constructor(message: string, status: number) {
      super(message);
      this.name = 'ApiError';
      this.status = status;
    }
  }

  const redirects: string[] = [];
  const location = {
    href: `https://assistant.test/${options.search ?? ''}`,
    search: options.search ?? '',
    replace(url: string) { redirects.push(url); },
  };
  const fakeDocument = {
    visibilityState: 'visible',
    addEventListener(type: string, listener: () => void) {
      if (type === 'visibilitychange') visibilityListeners.add(listener);
    },
    removeEventListener(type: string, listener: () => void) {
      if (type === 'visibilitychange') visibilityListeners.delete(listener);
    },
  };

  const reactMock = {
    useState(initial: any) {
      const index = slotCursor++;
      if (!slots[index]) {
        const initValue = typeof initial === 'function' ? initial() : initial;
        slots[index] = {
          value: initValue,
          set(next: any) {
            pendingStateUpdates.push(() => {
              slots[index].value = typeof next === 'function' ? next(slots[index].value) : next;
            });
          },
        };
      }
      return [slots[index].value, slots[index].set];
    },
    useRef(initial: any) {
      const index = slotCursor++;
      if (!slots[index]) slots[index] = { current: initial };
      return slots[index];
    },
    useCallback(fn: any, deps?: any[]) {
      const index = slotCursor++;
      const prev = slots[index];
      if (!prev || !deps || deps.length !== prev.deps.length || deps.some((dep, i) => !Object.is(dep, prev.deps[i]))) {
        slots[index] = { fn, deps };
      }
      return slots[index].fn;
    },
    useEffect(effect: () => (() => void) | void, deps: any[]) {
      const index = slotCursor++;
      const prev = slots[index];
      if (!prev || !deps || deps.length !== prev.deps.length || deps.some((dep, i) => !Object.is(dep, prev.deps[i]))) {
        if (prev?.cleanup) {
          const oldCleanup = prev.cleanup;
          prev.cleanup = undefined;
          oldCleanup();
        }
        pendingEffects.push(() => {
          const cleanup = effect();
          slots[index] = { deps, cleanup };
          if (cleanup) cleanups.push(cleanup);
        });
      }
    },
  };

  const jsxRuntime = {
    Fragment: 'Fragment',
    jsx: (type: any, props: any) => ({ type, props: props ?? {} }),
    jsxs: (type: any, props: any) => ({ type, props: props ?? {} }),
  };

  const antdMock = {
    Alert: 'Alert',
    Button: 'Button',
    Form: Object.assign('Form', { Item: 'FormItem' }),
    Input: Object.assign('Input', { Password: 'InputPassword' }),
    QRCode: 'QRCode',
    Skeleton: { Avatar: 'SkeletonAvatar', Button: 'SkeletonButton' },
    Spin: 'Spin',
    Tabs: 'Tabs',
    Typography: { Text: 'TypographyText', Title: 'TypographyTitle', Paragraph: 'TypographyParagraph', Link: 'TypographyLink' },
    message: { error() {} },
  };

  const iconsMock = Object.fromEntries(
    ['ClockCircleOutlined', 'CopyrightOutlined', 'ExportOutlined', 'LockOutlined', 'ReloadOutlined', 'SafetyCertificateOutlined', 'UserOutlined']
      .map(name => [name, name]),
  );

  const apiMock = {
    ApiError: FakeApiError,
    authApi: {
      async login() { throw new Error('unused'); },
      async createOAuth2Qr(providerKey: string, state?: string, channel?: string, directLogin = false) {
        qrCalls.push([providerKey, state, channel, directLogin]);
        return options.createQr(providerKey, state, channel);
      },
      async pollOAuth2(loginId: string, pollToken: string) {
        pollCalls.push([loginId, pollToken]);
        return options.poll(loginId, pollToken);
      },
    },
  };

  const clockDate = {
    now: () => now,
  };

  const context = vm.createContext({
    Date: clockDate,
    URL,
    URLSearchParams,
    document: fakeDocument,
    window: {
      location,
      setTimeout(fn: () => void, delay = 0) {
        const id = nextTimerId++;
        timeouts.set(id, { fn, dueAt: now + delay });
        return id;
      },
      clearTimeout(id: number) {
        timeouts.delete(id);
      },
      setInterval(fn: () => void, interval = 0) {
        const id = nextTimerId++;
        intervals.set(id, { fn, interval, nextAt: now + interval });
        return id;
      },
      clearInterval(id: number) {
        intervals.delete(id);
      },
    },
  });

  const values: Record<string, Record<string, any>> = {
    react: reactMock,
    'react/jsx-runtime': jsxRuntime,
    antd: antdMock,
    '@ant-design/icons': iconsMock,
    './api': apiMock,
  };

  const source = ts.transpileModule(readFileSync(new URL('../src/LoginPage.tsx', import.meta.url), 'utf8'), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  const module = new vm.SourceTextModule(source, { context });
  await module.link(specifier => {
    const exports = values[specifier];
    assert.ok(exports, `Unexpected import ${specifier}`);
    return new vm.SyntheticModule(Object.keys(exports), function () {
      for (const [name, value] of Object.entries(exports)) this.setExport(name, value);
    }, { context });
  });
  await module.evaluate();
  const LoginPage = module.namespace.default as (props: any) => any;

  const onLogin = (user: any) => { onLoginCalls.push(user); };

  function commitRender() {
    slotCursor = 0;
    renderedTree = LoginPage({
      systemName: '测试助手',
      injectPromptEnabled: true,
      channel: 'web_client',
      oauth2: options.oauth2,
      onLogin,
    });
  }

  async function flush() {
    for (let round = 0; round < 12; round++) {
      let progressed = false;
      if (pendingStateUpdates.length > 0) {
        const updates = pendingStateUpdates;
        pendingStateUpdates = [];
        updates.forEach(update => update());
        commitRender();
        progressed = true;
      }
      if (pendingEffects.length > 0) {
        const effects = pendingEffects;
        pendingEffects = [];
        effects.forEach(effect => effect());
        progressed = true;
      }
      await new Promise(resolve => setImmediate(resolve));
      if (pendingStateUpdates.length > 0 || pendingEffects.length > 0) {
        progressed = true;
      }
      if (!progressed) break;
    }
  }

  async function render() {
    if (!renderedTree) commitRender();
    await flush();
    return renderedTree;
  }

  async function advanceTime(ms: number) {
    const target = now + ms;
    while (true) {
      let earliest = target + 1;
      let kind: 'timeout' | 'interval' | undefined;
      let chosenId: number | undefined;
      for (const [id, timer] of timeouts) {
        if (timer.dueAt <= target && timer.dueAt < earliest) {
          earliest = timer.dueAt;
          kind = 'timeout';
          chosenId = id;
        }
      }
      for (const [id, timer] of intervals) {
        if (timer.nextAt <= target && timer.nextAt < earliest) {
          earliest = timer.nextAt;
          kind = 'interval';
          chosenId = id;
        }
      }
      if (!kind || chosenId === undefined) break;
      now = Math.max(now, earliest);
      if (kind === 'timeout') {
        const timer = timeouts.get(chosenId)!;
        timeouts.delete(chosenId);
        timer.fn();
      } else {
        const timer = intervals.get(chosenId)!;
        timer.nextAt += timer.interval;
        timer.fn();
      }
      await flush();
    }
    now = target;
    await flush();
  }

  async function emitVisibilityChange(state: string) {
    fakeDocument.visibilityState = state;
    for (const listener of [...visibilityListeners]) listener();
    await flush();
  }

  function unmount() {
    for (const slot of slots) {
      if (slot?.cleanup) slot.cleanup();
    }
    timeouts.clear();
    intervals.clear();
    visibilityListeners.clear();
  }

  return {
    namespace: module.namespace,
    ApiError: FakeApiError,
    qrCalls,
    pollCalls,
    onLoginCalls,
    redirects,
    timeouts,
    intervals,
    visibilityListeners,
    getTree: () => renderedTree,
    render,
    flush,
    advanceTime,
    emitVisibilityChange,
    unmount,
    setNow(value: number) { now = value; },
    getNow: () => now,
  };
}

function collectNodes(tree: any, predicate: (node: any) => boolean, out: any[] = []): any[] {
  if (!tree || typeof tree !== 'object') return out;
  if (Array.isArray(tree)) {
    for (const item of tree) collectNodes(item, predicate, out);
    return out;
  }
  if (predicate(tree)) out.push(tree);
  const record = tree.props ?? tree;
  for (const value of Object.values(record)) {
    collectNodes(value, predicate, out);
  }
  return out;
}

function textOf(tree: any): string {
  if (tree === null || tree === undefined || typeof tree === 'boolean') return '';
  if (typeof tree === 'string' || typeof tree === 'number') return String(tree);
  if (Array.isArray(tree)) return tree.map(textOf).join('');
  if (typeof tree === 'object') {
    return textOf(tree.props?.children);
  }
  return '';
}

function visibleTree(tree: any): any {
  const tabs = collectNodes(tree, node => node.type === 'Tabs')[0];
  if (!tabs) return tree;
  const activeItem = tabs.props.items.find((item: any) => item.key === tabs.props.activeKey);
  return activeItem?.children ?? null;
}

function findByClass(tree: any, className: string): any {
  return collectNodes(tree, node =>
    typeof node.props?.className === 'string' && node.props.className.split(/\s+/).includes(className),
  )[0];
}

function findButtons(tree: any): any[] {
  return collectNodes(tree, node => node.type === 'Button' || node.type === 'button');
}

test('countdown formatting, remaining seconds and expiry error helpers handle boundary cases', async () => {
  const harness = await createLoginHarness({
    oauth2: {},
    createQr: async () => { throw new Error('unused'); },
    poll: async () => ({ status: 'pending' }),
  });
  const { formatQrCountdown, computeQrRemainingSeconds, isQrExpiredError } = harness.namespace as any;
  const { ApiError } = harness;

  assert.equal(formatQrCountdown(300), '05:00');
  assert.equal(formatQrCountdown(299), '04:59');
  assert.equal(formatQrCountdown(65), '01:05');
  assert.equal(formatQrCountdown(9), '00:09');
  assert.equal(formatQrCountdown(0), '00:00');
  assert.equal(formatQrCountdown(-10), '00:00');
  assert.equal(formatQrCountdown(Number.NaN), '00:00');
  assert.equal(formatQrCountdown(3661), '01:01:01');

  assert.equal(computeQrRemainingSeconds(10_000, 10_000), 0);
  assert.equal(computeQrRemainingSeconds(10_001, 10_000), 1);
  assert.equal(computeQrRemainingSeconds(10_500, 10_000), 1);
  assert.equal(computeQrRemainingSeconds(11_000, 10_000), 1);
  assert.equal(computeQrRemainingSeconds(11_001, 10_000), 2);
  assert.equal(computeQrRemainingSeconds(Number.NaN, 10_000), 0);

  assert.equal(isQrExpiredError(new ApiError('登录请求已失效，请重新发起授权。', 404)), true);
  assert.equal(isQrExpiredError(new ApiError('设备授权已过期，请重新发起授权。', 400)), true);
  assert.equal(isQrExpiredError(new ApiError('设备授权已被拒绝。', 400)), false);
  assert.equal(isQrExpiredError(new ApiError('OAuth2 服务请求失败，请返回登录页重试。', 502)), false);
  assert.equal(isQrExpiredError(new Error('Failed to fetch')), false);
});

test('QR code scan login shows live countdown, stops polling on expiry, and supports manual refresh', async () => {
  let qrSeq = 0;
  let resolveSecondQr: ((value: any) => void) | undefined;
  const harness = await createLoginHarness({
    oauth2: {
      feishu: { provider_name: '飞书', display_type: 'qrcode', device_authorization: true },
    },
    createQr: async () => {
      qrSeq += 1;
      if (qrSeq === 2) {
        return new Promise(resolve => { resolveSecondQr = resolve; });
      }
      return {
        authorization_url: `https://oauth.test/qr-${qrSeq}`,
        login_id: `login-${qrSeq}`,
        poll_token: `token-${qrSeq}`,
        expires_in: 4,
      };
    },
    poll: async () => ({ status: 'pending' }),
  });

  await harness.render();
  // Switch to Feishu QR login tab
  const tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
  tabs.props.onChange('oauth2:feishu');
  await harness.render();

  let view = visibleTree(harness.getTree());
  assert.equal(harness.qrCalls.length, 1);
  const qrNode = collectNodes(view, node => node.type === 'QRCode')[0];
  assert.equal(qrNode.props.value, 'https://oauth.test/qr-1');
  const link = findButtons(view).find(button => button.props.type === 'link');
  assert.equal(link.props.size, 'small');
  assert.equal(link.props.href, qrNode.props.value);
  assert.equal(link.props.target, '_blank');
  assert.equal(link.props.rel, 'noopener noreferrer');
  assert.equal(findByClass(view, 'oauth2-qr-expired-overlay'), undefined);
  // No manual refresh button while QR code is still valid
  assert.equal(findByClass(view, 'oauth2-refresh'), undefined);
  const countdown = findByClass(view, 'oauth2-qr-countdown');
  assert.ok(countdown);
  assert.equal(countdown.props.role, 'timer');
  assert.match(textOf(countdown), /二维码有效倒计时：00:04/);
  assert.equal(textOf(findByClass(view, 'oauth2-qr-countdown-value')), '00:04');

  // After 2 seconds: 00:02 remaining, urgent threshold (<= 30s) applied, polling ran once
  await harness.advanceTime(2000);
  await harness.render();
  view = visibleTree(harness.getTree());
  assert.equal(textOf(findByClass(view, 'oauth2-qr-countdown-value')), '00:02');
  assert.ok(findByClass(view, 'oauth2-qr-countdown').props.className.includes('is-urgent'));
  assert.equal(harness.pollCalls.length, 1);
  assert.deepEqual(harness.pollCalls[0], ['login-1', 'token-1']);

  // After another 2 seconds (total 4s): expired!
  await harness.advanceTime(2000);
  await harness.render();
  view = visibleTree(harness.getTree());

  // Must NOT auto-refresh
  assert.equal(harness.qrCalls.length, 1);
  const pollsAtExpiry = harness.pollCalls.length;
  // Advance further and verify polling stopped completely
  await harness.advanceTime(5000);
  await harness.render();
  assert.equal(harness.pollCalls.length, pollsAtExpiry);
  assert.equal(harness.intervals.size, 0);
  assert.equal(harness.timeouts.size, 0);

  // Expired UI and manual refresh button are shown
  const expiredOverlay = findByClass(view, 'oauth2-qr-expired-overlay');
  assert.equal(findButtons(view).some(button => button.props.type === 'link'), false);
  assert.ok(expiredOverlay);
  assert.match(textOf(expiredOverlay), /二维码已过期/);
  const refreshButton = findByClass(view, 'oauth2-refresh');
  assert.ok(refreshButton);
  assert.equal(textOf(refreshButton), '刷新二维码');

  // Clicking manual refresh enters loading state while request is in flight
  refreshButton.props.onClick();
  await harness.render();
  view = visibleTree(harness.getTree());
  assert.equal(harness.qrCalls.length, 2);
  assert.equal(findByClass(view, 'oauth2-refresh').props.loading, true);
  assert.equal(textOf(findByClass(view, 'oauth2-refresh')), '正在刷新…');
  assert.equal(findByClass(view, 'oauth2-qr-expired-overlay').props.disabled, true);

  // Complete in-flight refresh request -> fresh QR code and reset countdown
  resolveSecondQr!({
    authorization_url: 'https://oauth.test/qr-2',
    login_id: 'login-2',
    poll_token: 'token-2',
    expires_in: 4,
  });
  await harness.render();
  view = visibleTree(harness.getTree());
  assert.equal(findByClass(view, 'oauth2-qr-expired-overlay'), undefined);
  assert.equal(findByClass(view, 'oauth2-refresh'), undefined);
  assert.equal(collectNodes(view, node => node.type === 'QRCode')[0].props.value, 'https://oauth.test/qr-2');
  assert.equal(textOf(findByClass(view, 'oauth2-qr-countdown-value')), '00:04');

  // Advancing 1.5s ticks new countdown down and polls login-2
  await harness.advanceTime(1500);
  await harness.render();
  view = visibleTree(harness.getTree());
  assert.equal(textOf(findByClass(view, 'oauth2-qr-countdown-value')), '00:03');
  assert.ok(harness.pollCalls.some(call => call[0] === 'login-2' && call[1] === 'token-2'));

  harness.unmount();
});

test('expired QR overlay click triggers manual refresh and approves login when scanned', async () => {
  let qrSeq = 0;
  const harness = await createLoginHarness({
    oauth2: {
      scan: { provider_name: '企业扫码', display_type: 'qrcode', device_authorization: false },
    },
    createQr: async () => {
      qrSeq += 1;
      return {
        authorization_url: `https://oauth.test/auth-qr-${qrSeq}`,
        login_id: `auth-login-${qrSeq}`,
        poll_token: `auth-token-${qrSeq}`,
        expires_in: 2,
      };
    },
    poll: async (loginId) => {
      if (loginId === 'auth-login-2') {
        return { status: 'approved', user: { id: 9, user_id: 'alice', username: 'Alice', channel: 'web_client' } };
      }
      return { status: 'pending' };
    },
  });

  await harness.render();
  const tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
  tabs.props.onChange('oauth2:scan');
  await harness.render();

  assert.equal(textOf(findByClass(visibleTree(harness.getTree()), 'oauth2-qr-countdown-value')), '00:02');
  await harness.advanceTime(2000);
  await harness.render();

  const overlay = findByClass(visibleTree(harness.getTree()), 'oauth2-qr-expired-overlay');
  assert.ok(overlay);
  overlay.props.onClick();
  await harness.render();

  assert.equal(harness.qrCalls.length, 2);
  await harness.advanceTime(1200);
  assert.equal(harness.onLoginCalls.length, 1);
  assert.equal(harness.onLoginCalls[0].user_id, 'alice');
  assert.equal(harness.intervals.size, 0);
  assert.equal(harness.timeouts.size, 0);
});

test('server-reported expiry during poll enters expired state while non-expired errors show alert', async () => {
  let pollError: any = new Error('登录请求已失效，请重新发起授权。');
  const harness = await createLoginHarness({
    oauth2: {
      feishu: { provider_name: '飞书', display_type: 'qrcode', device_authorization: true },
    },
    createQr: async () => ({
      authorization_url: 'https://oauth.test/qr',
      login_id: 'login-1',
      poll_token: 'token-1',
      expires_in: 300,
    }),
    poll: async () => { throw pollError; },
  });

  await harness.render();
  const tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
  tabs.props.onChange('oauth2:feishu');
  await harness.render();

  await harness.advanceTime(1200);
  await harness.render();

  // Expired error transitions cleanly to expired QR UI instead of error Alert
  let view = visibleTree(harness.getTree());
  assert.equal(collectNodes(view, node => node.type === 'Alert').length, 0);
  assert.ok(findByClass(view, 'oauth2-qr-expired-overlay'));
  assert.equal(textOf(findByClass(view, 'oauth2-refresh')), '刷新二维码');

  // Non-expired error (e.g. access denied) shows Alert + manual refresh button
  pollError = new Error('设备授权已被拒绝。');
  findByClass(view, 'oauth2-refresh').props.onClick();
  await harness.render();
  await harness.advanceTime(1200);
  await harness.render();
  view = visibleTree(harness.getTree());
  const alert = collectNodes(view, node => node.type === 'Alert')[0];
  assert.ok(alert);
  assert.equal(alert.props.message, '二维码登录失败');
  assert.equal(alert.props.description, '设备授权已被拒绝。');
  assert.equal(textOf(findByClass(view, 'oauth2-refresh')), '刷新二维码');
});

test('background tab visibility return immediately expires stale QR code', async () => {
  const harness = await createLoginHarness({
    oauth2: {
      feishu: { provider_name: '飞书', display_type: 'qrcode', device_authorization: true },
    },
    createQr: async () => ({
      authorization_url: 'https://oauth.test/qr',
      login_id: 'login-1',
      poll_token: 'token-1',
      expires_in: 10,
    }),
    poll: async () => ({ status: 'pending' }),
  });

  await harness.render();
  const tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
  tabs.props.onChange('oauth2:feishu');
  await harness.render();

  assert.equal(textOf(findByClass(visibleTree(harness.getTree()), 'oauth2-qr-countdown-value')), '00:10');
  // Simulate system sleep / background throttling where Date.now() jumps past expiry before timer ticks
  harness.setNow(harness.getNow() + 15_000);
  await harness.emitVisibilityChange('visible');
  await harness.render();

  const view = visibleTree(harness.getTree());
  assert.ok(findByClass(view, 'oauth2-qr-expired-overlay'));
  assert.equal(textOf(findByClass(view, 'oauth2-refresh')), '刷新二维码');
  assert.equal(harness.timeouts.size, 0);
  assert.equal(harness.intervals.size, 0);
});

test('non-expired poll error and refresh failure recover cleanly via refresh button', async () => {
  let qrAttempt = 0;
  let refreshShouldFail = true;
  const harness = await createLoginHarness({
    oauth2: {
      feishu: { provider_name: '飞书', display_type: 'qrcode', device_authorization: true },
    },
    createQr: async () => {
      qrAttempt += 1;
      if (qrAttempt === 2 && refreshShouldFail) {
        throw new Error('服务暂不可用');
      }
      return {
        authorization_url: `https://oauth.test/qr-${qrAttempt}`,
        login_id: `login-${qrAttempt}`,
        poll_token: `token-${qrAttempt}`,
        expires_in: 2,
      };
    },
    poll: async () => ({ status: 'pending' }),
  });

  await harness.render();
  const tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
  tabs.props.onChange('oauth2:feishu');
  await harness.render();

  // Expire first QR
  await harness.advanceTime(2000);
  await harness.render();
  let view = visibleTree(harness.getTree());
  assert.ok(findByClass(view, 'oauth2-refresh'));

  // Manual refresh fails -> displays error Alert and keeps refresh button available
  findByClass(view, 'oauth2-refresh').props.onClick();
  await harness.render();
  view = visibleTree(harness.getTree());
  const alert = collectNodes(view, node => node.type === 'Alert')[0];
  assert.ok(alert);
  assert.equal(alert.props.message, '二维码登录失败');
  assert.equal(alert.props.description, '服务暂不可用');
  assert.equal(textOf(findByClass(view, 'oauth2-refresh')), '刷新二维码');

  // Retry refresh succeeds -> restores QR code and countdown
  refreshShouldFail = false;
  findByClass(view, 'oauth2-refresh').props.onClick();
  await harness.render();
  view = visibleTree(harness.getTree());
  assert.equal(collectNodes(view, node => node.type === 'Alert').length, 0);
  assert.equal(collectNodes(view, node => node.type === 'QRCode')[0].props.value, 'https://oauth.test/qr-3');
  assert.equal(textOf(findByClass(view, 'oauth2-qr-countdown-value')), '00:02');
});

test('device login displays the fallback code only while the QR or link is valid', async () => {
  for (const display_type of ['qrcode', 'link'] as const) {
    const url = 'https://oauth.test/verify';
    const harness = await createLoginHarness({
      search: '?oauth2provider=device',
      oauth2: { device: { provider_name: '飞书', display_type, device_authorization: true } },
      createQr: async () => ({
        authorization_url: url, user_code: 'ABCD-1234', login_id: 'login', poll_token: 'token', expires_in: 4,
      }),
      poll: async () => ({ status: 'pending' }),
    });
    const view = visibleTree(await harness.render());
    assert.match(textOf(view), /请在授权页面输入用户码 ABCD-1234/);
    if (display_type === 'qrcode') {
      assert.equal(collectNodes(view, node => node.type === 'QRCode')[0].props.value, url);
    } else {
      assert.equal(findByClass(view, 'oauth2-link-button').props.href, url);
    }
    await harness.advanceTime(4000);
    assert.doesNotMatch(textOf(visibleTree(harness.getTree())), /ABCD-1234/);
    harness.unmount();
  }
});

test('device link mode auto-generates link without user_code, shows countdown, stops polling on expiry and refreshes manually', async () => {
  let seq = 0;
  const harness = await createLoginHarness({
    oauth2: {
      feishu: { provider_name: '飞书', display_type: 'qrcode', device_authorization: true },
      deviceLink: { provider_name: '飞书链接', display_type: 'link', device_authorization: true },
    },
    createQr: async (providerKey) => {
      seq += 1;
      return {
        authorization_url: `https://oauth.test/${providerKey}-${seq}`,
        login_id: `login-${seq}`,
        poll_token: `token-${seq}`,
        expires_in: 4,
      };
    },
    poll: async () => ({ status: 'pending' }),
  });

  await harness.render();
  let tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
  tabs.props.onChange('oauth2:feishu');
  await harness.render();
  assert.equal(harness.intervals.size, 1);
  assert.equal(harness.visibilityListeners.size, 1);

  // Switch to password tab -> timers & visibility listener cleaned up, password form visible
  tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
  tabs.props.onChange('password');
  await harness.render();
  assert.equal(harness.intervals.size, 0);
  assert.equal(harness.timeouts.size, 0);
  assert.equal(harness.visibilityListeners.size, 0);
  assert.equal(findByClass(visibleTree(harness.getTree()), 'oauth2-qr-countdown'), undefined);

  // Switch to device link mode -> immediately generates link without clicking 开始授权, hides user_code/verification_uri
  tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
  tabs.props.onChange('oauth2:deviceLink');
  await harness.render();
  let view = visibleTree(harness.getTree());
  assert.equal(harness.qrCalls.length, 2);
  assert.equal(findButtons(view).find(btn => textOf(btn) === '开始授权'), undefined);
  assert.doesNotMatch(textOf(view), /ABCD-1234|oauth\.test\/verify|核对用户码/);

  // Link button opens in new tab and shows link validity countdown
  const activeLinkBtn = findByClass(view, 'oauth2-link-button');
  assert.ok(activeLinkBtn);
  assert.equal(activeLinkBtn.props.href, 'https://oauth.test/deviceLink-2');
  assert.equal(activeLinkBtn.props.target, '_blank');
  assert.equal(activeLinkBtn.props.rel, 'noopener noreferrer');
  assert.equal(textOf(findByClass(view, 'oauth2-qr-countdown-value')), '00:04');
  assert.match(textOf(findByClass(view, 'oauth2-qr-countdown')), /链接有效倒计时：00:04/);

  // Advance 1.5s -> polling starts
  await harness.advanceTime(1500);
  await harness.render();
  assert.ok(harness.pollCalls.some(call => call[0] === 'login-2'));

  // Advance past 4s -> expires, stops polling, does NOT auto-refresh, shows manual refresh button
  await harness.advanceTime(3000);
  await harness.render();
  view = visibleTree(harness.getTree());
  assert.equal(harness.qrCalls.length, 2);
  assert.equal(harness.intervals.size, 0);
  assert.equal(harness.timeouts.size, 0);
  assert.equal(collectNodes(view, node => node.type === 'Button' && Boolean(node.props.href)).length, 0);
  assert.match(textOf(view), /授权链接已过期/);
  const refreshBtn = findByClass(view, 'oauth2-link-button');
  assert.ok(refreshBtn);
  assert.equal(textOf(refreshBtn), '刷新链接');

  // Advancing further sends zero poll requests
  const pollsAtExpiry = harness.pollCalls.length;
  await harness.advanceTime(5000);
  await harness.render();
  assert.equal(harness.pollCalls.length, pollsAtExpiry);

  // Clicking manual refresh generates fresh link and restores countdown & polling
  refreshBtn.props.onClick();
  await harness.render();
  view = visibleTree(harness.getTree());
  assert.equal(harness.qrCalls.length, 3);
  assert.equal(findByClass(view, 'oauth2-link-button').props.href, 'https://oauth.test/deviceLink-3');
  assert.equal(textOf(findByClass(view, 'oauth2-qr-countdown-value')), '00:04');

  harness.unmount();
});

test('authorization code QR link starts a direct login in the current tab and stops QR polling', async () => {
  let sequence = 0;
  const harness = await createLoginHarness({
    search: '?state=state-token-1234567890',
    oauth2: {
      auth: { provider_name: '统一认证', display_type: 'qrcode', device_authorization: false },
    },
    createQr: async () => ({
      authorization_url: `https://oauth.test/authorize-${++sequence}`,
      login_id: 'auth-login',
      poll_token: 'auth-token',
      expires_in: 60,
    }),
    poll: async () => ({ status: 'pending' }),
  });
  await harness.render();
  collectNodes(harness.getTree(), node => node.type === 'Tabs')[0].props.onChange('oauth2:auth');
  await harness.render();
  const link = findButtons(visibleTree(harness.getTree())).find(button => button.props.type === 'link');
  assert.equal(link.props.size, 'small');
  assert.equal(link.props.target, undefined);
  assert.deepEqual(harness.redirects, []);
  link.props.onClick();
  await harness.render();
  assert.deepEqual(harness.qrCalls, [
    ['auth', 'state-token-1234567890', 'web_client', false],
    ['auth', 'state-token-1234567890', 'web_client', true],
  ]);
  assert.deepEqual(harness.redirects, ['https://oauth.test/authorize-2']);
  assert.equal(harness.intervals.size, 0);
  assert.equal(harness.timeouts.size, 0);
  harness.unmount();
});

test('authorization_code link mode uses same-tab link, shows countdown, polls while active, and requires manual refresh on expiry', async () => {
  let seq = 0;
  const harness = await createLoginHarness({
    oauth2: {
      authLink: { provider_name: '统一认证', display_type: 'link', device_authorization: false },
    },
    createQr: async () => {
      seq += 1;
      return {
        authorization_url: `https://oauth.test/authorize-${seq}`,
        login_id: `auth-login-${seq}`,
        poll_token: `auth-token-${seq}`,
        expires_in: 3,
      };
    },
    poll: async () => ({ status: 'pending' }),
  });

  await harness.render();
  const tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
  tabs.props.onChange('oauth2:authLink');
  await harness.render();

  let view = visibleTree(harness.getTree());
  const linkBtn = findByClass(view, 'oauth2-link-button');
  assert.equal(linkBtn.props.href, 'https://oauth.test/authorize-1');
  assert.equal(linkBtn.props.target, undefined);
  assert.equal(harness.intervals.size, 1);
  assert.equal(textOf(findByClass(view, 'oauth2-qr-countdown-value')), '00:03');

  // Polling runs while countdown ticks down
  await harness.advanceTime(1200);
  await harness.render();
  assert.equal(harness.pollCalls.length, 1);
  assert.equal(textOf(findByClass(visibleTree(harness.getTree()), 'oauth2-qr-countdown-value')), '00:02');

  // Reaching 00:00 stops both polling and countdown, shows manual refresh button
  await harness.advanceTime(2000);
  await harness.render();
  view = visibleTree(harness.getTree());
  const pollsAtExpiry = harness.pollCalls.length;
  await harness.advanceTime(3000);
  await harness.render();
  assert.equal(harness.pollCalls.length, pollsAtExpiry);
  assert.equal(harness.intervals.size, 0);
  assert.equal(harness.timeouts.size, 0);
  assert.match(textOf(view), /授权链接已过期/);
  assert.equal(textOf(findByClass(view, 'oauth2-link-button')), '刷新链接');
  harness.unmount();

  // Server reports 404 expired -> stops polling, enters expired link UI instead of error Alert
  const expiredHarness = await createLoginHarness({
    oauth2: {
      authLink: { provider_name: '统一认证', display_type: 'link', device_authorization: false },
    },
    createQr: async () => ({
      authorization_url: 'https://oauth.test/authorize-1',
      login_id: 'auth-login-1',
      poll_token: 'auth-token-1',
      expires_in: 60,
    }),
    poll: async () => { throw new Error('登录请求已失效，请重新发起授权。'); },
  });
  await expiredHarness.render();
  collectNodes(expiredHarness.getTree(), node => node.type === 'Tabs')[0].props.onChange('oauth2:authLink');
  await expiredHarness.render();
  await expiredHarness.advanceTime(1200);
  await expiredHarness.render();
  view = visibleTree(expiredHarness.getTree());
  assert.equal(collectNodes(view, node => node.type === 'Alert').length, 0);
  assert.match(textOf(view), /授权链接已过期/);
  assert.equal(textOf(findByClass(view, 'oauth2-link-button')), '刷新链接');
  assert.equal(expiredHarness.intervals.size, 0);
  assert.equal(expiredHarness.timeouts.size, 0);
  expiredHarness.unmount();
});

test('every polling combination of (device/authorization_code) x (qrcode/link) runs countdown in lockstep with polling', async () => {
  const matrix = [
    { name: 'device + qrcode', device_authorization: true, display_type: 'qrcode' as const, expectedPrefix: '二维码有效倒计时：' },
    { name: 'device + link', device_authorization: true, display_type: 'link' as const, expectedPrefix: '链接有效倒计时：' },
    { name: 'auth_code + qrcode', device_authorization: false, display_type: 'qrcode' as const, expectedPrefix: '二维码有效倒计时：' },
    { name: 'auth_code + link', device_authorization: false, display_type: 'link' as const, expectedPrefix: '链接有效倒计时：' },
  ];

  for (const item of matrix) {
    const harness = await createLoginHarness({
      oauth2: {
        provider: {
          provider_name: item.name,
          display_type: item.display_type,
          device_authorization: item.device_authorization,
        },
      },
      createQr: async () => ({
        authorization_url: `https://oauth.test/${item.device_authorization ? 'device' : 'auth'}-${item.display_type}`,
        login_id: `login-${item.name}`,
        poll_token: `token-${item.name}`,
        expires_in: 5,
      }),
      poll: async () => ({ status: 'pending' }),
    });

    await harness.render();
    const tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
    tabs.props.onChange('oauth2:provider');
    await harness.render();

    // Active: polling timer armed AND countdown timer armed AND countdown text rendered
    assert.equal(harness.qrCalls.length, 1, `${item.name}: creates login once`);
    assert.equal(harness.intervals.size, 1, `${item.name}: countdown interval armed`);
    assert.equal(harness.timeouts.size, 1, `${item.name}: poll timeout armed`);

    let view = visibleTree(harness.getTree());
    const countdown = findByClass(view, 'oauth2-qr-countdown');
    assert.ok(countdown, `${item.name}: countdown element rendered`);
    assert.match(textOf(countdown), new RegExp(`${item.expectedPrefix}00:05`));

    // Advance 1.5s -> poll executes AND countdown ticks down
    await harness.advanceTime(1500);
    await harness.render();
    assert.equal(harness.pollCalls.length, 1, `${item.name}: poll executed`);
    view = visibleTree(harness.getTree());
    assert.equal(textOf(findByClass(view, 'oauth2-qr-countdown-value')), '00:04', `${item.name}: countdown ticked`);

    // Advance to expiry (total 5s) -> both polling and countdown stop, manual refresh button shown
    await harness.advanceTime(3500);
    await harness.render();
    const pollsAtExpiry = harness.pollCalls.length;
    await harness.advanceTime(4000);
    await harness.render();
    assert.equal(harness.pollCalls.length, pollsAtExpiry, `${item.name}: polling stopped after expiry`);
    assert.equal(harness.intervals.size, 0, `${item.name}: countdown interval cleared`);
    assert.equal(harness.timeouts.size, 0, `${item.name}: poll timeout cleared`);
    view = visibleTree(harness.getTree());
    assert.ok(findByClass(view, 'oauth2-refresh') || findByClass(view, 'oauth2-link-button'), `${item.name}: manual refresh shown`);

    harness.unmount();
  }
});

test('oauth2provider query preselects device link without auto-redirect while auth-code link auto-redirects without polling', async () => {
  const baseCreate = async (providerKey: string) => ({
    authorization_url: `https://oauth.test/go/${providerKey}`,
    login_id: `login-${providerKey}`,
    poll_token: `token-${providerKey}`,
    expires_in: 30,
  });

  // Device link with ?oauth2provider=devLink -> preselects tab and starts link + countdown + polling
  const devHarness = await createLoginHarness({
    search: '?oauth2provider=devLink',
    oauth2: {
      devLink: { provider_name: '飞书设备', display_type: 'link', device_authorization: true },
    },
    createQr: baseCreate,
    poll: async () => ({ status: 'pending' }),
  });
  await devHarness.render();
  const devView = visibleTree(devHarness.getTree());
  assert.equal(collectNodes(devHarness.getTree(), node => node.type === 'Spin').length, 0);
  assert.equal(devHarness.redirects.length, 0);
  assert.equal(findByClass(devView, 'oauth2-link-button').props.target, '_blank');
  assert.equal(textOf(findByClass(devView, 'oauth2-qr-countdown-value')), '00:30');
  assert.doesNotMatch(textOf(devView), /WXYZ-9999|oauth\.test\/verify/);
  devHarness.unmount();

  // Auth-code link with ?oauth2provider=authLink -> auto-redirects without polling or countdown
  const authHarness = await createLoginHarness({
    search: '?oauth2provider=authLink',
    oauth2: {
      authLink: { provider_name: '飞书授权码', display_type: 'link', device_authorization: false },
    },
    createQr: baseCreate,
    poll: async () => ({ status: 'pending' }),
  });
  await authHarness.render();
  const authTree = authHarness.getTree();
  assert.equal(findByClass(authTree, 'oauth2-auto-redirect') !== undefined, true);
  assert.deepEqual(authHarness.redirects, ['https://oauth.test/go/authLink']);
  assert.equal(findByClass(authTree, 'oauth2-qr-countdown'), undefined);
  assert.equal(authHarness.intervals.size, 0);
  assert.equal(authHarness.timeouts.size, 0);
  authHarness.unmount();
});

test('api.ts throws ApiError with HTTP status code for QR poll expiration detection', async () => {
  let status = 404;
  let detail = '登录请求已失效，请重新发起授权。';
  const context = vm.createContext({
    Headers, FormData, URLSearchParams, Event, Response,
    window: { dispatchEvent() {} },
    fetch: async () => Response.json({ detail }, { status }),
  });
  const source = ts.transpileModule(readFileSync(new URL('../src/api.ts', import.meta.url), 'utf8'), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
  }).outputText;
  const module = new vm.SourceTextModule(source, { context });
  await module.link(() => { throw new Error('Only type imports are expected'); });
  await module.evaluate();
  const api = module.namespace as { ApiError: any; authApi: { pollOAuth2: (id: string, token: string) => Promise<any> } };

  await assert.rejects(
    api.authApi.pollOAuth2('login-1', 'token-1'),
    (error: any) => error instanceof api.ApiError && error.status === 404 && error.message === '登录请求已失效，请重新发起授权。',
  );

  status = 400;
  detail = '设备授权已过期，请重新发起授权。';
  await assert.rejects(
    api.authApi.pollOAuth2('login-1', 'token-1'),
    (error: any) => error instanceof api.ApiError && error.status === 400 && error.message === '设备授权已过期，请重新发起授权。',
  );
});

test('in-flight poll approval still logs in right as countdown reaches zero', async () => {
  let resolvePoll: ((value: any) => void) | undefined;
  let pollCount = 0;
  const harness = await createLoginHarness({
    oauth2: {
      feishu: { provider_name: '飞书', display_type: 'qrcode', device_authorization: true },
    },
    createQr: async () => ({
      authorization_url: 'https://oauth.test/qr',
      login_id: 'login-1',
      poll_token: 'token-1',
      expires_in: 4,
    }),
    poll: async () => {
      pollCount += 1;
      if (pollCount === 2) {
        return new Promise(resolve => { resolvePoll = resolve; });
      }
      return { status: 'pending' };
    },
  });

  await harness.render();
  const tabs = collectNodes(harness.getTree(), node => node.type === 'Tabs')[0];
  tabs.props.onChange('oauth2:feishu');
  await harness.render();

  // At t = 1.2s first poll returns pending and schedules second poll at t = 2.7s
  await harness.advanceTime(2700);
  assert.equal(pollCount, 2);
  assert.ok(resolvePoll);

  // Reach expiry at t = 4.0s while second poll is still in flight
  await harness.advanceTime(1300);
  await harness.render();
  assert.ok(findByClass(visibleTree(harness.getTree()), 'oauth2-qr-expired-overlay'));

  // Approval response arrives from the in-flight poll
  resolvePoll!({ status: 'approved', user: { id: 3, user_id: 'bob', username: 'Bob', channel: 'web_client' } });
  await harness.render();
  assert.equal(harness.onLoginCalls.length, 1);
  assert.equal(harness.onLoginCalls[0].user_id, 'bob');
});

test('a late poll cannot change the login after manual refresh', async () => {
  for (const status of ['pending', 'approved', 'error']) {
    let finishPoll!: () => void;
    let sequence = 0;
    const harness = await createLoginHarness({
      search: '?oauth2provider=feishu',
      oauth2: {
        feishu: { provider_name: '飞书', display_type: 'qrcode', device_authorization: true },
      },
      createQr: async () => ({
        authorization_url: `https://oauth.test/qr-${++sequence}`,
        login_id: `login-${sequence}`,
        poll_token: `token-${sequence}`,
        expires_in: 4,
      }),
      poll: async () => new Promise((resolve, reject) => {
        finishPoll = () => {
          if (status === 'error') reject(new Error('Network error'));
          else resolve({ status, user: { user_id: 'old' } });
        };
      }),
    });
    await harness.render();
    await harness.advanceTime(4000);
    findByClass(visibleTree(harness.getTree()), 'oauth2-qr-expired-overlay').props.onClick();
    await harness.render();
    finishPoll();
    await harness.advanceTime(1200);
    assert.deepEqual(harness.onLoginCalls, []);
    assert.deepEqual(harness.pollCalls, [['login-1', 'token-1'], ['login-2', 'token-2']]);
    assert.equal(textOf(findByClass(visibleTree(harness.getTree()), 'oauth2-qr-countdown-value')), '00:03');
    harness.unmount();
  }
});
