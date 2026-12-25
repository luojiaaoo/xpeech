import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import ts from 'typescript';

async function appHarness(search: string, currentUser: any = null, configError?: Error) {
  const initialURL = new URL(`https://assistant.test/${search}`);
  const location = { href: initialURL.href, search: initialURL.search };
  const calls: any[] = [];
  const slots: any[] = [];
  let cursor = 0;
  let effects: Function[] = [];
  let lazyIndex = 0;
  const channel = initialURL.searchParams.get('channel') ?? 'web_client';
  const config = { system_name: channel === 'crm' ? '客户服务助手' : '默认助手', channel, recommended_questions: channel === 'crm' ? ['查询客户'] : null, oauth2: {}, copyright_text: '' };
  const user = { id: 1, user_id: 'admin', username: 'Admin', channel: 'crm', is_admin: false };
  const document = { title: '' };
  const context = vm.createContext({
    URL, URLSearchParams, document,
    window: {
      location,
      history: {
        state: null,
        replaceState(_state: any, _title: string, target: string) {
          location.href = new URL(target, location.href).href;
          location.search = new URL(location.href).search;
        },
      },
    },
  });
  const values: Record<string, Record<string, any>> = {
    react: {
      lazy: () => ['LoginPage', 'StatisticsDashboard', 'UserManagement', 'EmbeddedApp'][lazyIndex++],
      Suspense: 'Suspense',
      useState(initial: any) {
        const index = cursor++;
        if (!slots[index]) {
          slots[index] = { value: initial, set: (value: any) => { slots[index].value = value; } };
        }
        return [slots[index].value, slots[index].set];
      },
      useEffect(effect: Function, deps: any[]) {
        const index = cursor++;
        if (!slots[index] || deps.some((value, i) => !Object.is(value, slots[index][i]))) {
          effects.push(effect);
          slots[index] = deps;
        }
      },
    },
    'react/jsx-runtime': { Fragment: 'Fragment', jsx: (type: any, props: any) => ({ type, props }), jsxs: (type: any, props: any) => ({ type, props }) },
    antd: {
      ...Object.fromEntries(['Alert', 'Avatar', 'Button', 'Dropdown', 'Input', 'Modal', 'Skeleton', 'Space'].map(name => [name, name])),
      Form: { useForm: () => [{}], Item: 'FormItem' },
      Layout: { Header: 'Header', Content: 'Content' }, Typography: { Text: 'Text' }, message: { error() {}, success() {} },
    },
    '@ant-design/icons': Object.fromEntries([
      'DashboardOutlined', 'DownOutlined', 'LockOutlined', 'LogoutOutlined', 'SettingOutlined', 'TeamOutlined',
    ].map(name => [name, name])),
    './api': {
      appApi: { async config(channel?: string) { calls.push(['config', channel]); if (configError) throw configError; return config; } },
      authApi: {
        async me() { return currentUser; },
        async logout() { calls.push(['logout']); },
        async injectPrompt(state: string) { calls.push(['injectPrompt', state]); return { user_prefix: '注入内容' }; },
      },
    },
    './pendingUserPrefix': { savePendingUserPrefix(text: string) { calls.push(['draft', text]); } },
    './ChatWorkspace': { default: 'ChatWorkspace' },
    './ChatLoading': { EmbeddedLoading: 'EmbeddedLoading' },
  };
  const source = ts.transpileModule(readFileSync(new URL('../src/App.tsx', import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.ESNext, jsx: ts.JsxEmit.ReactJSX },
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
  return {
    location, calls, config, document, user,
    render() {
      cursor = 0;
      const root = (module.namespace.default as Function)();
      return typeof root.type === 'function' ? root.type(root.props) : root;
    },
    async flush() {
      const pending = effects;
      effects = [];
      pending.forEach(effect => effect());
      await new Promise(resolve => setTimeout(resolve, 0));
    },
  };
}

function find(tree: any, type: string): any {
  if (!tree || typeof tree !== 'object') return undefined;
  if (tree.type === type) return tree;
  return Object.values(tree.props ?? {}).flat().map(child => find(child, type)).find(Boolean);
}

test('the configured attribution is passed only to the login page', async () => {
  const app = await appHarness('?channel=crm');
  app.config.copyright_text = '出品方：示例团队\n产权方：示例公司';
  app.render();
  await app.flush();

  const login = find(app.render(), 'LoginPage');
  assert.equal(login.props.copyrightText, app.config.copyright_text);
  login.props.onLogin(app.user);
  assert.equal(find(app.render(), 'ChatWorkspace').props.copyrightText, undefined);
});

test('custom login preserves the channel and fills the state draft without a feature switch', async () => {
  const app = await appHarness('?channel=crm&state=preserved#chat');
  app.render();
  await app.flush();
  let tree = app.render();
  const login = find(tree, 'LoginPage');
  assert.equal(login.props.systemName, '客户服务助手');
  assert.equal(login.props.channel, 'crm');
  assert.equal(app.calls[0][1], 'crm');
  assert.equal(app.document.title, '客户服务助手');
  login.props.onLogin(app.user);
  tree = app.render();
  await app.flush();
  assert.equal(new URL(app.location.href).searchParams.get('channel'), 'crm');
  assert.equal(new URL(app.location.href).searchParams.has('state'), false);
  assert.ok(app.calls.some(call => call[0] === 'injectPrompt' && call[1] === 'preserved'));
  assert.ok(app.calls.some(call => call[0] === 'draft' && call[1] === '注入内容'));
  assert.equal(new URL(app.location.href).hash, '#chat');
  const workspace = find(tree, 'ChatWorkspace');
  assert.equal(workspace.props.systemName, '客户服务助手');
  assert.deepEqual(workspace.props.recommendedQuestions, ['查询客户']);
  find(tree, 'Dropdown').props.menu.onClick({ key: 'logout' });
  await app.flush();
  assert.ok(find(app.render(), 'LoginPage'));
  assert.equal(new URL(app.location.href).searchParams.get('channel'), 'crm');
});

test('the URL selects the channel and only a matching login session opens the workspace', async () => {
  for (const query of ['', '?channel=crm', '?channel=web_client']) {
    for (const channel of ['crm', 'web_client']) {
      const app = await appHarness(query, { id: 1, username: 'Admin', channel, is_admin: false });
      app.render();
      await app.flush();
      const tree = app.render();
      const requestedChannel = new URLSearchParams(query).get('channel');
      const selectedChannel = requestedChannel ?? 'web_client';
      assert.ok(find(tree, channel === selectedChannel ? 'ChatWorkspace' : 'LoginPage'));
      assert.equal(app.calls[0][1], requestedChannel ?? undefined);
      assert.equal(app.document.title, selectedChannel === 'crm' ? '客户服务助手' : '默认助手');
      assert.equal(app.location.search, query);
    }
  }
});

test('channel and embed cannot be combined and invalid channels display a useful error', async () => {
  for (const query of ['?channel=crm&embed=1', '?embed=0']) {
    const app = await appHarness(query);
    const tree = app.render();
    assert.equal(tree.type, 'Alert');
    assert.equal(app.calls.length, 0);
  }
  const app = await appHarness('?channel=unknown', null, new Error('该 channel 未允许通过 Web 登录'));
  app.render();
  await app.flush();
  const tree = app.render();
  assert.equal(tree.type, 'Alert');
  assert.match(tree.props.description, /未允许/);
  const embed = await appHarness('?embed=1');
  assert.ok(find(embed.render(), 'EmbeddedApp'));
  assert.equal(embed.calls.length, 0);
});

test('login and OAuth2 send the selected channel while embedded config omits login cookies', async () => {
  const calls: { url: string; init: RequestInit }[] = [];
  const context = vm.createContext({
    Headers, FormData, URLSearchParams,
    async fetch(url: string, init: RequestInit) {
      calls.push({ url, init });
      return Response.json({});
    },
  });
  const source = ts.transpileModule(readFileSync(new URL('../src/api.ts', import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.ESNext },
  }).outputText;
  const module = new vm.SourceTextModule(source, { context });
  await module.link(() => { throw new Error('Only type imports are expected'); });
  await module.evaluate();
  const api = module.namespace as any;
  await api.appApi.config('crm');
  await api.appApi.config(undefined, { credentials: 'omit' });
  await api.authApi.login('alice', 'password', 'crm');
  await Promise.all([
    api.authApi.createOAuth2Qr('test', undefined, 'crm'),
    api.authApi.createOAuth2Qr('test', undefined, 'crm'),
    api.authApi.createOAuth2Qr('test', undefined, 'erp'),
    api.authApi.createOAuth2Qr('test', undefined, 'crm', true),
  ]);
  assert.equal(calls[0].url, '/api/config?channel=crm');
  assert.equal(calls[0].init.credentials, 'same-origin');
  assert.equal(calls[1].url, '/api/config');
  assert.equal(calls[1].init.credentials, 'omit');
  assert.equal(JSON.parse(String(calls[2].init.body)).channel, 'crm');
  const oauthCalls = calls.filter(call => call.url === '/api/auth/oauth2/qr');
  assert.equal(oauthCalls.length, 3);
  assert.deepEqual(oauthCalls.map(call => JSON.parse(String(call.init.body))), [
    { provider_key: 'test', channel: 'crm' },
    { provider_key: 'test', channel: 'erp' },
    { provider_key: 'test', channel: 'crm', direct_login: true },
  ]);
});
