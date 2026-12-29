import type {
  AppConfig,
  ChatCommandCatalog,
  WorkspaceEntries,
  ChatEvent,
  ChatHistory,
  ChatHistorySession,
  CommandReply,
  StatisticsLatestRecords,
  StatisticsOverview,
  StatisticsRecords,
  StatisticsSessions,
  StatisticsTimeseries,
  StatisticsUpdates,
  StatisticsUsers,
  OAuth2PollResult,
  OAuth2QrLogin,
  User,
} from './types';

let memoryJWT: string | null = null;
let memorySenderName: string | null = null;
let memorySessionMetadata: Record<string, unknown> = {};

export function setEmbeddedJWT(
  token: string | null, senderName: string | null = null, sessionMetadata: Record<string, unknown> = {},
) {
  memoryJWT = token;
  memorySenderName = token ? senderName : null;
  memorySessionMetadata = token ? sessionMetadata : {};
}

function authHeaders(initial?: HeadersInit): Headers {
  const headers = new Headers(initial);
  if (memoryJWT) headers.set('Authorization', `Bearer ${memoryJWT}`);
  return headers;
}

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function jwtExpired() {
  if (memoryJWT) window.dispatchEvent(new Event('xpeech:jwt-expired'));
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = authHeaders(init?.headers);
  if (!(init?.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const response = await fetch(url, {
    ...init,
    credentials: init?.credentials ?? (memoryJWT ? 'omit' : 'same-origin'),
    headers,
  });
  if (!response.ok) {
    if (response.status === 401) jwtExpired();
    let detail = `${response.status} ${response.statusText}`;
    try {
      detail = (await response.json()).detail || detail;
    } catch {
      // Keep HTTP fallback.
    }
    throw new ApiError(detail, response.status);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

const injectPromptRequests = new Map<string, Promise<{ user_prefix: string }>>();
const oauth2CreateRequests = new Map<string, Promise<OAuth2QrLogin>>();

function injectPrompt(state: string) {
  const existing = injectPromptRequests.get(state);
  if (existing) return existing;

  const pending = request<{ user_prefix: string }>(
    `/api/auth/inject-prompt?${new URLSearchParams({ state }).toString()}`,
  ).finally(() => {
    if (injectPromptRequests.get(state) === pending) injectPromptRequests.delete(state);
  });
  injectPromptRequests.set(state, pending);
  return pending;
}

function createOAuth2Qr(providerKey: string, state?: string, channel?: string, directLogin = false) {
  const create = () => request<OAuth2QrLogin>('/api/auth/oauth2/qr', {
    method: 'POST',
    body: JSON.stringify({
      provider_key: providerKey,
      ...(state ? { state } : {}),
      ...(channel ? { channel } : {}),
      ...(directLogin ? { direct_login: true } : {}),
    }),
  });
  const requestKey = JSON.stringify([providerKey, state ?? null, channel ?? null, directLogin]);

  const existing = oauth2CreateRequests.get(requestKey);
  if (existing) return existing;
  const pending = create().finally(() => {
    if (oauth2CreateRequests.get(requestKey) === pending) oauth2CreateRequests.delete(requestKey);
  });
  oauth2CreateRequests.set(requestKey, pending);
  return pending;
}

export const authApi = {
  me: () => request<User>('/api/auth/me'),
  login: (userId: string, password: string, channel?: string) =>
    request<User>('/api/auth/login', { method: 'POST', body: JSON.stringify({ user_id: userId, password, ...(channel ? { channel } : {}) }) }),
  logout: () => request<void>('/api/auth/logout', { method: 'POST' }),
  changePassword: (newPassword: string) => request<void>('/api/auth/password', {
    method: 'PATCH',
    body: JSON.stringify({ new_password: newPassword }),
  }),
  injectPrompt,
  createOAuth2Qr,
  pollOAuth2: (loginId: string, pollToken: string) => request<OAuth2PollResult>('/api/auth/oauth2/poll', {
    method: 'POST',
    body: JSON.stringify({ login_id: loginId, poll_token: pollToken }),
  }),
};

export const appApi = {
  config: (channel?: string, options?: Pick<RequestInit, 'credentials'>) => request<AppConfig>(
    `/api/config${channel === undefined ? '' : `?${new URLSearchParams({ channel })}`}`,
    options,
  ),
};

export const historyApi = {
  list: (signal?: AbortSignal) => request<ChatHistorySession[]>('/api/history/sessions', { signal }),
  get: (sessionId: string, signal?: AbortSignal) => request<ChatHistory>(
    `/api/history/sessions/${encodeURIComponent(sessionId)}`,
    { signal },
  ),
};

export const chatCommandApi = {
  catalog: (signal?: AbortSignal) => request<ChatCommandCatalog>('/api/chat_command', { signal }),
  searchFiles: async (query: string, signal?: AbortSignal): Promise<WorkspaceEntries> => {
    try {
      return await request<WorkspaceEntries>(`/api/files/search?${new URLSearchParams({ query })}`, { signal });
    } catch (error) {
      if (error instanceof Error && error.message === 'Invalid glob pattern') return { entries: [], truncated: false };
      throw error;
    }
  },
  files: (
    path: string, query: string, signal?: AbortSignal, offset = 0,
    { initialLoad = false }: { initialLoad?: boolean } = {},
  ) => request<WorkspaceEntries>(
    `/api/files/list?${new URLSearchParams({
      path, query, ...(offset ? { offset: String(offset) } : {}),
      ...(initialLoad ? { initial_load: 'true' } : {}),
    })}`, { signal },
  ),
};

export async function getFile(path: string, signal?: AbortSignal): Promise<File> {
  const response = await fetch(`/api/files?${new URLSearchParams({ path })}`, {
    credentials: memoryJWT ? 'omit' : 'same-origin',
    headers: authHeaders(),
    signal,
  });
  if (!response.ok) {
    if (response.status === 401) jwtExpired();
    throw new Error('文件下载失败');
  }
  const blob = await response.blob();
  signal?.throwIfAborted();
  return new File([blob], path.split(/[\\/]/).pop() || 'download', { type: blob.type });
}

export async function downloadFile(path: string, signal?: AbortSignal) {
  const file = await getFile(path, signal);
  signal?.throwIfAborted();
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = file.name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const userApi = {
  list: () => request<User[]>('/api/admin/users'),
  create: (values: { username: string; user_id: string; password: string; is_admin: boolean }) =>
    request<User>('/api/admin/users', { method: 'POST', body: JSON.stringify(values) }),
  update: (id: number, values: { username?: string; user_id?: string; password?: string; is_admin?: boolean; is_active?: boolean }) =>
    request<User>(`/api/admin/users/${id}`, { method: 'PATCH', body: JSON.stringify(values) }),
  remove: (id: number) => request<void>(`/api/admin/users/${id}`, { method: 'DELETE' }),
};

function statisticsUrl(path: string, startAt?: string, extra: Record<string, string | string[]> = {}) {
  const params = new URLSearchParams();
  Object.entries(extra).forEach(([key, value]) => {
    if (Array.isArray(value)) value.forEach((item) => params.append(key, item));
    else params.set(key, value);
  });
  if (startAt) params.set('start_at', startAt);
  const query = params.toString();
  return `/api/statistics${path}${query ? `?${query}` : ''}`;
}

export const statisticsApi = {
  overview: (startAt?: string) => request<StatisticsOverview>(statisticsUrl('', startAt)),
  timeseries: (startAt?: string) => request<StatisticsTimeseries>(statisticsUrl('/timeseries', startAt, {
    granularity: 'day',
    timezone: 'Asia/Shanghai',
  })),
  channels: () => request<string[]>('/api/statistics/channels'),
  users: (startAt?: string, limit = 20, offset = 0, channel?: string) => request<StatisticsUsers>(statisticsUrl('/users', startAt, {
    timezone: 'Asia/Shanghai',
    limit: String(limit),
    offset: String(offset),
    ...(channel ? { channel } : {}),
  })),
  sessions: (startAt?: string) => request<StatisticsSessions>(statisticsUrl('/sessions', startAt, {
    limit: '8',
  })),
  latestRecords: () => request<StatisticsLatestRecords>('/api/statistics/records/latest?limit=20'),
  updates: (dataAsOf: string | null, startAt?: string) => request<StatisticsUpdates>(
    statisticsUrl('/updates', startAt, dataAsOf ? { data_as_of: dataAsOf } : {}),
  ),
  records: (userId: string, limit = 10) => request<StatisticsRecords>(
    statisticsUrl('/records', undefined, {
      user_id: userId,
      limit: String(limit),
    }),
  ),
  searchRecords: (channel: string, userIds: string[], keyword: string, limit = 10) => request<StatisticsRecords>(
    statisticsUrl('/records', undefined, {
      channel,
      user_id: userIds,
      ...(keyword ? { keyword } : {}),
      limit: String(limit),
    }),
  ),
  exportRecords: async (channel: string, userIds: string[], keyword: string) => {
    const response = await fetch(statisticsUrl('/records/export', undefined, {
      channel,
      user_id: userIds,
      ...(keyword ? { keyword } : {}),
    }), {
      credentials: memoryJWT ? 'omit' : 'same-origin',
      headers: authHeaders(),
    });
    if (!response.ok) {
      if (response.status === 401) jwtExpired();
      throw new Error(await response.text());
    }
    return response.blob();
  },
  recordYaml: async (recordId: number) => {
    const response = await fetch(`/api/statistics/records/${recordId}/yaml`, {
      credentials: memoryJWT ? 'omit' : 'same-origin',
      headers: authHeaders(),
    });
    if (!response.ok) {
      if (response.status === 401) jwtExpired();
      let detail = `${response.status} ${response.statusText}`;
      try {
        detail = (await response.json()).detail || detail;
      } catch {
        // Keep HTTP fallback.
      }
      throw new Error(detail);
    }
    return response.blob();
  },
};

type ChatOptions = { sessionId: string; signal?: AbortSignal };

function chatHeaders(sessionId: string): Headers {
  if (!sessionId) throw new Error('必须提供 sessionId');
  return authHeaders({ 'x-session-id': sessionId });
}

async function sendChat(path: string, text: string, files: File[], options: ChatOptions) {
  const headers = chatHeaders(options?.sessionId);
  options.signal?.throwIfAborted();
  const form = new FormData();
  form.set('content', JSON.stringify(text.trim() ? [{ text: text.trim() }] : []));
  if (memoryJWT) form.set('session_metadata', JSON.stringify(memorySessionMetadata));
  // Disk-backed Files received through cross-site postMessage can be read with
  // arrayBuffer(), but Chromium may reject Response(form).blob() for them.
  // Copy the bytes in this frame before constructing the multipart body.
  const uploads = await Promise.all(files.map(async (file) => {
    try {
      return new Blob([await file.arrayBuffer()], { type: file.type });
    } catch (error) {
      throw new Error(`读取附件失败（${file.name}）：${error instanceof Error ? error.message : String(error)}`, { cause: error });
    }
  }));
  uploads.forEach((blob, index) => form.append('files', blob, files[index].name));
  if (memorySenderName !== null) {
    headers.set('x-sender-name', encodeURIComponent(memorySenderName));
  }
  options.signal?.throwIfAborted();
  // Materialize multipart uploads so the body has a known size on HTTP/1.1.
  // Preserve the original boundary: Blob MIME types can lowercase it.
  let body: FormData | Blob = form;
  if (files.length) {
    const multipart = new Response(form);
    headers.set('Content-Type', multipart.headers.get('Content-Type')!);
    body = await multipart.blob();
  }
  options.signal?.throwIfAborted();
  const response = await fetch(path, {
    method: 'POST', body,
    credentials: memoryJWT ? 'omit' : 'same-origin', headers, signal: options.signal,
  });
  if (!response.ok || !response.body) {
    if (response.status === 401) {
      if (memoryJWT) jwtExpired(); else window.location.reload();
    }
    throw new Error((await response.text()) || '消息发送失败');
  }
  return response;
}

export async function chatSync(text: string, files: File[], options: ChatOptions): Promise<ChatEvent[]> {
  const response = await sendChat('/api/chat_sync', text, files, options);
  return response.json();
}

export function warmupMcp(): Promise<void> {
  return request('/api/mcp/warmup', { method: 'POST' });
}

export async function stopChat(sessionId: string): Promise<{ stopped: boolean }> {
  return request('/api/chat/stop', {
    method: 'POST',
    headers: chatHeaders(sessionId),
  });
}

function abortError() {
  return new DOMException('The chat request was aborted', 'AbortError');
}

function recoveryDelay(signal?: AbortSignal) {
  signal?.throwIfAborted();
  return new Promise<void>((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(abortError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', abort);
      resolve();
    }, 1000);
    signal?.addEventListener('abort', abort, { once: true });
  });
}

async function waitForChatIdle(sessionId: string, signal?: AbortSignal) {
  while (true) {
    signal?.throwIfAborted();
    let response: Response | undefined;
    try {
      response = await fetch('/api/chat/status', {
        headers: chatHeaders(sessionId), signal, cache: 'no-store',
        credentials: memoryJWT ? 'omit' : 'same-origin',
      });
    } catch {
      signal?.throwIfAborted();
    }
    if (response?.status === 401) {
      if (memoryJWT) jwtExpired();
      else window.location.reload();
      throw new Error('登录已失效，请重新登录后继续');
    }
    if (response?.ok) {
      try {
        if ((await response.json()).active === false) return;
      } catch {
        // An unavailable status must not be treated as an idle session.
      }
    }
    await recoveryDelay(signal);
  }
}

async function encodeChatFile(file: File) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = '';
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 0x8000));
  }
  return { name: file.name, type: file.type, data: btoa(binary) };
}

export async function streamChat(
  text: string, files: File[], onEvent: (event: ChatEvent) => void,
  options: ChatOptions,
) {
  const sessionId = options?.sessionId;
  if (!sessionId) throw new Error('必须提供 sessionId');
  const signal = options.signal;
  signal?.throwIfAborted();
  const token = memoryJWT;
  const senderName = memorySenderName;
  const sessionMetadata = memorySessionMetadata;
  const encodedFiles = await Promise.all(files.map(encodeChatFile));
  signal?.throwIfAborted();
  let needsRecovery = false;
  const streaming = new Promise<void>((resolve, reject) => {
    const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const socket = new WebSocket(`${scheme}//${window.location.host}/api/chat/ws`);
    let settled = false;
    const finish = (error?: Error) => {
      if (settled) return;
      settled = true;
      signal?.removeEventListener('abort', abort);
      if (error) reject(error);
      else resolve();
    };
    const abort = () => {
      finish(abortError());
      socket.close();
    };
    signal?.addEventListener('abort', abort, { once: true });
    socket.onopen = () => {
      socket.send(JSON.stringify({
        type: 'start',
        session_id: sessionId,
        content: JSON.stringify(text.trim() ? [{ text: text.trim() }] : []),
        token,
        sender_name: senderName === null ? null : encodeURIComponent(senderName),
        session_metadata: sessionMetadata,
        files: encodedFiles,
      }));
    };
    socket.onmessage = ({ data }) => {
      let message: {
        type?: string; session_id?: string; event?: ChatEvent; detail?: string; status?: number;
      };
      try {
        message = JSON.parse(String(data));
      } catch {
        return;
      }
      if (message.session_id !== sessionId) return;
      if (message.type === 'event' && message.event) {
        onEvent(message.event);
      } else if (message.type === 'done') {
        finish();
        socket.close();
      } else if (message.type === 'error') {
        needsRecovery = message.status === 409;
        if (message.status === 401) {
          if (token) jwtExpired();
          else window.location.reload();
        }
        finish(new Error(message.detail || '消息发送失败'));
        socket.close();
      }
    };
    socket.onclose = () => {
      if (!settled) needsRecovery = true;
      finish(new Error('聊天连接已中断，请重新发送'));
    };
  });
  try {
    await streaming;
  } catch (error) {
    if (needsRecovery && !signal?.aborted) {
      const reply: CommandReply = { type: 'raw', content: '正在确认上一条请求是否结束，请稍候…' };
      onEvent({ event: 'command', context: JSON.stringify(reply) });
      // Keep ChatPage's request and loading state until the backend releases its lease.
      await waitForChatIdle(sessionId, signal);
      throw new Error('上一条请求已结束，可以重新发送消息');
    }
    throw error;
  }
}

export async function answerQuestion(answer: unknown, sessionId: string) {
  const form = new FormData();
  form.set('answer', typeof answer === 'string' ? answer : JSON.stringify(answer));
  const headers = chatHeaders(sessionId);
  const response = await fetch('/api/answer_question', {
    method: 'POST', body: form,
    credentials: memoryJWT ? 'omit' : 'same-origin', headers,
  });
  if (response.status === 401) jwtExpired();
  if (!response.ok) throw new Error(await response.text());
  const result = await response.json() as { message?: string };
  if (result.message === 'Question event not found') {
    throw new Error('答案未被接收：问题已结束、已超时，或请求未到达等待答案的后端实例');
  }
  if (result.message !== 'Answer received') {
    throw new Error('答案提交失败：后端未确认收到答案');
  }
}
