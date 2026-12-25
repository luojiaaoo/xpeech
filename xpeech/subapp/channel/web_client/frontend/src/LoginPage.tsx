import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ClockCircleOutlined,
  CopyrightOutlined,
  ExportOutlined,
  LockOutlined,
  ReloadOutlined,
  SafetyCertificateOutlined,
  UserOutlined,
} from '@ant-design/icons';
import { Alert, Button, Form, Input, QRCode, Skeleton, Spin, Tabs, Typography, message } from 'antd';
import { ApiError, authApi } from './api';
import type { AppConfig, OAuth2Provider, OAuth2QrLogin, User } from './types';

const QR_COUNTDOWN_INTERVAL_MS = 500;
const QR_URGENT_THRESHOLD_SECONDS = 30;

function oauth2LoginKey(providerKey: string) {
  return `oauth2:${providerKey}`;
}

export function formatQrCountdown(seconds: number): string {
  const totalSeconds = Number.isFinite(seconds) ? Math.max(0, Math.floor(seconds)) : 0;
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const secs = totalSeconds % 60;
  const mm = String(minutes).padStart(2, '0');
  const ss = String(secs).padStart(2, '0');
  return hours > 0 ? `${String(hours).padStart(2, '0')}:${mm}:${ss}` : `${mm}:${ss}`;
}

export function computeQrRemainingSeconds(expiresAtMs: number, nowMs = Date.now()): number {
  if (!Number.isFinite(expiresAtMs)) return 0;
  return Math.max(0, Math.ceil((expiresAtMs - nowMs) / 1000));
}

export function isQrExpiredError(error: unknown): boolean {
  if (error instanceof ApiError) {
    if (error.status === 404) return true;
    if (error.status === 400 && /已过期|已失效|过期|失效/.test(error.message)) return true;
  }
  if (typeof error === 'object' && error !== null && 'status' in error && 'message' in error) {
    const { status, message } = error as { status?: unknown; message?: unknown };
    if (status === 404) return true;
    if (status === 400 && typeof message === 'string' && /已过期|已失效|过期|失效/.test(message)) return true;
  }
  const detail = formatErrorMessage(error);
  return /已过期|已失效/.test(detail);
}

function formatErrorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (typeof error === 'object' && error !== null && 'message' in error && typeof (error as { message?: unknown }).message === 'string') {
    return (error as { message: string }).message;
  }
  return String(error);
}

export default function LoginPage({
  systemName,
  copyrightText,
  channel,
  oauth2,
  onLogin,
}: {
  systemName: string;
  copyrightText: string;
  channel: string;
  oauth2: AppConfig['oauth2'];
  onLogin: (user: User) => void;
}) {
  const searchParams = new URLSearchParams(window.location.search);
  const requestedProviderKey = searchParams.get('oauth2provider');
  const [submitting, setSubmitting] = useState(false);
  const [loginMethod, setLoginMethod] = useState(() => {
    const provider = requestedProviderKey ? oauth2[requestedProviderKey] : undefined;
    return requestedProviderKey && provider?.device_authorization
      ? oauth2LoginKey(requestedProviderKey)
      : 'password';
  });
  const [qrLogin, setQrLogin] = useState<OAuth2QrLogin>();
  const [qrRemainingSeconds, setQrRemainingSeconds] = useState(0);
  const [qrExpired, setQrExpired] = useState(false);
  const [qrError, setQrError] = useState<string>();
  const [qrRefreshing, setQrRefreshing] = useState(false);
  const [directProviderKey, setDirectProviderKey] = useState<string>();
  const refreshQrRef = useRef<(() => Promise<void>) | undefined>(undefined);
  const refreshingRef = useRef(false);

  const stateParam = searchParams.get('state');
  const injectPromptState = stateParam?.trim() ? stateParam : undefined;
  const oauth2Providers = Object.entries(oauth2);

  const autoRedirectProviderKey = directProviderKey ?? oauth2Providers.find(
    ([key, provider]) => key === requestedProviderKey && provider.display_type === 'link'
      && !provider.device_authorization,
  )?.[0];
  const selectedProviderKey = oauth2Providers.find(([key]) => oauth2LoginKey(key) === loginMethod)?.[0];

  const resetQrState = useCallback(() => {
    setQrLogin(undefined);
    setQrRemainingSeconds(0);
    setQrExpired(false);
    setQrError(undefined);
    setQrRefreshing(false);
    refreshingRef.current = false;
  }, []);

  const refreshQrCode = useCallback(() => {
    void refreshQrRef.current?.();
  }, []);

  const redirectToProvider = useCallback(async () => {
    if (!autoRedirectProviderKey) return;
    setQrError(undefined);
    try {
      const qr = await authApi.createOAuth2Qr(autoRedirectProviderKey, injectPromptState, channel, true);
      window.location.replace(qr.authorization_url);
    } catch (error) {
      setQrError(formatErrorMessage(error));
    }
  }, [autoRedirectProviderKey, injectPromptState, channel]);

  async function submit(values: { user_id: string; password: string }) {
    setSubmitting(true);
    try {
      onLogin(await authApi.login(values.user_id, values.password, channel));
    } catch (error) {
      message.error(formatErrorMessage(error));
    } finally {
      setSubmitting(false);
    }
  }

  useEffect(() => {
    if (autoRedirectProviderKey || !selectedProviderKey) return;

    let cancelled = false;
    let stopped = false;
    let pollTimer: number | undefined;
    let countdownTimer: number | undefined;
    let activeExpiresAt: number | undefined;
    let activeLoginId: string | undefined;

    const clearTimers = () => {
      if (pollTimer !== undefined) {
        window.clearTimeout(pollTimer);
        pollTimer = undefined;
      }
      if (countdownTimer !== undefined) {
        window.clearInterval(countdownTimer);
        countdownTimer = undefined;
      }
    };

    const markExpired = () => {
      stopped = true;
      clearTimers();
      setQrRemainingSeconds(0);
      setQrExpired(true);
    };

    const syncCountdown = () => {
      if (cancelled || stopped || activeExpiresAt === undefined) return;
      const remaining = computeQrRemainingSeconds(activeExpiresAt);
      if (remaining <= 0) {
        markExpired();
        return;
      }
      setQrRemainingSeconds(remaining);
    };

    const poll = async (loginId: string, pollToken: string, expiresAtMs: number) => {
      if (cancelled || stopped) return;
      if (Date.now() >= expiresAtMs) {
        markExpired();
        return;
      }
      try {
        const result = await authApi.pollOAuth2(loginId, pollToken);
        if (cancelled || loginId !== activeLoginId) return;
        if (result.status === 'approved') {
          stopped = true;
          clearTimers();
          onLogin(result.user);
          return;
        }
        if (stopped || Date.now() >= expiresAtMs) {
          markExpired();
          return;
        }
        pollTimer = window.setTimeout(() => {
          void poll(loginId, pollToken, expiresAtMs);
        }, 1500);
      } catch (error) {
        if (cancelled || loginId !== activeLoginId) return;
        if (Date.now() >= expiresAtMs || isQrExpiredError(error)) {
          markExpired();
          return;
        }
        stopped = true;
        clearTimers();
        setQrError(formatErrorMessage(error));
      }
    };

    const startLogin = (qr: OAuth2QrLogin) => {
      if (cancelled) return;
      const receivedAt = Date.now();
      const expiresIn = Number.isFinite(qr.expires_in) && qr.expires_in > 0
        ? Math.ceil(qr.expires_in)
        : 0;
      const expiresAtMs = receivedAt + expiresIn * 1000;
      activeLoginId = qr.login_id;
      activeExpiresAt = expiresAtMs;

      setQrLogin(qr);
      setQrError(undefined);
      setQrExpired(false);
      setQrRefreshing(false);
      setQrRemainingSeconds(expiresIn);

      if (expiresIn <= 0) {
        markExpired();
        return;
      }

      if (typeof window.setInterval === 'function') {
        countdownTimer = window.setInterval(syncCountdown, QR_COUNTDOWN_INTERVAL_MS);
      }
      pollTimer = window.setTimeout(() => {
        void poll(qr.login_id, qr.poll_token, expiresAtMs);
      }, 1200);
    };

    refreshQrRef.current = async () => {
      if (cancelled || refreshingRef.current) return;
      refreshingRef.current = true;
      setQrRefreshing(true);
      activeLoginId = undefined;
      stopped = true;
      clearTimers();
      try {
        const qr = await authApi.createOAuth2Qr(
          selectedProviderKey,
          injectPromptState,
          channel,
        );
        if (cancelled) return;
        stopped = false;
        startLogin(qr);
      } catch (error) {
        if (cancelled) return;
        setQrExpired(false);
        setQrError(formatErrorMessage(error));
        setQrRefreshing(false);
      } finally {
        refreshingRef.current = false;
      }
    };

    const canListenVisibility = typeof document !== 'undefined' && typeof document.addEventListener === 'function';
    const onVisibilityChange = () => {
      if (document.visibilityState === 'visible') syncCountdown();
    };

    const beginOAuth2Login = async () => {
      resetQrState();
      try {
        const qr = await authApi.createOAuth2Qr(
          selectedProviderKey,
          injectPromptState,
          channel,
        );
        startLogin(qr);
      } catch (error) {
        if (!cancelled) setQrError(formatErrorMessage(error));
      }
    };

    if (canListenVisibility) {
      document.addEventListener('visibilitychange', onVisibilityChange);
    }
    void beginOAuth2Login();
    return () => {
      cancelled = true;
      clearTimers();
      if (canListenVisibility) {
        document.removeEventListener('visibilitychange', onVisibilityChange);
      }
      refreshQrRef.current = undefined;
      refreshingRef.current = false;
    };
  }, [autoRedirectProviderKey, injectPromptState, channel, onLogin, selectedProviderKey, resetQrState]);

  useEffect(() => {
    if (!autoRedirectProviderKey) return;

    void redirectToProvider();
  }, [autoRedirectProviderKey, redirectToProvider]);

  if (autoRedirectProviderKey) {
    return (
      <main className="login-page oauth2-auto-redirect">
        {qrError ? (
          <section className="login-panel">
            <div className="login-card">
              <Alert type="error" showIcon message="跳转授权失败" description={qrError} />
              <Button block onClick={() => void redirectToProvider()}>
                重试
              </Button>
            </div>
          </section>
        ) : (
          <Spin size="large" tip={`正在前往 ${oauth2[autoRedirectProviderKey].provider_name} 授权…`}>
            <div className="oauth2-auto-redirect-placeholder" />
          </Spin>
        )}
      </main>
    );
  }

  const passwordLogin = (
    <Form layout="vertical" size="large" onFinish={submit}>
      <Form.Item name="user_id" label="用户 ID" rules={[{ required: true, message: '请输入用户 ID' }]}>
        <Input prefix={<UserOutlined />} autoComplete="username" placeholder="请输入用户 ID" />
      </Form.Item>
      <Form.Item name="password" label="密码" rules={[{ required: true, message: '请输入密码' }]}>
        <Input.Password prefix={<LockOutlined />} autoComplete="current-password" placeholder="请输入密码" />
      </Form.Item>
      <Button block type="primary" htmlType="submit" loading={submitting}>
        {submitting ? '正在登录' : '登录'}
      </Button>
    </Form>
  );

  const oauth2Login = (provider: OAuth2Provider) => {
    const isQrCode = provider.display_type === 'qrcode';
    const isExpired = Boolean(qrLogin) && !qrError && (qrExpired || qrRemainingSeconds <= 0);

    return (
      <div className="oauth2-login">
        {qrError ? (
          <Alert
            type="error"
            showIcon
            message={isQrCode ? '二维码登录失败' : '授权登录失败'}
            description={qrError}
          />
        ) : qrLogin ? (
          isQrCode ? (
            isExpired ? (
              <>
                <div className="oauth2-qr-frame is-expired">
                  <div className="oauth2-qr-canvas-wrap is-expired">
                    <QRCode value={qrLogin.authorization_url} size={204} bordered={false} />
                    <button
                      type="button"
                      className="oauth2-qr-expired-overlay"
                      onClick={refreshQrCode}
                      disabled={qrRefreshing}
                      aria-label={qrRefreshing ? '正在刷新二维码' : '二维码已过期，点击刷新二维码'}
                    >
                      <span className="oauth2-qr-expired-title" role="status">
                        {qrRefreshing ? '正在刷新…' : '二维码已过期'}
                      </span>
                    </button>
                  </div>
                </div>
                <Typography.Text type="secondary" className="oauth2-login-hint">
                  {qrRefreshing ? '正在刷新二维码…' : '请点击下方按钮刷新二维码'}
                </Typography.Text>
              </>
            ) : (
              <>
                <div className="oauth2-qr-frame">
                  <QRCode value={qrLogin.authorization_url} size={204} bordered={false} />
                </div>
                <Typography.Text
                  type="secondary"
                  role="timer"
                  className={`oauth2-qr-countdown${qrRemainingSeconds <= QR_URGENT_THRESHOLD_SECONDS ? ' is-urgent' : ''}`}
                >
                  二维码有效倒计时：
                  <span className="oauth2-qr-countdown-value">{formatQrCountdown(qrRemainingSeconds)}</span>
                </Typography.Text>
                <Button
                  type="link"
                  size="small"
                  icon={<ExportOutlined />}
                  href={provider.device_authorization ? qrLogin.authorization_url : undefined}
                  target={provider.device_authorization ? '_blank' : undefined}
                  rel={provider.device_authorization ? 'noopener noreferrer' : undefined}
                  onClick={provider.device_authorization ? undefined : () => setDirectProviderKey(selectedProviderKey)}
                >
                  打开授权链接
                </Button>
              </>
            )
          ) : isExpired ? (
            <div className="oauth2-link-login is-expired">
              <div className="oauth2-link-icon is-expired"><ClockCircleOutlined /></div>
              <Typography.Text strong role="status">授权链接已过期</Typography.Text>
              <Typography.Text type="secondary" className="oauth2-login-hint">
                {qrRefreshing ? '正在刷新授权链接…' : '请刷新链接后重新发起授权'}
              </Typography.Text>
              <Button
                type="primary"
                icon={<ReloadOutlined />}
                loading={qrRefreshing}
                className="oauth2-link-button"
                onClick={refreshQrCode}
              >
                {qrRefreshing ? '正在刷新…' : '刷新链接'}
              </Button>
            </div>
          ) : (
            <div className="oauth2-link-login">
              <div className="oauth2-link-icon"><ExportOutlined /></div>
              <Typography.Text strong>使用 {provider.provider_name} 授权登录</Typography.Text>
              <Typography.Text type="secondary" className="oauth2-login-hint">
                点击下方按钮前往授权页
              </Typography.Text>
              <Button
                type="primary"
                icon={<ExportOutlined />}
                href={qrLogin.authorization_url}
                target={provider.device_authorization ? '_blank' : undefined}
                rel={provider.device_authorization ? 'noopener noreferrer' : undefined}
                className="oauth2-link-button"
              >
                {provider.provider_name}登录
              </Button>
              <Typography.Text
                type="secondary"
                role="timer"
                className={`oauth2-qr-countdown${qrRemainingSeconds <= QR_URGENT_THRESHOLD_SECONDS ? ' is-urgent' : ''}`}
              >
                链接有效倒计时：
                <span className="oauth2-qr-countdown-value">{formatQrCountdown(qrRemainingSeconds)}</span>
              </Typography.Text>
            </div>
          )
        ) : (
          <div className="oauth2-qr-loading">
            {isQrCode ? (
              <Skeleton.Avatar active shape="square" size={204} />
            ) : (
              <Skeleton.Button active size="large" block />
            )}
            <Typography.Text type="secondary">
              {isQrCode ? '正在生成登录二维码…' : '正在生成授权链接…'}
            </Typography.Text>
          </div>
        )}
        {provider.device_authorization && !qrError && !isExpired && qrLogin?.user_code ? (
          <Typography.Text>
            请在授权页面输入用户码 <Typography.Text strong copyable>{qrLogin.user_code}</Typography.Text>
          </Typography.Text>
        ) : null}
        {qrError || (isQrCode && isExpired) ? (
          <Button
            type="primary"
            icon={<ReloadOutlined />}
            loading={qrRefreshing}
            className="oauth2-refresh"
            onClick={refreshQrCode}
          >
            {qrRefreshing
              ? '正在刷新…'
              : isQrCode ? '刷新二维码' : '重新生成链接'}
          </Button>
        ) : null}
      </div>
    );
  };

  return (
    <main className="login-page">
      <section className="login-brand">
        <div className="login-aurora aurora-one" aria-hidden="true" />
        <div className="login-aurora aurora-two" aria-hidden="true" />
        <div className="login-grid" aria-hidden="true" />
        <div className="brand-orbit orbit-one" aria-hidden="true">
          <i className="orbit-node" />
        </div>
        <div className="brand-orbit orbit-two" aria-hidden="true">
          <i className="orbit-node" />
        </div>
        <div className="brand-particles" aria-hidden="true">
          {Array.from({ length: 7 }, (_, index) => <i key={index} />)}
        </div>
        <div className="brand-stage">
          <div className="brand-content">
            <Typography.Title className="brand-system-name">{systemName}</Typography.Title>
            <div className="brand-name-signal" aria-hidden="true"><i /><span /><i /></div>
          </div>
        </div>
      </section>
      <section className="login-panel">
        <div className="panel-glow panel-glow-top" aria-hidden="true" />
        <div className="panel-glow panel-glow-bottom" aria-hidden="true" />
        <div className="login-card">
          <div className="login-card-icon"><SafetyCertificateOutlined /></div>
          <Typography.Text className="login-kicker">欢迎使用</Typography.Text>
          <Typography.Title level={2}>欢迎回来</Typography.Title>
          <Typography.Paragraph type="secondary" className="login-subtitle">
            登录你的账号，开始与 {systemName} 对话
          </Typography.Paragraph>
          {oauth2Providers.length > 0 ? (
            <Tabs
              activeKey={loginMethod}
              onChange={(key) => {
                setLoginMethod(key);
                resetQrState();
              }}
              centered
              items={[
                { key: 'password', label: '账号密码', children: passwordLogin },
                ...oauth2Providers.map(([key, provider]) => ({
                  key: oauth2LoginKey(key),
                  label: `${provider.provider_name}登录`,
                  children: oauth2Login(provider),
                })),
              ]}
            />
          ) : passwordLogin}
          {copyrightText ? (
            <Typography.Text type="secondary" className="login-attribution">
              <CopyrightOutlined aria-hidden="true" />{copyrightText}
            </Typography.Text>
          ) : null}
        </div>
      </section>
    </main>
  );
}
