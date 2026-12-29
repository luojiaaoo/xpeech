export interface User {
  id: number;
  user_id: string;
  username: string;
  is_admin: boolean;
  is_active: boolean;
  created_at: string;
  channel: string;
}

export interface OAuth2Provider {
  provider_name: string;
  display_type: 'qrcode' | 'link';
  device_authorization: boolean;
}

export interface AppConfig {
  system_name: string;
  copyright_text: string;
  channel: string;
  recommended_questions: string[] | null;
  oauth2: Record<string, OAuth2Provider>;
}

export interface OAuth2QrLogin {
  authorization_url: string;
  user_code?: string;
  login_id: string;
  poll_token: string;
  expires_in: number;
}

export type OAuth2PollResult =
  | { status: 'pending' }
  | { status: 'approved'; user: User };

export interface StatisticsOverview {
  question_count: number;
  active_user_count: number;
  model_call_count: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  average_tokens_per_question: number;
  average_duration_s: number | null;
  data_as_of: string | null;
}

export interface StatisticsTimeseriesPoint {
  bucket: string;
  question_count: number;
  active_user_count: number;
  model_call_count: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  average_duration_s: number | null;
}

export interface StatisticsTimeseries {
  granularity: 'hour' | 'day' | 'week' | 'month';
  timezone: string;
  data: StatisticsTimeseriesPoint[];
}

export interface StatisticsUser {
  sender_name: string;
  user_id: string;
  question_count: number;
  active_day_count: number;
  model_call_count: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  average_duration_s: number | null;
  last_active_at: string | null;
}

export interface StatisticsUsers {
  data: StatisticsUser[];
  total: number;
  limit: number;
  offset: number;
}

export interface StatisticsSession {
  user_id: string;
  sender_name: string;
  question_count: number;
  model_call_count: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  average_duration_s: number | null;
  first_active_at: string | null;
  last_active_at: string | null;
}

export interface StatisticsSessions {
  data: StatisticsSession[];
  total: number;
  limit: number;
  offset: number;
}

export interface StatisticsRecord {
  request_id: string;
  session_id: string;
  channel: string;
  id: number;
  created_at: string;
  duration_s: number;
  user_id: string;
  sender_name: string;
  user_question: string;
  model_response: string;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  model_call_count: number;
}

export interface StatisticsLatestRecords {
  data: StatisticsRecord[];
  latest_id: number | null;
}

export interface StatisticsUpdates {
  has_updates: boolean;
  data_as_of: string | null;
}

export interface StatisticsRecords extends StatisticsLatestRecords {
  total: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  limit: number;
  offset: number;
}

export interface ChatHistorySession {
  session_id: string;
  channel: string;
  updated_at: string;
  size_bytes: number;
  preview: string;
}

export interface ChatHistory {
  session_id: string;
  channel: string;
  events: ChatEvent[];
}

export type InteractionType = 'question' | 'execution_confirmation';

export type ChatEventType =
  | 'user'
  | 'assistant'
  | 'assistant_end'
  | 'thinking'
  | 'thinking_end'
  | 'tool_call'
  | 'tool_call_result'
  | 'command'
  | 'send_file'
  | InteractionType
  | 'token_usage'
  | 'error';

export interface ChatEvent {
  event: ChatEventType;
  turn_id: string;
  context: string;
}

export interface CommandReply {
  type: 'raw' | 'markdown';
  content: string;
}

export interface ToolCallResult {
  tool_call_id: string;
  background_task_id?: string;
  name: string;
  result: unknown;
  duration_seconds: number;
  success: boolean;
}

export type ToolCallInfo = {
  id: string;
  name: string;
  input: unknown;
} & (
  | { status: 'running' | 'interrupted'; output?: never; durationSeconds?: never; success?: never }
  | { status: 'background'; backgroundTaskId: string; output: unknown; durationSeconds: number; success?: never }
  | { status: 'completed'; output: unknown; durationSeconds: number; success: boolean }
);

export interface ChatMessage {
  key: string;
  turnId: string;
  role: 'user' | 'assistant' | 'thinking' | 'tool' | 'command' | 'file' | InteractionType | 'summary' | 'error';
  content: string;
  commandType?: CommandReply['type'];
  streaming?: boolean;
  tokenUsage?: string;
  toolCall?: ToolCallInfo;
  historical?: boolean;
  answerToolId?: string;
}
export type ChatCommandChoice = { name: string; description: string; sandbox_filepath?: string };
export type ChatCommandCatalog = { commands: ChatCommandChoice[]; skills: ChatCommandChoice[] };
export type WorkspaceEntry = {
  name: string; path: string; is_directory: boolean;
  modified_at: string; size: number | null;
};
export type WorkspaceEntries = { entries: WorkspaceEntry[]; truncated: boolean };
