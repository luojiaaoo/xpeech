import type { WorkspaceEntry } from './types';

function formatModifiedAt(value: string): string {
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return '';
  const pad = (part: number) => String(part).padStart(2, '0');
  return `${date.getFullYear()}/${pad(date.getMonth() + 1)}/${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function formatFileSize(size: number): string {
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) { size /= 1024; unit++; }
  return `${Number(size.toFixed(unit ? 1 : 0))} ${units[unit]}`;
}

export function fileEntryDetails(item: WorkspaceEntry): { modifiedAt: string; fileSize: string } {
  return {
    modifiedAt: item.modified_at ? formatModifiedAt(item.modified_at) : '',
    fileSize: !item.is_directory && typeof item.size === 'number' ? formatFileSize(item.size) : '',
  };
}

export function insertFileReference(text: string, start: number, end: number, path: string) {
  const before = text.slice(0, start);
  const reference = `${before && !/\s$/.test(before) ? ' ' : ''}@${JSON.stringify(path)} `;
  return { value: before + reference + text.slice(end), caret: start + reference.length };
}
