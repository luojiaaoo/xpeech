import { forwardRef, useEffect, useId, useImperativeHandle, useRef, useState } from 'react';
import type { ComponentProps, ComponentRef } from 'react';
import { Sender } from '@ant-design/x';
import { Button } from 'antd';
import { CloseOutlined } from '@ant-design/icons';
import { insertFileReference } from './chatCommandSuggestions';
import WorkspaceFileTree from './WorkspaceFileTree';

const ChatCommandInput = forwardRef<ComponentRef<typeof Sender>, ComponentProps<typeof Sender>>(function ChatCommandInput(props, ref) {
  const senderRef = useRef<ComponentRef<typeof Sender>>(null);
  useImperativeHandle(ref, () => senderRef.current!);
  const [treeOpen, setTreeOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const treeInsertion = useRef({ start: 0, end: 0 });
  const listId = useId();
  const value = props.value ?? '';

  useEffect(() => {
    if (!treeOpen) return;
    function closeOutside(event: PointerEvent) {
      if (event.target instanceof Node && !containerRef.current?.contains(event.target)) setTreeOpen(false);
    }
    function closeOnEscape(event: globalThis.KeyboardEvent) {
      if (event.key === 'Escape') {
        event.preventDefault();
        setTreeOpen(false);
        focusAt(treeInsertion.current.start);
      }
    }
    document.addEventListener('pointerdown', closeOutside);
    document.addEventListener('keydown', closeOnEscape);
    return () => {
      document.removeEventListener('pointerdown', closeOutside);
      document.removeEventListener('keydown', closeOnEscape);
    };
  }, [treeOpen]);

  function focusAt(position: number) {
    requestAnimationFrame(() => {
      senderRef.current?.focus();
      const input = senderRef.current?.inputElement;
      if (input instanceof HTMLTextAreaElement) input.setSelectionRange(position, position);
    });
  }

  function chooseFile(path: string) {
    const next = insertFileReference(value, treeInsertion.current.start, treeInsertion.current.end, path);
    props.onChange?.(next.value);
    setTreeOpen(false);
    focusAt(next.caret);
  }

  return (
    <div ref={containerRef} className="chat-command-input">
      {treeOpen ? (
        <div className="chat-command-file-picker" role="dialog" aria-label="选择工作区文件或文件夹" id={`${listId}-files`}>
          <div className="chat-command-file-picker-heading">
            <span>选择工作区文件或文件夹</span>
            <Button type="text" size="small" icon={<CloseOutlined />} aria-label="关闭文件选择" onClick={() => {
              setTreeOpen(false); focusAt(treeInsertion.current.start);
            }} />
          </div>
          <WorkspaceFileTree onSelect={chooseFile} />
        </div>
      ) : null}
      <Sender {...props} ref={senderRef}
        prefix={(node, info) => (
          <div className="chat-command-input-prefix">
            {typeof props.prefix === 'function' ? props.prefix(node, info) : props.prefix}
            <Button type="text" aria-label="选择工作区文件或文件夹" title="选择工作区文件或文件夹" aria-expanded={treeOpen}
              aria-controls={treeOpen ? `${listId}-files` : undefined}
              onMouseDown={event => event.preventDefault()} onClick={() => {
                const input = senderRef.current?.inputElement;
                treeInsertion.current = input instanceof HTMLTextAreaElement
                  ? { start: input.selectionStart, end: input.selectionEnd } : { start: value.length, end: value.length };
                setTreeOpen(open => !open);
              }}>@</Button>
          </div>
        )}
        onChange={(...args) => {
          setTreeOpen(false);
          props.onChange?.(...args);
        }}
      />
    </div>
  );
});

export default ChatCommandInput;
