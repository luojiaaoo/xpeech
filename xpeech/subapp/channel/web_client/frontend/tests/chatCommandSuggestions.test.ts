import assert from 'node:assert/strict';
import test from 'node:test';
import { insertFileReference } from '../src/chatCommandSuggestions.ts';

test('tree references insert at the saved selection without interpreting existing @ text', () => {
  assert.deepEqual(insertFileReference('分析这些', 4, 4, 'docs/中文 文件.txt'), {
    value: '分析这些 @"docs/中文 文件.txt" ', caret: '分析这些 @"docs/中文 文件.txt" '.length,
  });
  assert.deepEqual(insertFileReference('查看旧文件然后解释', 2, 5, 'a"b.txt'), {
    value: '查看 @"a\\"b.txt" 然后解释', caret: '查看 @"a\\"b.txt" '.length,
  });
  assert.equal(insertFileReference('', 0, 0, 'README.md').value, '@"README.md" ');
});
