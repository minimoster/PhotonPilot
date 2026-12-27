import assert from 'node:assert/strict';
import { test } from 'node:test';
import { applyCancellation } from '../src/App.tsx';
import { APIError } from '../src/api.ts';
import type { Run } from '../src/types.ts';

const origin = { projectID: 'p', runID: 'A' };
const other = { projectID: 'p', runID: 'B' };
const cancelled = { project_id: 'p', id: 'A', status: 'cancelled' } as Run;
const scenarios = [
  ['stay', [], true],
  ['switch run', [other], false],
  ['switch project with same ID', [{ projectID: 'q', runID: 'A' }], false],
  ['switch project with different ID', [{ projectID: 'q', runID: 'B' }], false],
  ['leave run screen', [{ projectID: 'p' }], false],
  ['return before response', [other, origin], true],
] as const;

for (const [name, changes, visible] of scenarios) {
  for (const status of [200, 409, 500, 'network'] as const) {
    test(`cancel feedback: ${name} / ${status}`, async () => {
      let selection: { projectID: string; runID?: string } = origin;
      const received: Run[] = [];
      const feedback: string[] = [];
      const response = Promise.withResolvers<Run>();
      const pending = applyCancellation(cancelled, response.promise, () => selection,
        run => received.push(run), text => feedback.push('toast ' + text), text => feedback.push('error ' + text));
      for (const next of changes) selection = next;
      if (status === 200) response.resolve(cancelled);
      else response.reject(status === 'network' ? new TypeError('network') : new APIError(String(status), status, 'failed'));
      await pending;
      assert.deepEqual(received, status === 200 ? [cancelled] : []);
      assert.deepEqual(feedback, visible ? [status === 200 ? 'toast 取消请求已记录' : 'error ' + status] : []);
    });
  }
}
