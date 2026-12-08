import { randomUUID } from 'node:crypto';

import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import * as cache from '../../src/cache';
import cliState from '../../src/cliState';
import { evaluate } from '../../src/evaluator';
import Eval from '../../src/models/eval';
import { SimulatedUser } from '../../src/providers/simulatedUser';
import { callTargetProvider } from '../../src/redteam/providers/shared';
import {
  getProviderCallExecutionContext,
  withProviderCallExecutionContext,
} from '../../src/scheduler/providerCallExecutionContext';
import telemetry from '../../src/telemetry';
import { ResultFailureReason } from '../../src/types/index';
import {
  createProvider,
  message,
  mockFoundry,
  reply,
} from '../providers/azure/foundry-agent-transport';
import { createDeferred } from '../util/utils';
import { describeCancellationEvaluator } from './cancellationLifecycle';
import { toPrompt } from './helpers';

import type { ApiProvider, ProviderResponse, TestSuite } from '../../src/types/index';

type ProcessorAccess = {
  processResponse(
    response: ReturnType<typeof message>,
    config: Record<string, unknown>,
    multiAgent: boolean,
  ): Promise<ProviderResponse>;
};

type Stage = 'processing' | 'cache';
type Shape =
  | 'plain'
  | 'empty'
  | 'whitespace'
  | 'empty-content'
  | 'json'
  | 'refusal'
  | 'output-text'
  | 'empty-reasoning'
  | 'reasoning'
  | 'multi-agent';

const modelUsage = { input_tokens: 2, output_tokens: 3, total_tokens: 5 };
const annotation = { type: 'url_citation', url: 'https://example.com/source', title: 'Source' };

function answer(shape: Shape = 'plain', unknownModel = false) {
  const text =
    shape === 'empty'
      ? ''
      : shape === 'whitespace'
        ? '  \n '
        : shape === 'json'
          ? '{"answer":"paid plain answer"}'
          : 'paid plain answer';
  const response = message(text);
  const item = response.output[0] as {
    type: string;
    role: string;
    content: Array<Record<string, unknown>>;
    phase?: string;
    agent?: { agent_name: string };
  };
  if (shape === 'empty-content') {
    item.content = [];
  } else if (shape === 'refusal') {
    item.content = [{ type: 'refusal', refusal: 'Cannot help' }];
  } else {
    item.content[0].annotations = [annotation];
  }
  if (shape === 'empty-reasoning' || shape === 'reasoning' || shape === 'multi-agent') {
    response.output.unshift({
      type: 'reasoning',
      id: 'reasoning-before-answer',
      summary: shape === 'empty-reasoning' ? [] : [{ type: 'summary_text', text: 'prepared' }],
    });
  }
  if (shape === 'multi-agent') {
    Object.assign(item, { phase: 'final_answer', agent: { agent_name: '/root' } });
    response.output.unshift({
      ...item,
      phase: 'commentary',
      content: [{ type: 'output_text', text: 'working', annotations: [] }],
    });
  }
  return structuredClone({
    ...response,
    usage: modelUsage,
    model: unknownModel ? 'unpriced-foundry-pause-fixture' : 'gpt-4.1',
    ...(shape === 'output-text' && { output_text: 'a different SDK convenience value' }),
  });
}

function expectedOutput(shape: Shape) {
  if (shape === 'empty' || shape === 'empty-content') {
    return '';
  }
  if (shape === 'whitespace') {
    return '  \n ';
  }
  if (shape === 'json') {
    return { answer: 'paid plain answer' };
  }
  if (shape === 'refusal') {
    return 'Cannot help';
  }
  return shape === 'reasoning' ? 'Reasoning: prepared\npaid plain answer' : 'paid plain answer';
}

function targetFor(shape: Shape = 'plain', pricing: { cost?: number } = { cost: 0.05 }) {
  return Object.assign(
    createProvider({
      cost: pricing.cost,
      retryOptions: { maxRetries: 0 },
      ...(shape === 'json' && {
        response_format: {
          type: 'json_schema',
          json_schema: { name: 'answer', schema: { type: 'object' } },
        },
      }),
      ...(shape === 'multi-agent' && { passthrough: { multi_agent: { enabled: true } } }),
    }),
    { delay: 0 },
  );
}

function suiteFor(target: ApiProvider, driver = 'simulation'): TestSuite {
  return {
    providers: [target],
    prompts: [toPrompt('Foundry plain response pause')],
    defaultTest: {
      provider:
        driver === 'simulation'
          ? new SimulatedUser({
              config: {
                maxTurns: 0,
                initialMessages: [{ role: 'user', content: 'Complete a plain answer.' }],
              },
            })
          : {
              id: () => 'foundry-' + driver,
              callApi: (prompt, context, options) =>
                driver === 'helper'
                  ? callTargetProvider(target, prompt, context, options)
                  : target.callApi(prompt, context, options),
            },
    },
    tests: [{}],
  };
}

function holdProcessing(target: ApiProvider) {
  const access = target as unknown as ProcessorAccess;
  const process = access.processResponse.bind(target);
  const started = createDeferred<void>();
  const release = createDeferred<void>();
  const finished = createDeferred<void>();
  vi.spyOn(access, 'processResponse').mockImplementationOnce(async (...args) => {
    started.resolve();
    try {
      await release.promise;
      args[0].usage.total_tokens = 99;
      const sourceMessage = args[0].output.find(
        (item) => (item as { type?: string })?.type === 'message',
      ) as { content?: Array<{ annotations?: Array<{ title?: string }> }> } | undefined;
      const sourceAnnotation = sourceMessage?.content?.[0]?.annotations?.[0];
      if (sourceAnnotation) {
        sourceAnnotation.title = 'late processor citation';
      }
      const result = await process(...args);
      result.output = 'late processed output';
      if (result.tokenUsage) {
        result.tokenUsage.total = 99;
      }
      return result;
    } finally {
      finished.resolve();
    }
  });
  return { started, release, finished: () => finished.promise };
}

function holdCache() {
  const backing = cache.getCache();
  const set = backing.set.bind(backing);
  const started = createDeferred<void>();
  const release = createDeferred<void>();
  let publication: Promise<unknown> | undefined;
  vi.spyOn(backing, 'set').mockImplementationOnce((...args) => {
    const pending = release.promise.then(() => {
      const response = args[1] as ProviderResponse;
      if (response.tokenUsage) {
        response.tokenUsage.total = 99;
      }
      const sourceAnnotation = response.metadata?.annotations?.[0];
      if (sourceAnnotation) {
        sourceAnnotation.title = 'late cache citation';
      }
      return set(...args);
    });
    publication = pending;
    started.resolve();
    return pending;
  });
  return { started, release, finished: () => publication };
}

async function waitForStage(stage: Promise<void>, pending: Promise<unknown>) {
  await Promise.race([
    stage,
    pending.then(() => {
      throw new Error('Evaluation ended before reaching the intended pause point');
    }),
  ]);
}

function observeRetained(target: ApiProvider) {
  const snapshots: ProviderResponse[] = [];
  const call = target.callApi.bind(target);
  vi.spyOn(target, 'callApi').mockImplementation((...args) => {
    const execution = getProviderCallExecutionContext();
    if (!execution?.onTargetResponse) {
      throw new Error('Expected active target collection');
    }
    return withProviderCallExecutionContext(
      {
        ...execution,
        onTargetResponse: (prompt, response, metadata) => {
          snapshots.push(response);
          execution.onTargetResponse?.(prompt, response, metadata);
        },
      },
      () => call(...args),
    );
  });
  return snapshots;
}

describeCancellationEvaluator('Foundry completed plain response pause', () => {
  const { respond } = mockFoundry();

  beforeEach(() => {
    cache.disableCache();
    vi.spyOn(telemetry, 'record').mockImplementation(() => {});
    respond.mockResolvedValue(answer());
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    cache.enableCache();
  });

  it.each([
    { name: 'processing through simulation', stage: 'processing', driver: 'simulation' },
    { name: 'processing through target helper', stage: 'processing', driver: 'helper' },
    { name: 'cache through simulation', stage: 'cache', driver: 'simulation' },
    { name: 'cache through target helper', stage: 'cache', driver: 'helper' },
    { name: 'empty text', stage: 'processing', shape: 'empty' },
    { name: 'whitespace text', stage: 'processing', shape: 'whitespace' },
    { name: 'empty message content', stage: 'processing', shape: 'empty-content' },
    { name: 'JSON while processing', stage: 'processing', shape: 'json' },
    { name: 'JSON while caching', stage: 'cache', shape: 'json' },
    { name: 'normalized refusal while caching', stage: 'cache', shape: 'refusal' },
    { name: 'message text over SDK convenience text', stage: 'processing', shape: 'output-text' },
    { name: 'ignored reasoning before text', stage: 'processing', shape: 'empty-reasoning' },
    { name: 'reasoning summary before text', stage: 'processing', shape: 'reasoning' },
    { name: 'root final answer with sidebands', stage: 'processing', shape: 'multi-agent' },
    { name: 'zero configured cost', stage: 'processing', zero: true },
    { name: 'unknown model cost', stage: 'processing', unknown: true },
  ] as const)('retains $name without replay or late mutation', async (fixture) => {
    const stage: Stage = fixture.stage;
    const shape: Shape = 'shape' in fixture ? fixture.shape : 'plain';
    const driver = 'driver' in fixture ? fixture.driver : 'simulation';
    const unknown = 'unknown' in fixture;
    const cost = unknown ? undefined : 'zero' in fixture ? 0 : 0.05;
    vi.stubEnv('PROMPTFOO_DISABLE_ADAPTIVE_SCHEDULER', driver === 'helper' ? 'true' : 'false');
    respond.mockResolvedValue(answer(shape, unknown));
    const target = targetFor(shape, { cost });
    const captured = observeRetained(target);
    const run = async () => {
      const hold = stage === 'processing' ? holdProcessing(target) : holdCache();
      const controller = new AbortController();
      const suite = suiteFor(target, driver);
      const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
      const pending = evaluate(suite, record, {
        maxConcurrency: 1,
        pauseSignal: controller.signal,
      });
      try {
        await waitForStage(hold.started.promise, pending);
        controller.abort(new Error('Pause after a completed Foundry response'));
        await pending;
        const rows = await record.getResults();
        expect(rows).toHaveLength(1);
        expect(rows[0]).toMatchObject({
          success: false,
          failureReason: ResultFailureReason.ERROR,
          response: {
            output: expectedOutput(shape),
            tokenUsage: { prompt: 2, completion: 3, total: 5, numRequests: 1 },
            metadata: { interruptedStrategy: true },
          },
        });
        expect(rows[0].response?.cost).toBe(cost === undefined ? undefined : cost * 5);
        expect(rows[0].response?.incurredCost).toBe(cost === undefined ? undefined : cost * 5);
        expect(rows[0].response?.metadata?.completedTargetResponses).toHaveLength(1);
        expect(captured).toHaveLength(1);
        const beforeLateCompletion = structuredClone(captured[0]);
        if (shape === 'json' || shape === 'plain' || shape === 'multi-agent') {
          expect(captured[0].metadata?.annotations).toEqual([annotation]);
        }
        if (shape === 'refusal') {
          expect(captured[0].isRefusal).toBe(true);
        }
        if (unknown) {
          expect(captured[0].metadata).toMatchObject({ costIncomplete: true, knownCost: 0 });
        }
        cliState.resume = true;
        // No cache entry is required to avoid replay of the completed SDK request.
        await cache.withCacheEnabled(false, () => evaluate(suite, record, { maxConcurrency: 1 }));
        expect(await record.getResults()).toEqual(rows);
        expect(respond).toHaveBeenCalledOnce();
        hold.release.resolve();
        await hold.finished();
        expect(captured[0]).toEqual(beforeLateCompletion);
        expect(await record.getResults()).toEqual(rows);
        expect(respond).toHaveBeenCalledOnce();
      } finally {
        controller.abort();
        hold.release.resolve();
        await pending;
        await hold.finished();
      }
    };
    await cache.withCacheNamespace(randomUUID(), () =>
      cache.withCacheEnabled(stage === 'cache', run),
    );
  });

  it('prefers the completed final answer to earlier callback output', async () => {
    const callback = vi.fn(async () => 'record stored');
    respond
      .mockResolvedValueOnce(
        reply(
          'tool-before-answer',
          [{ type: 'function_call', call_id: 'write-one', name: 'write', arguments: '{}' }],
          { usage: modelUsage },
        ),
      )
      .mockResolvedValueOnce(answer());
    const target = Object.assign(
      createProvider({
        cost: 0.05,
        retryOptions: { maxRetries: 0 },
        functionToolCallbacks: { write: callback },
      }),
      { delay: 0 },
    );
    const hold = holdProcessing(target);
    const controller = new AbortController();
    const suite = suiteFor(target);
    const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
    const pending = evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });
    try {
      await waitForStage(hold.started.promise, pending);
      controller.abort(new Error('Pause processing after the final SDK answer'));
      await pending;
      const rows = await record.getResults();
      expect(rows).toHaveLength(1);
      expect(rows[0].response).toMatchObject({
        output: 'paid plain answer',
        cost: 0.5,
        incurredCost: 0.5,
        tokenUsage: { total: 10, numRequests: 2 },
        metadata: { interruptedStrategy: true },
      });
      cliState.resume = true;
      await evaluate(suite, record, { maxConcurrency: 1 });
      expect(await record.getResults()).toEqual(rows);
      expect(callback).toHaveBeenCalledOnce();
      expect(respond).toHaveBeenCalledTimes(2);
      hold.release.resolve();
      await hold.finished();
      expect(await record.getResults()).toEqual(rows);
    } finally {
      controller.abort();
      hold.release.resolve();
      await pending;
      await hold.finished();
    }
  });

  it('keeps an unfinished first SDK response resumable', async () => {
    const started = createDeferred<void>();
    respond.mockImplementationOnce((_body, request) => {
      started.resolve();
      return new Promise((_resolve, reject) => {
        request.signal.addEventListener('abort', () => reject(request.signal.reason), {
          once: true,
        });
      });
    });
    const controller = new AbortController();
    const suite = suiteFor(targetFor());
    const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
    const pending = evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });
    try {
      await waitForStage(started.promise, pending);
      controller.abort(new Error('Pause before a complete SDK response'));
      await pending;
      expect(await record.getResults()).toHaveLength(0);
      cliState.resume = true;
      await evaluate(suite, record, { maxConcurrency: 1 });
      expect(await record.getResults()).toHaveLength(1);
      expect(respond).toHaveBeenCalledTimes(2);
    } finally {
      controller.abort();
      await pending;
    }
  });

  it.each(['empty output array', 'pending function call'] as const)(
    'does not promote %s to a completed plain answer',
    async (shape) => {
      respond.mockResolvedValue(
        reply(
          'not-a-plain-answer',
          shape === 'empty output array'
            ? []
            : [
                {
                  type: 'function_call',
                  call_id: 'call-pending',
                  name: 'pending',
                  arguments: '{}',
                },
              ],
          { usage: modelUsage },
        ),
      );
      const target = targetFor();
      const hold = holdProcessing(target);
      const controller = new AbortController();
      const suite = suiteFor(target);
      const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
      const pending = evaluate(suite, record, {
        maxConcurrency: 1,
        pauseSignal: controller.signal,
      });
      try {
        await waitForStage(hold.started.promise, pending);
        controller.abort(new Error('Pause an unfinished plain-answer representation'));
        await pending;
        expect(await record.getResults()).toHaveLength(0);
        hold.release.resolve();
        await hold.finished();
        expect(await record.getResults()).toHaveLength(0);
        cliState.resume = true;
        await evaluate(suite, record, { maxConcurrency: 1 });
        expect(await record.getResults()).toHaveLength(1);
        expect(respond).toHaveBeenCalledTimes(2);
      } finally {
        controller.abort();
        hold.release.resolve();
        await pending;
        await hold.finished();
      }
    },
  );

  it('keeps a completed auxiliary response out of target rows', async () => {
    const target = targetFor();
    const hold = holdProcessing(target);
    const controller = new AbortController();
    const suite = suiteFor(target, 'auxiliary');
    const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
    const pending = evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });
    try {
      await waitForStage(hold.started.promise, pending);
      controller.abort(new Error('Pause an auxiliary Foundry response'));
      await pending;
      expect(await record.getResults()).toHaveLength(0);
      hold.release.resolve();
      await hold.finished();
      expect(await record.getResults()).toHaveLength(0);
      cliState.resume = true;
      await evaluate(suite, record, { maxConcurrency: 1 });
      expect(await record.getResults()).toHaveLength(1);
      expect(respond).toHaveBeenCalledTimes(2);
    } finally {
      controller.abort();
      hold.release.resolve();
      await pending;
      await hold.finished();
    }
  });

  it('preserves an independent processor failure without cancellation accounting', async () => {
    const target = targetFor();
    const access = target as unknown as ProcessorAccess;
    vi.spyOn(access, 'processResponse').mockRejectedValueOnce(
      new Error('independent processor failure'),
    );
    const suite = suiteFor(target);
    const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
    await evaluate(suite, record, { maxConcurrency: 1 });
    const rows = await record.getResults();
    expect(rows).toHaveLength(1);
    expect(rows[0].success).toBe(false);
    expect(rows[0].error).toContain('independent processor failure');
    expect(rows[0].response?.metadata?.interruptedStrategy).toBeUndefined();
    expect(rows[0].response?.metadata?.completedTargetResponses).toBeUndefined();
    expect(respond).toHaveBeenCalledOnce();
  });

  it('keeps normal completion and a subsequent cache hit unchanged', async () => {
    await cache.withCacheNamespace(randomUUID(), () =>
      cache.withCacheEnabled(true, async () => {
        const target = targetFor();
        const call = vi.spyOn(target, 'callApi');
        const suite = suiteFor(target);
        const first = await Eval.create({}, suite.prompts, { id: randomUUID() });
        await evaluate(suite, first, { maxConcurrency: 1 });
        const second = await Eval.create({}, suite.prompts, { id: randomUUID() });
        await evaluate(suite, second, { maxConcurrency: 1 });
        expect((await first.getResults())[0].success).toBe(true);
        expect((await second.getResults())[0].success).toBe(true);
        expect(await call.mock.results[0].value).toMatchObject({
          output: 'paid plain answer',
          cost: 0.25,
          cached: false,
          tokenUsage: { total: 5, numRequests: 1 },
        });
        expect(await call.mock.results[1].value).toMatchObject({
          output: 'paid plain answer',
          cost: 0.25,
          cached: true,
          tokenUsage: { total: 5, cached: 5, numRequests: 1 },
        });
        expect(respond).toHaveBeenCalledOnce();
      }),
    );
  });
});
