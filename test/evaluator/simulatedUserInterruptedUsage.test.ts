import { randomUUID } from 'node:crypto';

import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { disableCache, enableCache } from '../../src/cache';
import cliState from '../../src/cliState';
import { evaluate } from '../../src/evaluator';
import Eval from '../../src/models/eval';
import { PromptfooSimulatedUserProvider } from '../../src/providers/promptfoo';
import { providerRegistry } from '../../src/providers/providerRegistry';
import { SequenceProvider } from '../../src/providers/sequence';
import { SimulatedUser } from '../../src/providers/simulatedUser';
import RedteamMischievousUserProvider from '../../src/redteam/providers/mischievousUser';
import {
  getProviderCallExecutionContext,
  withProviderCallExecutionContext,
} from '../../src/scheduler/providerCallExecutionContext';
import telemetry from '../../src/telemetry';
import { ResultFailureReason } from '../../src/types/index';
import { createDeferred } from '../util/utils';
import { describeCancellationEvaluator } from './cancellationLifecycle';
import { toPrompt } from './helpers';

import type {
  ApiProvider,
  CallApiContextParams,
  CallApiOptionsParams,
  ProviderResponse,
  TestSuite,
  TokenUsage,
} from '../../src/types/index';

const generationUrl = 'https://interrupted-generation.example/generate';
const generationUsage = { prompt: 3, completion: 4, total: 7, numRequests: 1 };

function paidResponse(): ProviderResponse {
  return {
    output: 'Completed target answer',
    tokenUsage: { prompt: 2, completion: 3, total: 5, numRequests: 1 },
    cost: 0.25,
  };
}

function simulationFor(attacker: boolean, maxTurns = 2) {
  return attacker
    ? new RedteamMischievousUserProvider({ injectVar: 'attack', maxTurns })
    : new SimulatedUser({ config: { maxTurns } });
}

class BoundSequence extends SequenceProvider {
  constructor(private readonly child: ApiProvider) {
    super({ config: { inputs: ['Nested conversation'] } });
  }

  override callApi(prompt: string, context?: CallApiContextParams, options?: CallApiOptionsParams) {
    return super.callApi(prompt, { ...context!, originalProvider: this.child }, options);
  }
}

function suiteFor(
  target: ApiProvider,
  simulation: SimulatedUser,
  { seeded = false, nested = false } = {},
): TestSuite {
  const bound: ApiProvider = {
    id: () => simulation.id(),
    callApi: (prompt, context, options) =>
      simulation.callApi(prompt, { ...context!, originalProvider: target }, options),
  };
  return {
    providers: [target],
    prompts: [toPrompt('Question: {{attack}}')],
    defaultTest: {
      provider: nested ? new BoundSequence(bound) : simulation,
      vars: {
        attack: 'Usage fixture question',
        ...(seeded && { initialMessages: [{ role: 'user', content: 'Seeded question' }] }),
      },
    },
    tests: [{}],
  };
}

describeCancellationEvaluator('interrupted simulated-user generation accounting', () => {
  beforeEach(() => {
    disableCache();
    vi.spyOn(telemetry, 'record').mockImplementation(() => {});
    vi.stubEnv('PROMPTFOO_REMOTE_GENERATION_URL', generationUrl);
    vi.stubEnv('PROMPTFOO_DISABLE_REMOTE_GENERATION', 'false');
    vi.stubEnv('PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION', 'false');
    vi.stubEnv('PROMPTFOO_DISABLE_ADAPTIVE_SCHEDULER', 'true');
  });

  afterEach(async () => {
    await providerRegistry.shutdownAll();
    vi.unstubAllEnvs();
    enableCache();
  });

  function completedGeneration() {
    return Response.json({ result: 'Generated question', tokenUsage: generationUsage });
  }

  function generationThen(next: (signal: AbortSignal) => Promise<Response>, cachedFirst = false) {
    const calls = vi.spyOn(PromptfooSimulatedUserProvider.prototype, 'callApi');
    if (cachedFirst) {
      // Exercise the provider response contract for a locally cached generation.
      // The next request still runs through the actual HTTP/cancellation adapter.
      calls.mockResolvedValueOnce({
        output: 'Generated cached question',
        cached: true,
        tokenUsage: { total: 0, cached: 7, numRequests: 0 },
      });
    }
    let networkCalls = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = input instanceof Request ? input.url : String(input);
      expect(url).toBe(generationUrl);
      networkCalls++;
      if (!cachedFirst && networkCalls === 1) {
        return completedGeneration();
      }
      const signal = init?.signal ?? (input instanceof Request ? input.signal : undefined);
      if (!signal) {
        throw new Error('Expected a generated-user cancellation signal');
      }
      return next(signal);
    });
    return calls;
  }

  async function expectRetained(
    record: Eval,
    attacker: boolean,
    targetCount: number,
    cached = false,
  ) {
    const rows = await record.getResults();
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({
      success: false,
      failureReason: ResultFailureReason.ERROR,
      response: {
        output: 'Completed target answer',
        cost: targetCount * 0.25,
        incurredCost: targetCount * 0.25,
        metadata: { interruptedStrategy: true },
      },
    });
    expect(rows[0].response?.error).toContain('Evaluation paused');
    expect(rows[0].response?.tokenUsage).toMatchObject(
      attacker
        ? {
            total: targetCount * 5,
            numRequests: targetCount,
            attacker: { total: 7, numRequests: 1 },
          }
        : { total: targetCount * 5 + 7, numRequests: targetCount + 1 },
    );
    if (cached) {
      expect(rows[0].response?.tokenUsage?.incurredTokenUsage).toMatchObject({
        total: targetCount * 5,
        numRequests: targetCount,
        ...(attacker && { attacker: { total: 0, numRequests: 0 } }),
      });
    }
    const snapshots = rows[0].response?.metadata?.completedTargetResponses as {
      response: ProviderResponse;
      accountingOnly?: boolean;
    }[];
    expect(snapshots.filter((snapshot) => !snapshot.accountingOnly)).toHaveLength(targetCount);
    const usage = snapshots.filter((snapshot) => snapshot.accountingOnly);
    expect(usage).toHaveLength(1);
    expect(usage[0].response.cost).toBeUndefined();
    expect(usage[0].response.output).toBeUndefined();
    expect(usage[0].response.error).toBeUndefined();
    return rows;
  }

  it.each(
    [false, true].flatMap((attacker) =>
      [
        { name: 'generated first turn', seeded: false, cached: false },
        { name: 'seeded history', seeded: true, cached: false },
        { name: 'cached generation', seeded: false, cached: true },
      ].map((fixture) => ({ ...fixture, attacker })),
    ),
  )('retains $name before the next user cancellation (attacker: $attacker)', async (fixture) => {
    const controller = new AbortController();
    const waiting = createDeferred<void>();
    const generation = generationThen(
      (signal) =>
        new Promise<Response>((_resolve, reject) => {
          signal.throwIfAborted();
          signal.addEventListener('abort', () => reject(signal.reason), { once: true });
          waiting.resolve();
        }),
      fixture.cached,
    );
    const target: ApiProvider = {
      id: () => 'interrupted-generation-target',
      callApi: vi.fn<ApiProvider['callApi']>().mockImplementation(async () => paidResponse()),
    };
    const simulation = simulationFor(fixture.attacker);
    const suite = suiteFor(target, simulation, fixture);
    const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
    const pending = evaluate(suite, record, {
      maxConcurrency: 1,
      pauseSignal: controller.signal,
    });
    try {
      await Promise.race([
        waiting.promise,
        pending.then(() => {
          throw new Error('Evaluation ended before the next user request started');
        }),
      ]);
      controller.abort(new Error('pause during the next user request'));
      await pending;

      const count = fixture.seeded ? 2 : 1;
      const rows = await expectRetained(record, fixture.attacker, count, fixture.cached);
      cliState.resume = true;
      await evaluate(suite, record, { maxConcurrency: 1 });
      expect(await record.getResults()).toEqual(rows);
      expect(generation).toHaveBeenCalledTimes(2);
      expect(target.callApi).toHaveBeenCalledTimes(count);
    } finally {
      controller.abort();
      await pending;
    }
  });

  it.each(
    [false, true].flatMap((attacker) => [false, true].map((nested) => ({ attacker, nested }))),
  )(
    'keeps prior generation while the next user body hangs (attacker: $attacker, nested: $nested)',
    async ({ attacker, nested }) => {
      vi.stubEnv('PROMPTFOO_DISABLE_ADAPTIVE_SCHEDULER', nested ? 'false' : 'true');
      const controller = new AbortController();
      const reading = createDeferred<void>();
      const finished = createDeferred<void>();
      const releaseBody = createDeferred<void>();
      const generation = generationThen(async () => {
        const body = new ReadableStream<Uint8Array>({
          async start(stream) {
            await releaseBody.promise;
            stream.enqueue(
              new TextEncoder().encode(
                JSON.stringify({
                  result: 'Late generated question',
                  tokenUsage: { prompt: 99, total: 99, numRequests: 1 },
                }),
              ),
            );
            stream.close();
          },
        });
        const response = new Response(body, {
          headers: { 'content-type': 'application/json' },
        });
        const parse = response.json.bind(response);
        vi.spyOn(response, 'json').mockImplementation(() => {
          reading.resolve();
          return parse();
        });
        return response;
      });
      const target: ApiProvider = {
        id: () => 'hanging-generation-target',
        callApi: vi.fn<ApiProvider['callApi']>().mockImplementation(async () => paidResponse()),
      };
      const simulation = simulationFor(attacker);
      const invoke = simulation.callApi.bind(simulation);
      const observedUsage: TokenUsage[] = [];
      vi.spyOn(simulation, 'callApi').mockImplementation(async (...args) => {
        const executionContext = getProviderCallExecutionContext();
        try {
          return await withProviderCallExecutionContext(
            {
              ...executionContext,
              onTargetResponse: (prompt, response, metadata) => {
                if (metadata?.additionalUsage) {
                  observedUsage.push(metadata.additionalUsage.tokenUsage);
                }
                executionContext?.onTargetResponse?.(prompt, response, metadata);
              },
            },
            () => invoke(...args),
          );
        } finally {
          finished.resolve();
        }
      });
      const suite = suiteFor(target, simulation, { nested });
      const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
      const pending = evaluate(suite, record, {
        maxConcurrency: 1,
        pauseSignal: controller.signal,
      });
      try {
        await Promise.race([
          reading.promise,
          pending.then(() => {
            throw new Error('Evaluation ended before the next user body was pending');
          }),
        ]);
        controller.abort(new Error('pause before the generated-user body finishes'));
        await pending;

        const rows = await expectRetained(record, attacker, 1);
        expect(observedUsage.length).toBeGreaterThan(0);
        const retainedUsage = structuredClone(observedUsage[0]);
        releaseBody.resolve();
        await finished.promise;
        expect(observedUsage[0]).toEqual(retainedUsage);
        expect(await record.getResults()).toEqual(rows);
        cliState.resume = true;
        await evaluate(suite, record, { maxConcurrency: 1 });
        expect(await record.getResults()).toEqual(rows);
        expect(generation).toHaveBeenCalledTimes(2);
        expect(target.callApi).toHaveBeenCalledOnce();
      } finally {
        controller.abort();
        releaseBody.resolve();
        await pending;
        await finished.promise;
      }
    },
  );

  it.each(
    [false, true].flatMap((attacker) => [false, true].map((marker) => ({ attacker, marker }))),
  )(
    'keeps an unfinished first target resumable (attacker: $attacker, marker: $marker)',
    async ({ attacker, marker }) => {
      const controller = new AbortController();
      const waiting = createDeferred<void>();
      const generation = vi.spyOn(PromptfooSimulatedUserProvider.prototype, 'callApi');
      vi.spyOn(globalThis, 'fetch').mockImplementation(async () => completedGeneration());
      let finishTarget = false;
      const target: ApiProvider = {
        id: () => 'unfinished-generation-target',
        callApi: vi
          .fn<ApiProvider['callApi']>()
          .mockImplementation(async (prompt, _context, options) => {
            if (finishTarget) {
              return paidResponse();
            }
            if (marker) {
              getProviderCallExecutionContext()?.onTargetResponse?.(
                prompt,
                {},
                {
                  aggregateOnly: true,
                },
              );
            }
            const signal = options?.abortSignal;
            if (!signal) {
              throw new Error('Expected the first target cancellation signal');
            }
            return new Promise<ProviderResponse>((_resolve, reject) => {
              signal.addEventListener('abort', () => reject(signal.reason), { once: true });
              waiting.resolve();
            });
          }),
      };
      const simulation = simulationFor(attacker, 1);
      const suite = suiteFor(target, simulation);
      const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
      const pending = evaluate(suite, record, {
        maxConcurrency: 1,
        pauseSignal: controller.signal,
      });
      try {
        await Promise.race([
          waiting.promise,
          pending.then(() => {
            throw new Error('Evaluation ended before its first target was pending');
          }),
        ]);
        controller.abort(new Error('pause before the first target completes'));
        await pending;
        expect(await record.getResults()).toHaveLength(0);

        finishTarget = true;
        cliState.resume = true;
        await evaluate(suite, record, { maxConcurrency: 1 });
        const rows = await record.getResults();
        expect(rows).toHaveLength(1);
        expect(rows[0].success).toBe(true);
        expect(generation).toHaveBeenCalledTimes(2);
        expect(target.callApi).toHaveBeenCalledTimes(2);
      } finally {
        controller.abort();
        await pending;
      }
    },
  );

  it.each([
    { name: 'Error', failure: new Error('Independent generated-user failure') },
    { name: 'AbortError', failure: new DOMException('Independent user abort', 'AbortError') },
  ])('preserves an independent $name when the caller also cancels', async ({ failure }) => {
    const controller = new AbortController();
    const original = PromptfooSimulatedUserProvider.prototype.callApi;
    const generation = vi
      .spyOn(PromptfooSimulatedUserProvider.prototype, 'callApi')
      .mockImplementationOnce(function (this: PromptfooSimulatedUserProvider, ...args) {
        return original.apply(this, args);
      })
      .mockImplementationOnce(async () => {
        controller.abort(new Error('Concurrent caller pause'));
        throw failure;
      });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => completedGeneration());
    const target: ApiProvider = {
      id: () => 'independent-generation-failure-target',
      callApi: vi.fn<ApiProvider['callApi']>().mockImplementation(async () => paidResponse()),
    };
    const simulation = simulationFor(false);
    const invoke = simulation.callApi.bind(simulation);
    let thrown: unknown;
    vi.spyOn(simulation, 'callApi').mockImplementation(async (...args) => {
      try {
        return await invoke(...args);
      } catch (error) {
        thrown = error;
        throw error;
      }
    });
    const suite = suiteFor(target, simulation);
    const record = await Eval.create({}, suite.prompts, { id: randomUUID() });

    await evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });

    expect(thrown).toBe(failure);
    const rows = await record.getResults();
    expect(rows).toHaveLength(1);
    expect(rows[0].failureReason).toBe(ResultFailureReason.ERROR);
    expect(rows[0].error).toContain(failure.message);
    expect(rows[0].error).not.toContain('Evaluation paused');
    cliState.resume = true;
    await evaluate(suite, record, { maxConcurrency: 1 });
    expect(await record.getResults()).toEqual(rows);
    expect(generation).toHaveBeenCalledTimes(2);
    expect(target.callApi).toHaveBeenCalledOnce();
  });
});
