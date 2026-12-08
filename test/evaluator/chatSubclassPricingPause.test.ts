import { randomUUID } from 'node:crypto';

import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import * as cache from '../../src/cache';
import cliState from '../../src/cliState';
import { evaluate } from '../../src/evaluator';
import Eval from '../../src/models/eval';
import { loadApiProvider } from '../../src/providers';
import { SimulatedUser } from '../../src/providers/simulatedUser';
import telemetry from '../../src/telemetry';
import { ResultFailureReason } from '../../src/types/index';
import { createDeferred } from '../util/utils';
import { describeCancellationEvaluator } from './cancellationLifecycle';
import { toPrompt } from './helpers';

import type { ApiProvider, ProviderResponse, TestSuite } from '../../src/types/index';

const question = 'subclass pricing question';
const fixtures = [
  {
    name: 'Hyperbolic',
    path: 'hyperbolic:deepseek-ai/DeepSeek-R1',
    unknownPath: 'hyperbolic:unknown-pricing-fixture',
    cost: 0.00268,
  },
  {
    name: 'Meta',
    path: 'meta:chat:muse-spark-1.1',
    unknownPath: 'meta:chat:unknown-pricing-fixture',
    cost: 0.0055,
  },
];

function completedChat(
  message: Record<string, unknown> = { role: 'assistant', content: 'paid answer' },
  usage: Record<string, unknown> = {
    prompt_tokens: 1000,
    completion_tokens: 1000,
    total_tokens: 2000,
  },
  finishReason = 'stop',
) {
  return {
    id: 'subclass-pricing-pause',
    object: 'chat.completion',
    choices: [{ index: 0, finish_reason: finishReason, message }],
    usage,
  };
}

describeCancellationEvaluator('chat subclass pricing before completion publication', () => {
  let requests = 0;

  beforeEach(() => {
    cache.disableCache();
    requests = 0;
    vi.spyOn(telemetry, 'record').mockImplementation(() => {});
    respondWith(completedChat());
  });

  afterEach(() => {
    cache.enableCache();
  });

  function respondWith(data: ReturnType<typeof completedChat>) {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = input instanceof Request ? input.url : String(input);
      expect([
        'https://api.hyperbolic.xyz/v1/chat/completions',
        'https://api.meta.ai/v1/chat/completions',
      ]).toContain(url);
      requests++;
      return Response.json(data);
    });
  }

  function targetFor(path: string, config: Record<string, unknown> = {}) {
    return loadApiProvider(path, {
      options: { config: { apiKey: 'fixture-key', maxRetries: 0, ...config } },
    });
  }

  function suiteFor(target: ApiProvider, simulated = false): TestSuite {
    return {
      providers: [target],
      prompts: [toPrompt(question)],
      ...(simulated && {
        defaultTest: {
          provider: new SimulatedUser({
            config: {
              maxTurns: 0,
              initialMessages: [{ role: 'user', content: question }],
            },
          }),
        },
      }),
      tests: [{}],
    };
  }

  function pauseAfterTransport(controller: AbortController) {
    const original = cache.fetchWithCache;
    return vi.spyOn(cache, 'fetchWithCache').mockImplementation(async (...args) => {
      const response = await original(...args);
      controller.abort(new Error('pause after subclass reply delivery'));
      return response;
    });
  }

  async function expectRetained(
    record: Eval,
    expectedCost: number | undefined,
    incurredCost = expectedCost,
  ) {
    const rows = await record.getResults();
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({
      success: false,
      failureReason: ResultFailureReason.ERROR,
      response: { metadata: { interruptedStrategy: true } },
    });
    const snapshots = rows[0].response?.metadata?.completedTargetResponses as {
      response: ProviderResponse;
    }[];
    expect(snapshots).toHaveLength(1);
    if (expectedCost === undefined) {
      expect(rows[0].response?.cost).toBeUndefined();
      expect(snapshots[0].response.cost).toBeUndefined();
    } else {
      expect(rows[0].cost).toBeCloseTo(expectedCost, 10);
      expect(rows[0].response?.cost).toBeCloseTo(expectedCost, 10);
      expect(snapshots[0].response.cost).toBeCloseTo(expectedCost, 10);
    }
    if (incurredCost === undefined) {
      expect(rows[0].response?.incurredCost).toBeUndefined();
    } else {
      expect(rows[0].response?.incurredCost).toBeCloseTo(incurredCost, 10);
    }
    return rows;
  }

  for (const fixture of fixtures) {
    it.each(['direct', 'simulation'] as const)(
      `retains ${fixture.name} normal pricing through %s delivery without replay`,
      async (driver) => {
        const target = await targetFor(fixture.path);
        const normal = await target.callApi(question);
        expect(normal.cost).toBeCloseTo(fixture.cost, 10);
        const controller = new AbortController();
        const spy = pauseAfterTransport(controller);
        const suite = suiteFor(target, driver === 'simulation');
        const record = await Eval.create({}, suite.prompts, { id: randomUUID() });

        await evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });

        const rows = await expectRetained(record, fixture.cost);
        expect(rows[0].response).toMatchObject({
          output: 'paid answer',
          cached: false,
          tokenUsage: { prompt: 1000, completion: 1000, total: 2000, numRequests: 1 },
        });
        expect(requests).toBe(2);
        spy.mockRestore();
        cliState.resume = true;
        await evaluate(suite, record, { maxConcurrency: 1 });
        expect(await record.getResults()).toEqual(rows);
        expect(requests).toBe(2);
      },
    );

    it(`prices ${fixture.name} while cache publication is pending`, async () => {
      const target = await targetFor(fixture.path);
      expect((await target.callApi(question)).cost).toBeCloseTo(fixture.cost, 10);
      const controller = new AbortController();
      const prepared = createDeferred<void>();
      const writing = createDeferred<void>();
      const release = createDeferred<void>();
      const original = cache.fetchWithCache;
      vi.spyOn(cache, 'fetchWithCache').mockImplementation((...args) => {
        const observe = args[6];
        args[6] = (response) => {
          observe?.(response);
          prepared.resolve();
        };
        return original(...args);
      });
      const backing = cache.getCache();
      const set = backing.set.bind(backing);
      let publication: Promise<unknown> | undefined;
      vi.spyOn(backing, 'set').mockImplementationOnce((...args) => {
        publication = release.promise.then(() => set(...args));
        writing.resolve();
        return publication;
      });
      const suite = suiteFor(target, true);
      const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
      await cache.withCacheNamespace(randomUUID(), () =>
        cache.withCacheEnabled(true, async () => {
          const pending = evaluate(suite, record, {
            maxConcurrency: 1,
            pauseSignal: controller.signal,
          });
          try {
            await Promise.race([
              Promise.all([prepared.promise, writing.promise]),
              pending.then(() => {
                throw new Error('Evaluation ended before cache publication was held');
              }),
            ]);
            controller.abort(new Error('pause during subclass cache publication'));
            await pending;
            const rows = await expectRetained(record, fixture.cost);
            release.resolve();
            await publication;
            expect(await record.getResults()).toEqual(rows);
            cliState.resume = true;
            await evaluate(suite, record, { maxConcurrency: 1 });
            expect(await record.getResults()).toEqual(rows);
            expect(requests).toBe(2);
          } finally {
            release.resolve();
            controller.abort();
            await pending;
            await publication;
          }
        }),
      );
    });

    it(`prices ${fixture.name} before a completed tool callback pauses`, async () => {
      const controller = new AbortController();
      let pauseCallback = false;
      const callback = vi.fn(async () => {
        if (pauseCallback) {
          controller.abort(new Error('pause after stored tool output'));
        }
        return 'stored';
      });
      respondWith(
        completedChat(
          {
            role: 'assistant',
            content: null,
            tool_calls: [
              { id: 'call-store', type: 'function', function: { name: 'store', arguments: '{}' } },
            ],
          },
          undefined,
          'tool_calls',
        ),
      );
      const target = await targetFor(fixture.path, {
        tools: [{ type: 'function', function: { name: 'store', parameters: { type: 'object' } } }],
        functionToolCallbacks: { store: callback },
      });
      const normal = await target.callApi(question);
      expect(normal.cost).toBeCloseTo(fixture.cost, 10);
      expect(normal.output).toBe('stored');
      pauseCallback = true;
      const suite = suiteFor(target);
      const record = await Eval.create({}, suite.prompts, { id: randomUUID() });

      await evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });

      const rows = await expectRetained(record, fixture.cost);
      expect(rows[0].response?.output).toBe('stored');
      cliState.resume = true;
      await evaluate(suite, record, { maxConcurrency: 1 });
      expect(await record.getResults()).toEqual(rows);
      expect(callback).toHaveBeenCalledTimes(2);
      expect(requests).toBe(2);
    });

    it(`preserves ${fixture.name} local-cache pricing without a new charge`, async () => {
      const target = await targetFor(fixture.path);
      const suite = suiteFor(target);
      const record = await Eval.create({}, suite.prompts, { id: randomUUID() });
      await cache.withCacheNamespace(randomUUID(), () =>
        cache.withCacheEnabled(true, async () => {
          expect((await target.callApi(question)).cost).toBeCloseTo(fixture.cost, 10);
          const normalCached = await target.callApi(question);
          expect(normalCached.cached).toBe(true);
          const controller = new AbortController();
          const spy = pauseAfterTransport(controller);

          await evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });

          const rows = await expectRetained(record, normalCached.cost, 0);
          expect(rows[0].response).toMatchObject({ output: 'paid answer', cached: true });
          spy.mockRestore();
          cliState.resume = true;
          await evaluate(suite, record, { maxConcurrency: 1 });
          expect(await record.getResults()).toEqual(rows);
          expect(requests).toBe(1);
        }),
      );
    });

    it.each(['unknown model', 'partial usage', 'explicit zero'] as const)(
      `preserves ${fixture.name} %s pricing on pause`,
      async (control) => {
        if (control === 'partial usage') {
          respondWith(completedChat(undefined, { completion_tokens: 1000 }));
        }
        const target = await targetFor(
          control === 'unknown model' ? fixture.unknownPath : fixture.path,
          control === 'explicit zero' ? { cost: 0 } : {},
        );
        const expected =
          control === 'explicit zero'
            ? 0
            : control === 'partial usage' && fixture.name === 'Meta'
              ? 0.00425
              : undefined;
        expect((await target.callApi(question)).cost).toBe(expected);
        const controller = new AbortController();
        pauseAfterTransport(controller);
        const suite = suiteFor(target);
        const record = await Eval.create({}, suite.prompts, { id: randomUUID() });

        await evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });

        await expectRetained(record, expected);
        expect(requests).toBe(2);
      },
    );
  }

  it('preserves the Hyperbolic alias and provider price overrides on pause', async () => {
    const target = await targetFor('hyperbolic:DeepSeek-R1', {
      inputCost: 0.001,
      outputCost: 0.003,
    });
    expect((await target.callApi(question)).cost).toBe(4);
    const controller = new AbortController();
    pauseAfterTransport(controller);
    const suite = suiteFor(target);
    const record = await Eval.create({}, suite.prompts, { id: randomUUID() });

    await evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });

    await expectRetained(record, 4);
  });

  it('prices Meta prompt-cache reads before publishing a paused reply', async () => {
    respondWith(
      completedChat(undefined, {
        prompt_tokens: 1000,
        completion_tokens: 1000,
        total_tokens: 2000,
        prompt_tokens_details: { cached_tokens: 400 },
      }),
    );
    const target = await targetFor('meta:chat:muse-spark-1.1');
    const expected = 600 * 1.25e-6 + 400 * 0.15e-6 + 1000 * 4.25e-6;
    expect((await target.callApi(question)).cost).toBeCloseTo(expected, 10);
    const controller = new AbortController();
    pauseAfterTransport(controller);
    const suite = suiteFor(target);
    const record = await Eval.create({}, suite.prompts, { id: randomUUID() });

    await evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });

    await expectRetained(record, expected);
  });

  it('keeps Meta prompt model and price overrides on a paused reply', async () => {
    const target = await targetFor('meta:chat:muse-spark-1.1');
    const suite = suiteFor(target);
    suite.prompts[0].config = {
      model: 'muse-spark-1.3-contributor',
      inputCost: 0.001,
      outputCost: 0.002,
    };
    const normal = await target.callApi(question, { vars: {}, prompt: suite.prompts[0] });
    expect(normal.cost).toBe(3);
    const controller = new AbortController();
    pauseAfterTransport(controller);
    const record = await Eval.create({}, suite.prompts, { id: randomUUID() });

    await evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });

    await expectRetained(record, 3);
  });
});
