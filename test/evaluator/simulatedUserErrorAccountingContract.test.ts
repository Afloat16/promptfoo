import { randomUUID } from 'node:crypto';

import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { disableCache, enableCache } from '../../src/cache';
import cliState from '../../src/cliState';
import { evaluate } from '../../src/evaluator';
import Eval from '../../src/models/eval';
import { providerRegistry } from '../../src/providers/providerRegistry';
import { SimulatedUser } from '../../src/providers/simulatedUser';
import { callTargetProvider } from '../../src/redteam/providers/shared';
import {
  getProviderCallExecutionContext,
  withProviderCallExecutionContext,
} from '../../src/scheduler/providerCallExecutionContext';
import telemetry from '../../src/telemetry';
import { describeCancellationEvaluator } from './cancellationLifecycle';
import { toPrompt } from './helpers';

import type {
  ApiProvider,
  CallApiContextParams,
  CallApiOptionsParams,
  ProviderResponse,
  TestSuite,
} from '../../src/types/index';

class BoundSimulation extends SimulatedUser {
  constructor(private readonly child: ApiProvider) {
    super({
      config: {
        maxTurns: 0,
        initialMessages: [{ role: 'user', content: 'Seeded accounting question' }],
      },
    });
  }

  override callApi(prompt: string, context?: CallApiContextParams, options?: CallApiOptionsParams) {
    return super.callApi(prompt, { ...context!, originalProvider: this.child }, options);
  }
}

describeCancellationEvaluator('simulated-user explicit error accounting contract', () => {
  beforeEach(() => {
    vi.spyOn(telemetry, 'record').mockImplementation(() => {});
    disableCache();
  });

  afterEach(async () => {
    await providerRegistry.shutdownAll();
    enableCache();
  });

  it.each([
    { kind: 'independent terminal', aggregate: false, cost: 0.5, tokens: 10, snapshots: 2 },
    { kind: 'scoped aggregate', aggregate: true, cost: 0.25, tokens: 5, snapshots: 1 },
  ])('counts an equal-valued $kind according to its provenance', async (fixture) => {
    const controller = new AbortController();
    const reason = new Error('Pause after the completed composite error');
    const paid: ProviderResponse = {
      output: 'Completed paid prefix',
      tokenUsage: { prompt: 2, completion: 3, total: 5, numRequests: 1 },
      cost: 0.25,
    };
    // Identical accounting values cannot identify which work this response covers.
    const error: ProviderResponse = {
      error: 'Composite step failed',
      output: 'Completed diagnostic',
      tokenUsage: { prompt: 2, completion: 3, total: 5, numRequests: 1 },
      cost: 0.25,
    };
    const leaf: ApiProvider = {
      id: () => 'error-accounting-contract-leaf',
      callApi: vi
        .fn<ApiProvider['callApi']>()
        .mockImplementation(async (prompt) => (prompt === 'Prefix' ? paid : error)),
    };
    const composite: ApiProvider = {
      id: () => 'error-accounting-contract-composite',
      callApi: vi
        .fn<ApiProvider['callApi']>()
        .mockImplementation(async (prompt, context, options) => {
          const executionContext = getProviderCallExecutionContext();
          const onTargetResponse = executionContext?.onTargetResponse;
          const scope = {};
          await withProviderCallExecutionContext(
            {
              ...executionContext,
              onTargetResponse: (childPrompt, response, metadata) =>
                onTargetResponse?.(childPrompt, response, {
                  ...metadata,
                  scopes: [scope, ...(metadata?.scopes ?? [])],
                }),
            },
            () => callTargetProvider(leaf, 'Prefix', context, options),
          );
          if (fixture.aggregate) {
            // The producer knows that this error summarizes its completed prefix.
            onTargetResponse?.(prompt, error, { scopes: [scope], replaces: scope });
            return error;
          }
          // A separate unreported terminal call can have exactly the same bill.
          return leaf.callApi('Independent terminal', context, options);
        }),
    };
    const simulation = new BoundSimulation(composite);
    let returned: ProviderResponse | undefined;
    const strategy: ApiProvider = {
      id: () => 'error-accounting-contract-strategy',
      callApi: vi
        .fn<ApiProvider['callApi']>()
        .mockImplementation(async (prompt, context, options) => {
          returned = await callTargetProvider(simulation, prompt, context, options);
          await new Promise<void>((resolve) => setImmediate(resolve));
          controller.abort(reason);
          throw reason;
        }),
    };
    const suite: TestSuite = {
      providers: [composite],
      prompts: [toPrompt('Equal-valued error accounting')],
      defaultTest: { provider: strategy },
      tests: [{}],
    };
    const record = await Eval.create({}, suite.prompts, { id: randomUUID() });

    await evaluate(suite, record, { maxConcurrency: 1, pauseSignal: controller.signal });

    expect(returned?.error).toBe(error.error);
    const rows = await record.getResults();
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({
      success: false,
      cost: fixture.cost,
      response: {
        error: error.error,
        cost: fixture.cost,
        incurredCost: fixture.cost,
        tokenUsage: { total: fixture.tokens },
        metadata: { interruptedStrategy: true },
      },
    });
    const snapshots = rows[0].response?.metadata?.completedTargetResponses as {
      response: ProviderResponse;
    }[];
    expect(snapshots).toHaveLength(fixture.snapshots);
    expect(snapshots.filter((snapshot) => snapshot.response.error)).toHaveLength(1);
    cliState.resume = true;
    await evaluate(suite, record, { maxConcurrency: 1 });
    expect(await record.getResults()).toEqual(rows);
    expect(strategy.callApi).toHaveBeenCalledOnce();
    expect(composite.callApi).toHaveBeenCalledOnce();
    expect(leaf.callApi).toHaveBeenCalledTimes(fixture.aggregate ? 1 : 2);
  });
});
